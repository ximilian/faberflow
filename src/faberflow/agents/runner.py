"""Tool-calling agent loop with tool-output sanitization and windowing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from faberflow.audit import AuditHook
from faberflow.sanitize import (
    RECEIPT_KEY,
    make_receipt,
    sanitize_tool_history,
    window_messages,
)

MAX_TOOL_OUTPUT_CHARS = 60_000
MAX_ERROR_CHARS = 300


class StructuredOutputError(ValueError):
    """The model's final answer did not match the requested schema."""

    def __init__(self, schema: str, errors: list[str]) -> None:
        super().__init__(f"{schema} output was rejected: {'; '.join(errors)}")
        self.schema = schema
        self.errors = errors


def schema_errors(exc: Exception) -> list[str]:
    if isinstance(exc, ValidationError):
        return [
            f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}"
            for e in exc.errors(include_input=False)
        ]
    return [str(exc)[:MAX_ERROR_CHARS]]


def _rejection_detail(exc: Exception) -> Any:
    """What the model actually sent: logged for debugging, never fed back."""
    if isinstance(exc, ValidationError):
        return exc.errors(include_url=False)
    return {"error": str(exc), "llm_output": getattr(exc, "llm_output", None)}


def _reply_metadata(reply: BaseMessage) -> dict[str, Any]:
    meta = getattr(reply, "response_metadata", None) or {}
    return {
        "usage": getattr(reply, "usage_metadata", None),
        "model": meta.get("model_name"),
        "finish_reason": meta.get("finish_reason"),
    }


@dataclass
class AgentRun[T: BaseModel]:
    output: T | None
    messages: list[AnyMessage] = field(default_factory=list)
    tool_errors: list[str] = field(default_factory=list)


def execute_tool_call(
    tools: Mapping[str, BaseTool],
    call: ToolCall,
    config: RunnableConfig,
    audit: AuditHook,
    agent: str,
) -> ToolMessage:
    """Run one tool call; failures are reported to the model, never raised."""
    name, args, call_id = call["name"], call.get("args", {}), call["id"]
    tool = tools.get(name)
    if tool is None:
        content, is_error = (
            f"ERROR: tool {name!r} is not available to {agent}",
            True,
        )
    else:
        try:
            content, is_error = str(tool.invoke(args, config=config)), False
        except Exception as exc:  # report tool failures to the model
            content, is_error = f"ERROR: {type(exc).__name__}: {exc}", True
    if len(content) > MAX_TOOL_OUTPUT_CHARS:
        content = content[:MAX_TOOL_OUTPUT_CHARS] + "\n[truncated]"
    receipt = make_receipt(name, args, content, is_error=is_error)
    audit(
        "tool_call",
        {
            "tool": name,
            "call_id": call_id,
            "args": args,
            "error": is_error,
            "output": content,
            "receipt": receipt,
        },
    )
    return ToolMessage(
        content=content,
        tool_call_id=call_id or "",
        name=name,
        status="error" if is_error else "success",
        additional_kwargs={RECEIPT_KEY: receipt},
    )


class ToolCallingAgent:
    def __init__(
        self,
        llm: BaseChatModel,
        *,
        name: str,
        system_prompt: str,
        tools: Sequence[BaseTool],
        max_iterations: int,
        window: int,
        audit: AuditHook | None = None,
        structured_method: str | None = None,
    ) -> None:
        self.llm = llm
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in tools}
        self.max_iterations = max_iterations
        self.window = window
        self.audit = audit or (lambda _event, _fields: None)
        self.structured_method = structured_method

    def _execute(self, call: ToolCall, config: RunnableConfig) -> ToolMessage:
        return execute_tool_call(
            self.tools, call, config, self.audit, self.name
        )

    def run[T: BaseModel](
        self,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None = None,
    ) -> AgentRun[T]:
        messages: list[AnyMessage] = [
            SystemMessage(self.system_prompt),
            HumanMessage(instruction),
        ]
        tool_errors: list[str] = []
        self.audit(
            "agent_start",
            {
                "agent": self.name,
                "system_prompt": self.system_prompt,
                "instruction": instruction,
                "tools": sorted(self.tools),
            },
        )
        bound = (
            self.llm.bind_tools(list(self.tools.values()))
            if self.tools
            else self.llm
        )
        if self.tools:
            for iteration in range(self.max_iterations):
                sent = window_messages(messages, self.window)
                reply = bound.invoke(sent, config=_llm_config(config))
                messages.append(reply)
                calls = reply.tool_calls if isinstance(reply, AIMessage) else []
                self.audit(
                    "llm_turn",
                    {
                        "iteration": iteration,
                        "messages_sent": len(sent),
                        "content": reply.content,
                        "tool_calls": calls,
                        **_reply_metadata(reply),
                    },
                )
                if not calls:
                    break
                for call in calls:
                    result = self._execute(call, config)
                    if result.status == "error":
                        tool_errors.append(str(result.content))
                    messages.append(result)
                messages = sanitize_tool_history(messages)
            else:
                self.audit("max_iterations", {"limit": self.max_iterations})

        output: T | None = None
        if output_schema is not None:
            structured = (
                self.llm.with_structured_output(
                    output_schema, method=self.structured_method
                )
                if self.structured_method
                else self.llm.with_structured_output(output_schema)
            )
            final_prompt = HumanMessage(
                f"Produce the final `{output_schema.__name__}` result "
                "for this work as structured output."
            )
            context = window_messages(
                sanitize_tool_history([*messages, final_prompt]), self.window
            )
            try:
                result = structured.invoke(
                    _drop_dangling_tool_calls(context),
                    config=_llm_config(config),
                )
                output = (
                    result
                    if isinstance(result, output_schema)
                    else output_schema.model_validate(result)
                )
            except (ValidationError, OutputParserException) as exc:
                self.audit(
                    "structured_output",
                    {
                        "schema": output_schema.__name__,
                        "messages_sent": len(context),
                        "errors": schema_errors(exc),
                        "detail": _rejection_detail(exc),
                    },
                )
                raise StructuredOutputError(
                    output_schema.__name__, schema_errors(exc)
                ) from exc
            self.audit(
                "structured_output",
                {
                    "schema": output_schema.__name__,
                    "messages_sent": len(context),
                    "output": output,
                },
            )
        self.audit(
            "agent_end", {"agent": self.name, "tool_errors": len(tool_errors)}
        )
        return AgentRun(
            output=output,
            messages=sanitize_tool_history(messages),
            tool_errors=tool_errors,
        )


def _llm_config(config: RunnableConfig) -> RunnableConfig:
    # Only propagate callbacks/tags; tool config must not leak to the provider.
    return {
        k: v
        for k, v in config.items()
        if k in ("callbacks", "tags", "metadata")
    }  # type: ignore[return-value]


def _drop_dangling_tool_calls(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Strip unanswered tool calls (e.g. after max_iterations)."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    cleaned: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and any(
            c["id"] not in answered for c in message.tool_calls
        ):
            message = AIMessage(
                content=message.content or "(tool calls omitted)"
            )
        cleaned.append(message)
    keep_ids = {
        c["id"]
        for m in cleaned
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    }
    return [
        m
        for m in cleaned
        if not isinstance(m, ToolMessage) or m.tool_call_id in keep_ids
    ]
