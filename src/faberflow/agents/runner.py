"""Tool-calling agent loop with a file working set and budgeted history."""

from __future__ import annotations

import contextvars
import json
import re
import threading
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
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from faberflow.audit import Activity, AuditHook, UsageTotals
from faberflow.sanitize import (
    DEFAULT_HISTORY_TOKENS,
    DEFAULT_WORKING_SET_TOKENS,
    RECEIPT_KEY,
    WorkingSet,
    file_tool_path,
    make_receipt,
    sanitize_tool_history,
    window_messages,
)
from faberflow.state import RunOutcome, TestDefect
from faberflow.tools import describe_tool_call, read_file

MAX_TOOL_OUTPUT_CHARS = 60_000
# Cap and deduplicate tool calls inside a single AIMessage turn:
# 1. Models can enter token-repetition loops inside `tool_calls` and emit
#    thousands of duplicate `read_file` calls in one response.
# 2. `window_messages` always keeps the newest turn whole, so an unbounded
#    batch of tool calls in one turn bypasses the history budget and
#    overflows the provider's context limit on the next turn.
# 3. Chat-completions APIs require every `tool_call["id"]` in `AIMessage` to
#    have a matching `ToolMessage`, so duplicate or excess calls must receive
#    short synthetic `ToolMessage`s rather than being silently dropped.
MAX_TOOL_CALLS_PER_TURN = 16
# A response this far past the per-turn cap is a token-repetition loop, not a
# model that merely over-batched: truncating it and continuing would spend the
# rest of the iteration budget on a turn that was already pathological.
DEGENERATE_TOOL_CALLS_PER_TURN = 4 * MAX_TOOL_CALLS_PER_TURN
# A model that keeps re-requesting files already in its working set is looping,
# not working: every suppressed duplicate still costs a full iteration, so the
# run must end with a diagnosis instead of burning the whole budget and then
# reporting a generic "tool-call limit".
MAX_STALLED_TURNS = 3
STALLED_NOTE = (
    "Stopped after repeatedly re-reading files already in the working set."
)
OVERFLOW_NOTE = (
    "Stopped after one response requested more tool calls than a turn allows."
)
# Tool calls kept in the audit record of one turn; the count is always logged.
MAX_LOGGED_TOOL_CALLS = 32
MAX_ERROR_CHARS = 300
MAX_SUMMARY_CHARS = 2_000
STRUCTURED_OUTPUT_ATTEMPTS = 2
MUTATING_TOOLS = frozenset(
    {
        "replace_ast_node",
        "insert_ast_node",
        "upsert_module_statement",
        "add_import",
        "write_whole_file",
    }
)


class StructuredOutputError(ValueError):
    """The model's final answer did not match the requested schema."""

    def __init__(self, schema: str, errors: list[str]) -> None:
        super().__init__(f"{schema} output was rejected: {'; '.join(errors)}")
        self.schema = schema
        self.errors = errors


class LLMDeadlineError(TimeoutError):
    """A model call outlived its wall-clock deadline and was abandoned."""


def invoke_with_deadline(
    runnable: Runnable[Any, Any],
    messages: list[AnyMessage],
    config: RunnableConfig,
    deadline_seconds: float | None,
) -> Any:
    """Invoke `runnable`, giving up after `deadline_seconds` of wall clock.

    The call runs on a daemon thread that is abandoned on timeout: a blocked
    HTTP read cannot be cancelled, and the thread must not delay shutdown.
    """
    if deadline_seconds is None:
        return runnable.invoke(messages, config=config)
    box: dict[str, Any] = {}
    context = contextvars.copy_context()

    def work() -> None:
        try:
            box["result"] = context.run(
                runnable.invoke, messages, config=config
            )
        except BaseException as exc:  # re-raised on the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=work, name="llm-call", daemon=True)
    thread.start()
    thread.join(deadline_seconds)
    if thread.is_alive():
        raise LLMDeadlineError(
            f"model call exceeded its {deadline_seconds:g}s deadline"
        )
    if "error" in box:
        raise box["error"]
    return box["result"]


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
    raw_usage = getattr(reply, "usage_metadata", None)
    token_usage = meta.get("token_usage")
    usage: dict[str, Any] | None = None
    if isinstance(raw_usage, Mapping):
        usage = dict(raw_usage)
    if isinstance(token_usage, Mapping):
        if usage is None:
            usage = {}
        in_tok = token_usage.get("prompt_tokens")
        out_tok = token_usage.get("completion_tokens")
        tot_tok = token_usage.get("total_tokens")
        if in_tok is not None and "input_tokens" not in usage:
            usage["input_tokens"] = in_tok
        if out_tok is not None and "output_tokens" not in usage:
            usage["output_tokens"] = out_tok
        if tot_tok is not None and "total_tokens" not in usage:
            usage["total_tokens"] = tot_tok
        prompt_details = token_usage.get("prompt_tokens_details")
        if (
            isinstance(prompt_details, Mapping)
            and prompt_details.get("cached_tokens") is not None
        ):
            usage.setdefault("cached_tokens", prompt_details["cached_tokens"])
        comp_details = token_usage.get("completion_tokens_details")
        if (
            isinstance(comp_details, Mapping)
            and comp_details.get("reasoning_tokens") is not None
        ):
            usage.setdefault(
                "reasoning_tokens", comp_details["reasoning_tokens"]
            )
        if token_usage.get("cost") is not None:
            usage["cost"] = token_usage["cost"]
        if token_usage.get("cost_details") is not None:
            usage["cost_details"] = token_usage["cost_details"]
    return {
        "usage": usage,
        "model": meta.get("model_name"),
        "finish_reason": meta.get("finish_reason"),
    }


@dataclass
class AgentRun[T: BaseModel = BaseModel]:
    """One agent run.

    Coding agents return no `output`: verification, not the model's account
    of its own work, decides whether their edits succeeded.
    """

    output: T | None = None
    messages: list[AnyMessage] = field(default_factory=list)
    tool_errors: list[str] = field(default_factory=list)
    usage: UsageTotals = field(default_factory=UsageTotals)
    outcome: RunOutcome = RunOutcome.COMPLETED
    summary: str = ""
    files_edited: list[str] = field(default_factory=list)
    # Set when the agent called `report_test_defect`: a test it cannot satisfy
    # without contradicting the task's acceptance criteria.
    test_defect: TestDefect | None = None


def edited_files(messages: Sequence[AnyMessage]) -> list[str]:
    """Files changed by successful mutating tool calls, in call order."""
    succeeded = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and m.status != "error"
    }
    files: list[str] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            path = call.get("args", {}).get("filepath")
            if (
                call["name"] in MUTATING_TOOLS
                and call["id"] in succeeded
                and isinstance(path, str)
                and path not in files
            ):
                files.append(path)
    return files


def reported_test_defect(
    messages: Sequence[AnyMessage],
) -> TestDefect | None:
    """The last successful `report_test_defect` call, if the agent made one."""
    succeeded = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and m.status != "error"
    }
    found: TestDefect | None = None
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call["name"] != "report_test_defect":
                continue
            if call["id"] not in succeeded:
                continue
            args = call.get("args")
            if not isinstance(args, Mapping):
                continue
            try:
                found = TestDefect.model_validate(args)
            except ValidationError:
                continue
    return found


def run_summary(
    messages: Sequence[AnyMessage],
    files: list[str],
    outcome: RunOutcome,
    note: str = "",
) -> str:
    """The model's closing message, else a digest of what its tools did."""
    final = messages[-1] if messages else None
    text = (
        _text_of(final).strip()
        if isinstance(final, AIMessage) and not final.tool_calls
        else ""
    )
    if not text:
        text = f"Edited {', '.join(files)}." if files else "No files edited."
    if note:
        # A specific diagnosis beats the generic limit message: it is what the
        # retry feedback and `faberflow doctor` quote back to the user.
        text += f" {note}"
    elif outcome is RunOutcome.EXHAUSTED:
        text += " Stopped at the tool-call limit."
    return text[:MAX_SUMMARY_CHARS]


def finish_run[T: BaseModel](
    output: T | None,
    messages: list[AnyMessage],
    tool_errors: list[str],
    usage: UsageTotals,
    outcome: RunOutcome,
    note: str = "",
) -> AgentRun[T]:
    files = edited_files(messages)
    return AgentRun(
        output=output,
        messages=messages,
        tool_errors=tool_errors,
        usage=usage,
        outcome=outcome,
        summary=run_summary(messages, files, outcome, note),
        files_edited=files,
        test_defect=reported_test_defect(messages),
    )


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _text_of(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in content
    )


def _json_objects(text: str) -> list[dict[str, Any]]:
    """JSON objects in a final answer, last first: fenced blocks, then bare."""
    spans = [m.group(1) for m in _JSON_FENCE.finditer(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        spans.append(text[start : end + 1])
    objects: list[dict[str, Any]] = []
    for span in reversed(spans):
        try:
            data = json.loads(span)
        except ValueError:
            continue
        if isinstance(data, dict):
            objects.append(data)
    return objects


def parse_final_answer[T: BaseModel](
    schema: type[T], messages: Sequence[AnyMessage]
) -> T | None:
    """Validate the model's own final JSON, which keeps every field it wrote.

    Returns None when the answer holds no JSON shaped like `schema`, so the
    caller can fall back to a structured-output request. JSON that targets the
    schema but is invalid raises, with errors the model can act on.
    """
    final = messages[-1] if messages else None
    if not isinstance(final, AIMessage) or final.tool_calls:
        return None
    fields = set(schema.model_fields)
    for data in _json_objects(_text_of(final)):
        if not fields & set(data):
            continue
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            raise StructuredOutputError(
                schema.__name__, schema_errors(exc)
            ) from exc
    return None


def _schema_hint(schema: type[BaseModel]) -> str:
    return (
        "\n\nWhen your work is complete, end with a final message containing "
        "one JSON object, in a ```json fence, that matches this "
        f"`{schema.__name__}` JSON schema exactly (use these field names):\n"
        f"{json.dumps(schema.model_json_schema())}"
    )


def execute_tool_call(
    tools: Mapping[str, BaseTool],
    call: ToolCall,
    config: RunnableConfig,
    audit: AuditHook,
    agent: str,
) -> ToolMessage:
    """Run one tool call; failures are reported to the model, never raised."""
    name, args, call_id = call["name"], call.get("args", {}), call["id"]
    audit(
        "tool_start",
        {
            "tool": name,
            "call_id": call_id,
            "args": args,
            "activity": Activity(
                detail=describe_tool_call(
                    name, args if isinstance(args, Mapping) else None
                )
            ),
        },
    )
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
            "activity": Activity(detail="💭 Thinking…"),
        },
    )
    return ToolMessage(
        content=content,
        tool_call_id=call_id or "",
        name=name,
        status="error" if is_error else "success",
        additional_kwargs={RECEIPT_KEY: receipt},
    )


def _tool_call_key(call: ToolCall) -> tuple[str, str]:
    args = call.get("args", {})
    try:
        canonical = json.dumps(args, sort_keys=True, default=str)
    except TypeError:
        canonical = str(args)
    return call["name"], canonical


def _synthetic_tool_message(
    call: ToolCall, content: str, *, is_error: bool
) -> ToolMessage:
    name = call["name"]
    args = call.get("args", {})
    receipt = (
        make_receipt(
            name,
            args if isinstance(args, Mapping) else {},
            content,
            is_error=True,
        )
        if is_error
        else content
    )
    return ToolMessage(
        content=content,
        tool_call_id=call["id"] or "",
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
        history_tokens: int = DEFAULT_HISTORY_TOKENS,
        working_set_tokens: int = DEFAULT_WORKING_SET_TOKENS,
        audit: AuditHook | None = None,
        structured_method: str | None = None,
        deadline_seconds: float | None = None,
        activity: Activity | None = None,
    ) -> None:
        self.llm = llm
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in tools}
        self.max_iterations = max_iterations
        self.history_tokens = history_tokens
        self.working_set_tokens = working_set_tokens
        self.audit = audit or (lambda _event, _fields: None)
        self.structured_method = structured_method
        self.deadline_seconds = deadline_seconds
        base = activity or Activity()
        self.activity = Activity(
            emoji=base.emoji or "🤖",
            description=base.description or f"Running {name}",
            detail=base.detail,
        )

    def _invoke(
        self,
        runnable: Runnable[Any, Any],
        messages: list[AnyMessage],
        config: RunnableConfig,
    ) -> Any:
        return invoke_with_deadline(
            runnable, messages, _llm_config(config), self.deadline_seconds
        )

    def _execute(self, call: ToolCall, config: RunnableConfig) -> ToolMessage:
        return execute_tool_call(
            self.tools, call, config, self.audit, self.name
        )

    def _context(
        self, messages: Sequence[AnyMessage], views: WorkingSet
    ) -> list[AnyMessage]:
        """System prompt, task and file views, then budgeted history."""
        head = list(messages[:2])
        view = views.render()
        if view is not None:
            head.append(view)
        history = sanitize_tool_history(
            messages[2:], views.paths(), compact_older=False
        )
        return window_messages(head, history, self.history_tokens)

    @staticmethod
    def _track(
        call: ToolCall,
        result: ToolMessage,
        views: WorkingSet,
        config: RunnableConfig,
    ) -> None:
        args = call.get("args")
        path = file_tool_path(call["name"], args)
        if path is None or result.status == "error":
            return
        if (
            call["name"] == "read_file"
            and isinstance(args, Mapping)
            and args.get("start_line") is None
            and args.get("end_line") is None
        ):
            views.put(path, str(result.content))
            return
        try:
            fresh = read_file.invoke({"filepath": path}, config=config)
        except Exception:  # an unreadable file must not keep a stale view
            views.drop(path)
        else:
            views.put(path, str(fresh))

    def run[T: BaseModel](
        self,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None = None,
    ) -> AgentRun[T]:
        messages: list[AnyMessage] = [
            SystemMessage(self.system_prompt),
            HumanMessage(
                instruction + _schema_hint(output_schema)
                if output_schema is not None and self.tools
                else instruction
            ),
        ]
        tool_errors: list[str] = []
        self.audit(
            "agent_start",
            {
                "agent": self.name,
                "activity": self.activity.with_detail("💭 Thinking…"),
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
        run_usage = UsageTotals()
        outcome = RunOutcome.COMPLETED
        # Why the loop stopped early, when it was not a plain iteration cap.
        note = ""
        views = WorkingSet(self.working_set_tokens)
        read_since_edit: set[str] = set()
        length_nudged = False
        stalled_turns = 0
        if self.tools:
            for iteration in range(self.max_iterations):
                sent = self._context(messages, views)
                reply = self._invoke(bound, sent, config)
                calls = reply.tool_calls if isinstance(reply, AIMessage) else []
                meta = _reply_metadata(reply)
                run_usage = run_usage + UsageTotals.from_usage(
                    meta.get("usage")
                )
                self.audit(
                    "llm_turn",
                    {
                        "iteration": iteration,
                        "messages_sent": len(sent),
                        "content": reply.content,
                        # A repetition loop can emit thousands of calls; logging
                        # them all bloats the audit log without adding signal.
                        "tool_calls": calls[:MAX_LOGGED_TOOL_CALLS],
                        **(
                            {"tool_call_count": len(calls)}
                            if len(calls) > MAX_LOGGED_TOOL_CALLS
                            else {}
                        ),
                        **meta,
                        **(
                            {}
                            if calls
                            else {
                                "activity": Activity(
                                    detail="📦 Validating output…"
                                )
                            }
                        ),
                    },
                )
                if len(calls) > DEGENERATE_TOOL_CALLS_PER_TURN:
                    # Truncating and continuing would spend the remaining
                    # iterations on a turn that was already pathological.
                    outcome = RunOutcome.EXHAUSTED
                    note = OVERFLOW_NOTE
                    self.audit(
                        "degenerate_turn",
                        {
                            "tool_calls": len(calls),
                            "limit": DEGENERATE_TOOL_CALLS_PER_TURN,
                        },
                    )
                    break
                if not calls:
                    if meta.get("finish_reason") == "length":
                        if (
                            not length_nudged
                            and iteration + 1 < self.max_iterations
                        ):
                            length_nudged = True
                            if (
                                isinstance(reply, AIMessage)
                                and not _text_of(reply).strip()
                            ):
                                reply = reply.model_copy(
                                    update={"content": "[truncated]"}
                                )
                            messages.append(reply)
                            messages.append(
                                HumanMessage(
                                    "Your previous response hit the output "
                                    "token limit before calling a tool or "
                                    "completing. Call the required tool "
                                    "directly without lengthy reasoning."
                                )
                            )
                            continue
                        messages.append(reply)
                        outcome = RunOutcome.EXHAUSTED
                        break
                    messages.append(reply)
                    break
                seen_in_turn: set[tuple[str, str]] = set()
                executed_in_turn = 0
                # Calls answered with "you already have this" instead of being
                # executed: a turn made only of those is a stall, not progress.
                suppressed_in_turn = 0
                kept_calls: list[ToolCall] = []
                turn_results: list[ToolMessage] = []
                for idx, call in enumerate(calls):
                    key = _tool_call_key(call)
                    call_args = call.get("args")
                    full_read = (
                        call["name"] == "read_file"
                        and isinstance(call_args, Mapping)
                        and call_args.get("start_line") is None
                        and call_args.get("end_line") is None
                    )
                    read_path = (
                        file_tool_path(call["name"], call_args)
                        if full_read
                        else None
                    )
                    if key in seen_in_turn:
                        suppressed_in_turn += 1
                        kept_calls.append(call)
                        result = _synthetic_tool_message(
                            call,
                            f"[Duplicate tool call in the same turn: see the "
                            f"earlier {call['name']} output above]",
                            is_error=False,
                        )
                        turn_results.append(result)
                    elif (
                        read_path is not None
                        and read_path in read_since_edit
                        and read_path in views.paths()
                    ):
                        suppressed_in_turn += 1
                        kept_calls.append(call)
                        result = _synthetic_tool_message(
                            call,
                            f"[Already read {read_path} in an earlier turn "
                            "and no files have been modified since; its full "
                            "content is in `## Current file views` above. Do "
                            "not call read_file on it again.]",
                            is_error=False,
                        )
                        turn_results.append(result)
                    elif executed_in_turn >= MAX_TOOL_CALLS_PER_TURN:
                        dropped = len(calls) - idx
                        kept_calls.append(call)
                        result = _synthetic_tool_message(
                            call,
                            "ERROR: too many tool calls in a single turn "
                            f"(max {MAX_TOOL_CALLS_PER_TURN}); {dropped} "
                            "excess tool call(s) were dropped; continue in "
                            "the next turn",
                            is_error=True,
                        )
                        turn_results.append(result)
                        tool_errors.append(str(result.content))
                        break
                    else:
                        executed_in_turn += 1
                        kept_calls.append(call)
                        result = self._execute(call, config)
                        self._track(call, result, views, config)
                        if result.status != "error":
                            if call["name"] in MUTATING_TOOLS:
                                seen_in_turn.clear()
                                read_since_edit.clear()
                            else:
                                seen_in_turn.add(key)
                                if read_path is not None:
                                    read_since_edit.add(read_path)
                        if result.status == "error":
                            tool_errors.append(str(result.content))
                        turn_results.append(result)
                if len(kept_calls) < len(calls) and isinstance(
                    reply, AIMessage
                ):
                    extra = {
                        k: v
                        for k, v in reply.additional_kwargs.items()
                        if k != "tool_calls"
                    }
                    reply = reply.model_copy(
                        update={
                            "tool_calls": kept_calls,
                            "invalid_tool_calls": [],
                            "additional_kwargs": extra,
                        }
                    )
                messages.append(reply)
                messages.extend(turn_results)
                # A turn that only re-asked for files it already had made no
                # progress. Counting it lets the loop stop with a diagnosis
                # instead of silently spending the rest of the budget.
                stalled_turns = (
                    stalled_turns + 1
                    if suppressed_in_turn and not executed_in_turn
                    else 0
                )
                if stalled_turns >= MAX_STALLED_TURNS:
                    outcome = RunOutcome.EXHAUSTED
                    note = STALLED_NOTE
                    self.audit(
                        "stalled_turns",
                        {"turns": stalled_turns, "limit": MAX_STALLED_TURNS},
                    )
                    break
            else:
                outcome = RunOutcome.EXHAUSTED
                self.audit("max_iterations", {"limit": self.max_iterations})

        output: T | None = None
        if output_schema is not None:
            try:
                output = parse_final_answer(output_schema, messages)
            except StructuredOutputError as exc:
                self.audit(
                    "structured_output",
                    {
                        "schema": output_schema.__name__,
                        "source": "final_message",
                        "errors": exc.errors,
                    },
                )
                raise
        if output is not None and output_schema is not None:
            self.audit(
                "structured_output",
                {
                    "schema": output_schema.__name__,
                    "source": "final_message",
                    "output": output,
                },
            )
        elif output_schema is not None:
            output, struct_usage = self._invoke_structured(
                output_schema, messages, views, config
            )
            run_usage = run_usage + struct_usage
        self.audit(
            "agent_end",
            {
                "agent": self.name,
                "tool_errors": len(tool_errors),
                "usage": None if run_usage.empty else run_usage,
            },
        )
        return finish_run(
            output,
            sanitize_tool_history(messages),
            tool_errors,
            run_usage,
            outcome,
            note,
        )

    def _invoke_structured[T: BaseModel](
        self,
        output_schema: type[T],
        messages: list[AnyMessage],
        views: WorkingSet,
        config: RunnableConfig,
    ) -> tuple[T, UsageTotals]:
        structured = (
            self.llm.with_structured_output(
                output_schema, method=self.structured_method, include_raw=True
            )
            if self.structured_method
            else self.llm.with_structured_output(
                output_schema, include_raw=True
            )
        )
        base_prompt = (
            f"Produce the final `{output_schema.__name__}` result "
            "for this work as structured output."
        )
        last_exc: Exception | None = None
        last_sent = 0
        total_usage = UsageTotals()
        last_usage: dict[str, Any] | None = None
        for attempt in range(STRUCTURED_OUTPUT_ATTEMPTS):
            reason = (
                "; ".join(schema_errors(last_exc))
                if last_exc
                else "empty response"
            )
            prompt = (
                base_prompt
                if attempt == 0
                else (
                    f"{base_prompt} Your previous response could not be "
                    f"validated ({reason}). "
                    f"Respond with a valid `{output_schema.__name__}` object."
                )
            )
            context = self._context([*messages, HumanMessage(prompt)], views)
            last_sent = len(context)
            last_usage = None
            try:
                result = self._invoke(
                    structured, _drop_dangling_tool_calls(context), config
                )
                if isinstance(result, Mapping) and (
                    "raw" in result
                    or "parsed" in result
                    or "parsing_error" in result
                ):
                    raw_msg = result.get("raw")
                    if isinstance(raw_msg, BaseMessage):
                        last_usage = _reply_metadata(raw_msg).get("usage")
                        total_usage = total_usage + UsageTotals.from_usage(
                            last_usage
                        )
                    parse_err = result.get("parsing_error")
                    if isinstance(parse_err, Exception):
                        raise parse_err
                    candidate = result.get("parsed")
                    if candidate is None:
                        raise OutputParserException("empty structured output")
                else:
                    candidate = result
                output = (
                    candidate
                    if isinstance(candidate, output_schema)
                    else output_schema.model_validate(candidate)
                )
            except (ValidationError, OutputParserException) as exc:
                last_exc = exc
                if attempt + 1 < STRUCTURED_OUTPUT_ATTEMPTS and last_usage:
                    self.audit(
                        "llm_usage",
                        {"attempt": attempt, "usage": last_usage},
                    )
                continue
            self.audit(
                "structured_output",
                {
                    "schema": output_schema.__name__,
                    "source": "structured_call",
                    "messages_sent": last_sent,
                    "output": output,
                    **({"usage": last_usage} if last_usage is not None else {}),
                },
            )
            return output, total_usage
        assert last_exc is not None
        self.audit(
            "structured_output",
            {
                "schema": output_schema.__name__,
                "source": "structured_call",
                "messages_sent": last_sent,
                "errors": schema_errors(last_exc),
                "detail": _rejection_detail(last_exc),
                **({"usage": last_usage} if last_usage is not None else {}),
            },
        )
        raise StructuredOutputError(
            output_schema.__name__, schema_errors(last_exc)
        ) from last_exc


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
