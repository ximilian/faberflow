"""Tool-calling agent loop with a file working set and budgeted history."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import re
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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

from faberflow.agents.budget import (
    DEADLINE_NOTE,
    INVESTIGATIVE_TOOLS,
    OUTPUT_TRUNCATED_NOTE,
    TOOL_LIMIT_NOTE,
    BudgetTracker,
    ExecutionBudget,
)
from faberflow.audit import Activity, AuditHook, UsageTotals
from faberflow.harness import BuilderTestPaused
from faberflow.provider_errors import ProviderRequestError, http_failure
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
from faberflow.scratchpad import Scratchpad
from faberflow.state import (
    AgentExecutionSummary,
    AgentStopCause,
    RunOutcome,
)
from faberflow.tools import (
    SCRATCHPAD_KEY,
    WORKTREE_KEY,
    describe_tool_call,
    read_file,
)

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

    def __init__(
        self, schema: str, errors: list[str], *, truncated: bool = False
    ) -> None:
        super().__init__(f"{schema} output was rejected: {'; '.join(errors)}")
        self.schema = schema
        self.errors = errors
        # The model spent its output budget (often reasoning) without an answer.
        self.truncated = truncated


class LLMDeadlineError(TimeoutError):
    """A model call outlived its wall-clock deadline and was abandoned."""


def abort_model_http(llm: Any) -> None:
    """Cut the HTTP connections of a chat model so a blocked call returns.

    Shuts the sockets down (which wakes a read blocked in another thread) and
    closes the client so retries fail fast. The pool reaches into httpx and
    httpcore internals; any missing attribute just leaves that step undone.
    """
    for name in ("root_client", "root_async_client"):
        client = getattr(getattr(llm, name, None), "_client", None)
        if client is None:
            continue
        pool = getattr(getattr(client, "_transport", None), "_pool", None)
        for conn in list(getattr(pool, "connections", None) or []):
            inner = getattr(conn, "_connection", None)
            stream = getattr(inner, "_network_stream", None)
            sock = getattr(stream, "_sock", None)
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(Exception):
            client.close()


def close_model_http(llm: Any) -> None:
    """Close the sync HTTP client of a chat model that one run owned alone."""
    client = getattr(getattr(llm, "root_client", None), "_client", None)
    if client is not None:
        with contextlib.suppress(Exception):
            client.close()


def invoke_with_deadline(
    runnable: Runnable[Any, Any],
    messages: list[AnyMessage],
    config: RunnableConfig,
    deadline_seconds: float | None,
    on_deadline: Callable[[], None] | None = None,
) -> Any:
    """Invoke `runnable`, giving up after `deadline_seconds` of wall clock.

    On timeout `on_deadline` runs first to abort the in-flight HTTP call. The
    call still runs on a daemon thread, so a wedged call cannot delay exit,
    and the worker threads the LangChain pool starts are then unblocked too.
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
        if on_deadline is not None:
            on_deadline()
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
    stop_cause: AgentStopCause = AgentStopCause.COMPLETED
    execution: AgentExecutionSummary = field(
        default_factory=AgentExecutionSummary
    )
    summary: str = ""
    files_edited: list[str] = field(default_factory=list)
    # Files the agent read, most-read first: what an exhausted run learned.
    files_read: list[str] = field(default_factory=list)


def edited_files(messages: Sequence[AnyMessage]) -> list[str]:
    """Files changed by successful mutating tool calls, in call order."""
    succeeded = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage)
        and m.status != "error"
        and m.additional_kwargs.get("mutated", True)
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


def files_read(messages: Sequence[AnyMessage]) -> list[str]:
    """Files read by successful `read_file` calls, most-read first."""
    succeeded = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and m.status != "error"
    }
    counts: dict[str, int] = {}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call["name"] != "read_file" or call["id"] not in succeeded:
                continue
            path = file_tool_path(call["name"], call.get("args"))
            if path is not None:
                counts[path] = counts.get(path, 0) + 1
    # sorted() is stable, so ties keep first-read order.
    return sorted(counts, key=lambda p: -counts[p])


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
    *,
    stop_cause: AgentStopCause | None = None,
    execution: AgentExecutionSummary | None = None,
) -> AgentRun[T]:
    files = edited_files(messages)
    if stop_cause is None:
        if outcome is RunOutcome.EXHAUSTED:
            stop_cause = AgentStopCause.MAX_ITERATIONS
        else:
            stop_cause = AgentStopCause.COMPLETED
    if execution is None:
        execution = AgentExecutionSummary(
            stop_cause=stop_cause,
            effective_writes=len(files),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        )
    else:
        execution = execution.model_copy(
            update={
                "stop_cause": stop_cause,
                "effective_writes": len(files),
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "reasoning_tokens": usage.reasoning_tokens,
            }
        )
    return AgentRun(
        output=output,
        messages=messages,
        tool_errors=tool_errors,
        usage=usage,
        outcome=outcome,
        stop_cause=stop_cause,
        execution=execution,
        summary=run_summary(messages, files, outcome, note),
        files_edited=files,
        files_read=files_read(messages),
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


def _mark_cacheable(
    message: AnyMessage, cache_control: Mapping[str, str] | None
) -> AnyMessage:
    """A copy of `message` whose last text block carries `cache_control`."""
    if cache_control is None:
        return message
    content = message.content
    if isinstance(content, str):
        blocks: list[Any] = [{"type": "text", "text": content}]
    else:
        blocks = [dict(b) if isinstance(b, dict) else b for b in content]
    if not blocks or not isinstance(blocks[-1], dict):
        return message
    blocks[-1]["cache_control"] = dict(cache_control)
    return message.model_copy(update={"content": blocks})


def _file_digest(config: RunnableConfig | None, filepath: Any) -> str | None:
    if not isinstance(filepath, str) or not filepath.strip():
        return None
    configurable = (config or {}).get("configurable", {})
    worktree = configurable.get(WORKTREE_KEY)
    if not worktree:
        return None
    try:
        root = Path(worktree).resolve(strict=True)
        target = (root / filepath).resolve(strict=False)
        if not target.is_relative_to(root) or not target.is_file():
            return None
        return hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError:
        return None


def execute_tool_call(
    tools: Mapping[str, BaseTool],
    call: ToolCall,
    config: RunnableConfig,
    audit: AuditHook,
    agent: str,
) -> ToolMessage:
    """Report tool errors to the model; a graph pause ends the run instead."""
    name, args, call_id = call["name"], call.get("args", {}), call["id"]
    filepath = args.get("filepath") if isinstance(args, Mapping) else None
    before_digest = (
        _file_digest(config, filepath) if name in MUTATING_TOOLS else None
    )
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
    pause: BuilderTestPaused | None = None
    if tool is None:
        content, is_error = (
            f"ERROR: tool {name!r} is not available to {agent}",
            True,
        )
    else:
        try:
            content, is_error = str(tool.invoke(args, config=config)), False
        except BuilderTestPaused as exc:
            pause = exc
            content, is_error = str(exc), True
        except Exception as exc:  # report tool failures to the model
            content, is_error = f"ERROR: {type(exc).__name__}: {exc}", True
    mutated = False
    if not is_error and name in MUTATING_TOOLS:
        after_digest = _file_digest(config, filepath)
        if after_digest is not None:
            mutated = after_digest != before_digest
        else:
            mutated = not content.startswith("Import already present in ")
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
    if pause is not None:
        raise pause
    return ToolMessage(
        content=content,
        tool_call_id=call_id or "",
        name=name,
        status="error" if is_error else "success",
        additional_kwargs={RECEIPT_KEY: receipt, "mutated": mutated},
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
        budget: ExecutionBudget | None = None,
        clock: Callable[[], float] = time.monotonic,
        cache_control: Mapping[str, str] | None = None,
    ) -> None:
        self.llm = llm
        self.cache_control = cache_control
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in tools}
        self.max_iterations = max_iterations
        self.history_tokens = history_tokens
        self.working_set_tokens = working_set_tokens
        self.audit = audit or (lambda _event, _fields: None)
        self.structured_method = structured_method
        self.deadline_seconds = deadline_seconds
        self.budget = budget or ExecutionBudget(max_iterations=max_iterations)
        self.clock = clock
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
        deadline_override: float | None = None,
    ) -> Any:
        deadline = (
            deadline_override
            if deadline_override is not None
            else self.deadline_seconds
        )
        return invoke_with_deadline(
            runnable,
            messages,
            _llm_config(config),
            deadline,
            on_deadline=lambda: abort_model_http(self.llm),
        )

    def _execute(self, call: ToolCall, config: RunnableConfig) -> ToolMessage:
        return execute_tool_call(
            self.tools, call, config, self.audit, self.name
        )

    def _context(
        self,
        messages: Sequence[AnyMessage],
        views: WorkingSet,
        config: RunnableConfig | None = None,
    ) -> list[AnyMessage]:
        """System prompt, task, scratchpad and file views, then history.

        The scratchpad is re-read every turn and never windowed away: it is
        the one piece of the builder's memory that must survive a long run.
        """
        # Explicit breakpoints on the system prompt and task: they are the
        # only part that never changes, so they still hit when the file views
        # or history after them churn. Marked at send time, never stored.
        head = [_mark_cacheable(m, self.cache_control) for m in messages[:2]]
        notes = (config or {}).get("configurable", {}).get(SCRATCHPAD_KEY)
        if notes:
            head.append(HumanMessage(Scratchpad(Path(notes)).render()))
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
        tracker = BudgetTracker(self.budget, clock=self.clock)
        views = WorkingSet(self.working_set_tokens)
        read_since_edit: set[str] = set()
        length_nudged = False
        stalled_turns = 0
        if self.tools:
            for iteration in range(self.max_iterations):
                if tracker.check_deadline():
                    outcome = RunOutcome.EXHAUSTED
                    note = DEADLINE_NOTE
                    self.audit(
                        "run_deadline",
                        {
                            "elapsed_seconds": round(
                                tracker.elapsed_seconds, 3
                            ),
                            "limit": self.budget.max_active_seconds,
                        },
                    )
                    break
                sent = self._context(messages, views, config)
                call_deadline = tracker.clamp_deadline(self.deadline_seconds)
                try:
                    reply = self._invoke(
                        bound,
                        sent,
                        config,
                        deadline_override=call_deadline,
                    )
                except LLMDeadlineError:
                    if tracker.check_deadline():
                        outcome = RunOutcome.EXHAUSTED
                        note = DEADLINE_NOTE
                        self.audit(
                            "run_deadline",
                            {
                                "elapsed_seconds": round(
                                    tracker.elapsed_seconds, 3
                                ),
                                "limit": self.budget.max_active_seconds,
                            },
                        )
                        break
                    raise
                except Exception as exc:
                    failure = http_failure(exc)
                    if failure is None:
                        raise
                    # No tool ran, so the worktree is unchanged.
                    status, body = failure
                    raise ProviderRequestError(
                        status,
                        body,
                        effects=tracker.executed_tool_calls > 0,
                    ) from exc
                calls = reply.tool_calls if isinstance(reply, AIMessage) else []
                meta = _reply_metadata(reply)
                tracker.record_turn(
                    finish_reason=meta.get("finish_reason"),
                    model=meta.get("model"),
                )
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
                    tracker.mark_stopped(
                        AgentStopCause.DEGENERATE_TURN, OVERFLOW_NOTE
                    )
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
                            and not tracker.check_deadline()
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
                        note = OUTPUT_TRUNCATED_NOTE
                        tracker.mark_stopped(
                            AgentStopCause.OUTPUT_TRUNCATED,
                            OUTPUT_TRUNCATED_NOTE,
                        )
                        self.audit(
                            "output_truncated",
                            {
                                "iteration": iteration,
                                "reasoning_tokens": run_usage.reasoning_tokens,
                                "output_tokens": run_usage.output_tokens,
                            },
                        )
                        break
                    if tracker.check_investigation_limit():
                        outcome = RunOutcome.EXHAUSTED
                        note = tracker.stop_note
                        self.audit(
                            "investigation_limit",
                            {
                                "calls": tracker.investigation_streak,
                                "limit": self.budget.max_investigation_calls,
                            },
                        )
                        break
                    messages.append(reply)
                    break
                write_only_turn = (
                    not self.budget.planning
                    and tracker.investigation_exhausted()
                )
                seen_in_turn: set[tuple[str, str]] = set()
                executed_in_turn = 0
                # Calls answered with "you already have this" instead of being
                # executed: a turn made only of those is a stall, not progress.
                suppressed_in_turn = 0
                kept_calls: list[ToolCall] = []
                turn_results: list[ToolMessage] = []
                stop_loop = False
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
                    if (
                        not self.budget.planning
                        and tracker.investigation_exhausted()
                        and call["name"] in INVESTIGATIVE_TOOLS
                    ):
                        limit = self.budget.max_investigation_calls
                        if write_only_turn:
                            tracker.check_investigation_limit()
                            outcome = RunOutcome.EXHAUSTED
                            note = tracker.stop_note
                            self.audit(
                                "investigation_limit",
                                {
                                    "calls": tracker.investigation_streak,
                                    "limit": limit,
                                },
                            )
                            kept_calls.append(call)
                            result = _synthetic_tool_message(
                                call,
                                f"ERROR: investigation call limit ({limit}) "
                                "reached without a content-changing edit; "
                                "investigative tools are disabled",
                                is_error=True,
                            )
                            turn_results.append(result)
                            tool_errors.append(str(result.content))
                            stop_loop = True
                            break
                        kept_calls.append(call)
                        result = _synthetic_tool_message(
                            call,
                            f"[Investigation call limit ({limit}) reached in "
                            "this turn; investigative tools are now disabled. "
                            "Use the outputs above and make the required edit "
                            "in the next turn.]",
                            is_error=False,
                        )
                        turn_results.append(result)
                    elif key in seen_in_turn:
                        suppressed_in_turn += 1
                        tracker.record_suppressed()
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
                        tracker.record_suppressed()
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
                        allowed, deny_reason = tracker.can_execute_tool()
                        if not allowed:
                            outcome = RunOutcome.EXHAUSTED
                            if (
                                tracker.stop_cause
                                is AgentStopCause.RUN_DEADLINE
                            ):
                                note = DEADLINE_NOTE
                                self.audit(
                                    "run_deadline",
                                    {
                                        "elapsed_seconds": round(
                                            tracker.elapsed_seconds, 3
                                        ),
                                        "limit": (
                                            self.budget.max_active_seconds
                                        ),
                                    },
                                )
                            else:
                                note = TOOL_LIMIT_NOTE
                                self.audit(
                                    "max_tool_calls",
                                    {
                                        "executed": (
                                            tracker.executed_tool_calls
                                        ),
                                        "limit": self.budget.max_tool_calls,
                                    },
                                )
                            kept_calls.append(call)
                            result = _synthetic_tool_message(
                                call,
                                f"ERROR: {deny_reason}",
                                is_error=True,
                            )
                            turn_results.append(result)
                            tool_errors.append(str(result.content))
                            stop_loop = True
                            break
                        executed_in_turn += 1
                        kept_calls.append(call)
                        result = self._execute(call, config)
                        self._track(call, result, views, config)
                        is_error = result.status == "error"
                        if read_path is not None and not is_error:
                            tracker.record_full_read(read_path)
                        mutated = bool(
                            result.additional_kwargs.get("mutated", False)
                        )
                        tracker.record_tool(
                            call["name"],
                            is_error=is_error,
                            mutated=mutated,
                        )
                        if not is_error:
                            if mutated:
                                seen_in_turn.clear()
                                read_since_edit.clear()
                            else:
                                seen_in_turn.add(key)
                                if read_path is not None:
                                    read_since_edit.add(read_path)
                        if is_error:
                            tool_errors.append(str(result.content))
                        turn_results.append(result)
                        if (
                            self.budget.planning or write_only_turn
                        ) and tracker.check_investigation_limit():
                            outcome = RunOutcome.EXHAUSTED
                            note = tracker.stop_note
                            self.audit(
                                "investigation_limit",
                                {
                                    "calls": tracker.investigation_streak,
                                    "limit": (
                                        self.budget.max_investigation_calls
                                    ),
                                },
                            )
                            stop_loop = True
                            break
                        if tracker.check_deadline():
                            outcome = RunOutcome.EXHAUSTED
                            note = DEADLINE_NOTE
                            self.audit(
                                "run_deadline",
                                {
                                    "elapsed_seconds": round(
                                        tracker.elapsed_seconds, 3
                                    ),
                                    "limit": self.budget.max_active_seconds,
                                },
                            )
                            stop_loop = True
                            break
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
                if stop_loop:
                    break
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
                    tracker.mark_stopped(
                        AgentStopCause.STALLED_TURNS, STALLED_NOTE
                    )
                    self.audit(
                        "stalled_turns",
                        {"turns": stalled_turns, "limit": MAX_STALLED_TURNS},
                    )
                    break
                if (
                    not self.budget.planning
                    and tracker.investigation_exhausted()
                ):
                    limit = self.budget.max_investigation_calls
                    messages.append(
                        HumanMessage(
                            "You have reached the investigation call limit "
                            f"({limit}/{limit}) without a content-changing "
                            "edit. Investigative tools (read_file, "
                            "search_codebase, inspect_ast_exports) are now "
                            "disabled. Call a mutating tool to edit an owned "
                            "file now."
                        )
                    )
                elif tracker.should_warn_investigation():
                    limit = self.budget.max_investigation_calls
                    messages.append(
                        HumanMessage(
                            tracker.investigation_warning()
                            if self.budget.planning
                            else (
                                "You have made "
                                f"{tracker.investigation_streak}/{limit} "
                                "investigative tool calls without a "
                                "content-changing edit. Make the required "
                                "edit to an owned file, call "
                                "`report_roadblock` if something outside "
                                "your files blocks you, or finish your turn."
                            )
                        )
                    )
            else:
                outcome = RunOutcome.EXHAUSTED
                if tracker.check_investigation_limit():
                    note = tracker.stop_note
                    self.audit(
                        "investigation_limit",
                        {
                            "calls": tracker.investigation_streak,
                            "limit": self.budget.max_investigation_calls,
                        },
                    )
                else:
                    tracker.mark_stopped(
                        AgentStopCause.MAX_ITERATIONS, TOOL_LIMIT_NOTE
                    )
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
                output_schema,
                messages,
                views,
                config,
                tracker,
                exhausted=outcome is RunOutcome.EXHAUSTED and bool(self.tools),
            )
            run_usage = run_usage + struct_usage
        execution = AgentExecutionSummary(
            stop_cause=tracker.stop_cause,
            turns=tracker.turns,
            executed_tool_calls=tracker.executed_tool_calls,
            read_calls=tracker.read_calls,
            search_calls=tracker.search_calls,
            suppressed_calls=tracker.suppressed_calls,
            reread_calls=tracker.reread_calls,
            effective_writes=tracker.effective_writes,
            elapsed_seconds=round(tracker.elapsed_seconds, 3),
            max_iterations=self.max_iterations,
            max_tool_calls=self.budget.max_tool_calls,
            max_investigation_calls=self.budget.max_investigation_calls,
            max_active_seconds=self.budget.max_active_seconds,
            model=tracker.model,
            finish_reason=tracker.last_finish_reason,
            input_tokens=run_usage.input_tokens,
            output_tokens=run_usage.output_tokens,
            reasoning_tokens=run_usage.reasoning_tokens,
        )
        self.audit(
            "agent_end",
            {
                "agent": self.name,
                "tool_errors": len(tool_errors),
                "stop_cause": tracker.stop_cause.value,
                "execution": execution.model_dump(mode="json"),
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
            stop_cause=tracker.stop_cause,
            execution=execution,
        )

    def _invoke_structured[T: BaseModel](
        self,
        output_schema: type[T],
        messages: list[AnyMessage],
        views: WorkingSet,
        config: RunnableConfig,
        tracker: BudgetTracker | None = None,
        *,
        exhausted: bool = False,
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
        if exhausted:
            # Without this the model fills the schema with stand-in text.
            base_prompt += (
                " Your tool budget is spent and no more files can be read: "
                "use what you already learned (files still in view are under "
                "`## Current file views`) and put real content in every "
                "field; placeholder text is rejected."
            )
        last_exc: Exception | None = None
        last_sent = 0
        total_usage = UsageTotals()
        last_usage: dict[str, Any] | None = None
        truncated = False
        for attempt in range(STRUCTURED_OUTPUT_ATTEMPTS):
            floor = self.budget.structured_min_seconds
            if tracker is not None and tracker.check_deadline(floor=floor):
                raise LLMDeadlineError(
                    "agent run exceeded its "
                    f"{self.budget.max_active_seconds:g}s deadline"
                )
            reason = (
                "; ".join(schema_errors(last_exc))
                if last_exc
                else "empty response"
            )
            if attempt == 0:
                prompt = base_prompt
            elif truncated:
                prompt = (
                    f"{base_prompt} Your previous response hit the output "
                    "token limit before the result was written. Reply with "
                    f"the `{output_schema.__name__}` object directly and keep "
                    "any reasoning brief."
                )
            else:
                prompt = (
                    f"{base_prompt} Your previous response could not be "
                    f"validated ({reason}). "
                    f"Respond with a valid `{output_schema.__name__}` object."
                )
            context = self._context([*messages, HumanMessage(prompt)], views)
            last_sent = len(context)
            last_usage = None
            finish_reason: str | None = None
            call_deadline = (
                tracker.clamp_deadline(self.deadline_seconds, floor=floor)
                if tracker is not None
                else self.deadline_seconds
            )
            try:
                result = self._invoke(
                    structured,
                    _drop_dangling_tool_calls(context),
                    config,
                    deadline_override=call_deadline,
                )
                if isinstance(result, Mapping) and (
                    "raw" in result
                    or "parsed" in result
                    or "parsing_error" in result
                ):
                    raw_msg = result.get("raw")
                    if isinstance(raw_msg, BaseMessage):
                        meta = _reply_metadata(raw_msg)
                        last_usage = meta.get("usage")
                        finish_reason = meta.get("finish_reason")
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
                truncated = finish_reason == "length"
                if truncated:
                    usage = UsageTotals.from_usage(last_usage)
                    self.audit(
                        "output_truncated",
                        {
                            "iteration": -1,
                            "reasoning_tokens": usage.reasoning_tokens,
                            "output_tokens": usage.output_tokens,
                        },
                    )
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
            output_schema.__name__,
            [
                *schema_errors(last_exc),
                *(
                    [
                        "the model hit its output token limit (reasoning) "
                        "before writing the result"
                    ]
                    if truncated
                    else []
                ),
            ],
            truncated=truncated,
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
