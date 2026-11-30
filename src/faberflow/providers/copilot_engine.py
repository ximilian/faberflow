"""Copilot SDK engine: the SDK session owns context and the tool loop."""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
import threading
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_function
from pydantic import BaseModel, SecretStr

from faberflow.agents.budget import (
    DEADLINE_NOTE,
    INVESTIGATIVE_TOOLS,
    TOOL_LIMIT_NOTE,
    BudgetTracker,
    ExecutionBudget,
)
from faberflow.agents.runner import (
    AgentRun,
    LLMDeadlineError,
    StructuredOutputError,
    execute_tool_call,
    finish_run,
    schema_errors,
)
from faberflow.audit import Activity, AuditHook, UsageTotals
from faberflow.harness import BuilderTestPaused
from faberflow.providers.base import AgentSpec
from faberflow.providers.schema import strict_schema
from faberflow.sanitize import file_tool_path
from faberflow.state import (
    AgentExecutionSummary,
    AgentStopCause,
    RunOutcome,
)


def _no_audit(_event: str, _fields: dict[str, Any]) -> None:
    return None


def _copilot_usage_dict(data: Any) -> dict[str, Any]:
    usage: dict[str, Any] = {}
    if getattr(data, "input_tokens", None) is not None:
        usage["input_tokens"] = data.input_tokens
    if getattr(data, "output_tokens", None) is not None:
        usage["output_tokens"] = data.output_tokens
    if getattr(data, "cache_read_tokens", None) is not None:
        usage["cached_tokens"] = data.cache_read_tokens
    if getattr(data, "cache_write_tokens", None) is not None:
        usage["cache_write_tokens"] = data.cache_write_tokens
    if getattr(data, "reasoning_tokens", None) is not None:
        usage["reasoning_tokens"] = data.reasoning_tokens
    if getattr(data, "cost", None) is not None:
        usage["premium_requests"] = data.cost
    cu = getattr(data, "copilot_usage", None)
    if cu is not None and getattr(cu, "total_nano_aiu", None) is not None:
        usage["total_nano_aiu"] = cu.total_nano_aiu
    return usage


class CopilotRuntime:
    """One Copilot runtime shared by all engines, on its own event loop."""

    def __init__(self, token: SecretStr) -> None:
        self._token = token
        self._state = tempfile.TemporaryDirectory(prefix="faberflow-copilot-")
        self._client: Any = None
        self._loop = asyncio.new_event_loop()
        self._start_lock = asyncio.Lock()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name="faberflow-copilot",
            daemon=True,
        )
        self._thread.start()

    @property
    def state_dir(self) -> str:
        return self._state.name

    async def _ensure_client(self) -> Any:
        from copilot import CopilotClient

        from faberflow.providers import CREDENTIAL_ENV

        async with self._start_lock:
            if self._client is None:
                client = CopilotClient(
                    mode="empty",
                    base_directory=self.state_dir,
                    github_token=self._token.get_secret_value(),
                    use_logged_in_user=False,
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if k not in CREDENTIAL_ENV
                    },
                )
                await client.start()
                self._client = client
            return self._client

    def run[T](self, work: Callable[[Any], Awaitable[T]], timeout: float) -> T:
        async def job() -> T:
            return await work(await self._ensure_client())

        future = asyncio.run_coroutine_threadsafe(job(), self._loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()
            raise

    def close(self) -> None:
        if self._client is not None:
            # Best-effort: shutdown must not mask the error that ended the run.
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(
                    self._client.stop(), self._loop
                ).result(15)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)
        if not self._thread.is_alive():
            self._loop.close()
        self._state.cleanup()


class _GateRefused(RuntimeError):
    pass


class _ToolGate:
    """Caps tool calls and blocks new ones once the run has ended."""

    def __init__(
        self,
        limit: int,
        budget: ExecutionBudget | None = None,
        audit: AuditHook | None = None,
    ) -> None:
        effective = budget or ExecutionBudget(
            max_iterations=limit,
            max_tool_calls=limit,
        )
        if effective.max_tool_calls is None:
            effective = ExecutionBudget(
                max_iterations=effective.max_iterations,
                max_tool_calls=effective.max_investigation_calls or limit,
                max_investigation_calls=effective.max_investigation_calls,
                investigation_warn_at=effective.investigation_warn_at,
                max_active_seconds=effective.max_active_seconds,
                require_mutation_progress=effective.require_mutation_progress,
                planning=effective.planning,
            )
        self._limit = effective.max_tool_calls or limit
        self.tracker = BudgetTracker(effective)
        self._audit = audit or _no_audit
        self._calls = 0
        self._active = 0
        self._closed = False
        self._halted_reason: str = ""
        self._write_only_reason: str = ""
        self.exhausted = False
        self._cond = threading.Condition()

    def _halt_investigation(self) -> None:
        self.tracker.check_investigation_limit()
        self.exhausted = True
        self._halted_reason = (
            "planning investigation limit reached; return the complete plan now"
            if self.tracker.budget.planning
            else (
                "investigation limit reached without a "
                "content-changing edit; give your final answer now"
            )
        )
        self._audit(
            "investigation_limit",
            {
                "calls": self.tracker.investigation_streak,
                "limit": self.tracker.budget.max_investigation_calls,
            },
        )

    def enter(self, name: str = "", *, serial: bool = False) -> None:
        with self._cond:
            if serial:
                # A guard snapshots the whole worktree. A sibling SDK tool
                # must neither write during the test nor run past its pause.
                self._cond.wait_for(lambda: self._active == 0 or self._closed)
            if self._closed:
                raise _GateRefused("this agent run has ended")
            if self._halted_reason:
                raise _GateRefused(self._halted_reason)
            if self._write_only_reason and name in INVESTIGATIVE_TOOLS:
                self._halt_investigation()
                raise _GateRefused(self._halted_reason)
            if self.tracker.check_deadline():
                self.exhausted = True
                self._halted_reason = (
                    "agent run time limit reached; give your final answer now"
                )
                self._audit(
                    "run_deadline",
                    {
                        "elapsed_seconds": round(
                            self.tracker.elapsed_seconds, 3
                        ),
                        "limit": self.tracker.budget.max_active_seconds,
                    },
                )
                raise _GateRefused(self._halted_reason)
            if self._calls >= self._limit:
                self.exhausted = True
                self.tracker.mark_stopped(
                    AgentStopCause.MAX_TOOL_CALLS, TOOL_LIMIT_NOTE
                )
                self._halted_reason = (
                    f"tool call limit ({self._limit}) reached; "
                    "give your final answer now"
                )
                raise _GateRefused(self._halted_reason)
            self._calls += 1
            self._active += 1

    def record(
        self,
        name: str,
        message: ToolMessage,
        args: Mapping[str, Any] | None = None,
    ) -> str:
        with self._cond:
            is_error = message.status == "error"
            if (
                not is_error
                and name == "read_file"
                and isinstance(args, Mapping)
                and args.get("start_line") is None
                and args.get("end_line") is None
                and (read_path := file_tool_path(name, args)) is not None
            ):
                self.tracker.record_full_read(read_path)
            mutated = bool(message.additional_kwargs.get("mutated", False))
            self.tracker.record_tool(
                name,
                is_error=is_error,
                mutated=mutated,
            )
            if mutated and not is_error:
                self._write_only_reason = ""
            if self.tracker.investigation_exhausted():
                if self.tracker.budget.planning or self._write_only_reason:
                    self._halt_investigation()
                    return f"\n\n[NOTICE: {self.tracker.stop_note}]"
                self._write_only_reason = (
                    "investigation limit reached without a "
                    "content-changing edit; give your final answer now"
                )
                limit = self.tracker.budget.max_investigation_calls
                return (
                    f"\n\n[NOTICE: {self.tracker.investigation_streak}/{limit} "
                    "investigative calls reached without a content-changing "
                    "edit. Investigative tools are now disabled; make the "
                    "required edit, call report_roadblock, or finish.]"
                )
            if self.tracker.should_warn_investigation():
                if self.tracker.budget.planning:
                    return (
                        f"\n\n[NOTICE: {self.tracker.investigation_warning()}]"
                    )
                limit = self.tracker.budget.max_investigation_calls
                return (
                    f"\n\n[NOTICE: {self.tracker.investigation_streak}/{limit} "
                    "investigative calls without a content-changing edit. Make "
                    "the required edit, call report_roadblock, or finish.]"
                )
            return ""

    def leave(self) -> None:
        with self._cond:
            self._active -= 1
            self._cond.notify_all()

    def stop_tools(self, reason: str) -> None:
        with self._cond:
            self._halted_reason = reason

    def close(self) -> None:
        """Refuse new calls and wait for in-flight ones."""
        with self._cond:
            self._closed = True
            self._cond.wait_for(lambda: self._active == 0)
            if (
                not self._halted_reason
                and self.tracker.investigation_exhausted()
            ):
                self._halt_investigation()


class _Transcript:
    def __init__(self, instruction: str) -> None:
        self._lock = threading.Lock()
        self._messages: list[AnyMessage] = [HumanMessage(instruction)]

    def add_call(self, call: ToolCall, result: ToolMessage) -> None:
        with self._lock:
            self._messages += [AIMessage(content="", tool_calls=[call]), result]

    def snapshot(self) -> list[AnyMessage]:
        with self._lock:
            return list(self._messages)


def _reject_permission(_request: Any, _invocation: Any) -> Any:
    from copilot.rpc import PermissionDecisionReject

    return PermissionDecisionReject(
        feedback="only the provided tools may be used"
    )


class CopilotEngine:
    def __init__(
        self,
        runtime: CopilotRuntime,
        model: str,
        timeout_seconds: float,
        deadline_seconds: float,
    ) -> None:
        self.runtime = runtime
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.deadline_seconds = deadline_seconds

    def run[T: BaseModel](
        self,
        spec: AgentSpec,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None = None,
    ) -> AgentRun[T]:
        audit = spec.audit or _no_audit
        gate = _ToolGate(spec.max_iterations, spec.budget, audit)
        transcript = _Transcript(instruction)
        audit(
            "agent_start",
            {
                "agent": spec.name,
                "activity": Activity(
                    emoji=spec.activity.emoji or "🤖",
                    description=spec.activity.description
                    or f"Running {spec.name}",
                    detail="💭 Thinking…",
                ),
                "system_prompt": spec.system_prompt,
                "instruction": instruction,
                "tools": sorted(t.name for t in spec.tools),
            },
        )
        # One send covers the whole tool loop; never let it outlive a model
        # call's wall-clock deadline.
        effective_deadline = (
            min(self.deadline_seconds, spec.budget.max_active_seconds)
            if spec.budget and spec.budget.max_active_seconds is not None
            else self.deadline_seconds
        )
        wait = min(
            self.timeout_seconds * spec.max_iterations,
            effective_deadline,
        )
        # Structured-output correction can make one additional model call.
        outer_timeout = 2 * effective_deadline + 60
        try:
            output, answer, run_usage = self.runtime.run(
                lambda client: self._session(
                    client,
                    spec,
                    instruction,
                    config,
                    output_schema,
                    gate,
                    transcript,
                    wait,
                    effective_deadline,
                    audit,
                ),
                timeout=outer_timeout,
            )
        finally:
            gate.close()
        messages = [*transcript.snapshot(), AIMessage(answer)]
        tool_errors = [
            str(m.content)
            for m in messages
            if isinstance(m, ToolMessage) and m.status == "error"
        ]
        tracker = gate.tracker
        outcome = (
            RunOutcome.EXHAUSTED if gate.exhausted else RunOutcome.COMPLETED
        )
        stop_cause = tracker.stop_cause
        note = tracker.stop_note
        if (
            outcome is RunOutcome.EXHAUSTED
            and stop_cause is AgentStopCause.COMPLETED
        ):
            stop_cause = AgentStopCause.MAX_TOOL_CALLS
            note = TOOL_LIMIT_NOTE
        elif stop_cause is AgentStopCause.RUN_DEADLINE:
            note = DEADLINE_NOTE
        execution = AgentExecutionSummary(
            stop_cause=stop_cause,
            turns=tracker.turns,
            executed_tool_calls=tracker.executed_tool_calls,
            read_calls=tracker.read_calls,
            search_calls=tracker.search_calls,
            suppressed_calls=tracker.suppressed_calls,
            reread_calls=tracker.reread_calls,
            effective_writes=tracker.effective_writes,
            elapsed_seconds=round(tracker.elapsed_seconds, 3),
            max_iterations=spec.max_iterations,
            max_tool_calls=tracker.budget.max_tool_calls,
            max_investigation_calls=tracker.budget.max_investigation_calls,
            max_active_seconds=tracker.budget.max_active_seconds,
            model=tracker.model or self.model,
            finish_reason=tracker.last_finish_reason,
            input_tokens=run_usage.input_tokens,
            output_tokens=run_usage.output_tokens,
            reasoning_tokens=run_usage.reasoning_tokens,
        )
        audit(
            "agent_end",
            {
                "agent": spec.name,
                "tool_errors": len(tool_errors),
                "stop_cause": stop_cause.value,
                "execution": execution.model_dump(mode="json"),
                "usage": None if run_usage.empty else run_usage,
            },
        )
        return finish_run(
            output,
            messages,
            tool_errors,
            run_usage,
            outcome,
            note,
            stop_cause=stop_cause,
            execution=execution,
        )

    async def _session[T: BaseModel](
        self,
        client: Any,
        spec: AgentSpec,
        instruction: str,
        config: RunnableConfig,
        schema: type[T] | None,
        gate: _ToolGate,
        transcript: _Transcript,
        wait: float,
        effective_deadline: float,
        audit: AuditHook,
    ) -> tuple[T | None, str, UsageTotals]:
        from copilot.session_events import (
            AssistantMessageData,
            AssistantUsageData,
        )

        tools = {t.name: t for t in spec.tools}
        loop = asyncio.get_running_loop()
        paused: asyncio.Future[BuilderTestPaused] = loop.create_future()

        def pause_builder(exc: BuilderTestPaused) -> None:
            loop.call_soon_threadsafe(paused.set_result, exc)

        sdk_tools = [
            self._sdk_tool(
                t,
                tools,
                config,
                gate,
                transcript,
                audit,
                spec.name,
                pause_builder,
            )
            for t in spec.tools
        ]
        turn = 0
        run_usage = UsageTotals()
        pending_usage: dict[str, Any] | None = None

        def flush_usage() -> None:
            nonlocal pending_usage, run_usage
            if pending_usage is None:
                return
            usage, pending_usage = pending_usage, None
            run_usage = run_usage + UsageTotals.from_usage(usage)
            audit("llm_usage", {"usage": usage})

        def on_event(event: Any) -> None:
            nonlocal turn, pending_usage, run_usage
            if event.agent_id:
                return
            data = event.data
            if isinstance(data, AssistantUsageData):
                flush_usage()
                pending_usage = _copilot_usage_dict(data)
                return
            if not isinstance(data, AssistantMessageData):
                return
            has_calls = bool(data.tool_requests)
            if pending_usage is not None:
                usage, pending_usage = pending_usage, None
                if (
                    usage.get("output_tokens") is None
                    and data.output_tokens is not None
                ):
                    usage["output_tokens"] = data.output_tokens
            else:
                usage = {"output_tokens": data.output_tokens}
            run_usage = run_usage + UsageTotals.from_usage(usage)
            gate.tracker.record_turn(model=data.model)
            audit(
                "llm_turn",
                {
                    "iteration": turn,
                    "content": data.content,
                    "tool_calls": len(data.tool_requests or []),
                    "usage": usage,
                    "model": data.model,
                    **(
                        {}
                        if has_calls
                        else {
                            "activity": Activity(detail="📦 Validating output…")
                        }
                    ),
                },
            )
            turn += 1

        async def ask(
            session: Any, prompt: str, response_schema: dict | None = None
        ) -> str:
            try:
                reply = await asyncio.wait_for(
                    session.send_and_wait(
                        prompt, timeout=wait, response_schema=response_schema
                    ),
                    timeout=effective_deadline,
                )
            except TimeoutError as exc:
                raise LLMDeadlineError(
                    f"model call exceeded its {effective_deadline:g}s deadline"
                ) from exc
            finally:
                flush_usage()
            if reply is not None and isinstance(
                reply.data, AssistantMessageData
            ):
                return reply.data.content
            return ""

        async with await client.create_session(
            model=self.model,
            tools=sdk_tools,
            available_tools=[t.name for t in sdk_tools],
            system_message={"mode": "replace", "content": spec.system_prompt},
            infinite_sessions={"enabled": False},
            on_permission_request=_reject_permission,
            working_directory=self.runtime.state_dir,
        ) as session:
            session.on(on_event)
            if "run_tests" in tools and schema is None:
                request = asyncio.create_task(ask(session, instruction))
                try:
                    await asyncio.wait(
                        (request, paused), return_when=asyncio.FIRST_COMPLETED
                    )
                    if paused.done():
                        # SDK sessions own their tool loop: cancelling our
                        # local wait alone would leave the model running.
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(
                                session.abort(), timeout=min(wait, 15.0)
                            )
                        raise paused.result()
                    return None, request.result(), run_usage
                finally:
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)
            if schema is None:
                return None, await ask(session, instruction), run_usage
            wire_schema = strict_schema(schema)
            answer = await ask(session, instruction, wire_schema)
            for attempt in (1, 2):
                try:
                    result = schema.model_validate_json(answer)
                except ValueError as exc:
                    errors = schema_errors(exc)
                    if attempt == 2:
                        audit(
                            "structured_output",
                            {"schema": schema.__name__, "errors": errors},
                        )
                        raise StructuredOutputError(
                            schema.__name__, errors
                        ) from exc
                    answer = await ask(
                        session,
                        "Your answer was rejected: "
                        + "; ".join(errors)
                        + "\nReply again with a corrected answer.",
                        wire_schema,
                    )
                else:
                    audit(
                        "structured_output",
                        {"schema": schema.__name__, "output": result},
                    )
                    return result, answer, run_usage
        raise AssertionError("unreachable")

    @staticmethod
    def _sdk_tool(
        tool: BaseTool,
        tools: dict[str, BaseTool],
        config: RunnableConfig,
        gate: _ToolGate,
        transcript: _Transcript,
        audit: AuditHook,
        agent: str,
        pause_builder: Callable[[BuilderTestPaused], None],
    ) -> Any:
        from copilot import Tool, ToolInvocation, ToolResult

        function = convert_to_openai_function(tool)

        def call(invocation: ToolInvocation) -> ToolResult:
            args = (
                invocation.arguments
                if isinstance(invocation.arguments, dict)
                else {}
            )
            tool_call = ToolCall(
                name=tool.name,
                args=args,
                id=invocation.tool_call_id,
                type="tool_call",
            )
            try:
                gate.enter(tool.name, serial="run_tests" in tools)
            except _GateRefused as exc:
                return ToolResult(
                    text_result_for_llm=f"ERROR: {exc}",
                    result_type="failure",
                    error=str(exc),
                )
            try:
                message = execute_tool_call(
                    tools, tool_call, config, audit, agent
                )
                notice = gate.record(tool.name, message, args)
            except BuilderTestPaused as exc:
                gate.stop_tools(str(exc))
                pause_builder(exc)
                return ToolResult(
                    text_result_for_llm=str(exc),
                    result_type="failure",
                    error=str(exc),
                )
            finally:
                gate.leave()
            transcript.add_call(tool_call, message)
            return ToolResult(
                text_result_for_llm=str(message.content) + notice,
                result_type="failure"
                if message.status == "error"
                else "success",
            )

        async def handler(invocation: ToolInvocation) -> ToolResult:
            return await asyncio.to_thread(call, invocation)

        return Tool(
            name=tool.name,
            description=function.get("description", ""),
            handler=handler,
            parameters=function.get("parameters"),
            # Faberflow tool names may collide with built-ins (e.g. read_file).
            overrides_built_in_tool=True,
            # Faberflow's AccessPolicy is the permission check, not a prompt.
            skip_permission=True,
        )
