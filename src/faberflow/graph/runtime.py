"""Shared dependencies for graph nodes."""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from pydantic import BaseModel

from faberflow import git
from faberflow.agents import AgentSuite
from faberflow.audit import Activity, ActivitySink, AuditHook, AuditLog
from faberflow.config import FaberflowConfig, LimitsConfig
from faberflow.drivers import LanguageDriver, get_driver
from faberflow.harness import TestRunner
from faberflow.paths import ProjectPaths
from faberflow.policy import AccessPolicy
from faberflow.prompts import PromptLibrary
from faberflow.tools import (
    DEPENDENCY_ROOT_KEY,
    FORMATTER_KEY,
    LANGUAGE_KEY,
    POLICY_KEY,
    WORKTREE_KEY,
)
from faberflow.worktree import WorktreeManager

RECURSION_LIMIT = 1000
# Invalid plans tolerated before the approval gate offers retry/abort. Lives
# here because both the master graph and the progress display need it.
MAX_PLAN_ATTEMPTS = 3


class HaltRegistry:
    """Per-session stop flags shared by parallel task threads of one process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reasons: dict[str, dict[str, str]] = {}

    def halt(self, session_id: str, reason: str, task_id: str = "") -> None:
        with self._lock:
            self._reasons.setdefault(session_id, {}).setdefault(task_id, reason)

    def reason(self, session_id: str) -> str | None:
        with self._lock:
            reasons = self._reasons.get(session_id, {})
            return next(iter(reasons.values()), None)

    def clear(self, session_id: str, task_id: str | None = None) -> None:
        with self._lock:
            if task_id is None:
                self._reasons.pop(session_id, None)
                return
            reasons = self._reasons.get(session_id)
            if reasons is None:
                return
            reasons.pop(task_id, None)
            if not reasons:
                self._reasons.pop(session_id, None)

    def replace_task_reasons(
        self, session_id: str, task_reasons: Mapping[str, str]
    ) -> None:
        """Restore checkpointed task halts without discarding external stops."""
        with self._lock:
            external = self._reasons.get(session_id, {}).get("")
            reasons = dict(task_reasons)
            if external:
                reasons = {"": external, **reasons}
            if reasons:
                self._reasons[session_id] = reasons
            else:
                self._reasons.pop(session_id, None)


@dataclass
class Runtime:
    paths: ProjectPaths
    config: FaberflowConfig
    suite: AgentSuite
    on_event: ActivitySink | None = None
    driver: LanguageDriver = field(init=False)
    worktrees: WorktreeManager = field(init=False)
    prompts: PromptLibrary = field(init=False)
    halts: HaltRegistry = field(default_factory=HaltRegistry, init=False)

    def __post_init__(self) -> None:
        self.driver = get_driver(
            self.config.language.name, self.config.language.formatter
        )
        self.worktrees = WorktreeManager(self.paths)
        self.prompts = PromptLibrary(self.paths)

    @property
    def limits(self) -> LimitsConfig:
        return self.config.limits

    def audit(self, session_id: str) -> AuditLog:
        return AuditLog(
            self.paths.session_logs(session_id),
            self.on_event,
            ledger=self.paths.cost_ledger,
        )

    def tool_config(
        self,
        worktree: Path | str,
        policy: AccessPolicy,
        dependency_root: Path | str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> RunnableConfig:
        shared = dependency_root
        if (
            shared is None
            and Path(worktree).resolve() != self.paths.root.resolve()
        ):
            shared = self.paths.root
        return {
            "configurable": {
                WORKTREE_KEY: str(worktree),
                LANGUAGE_KEY: self.config.language.name,
                FORMATTER_KEY: self.config.language.formatter,
                POLICY_KEY: policy,
                DEPENDENCY_ROOT_KEY: str(shared) if shared else None,
                **(extra or {}),
            }
        }

    def test_runner(self) -> TestRunner:
        return TestRunner(
            profile=self.driver.test_profile,
            command_template=self.config.language.test_command,
            timeout_seconds=self.config.language.test_timeout_seconds,
            token_budget=self.config.limits.traceback_token_budget,
            max_output_bytes=self.config.language.max_output_bytes,
            pass_env=tuple(self.config.language.pass_env),
        )


def master_config(session_id: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": session_id},
        "recursion_limit": RECURSION_LIMIT,
    }


def thread_config(thread_id: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }


def agent_audit_hook(
    log: AuditLog, source: str, operation: str, task_id: str | None = None
) -> AuditHook:
    """Tag a step's events with its source and replay-journal operation id."""
    context = {"source": source, "operation": operation}

    def emit(event: str, fields: dict[str, Any]) -> None:
        record = {**context, **fields}
        if task_id is None:
            log.master(event, **record)
        else:
            log.task(task_id, event, **record)

    return emit


def _run_context() -> dict[str, Any]:
    """Locate the running node in the checkpoint history."""
    try:
        config = get_config()
    except RuntimeError:
        return {}
    return {
        "thread_id": config.get("configurable", {}).get("thread_id"),
        "step": config.get("metadata", {}).get("langgraph_step"),
    }


def _head(worktree: str | None) -> str:
    if not worktree:
        return ""
    try:
        return git.head_commit(Path(worktree))
    except git.GitError, OSError:
        return ""


def _update_fields(update: Any) -> dict[str, Any]:
    if not isinstance(update, dict):
        return {"update": type(update).__name__}
    return {"route": update.get("route", ""), "update": update}


def _retry_fields(rt: Runtime, state: Any) -> dict[str, list[int]]:
    """Attempt counters and their ceilings, read from the node's input state.

    Emitted on `node_start`, so a counter means "attempts spent before this
    node". The full mapping is always sent, zeros included, so a counter that
    reset (e.g. after a human decision) replaces a stale value
    instead of leaving it on screen. The renderer hides the zeros.
    """
    limits = rt.limits
    pairs = {
        "build": ("build_retries", limits.max_build_retries),
        "review": ("reviews_used", rt.config.recovery.max_reviews),
        "plan": ("plan_attempts", MAX_PLAN_ATTEMPTS),
        "reconcile": ("reconcile_retries", limits.max_reconcile_retries),
    }
    fields: dict[str, list[int]] = {}
    for name, (attribute, ceiling) in pairs.items():
        used = getattr(state, attribute, None)
        if isinstance(used, int) and not isinstance(used, bool):
            fields[name] = [used, ceiling]
    return fields


def _logged[S: BaseModel](
    rt: Runtime,
    name: str,
    fn: Callable[[S], dict[str, Any]],
    emitter: Callable[[AuditLog, S], Callable[..., None]],
    worktree: Callable[[S], str | None],
    activity: Activity | None = None,
) -> Callable[..., dict[str, Any]]:
    node_activity = activity or Activity("⚙️", f"Running {name}")

    @wraps(fn)
    def wrapper(state: S) -> dict[str, Any]:
        emit = emitter(rt.audit(state.session_id), state)  # type: ignore[attr-defined]
        where = worktree(state)
        context = {"node": name, **_run_context()}
        started = time.monotonic()
        emit(
            "node_start",
            activity=node_activity,
            retries=_retry_fields(rt, state),
            head=_head(where),
            **context,
        )
        try:
            update = fn(state)
        except Exception as exc:
            emit(
                "node_error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
                head=_head(where),
                **context,
            )
            raise
        emit(
            "node_end",
            duration_s=round(time.monotonic() - started, 3),
            head=_head(where),
            **context,
            **_update_fields(update),
        )
        return update

    return wrapper


def logged_master_node[S: BaseModel](
    rt: Runtime,
    name: str,
    fn: Callable[[S], dict[str, Any]],
    activity: Activity | None = None,
) -> Callable[..., dict[str, Any]]:
    return _logged(
        rt,
        name,
        fn,
        lambda log, _state: log.master,
        lambda state: getattr(state, "integration_path", None),
        activity,
    )


def logged_task_node[S: BaseModel](
    rt: Runtime,
    name: str,
    fn: Callable[[S], dict[str, Any]],
    activity: Activity | None = None,
) -> Callable[..., dict[str, Any]]:
    return _logged(
        rt,
        name,
        fn,
        lambda log, state: partial(log.task, state.task.task_id),  # type: ignore[attr-defined]
        lambda state: getattr(state, "worktree_path", None),
        activity,
    )
