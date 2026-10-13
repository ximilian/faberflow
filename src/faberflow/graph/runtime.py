"""Shared dependencies for graph nodes."""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from pydantic import BaseModel

from faberflow import git
from faberflow.agents import AgentSuite
from faberflow.audit import AuditHook, AuditLog
from faberflow.config import FaberflowConfig, LimitsConfig
from faberflow.drivers import LanguageDriver, get_driver
from faberflow.harness import TestRunner
from faberflow.paths import ProjectPaths
from faberflow.policy import AccessPolicy
from faberflow.prompts import PromptLibrary
from faberflow.tools import (
    FORMATTER_KEY,
    LANGUAGE_KEY,
    POLICY_KEY,
    WORKTREE_KEY,
)
from faberflow.worktree import WorktreeManager

RECURSION_LIMIT = 1000


@dataclass
class Runtime:
    paths: ProjectPaths
    config: FaberflowConfig
    suite: AgentSuite
    driver: LanguageDriver = field(init=False)
    worktrees: WorktreeManager = field(init=False)
    prompts: PromptLibrary = field(init=False)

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
        return AuditLog(self.paths.session_logs(session_id))

    def tool_config(
        self, worktree: Path | str, policy: AccessPolicy
    ) -> RunnableConfig:
        return {
            "configurable": {
                WORKTREE_KEY: str(worktree),
                LANGUAGE_KEY: self.config.language.name,
                FORMATTER_KEY: self.config.language.formatter,
                POLICY_KEY: policy,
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
    # Agent messages are already traced turn by turn.
    return {
        "route": update.get("route", ""),
        "update": {k: v for k, v in update.items() if k != "messages"},
    }


def _logged[S: BaseModel](
    rt: Runtime,
    name: str,
    fn: Callable[[S], dict[str, Any]],
    emitter: Callable[[AuditLog, S], Callable[..., None]],
    worktree: Callable[[S], str | None],
) -> Callable[..., dict[str, Any]]:
    @wraps(fn)
    def wrapper(state: S) -> dict[str, Any]:
        emit = emitter(rt.audit(state.session_id), state)  # type: ignore[attr-defined]
        where = worktree(state)
        context = {"node": name, **_run_context()}
        started = time.monotonic()
        emit("node_start", head=_head(where), **context)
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
    rt: Runtime, name: str, fn: Callable[[S], dict[str, Any]]
) -> Callable[..., dict[str, Any]]:
    return _logged(
        rt,
        name,
        fn,
        lambda log, _state: log.master,
        lambda state: getattr(state, "integration_path", None),
    )


def logged_task_node[S: BaseModel](
    rt: Runtime, name: str, fn: Callable[[S], dict[str, Any]]
) -> Callable[..., dict[str, Any]]:
    return _logged(
        rt,
        name,
        fn,
        lambda log, state: partial(log.task, state.task.task_id),  # type: ignore[attr-defined]
        lambda state: getattr(state, "worktree_path", None),
    )
