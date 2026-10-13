"""Shared dependencies for graph nodes."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from faberflow.agents import AgentSuite, AuditHook
from faberflow.audit import AuditLog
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


def task_audit_hook(log: AuditLog, agent_name: str, task_id: str) -> AuditHook:
    return lambda event, fields: log.task(agent_name, task_id, event, **fields)


def _summarize(update: Any) -> dict[str, Any]:
    if not isinstance(update, dict):
        return {"update": type(update).__name__}
    return {"keys": sorted(update), "route": update.get("route", "")}


def logged_master_node[S: BaseModel](
    rt: Runtime, name: str, fn: Callable[[S], dict[str, Any]]
) -> Callable[..., dict[str, Any]]:
    @wraps(fn)
    def wrapper(state: S) -> dict[str, Any]:
        log = rt.audit(state.session_id)  # type: ignore[attr-defined]
        started = time.monotonic()
        log.master("node_start", node=name)
        try:
            update = fn(state)
        except Exception as exc:
            log.master(
                "node_error", node=name, error=f"{type(exc).__name__}: {exc}"
            )
            raise
        log.master(
            "node_end",
            node=name,
            duration_s=round(time.monotonic() - started, 3),
            **_summarize(update),
        )
        return update

    return wrapper


def logged_task_node[S: BaseModel](
    rt: Runtime, name: str, fn: Callable[[S], dict[str, Any]]
) -> Callable[..., dict[str, Any]]:
    @wraps(fn)
    def wrapper(state: S) -> dict[str, Any]:
        log = rt.audit(state.session_id)  # type: ignore[attr-defined]
        task_id = state.task.task_id  # type: ignore[attr-defined]
        started = time.monotonic()
        log.task(name, task_id, "node_start", node=name)
        try:
            update = fn(state)
        except Exception as exc:
            log.task(
                name,
                task_id,
                "node_error",
                node=name,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        log.task(
            name,
            task_id,
            "node_end",
            node=name,
            duration_s=round(time.monotonic() - started, 3),
            **_summarize(update),
        )
        return update

    return wrapper
