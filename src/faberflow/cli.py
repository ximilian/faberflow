"""Faberflow command-line interface."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from typer._completion_classes import completion_init

from faberflow import format_version
from faberflow.completion import (
    Shell,
    complete_help_topic,
    complete_session,
    complete_task,
)
from faberflow.helptopics import OVERVIEW, TOPICS, topic_text
from faberflow.paths import (
    ProjectPaths,
    task_thread_id,
    validate_identifier,
)

# Everything else is imported inside the commands: shell completion imports
# this module on every Tab press, and langgraph/langchain/libcst cost ~0.7s.
if TYPE_CHECKING:
    import questionary
    from langgraph.checkpoint.sqlite import SqliteSaver

    from faberflow.config import FaberflowConfig
    from faberflow.doctor import Finding
    from faberflow.graph import Graphs, Runtime
    from faberflow.roadmap import FeatureProgress, Roadmap
    from faberflow.session import BlockedTask, Orphan, SessionSummary
    from faberflow.state import HumanDecision, MasterState

# Typer registers the shell classes only when add_completion=True.
completion_init()

app = typer.Typer(
    no_args_is_help=True,
    # Replaced by the `completion` group so it is listed like any command.
    add_completion=False,
    help="Faberflow: config-driven TDD agent pipeline.",
    epilog=(
        "New here? Run `faberflow help` for the guide, or "
        "`faberflow help workflow` for a step-by-step runbook."
    ),
)
console = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)

# The enums are StrEnums, so plain string keys match their members.
_STATUS_STYLE = {
    "pending": "dim",
    "running": "cyan",
    "blocked": "yellow",
    "completed": "green",
    "failed": "red",
}
_PHASE_STYLE = {
    "planning": "cyan",
    "awaiting_approval": "yellow",
    "executing": "cyan",
    "reconciling": "cyan",
    "documenting": "cyan",
    "awaiting_integration": "magenta",
    "completed": "green",
    "aborted": "red",
}

SessionOpt = Annotated[
    str | None,
    typer.Option(
        "--session",
        "-s",
        help="Session id (defaults to the last used).",
        autocompletion=complete_session,
    ),
]


class _OfflineSuite:
    """Agent suite for commands that inspect state and never call an LLM."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"agent {name!r} is not available in this command")


def _expected_errors() -> tuple[type[Exception], ...]:
    from pydantic import ValidationError

    from faberflow.config import ConfigError
    from faberflow.drivers.go_driver import GoToolchainError
    from faberflow.drivers.kotlin_helper import KotlinToolchainError
    from faberflow.git import GitError
    from faberflow.paths import InvalidIdentifierError
    from faberflow.persistence import ProjectBusyError, SharedStateError
    from faberflow.providers import ProviderError
    from faberflow.roadmap import RoadmapError
    from faberflow.session import SessionError
    from faberflow.workshop import WorkshopError
    from faberflow.worktree import WorktreeSafetyError

    return (
        ValidationError,
        ConfigError,
        SessionError,
        WorkshopError,
        SharedStateError,
        GitError,
        InvalidIdentifierError,
        GoToolchainError,
        KotlinToolchainError,
        ProjectBusyError,
        WorktreeSafetyError,
        RoadmapError,
        ProviderError,
    )


@contextmanager
def _cli_errors() -> Iterator[None]:
    try:
        yield
    except Exception as exc:
        if not isinstance(exc, _expected_errors()):
            raise
        console.print(f"[bold red]error:[/] {exc}")
        raise typer.Exit(1) from None


@contextmanager
def _open(
    paths: ProjectPaths, *, with_llm: bool, mutating: bool = False
) -> Iterator[tuple[Runtime, Graphs, SqliteSaver]]:
    from faberflow.config import load_config
    from faberflow.graph import Runtime, build_graphs
    from faberflow.persistence import open_checkpointer, project_lock

    config = load_config(paths)
    with ExitStack() as stack:
        suite: Any = _OfflineSuite()
        if with_llm:
            from faberflow.agents import LLMAgentSuite
            from faberflow.prompts import PromptLibrary
            from faberflow.providers import EngineRegistry

            engines = stack.enter_context(EngineRegistry(config.llm))
            engines.preflight()
            suite = LLMAgentSuite(
                engines,
                PromptLibrary(paths),
                config.llm,
                config.limits,
                config.recovery,
            )
        saver = stack.enter_context(open_checkpointer(paths.state_db))
        if mutating:
            stack.enter_context(project_lock(paths.state_db))
        rt = Runtime(paths, config, suite)  # type: ignore[arg-type]
        yield rt, build_graphs(rt, saver), saver


def _resolve_session(paths: ProjectPaths, session: str | None) -> str:
    from faberflow.session import SessionError

    value = session or paths.read_current_session()
    if not value:
        raise SessionError("no session given; pass --session/-s")
    return validate_identifier(value, "session id")


def _master_state(
    graphs: Graphs, session_id: str
) -> tuple[MasterState | None, tuple[str, ...]]:
    from faberflow.session import master_snapshot
    from faberflow.state import MasterState

    snapshot = master_snapshot(graphs, session_id)
    if not snapshot.values:
        return None, ()
    return MasterState.model_validate(snapshot.values), tuple(snapshot.next)


# ---------------------------------------------------------- host commands


@app.command(
    epilog="Example: faberflow init -l python. Next: faberflow bootstrap."
)
def init(
    language: Annotated[
        str | None,
        typer.Option(
            "--language",
            "-l",
            help=(
                "python, go or kotlin (default: detected from go.mod or "
                "settings.gradle(.kts), else python)."
            ),
        ),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Project name (default: directory name)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite existing Faberflow files."),
    ] = False,
) -> None:
    """\\[host] Scaffold .faberflow/ config, style guide, docs and prompts."""
    from faberflow.drivers import LANGUAGES, detect_language
    from faberflow.scaffold import scaffold

    paths = ProjectPaths(Path.cwd().resolve())
    detected = language or detect_language(paths.root)
    if detected not in LANGUAGES:
        console.print(
            f"[red]--language must be one of: {', '.join(LANGUAGES)}[/]"
        )
        raise typer.Exit(2)
    report = scaffold(paths, detected, project_name=name, force=force)
    for path in report.created:
        console.print(f"[green]created[/] {path.relative_to(paths.root)}")
    for path in report.skipped:
        console.print(f"[dim]exists[/]  {path.relative_to(paths.root)}")
    console.print(
        f"\nLanguage: [bold]{detected}[/]. Next: [bold]faberflow bootstrap[/]"
    )


@app.command(
    epilog=(
        "Next: faberflow shell, then faberflow run. "
        "See: faberflow help environment."
    )
)
def bootstrap() -> None:
    """\\[host] Create/launch the Workshop, link state, install Faberflow."""
    from faberflow.config import load_config
    from faberflow.workshop import bootstrap as run_bootstrap

    with _cli_errors():
        paths = ProjectPaths.discover()
        config = load_config(paths)
        run_bootstrap(paths, config, lambda msg: console.print(f"• {msg}"))
        console.print(
            "\nEnter the sandbox with "
            "[bold]faberflow shell[/] (or open in "
            "VS Code with [bold]code --folder-uri $(faberflow uri)[/]), "
            'then run [bold]faberflow run -s <session> -o "<objective>"[/].'
        )
        console.print(
            "\nTo plan a whole milestone, create a roadmap with "
            "[bold]faberflow roadmap init[/] (lorem ipsum template at "
            f"{paths.roadmap_file.relative_to(paths.root)}), edit it, then "
            "[bold]faberflow roadmap check[/]."
        )


@app.command(epilog="Next: faberflow shell, then faberflow run.")
def install() -> None:
    """\\[host] Install this Faberflow build into the running sandbox only."""
    from faberflow.config import load_config
    from faberflow.workshop import install_into_sandbox

    with _cli_errors():
        paths = ProjectPaths.discover()
        config = load_config(paths)
        install_into_sandbox(
            paths, config, lambda msg: console.print(f"• {msg}")
        )


@app.command(epilog="Example: code --folder-uri $(faberflow uri)")
def uri(
    ssh: Annotated[
        bool,
        typer.Option(
            "--ssh",
            "--host",
            "-H",
            help=(
                "Print the sandbox SSH hostname instead of the VS Code "
                "folder URI."
            ),
        ),
    ] = False,
) -> None:
    r"""\[host] Print the VS Code Remote-SSH URI or hostname of the sandbox."""
    from faberflow.config import load_config
    from faberflow.workshop import sandbox_uri

    with _cli_errors():
        paths = ProjectPaths.discover()
        config = load_config(paths)
        console.print(sandbox_uri(paths, config, ssh=ssh))


@app.command(epilog="Next: faberflow run.")
def shell() -> None:
    """\\[host] Open the sandbox shell for this project from any subfolder."""
    from faberflow.config import load_config
    from faberflow.workshop import open_shell

    with _cli_errors():
        paths = ProjectPaths.discover()
        config = load_config(paths)
        code = open_shell(paths, config)
    raise typer.Exit(code)


# ------------------------------------------------------- sandbox commands


def _session_usage_text(rt: Runtime | None, session_id: str) -> str:
    from faberflow.audit import UsageTotals, file_usage, session_usage

    if rt is None or not rt.config.llm.show_usage:
        return ""
    logs = rt.paths.session_logs(session_id)
    total = session_usage(logs)
    planning = file_usage(logs / "master.jsonl")
    text = total.format_compact()
    if planning.cost_usd > 0 and total.cost_usd > 0:
        tasks = total.cost_usd - planning.cost_usd
        text += (
            f" · tasks {UsageTotals(cost_usd=tasks).format_compact()}"
            f" · planning/docs "
            f"{UsageTotals(cost_usd=planning.cost_usd).format_compact()}"
        )
    return text


def _render_plan(state: MasterState, usage: str = "") -> None:
    assert state.plan is not None
    console.print(
        Panel(
            state.plan.overview,
            title="Architecture plan",
            subtitle=f"[dim]{escape(usage)}[/]" if usage else None,
            border_style="cyan",
        )
    )
    table = Table(title="Technical tasks")
    columns = ["Task", "Title", "Depends on", "Mutates (lock)", "Tests"]
    revising = state.superseded_plan is not None
    if revising:
        columns.append("Re-plan")
    for column in columns:
        table.add_column(column)
    for task in state.plan.tasks:
        row = [
            task.task_id,
            task.title,
            ", ".join(task.depends_on) or "-",
            "\n".join(task.mutates_modules),
            "\n".join(task.test_files),
        ]
        if revising:
            kept = state.replan_kept.get(task.task_id)
            row.append(
                f"keep (replay {kept[:12]})"
                if kept
                else "rebuild (sees previous attempt)"
                if task.task_id in state.prior_attempts
                else "new"
            )
        table.add_row(*row)
    console.print(table)
    if state.plan.contracts:
        contracts = Table(title="Interface contracts (stubbed after approval)")
        contracts.add_column("Module")
        contracts.add_column("Symbol")
        contracts.add_column("Stub")
        for c in state.plan.contracts:
            rows = [(stub.symbol, stub.code.strip()) for stub in c.symbols]
            meta = [f"doc: {c.doc.strip()}"] if c.doc.strip() else []
            meta += [f"import: {statement}" for statement in c.imports]
            if c.exports:
                meta.append(f"exports: {', '.join(c.exports)}")
            if meta or not rows:
                rows.insert(0, ("(module)", "\n".join(meta) or "(empty)"))
            # Text keeps model-written brackets from being read as markup.
            for index, (symbol, text) in enumerate(rows):
                contracts.add_row(
                    Text(c.module_path if index == 0 else ""),
                    Text(symbol),
                    Text(text),
                )
        console.print(contracts)
    by_task = {p.task_id: p for p in state.test_plans}
    if by_task:
        cases = Table(title="Test plan (each test is tagged with its case)")
        for column in ("Task", "Case", "Criterion", "Given / When / Then"):
            cases.add_column(column)
        cases.add_column("Expected")
        for task in state.plan.tasks:
            plan = by_task.get(task.task_id)
            for index, case in enumerate(plan.cases if plan else []):
                criterion = task.acceptance_criteria[
                    int(case.criterion[2:]) - 1
                ]
                cases.add_row(
                    Text(task.task_id if index == 0 else ""),
                    Text(case.case_id),
                    Text(f"{case.criterion} ({case.kind}): {criterion}"),
                    Text(
                        f"given {case.given}\nwhen {case.when}\n"
                        f"then {case.then}"
                    ),
                    Text(case.expected or "-"),
                )
        console.print(cases)


def _ask_feedback(prompt: str) -> str | None:
    """Free-text answer; None means the user cancelled (Ctrl-C)."""
    import questionary

    return questionary.text(prompt).ask()


_SUSPEND = "suspend"


def _select_action(message: str, choices: list[str]) -> Any:
    """Pick an action; None means suspend or cancel, deciding nothing.

    `suspend` is a menu entry only: it is never a `HumanDecision`, so the
    graph state stays exactly where it was and a later run asks again.
    """
    import questionary

    action = questionary.select(message, choices=[*choices, _SUSPEND]).ask()
    return None if action in (None, _SUSPEND) else action


def _ask_task_approval(
    state: MasterState, usage: str = ""
) -> HumanDecision | None:

    from faberflow.graph import GATE_TASK_APPROVAL
    from faberflow.state import HumanDecision

    if state.plan is None:
        console.print(
            Panel(
                f"The architect produced {state.plan_attempts} invalid "
                f"plans:\n{state.plan_diagnostics}",
                title="Planning failed",
                subtitle=f"[dim]{escape(usage)}[/]" if usage else None,
                border_style="red",
            )
        )
        action = _select_action(
            "Retry planning?", _gate_actions(GATE_TASK_APPROVAL, state)
        )
        if action is None:
            return None
        feedback = ""
        if action == "retry":
            feedback = _ask_feedback("Guidance for the architect:")
            if feedback is None:
                return None
        return HumanDecision(action=action, feedback=feedback)
    _render_plan(state, usage=usage)
    choices = _gate_actions(GATE_TASK_APPROVAL, state)
    if not state.test_plans:
        # Approval needs a valid test plan for every task.
        console.print(
            Panel(
                "The test planner produced no valid test plan:\n"
                f"{state.plan_diagnostics}",
                title="Test planning failed",
                border_style="red",
            )
        )
    action = _select_action("Approve the task plan?", choices)
    if action is None:
        return None
    feedback = ""
    if action == "reject":
        feedback = _ask_feedback("Feedback for the architect:")
        if feedback is None:
            return None
    return HumanDecision(action=action, feedback=feedback)


def _conflict_panel(state: MasterState) -> tuple[Panel, list[str]]:
    from faberflow.state import RecoveryKind

    conflict = state.merge_conflict
    files = ", ".join(conflict.files) if conflict and conflict.files else "-"
    recovery = state.recovery
    if recovery is not None and (
        recovery.kind is RecoveryKind.UNCERTAIN_OPERATION
    ):
        body = (
            f"Agent: {recovery.resume_node} (attempt {recovery.attempt})\n"
            f"Worktree: {state.integration_path}\n"
            f"{conflict.details if conflict else ''}\n\n"
            "Retry runs the agent again on the current worktree."
        )
        return Panel(body, title="Agent run interrupted", border_style="red"), [
            "retry",
            "abort",
        ]
    if recovery is not None:
        body = (
            f"Step: {recovery.resume_node}\n"
            f"Worktree: {recovery.worktree or state.integration_path}\n"
            f"Files: {files}\n"
            f"{conflict.details if conflict else ''}\n\n"
            f"Resume re-runs {recovery.resume_node}; nothing is "
            "committed for you."
        )
        return Panel(body, title="Verification paused", border_style="red"), [
            "resume",
            "abort",
        ]
    task_id = conflict.task_id if conflict else state.current_merge
    task_record = state.tasks.get(task_id) if task_id else None
    worktree = state.integration_path
    if task_record and task_record.accepted_commit:
        howto = (
            f"cd {worktree}\n"
            f"git merge {task_record.accepted_commit}\n"
            "# resolve conflicts in the files above, then:\n"
            "git add <file>...\n"
            "git commit"
        )
    else:
        howto = (
            f"cd {worktree}\n"
            "# resolve the reported problem in this worktree, then:\n"
            "git add <file>...\n"
            "git commit"
        )
    body = (
        f"Task: {task_id}\n"
        f"Files: {files}\n"
        f"{conflict.details if conflict else ''}\n\n"
        "Choose suspend to fix this in the worktree and come back later "
        "(abort cannot be resumed). To resolve it now:\n"
        f"{howto}\n"
        "then choose resume."
    )
    return Panel(
        body, title="Merge / integration conflict", border_style="red"
    ), ["resume", "abort"]


def _ask_merge_conflict(state: MasterState) -> HumanDecision | None:

    from faberflow.state import HumanDecision

    panel, choices = _conflict_panel(state)
    console.print(panel)
    if (
        state.recovery is None
        and state.latest_test_result
        and not state.latest_test_result.passed
    ):
        console.print(
            Panel(
                state.latest_test_result.output or "(no output)",
                title="Latest unit test output",
            )
        )
    action = _select_action("Action:", choices)
    return HumanDecision(action=action) if action else None


def _ask_integration(
    state: MasterState, usage: str = ""
) -> HumanDecision | None:

    from faberflow.graph import GATE_INTEGRATION
    from faberflow.state import HumanDecision

    usage_line = f"Usage: {escape(usage)}\n" if usage else ""
    console.print(
        Panel(
            f"Integration branch: [bold]{state.integration_branch}[/]\n"
            f"Worktree: {state.integration_path}\n"
            f"Verified commit: [bold]{state.verified_commit[:12]}[/] "
            "(docs updated, full suite passed)\n"
            f"Merged tasks: {', '.join(state.merged) or '-'}\n"
            f"{usage_line}\n"
            "Run your manual end-to-end checks in the integration "
            "worktree before approving. Any change re-runs verification.",
            title="Human integration gate",
            border_style="green",
        )
    )
    action = _select_action(
        "Approve integration?", _gate_actions(GATE_INTEGRATION, state)
    )
    return HumanDecision(action=action) if action else None


def _ask_verification(state: MasterState) -> HumanDecision | None:

    from faberflow.graph import GATE_VERIFICATION
    from faberflow.state import HumanDecision

    result = state.latest_test_result
    console.print(
        Panel(
            f"Final verification failed in integration worktree "
            f"[bold]{escape(state.integration_path)}[/] "
            f"({escape(str(result.outcome)) if result else 'unknown'}), "
            "also on a rerun.\n"
            "Fix the failing tests in the worktree, then retry, or abort.",
            title="Final verification failed",
            border_style="red",
        )
    )
    if result and result.output:
        console.print(Panel(result.output, title="Latest unit test output"))
    action = _select_action("Action:", _gate_actions(GATE_VERIFICATION, state))
    return HumanDecision(action=action) if action else None


def _ask_gate(
    node: str, state: MasterState, usage: str = ""
) -> HumanDecision | None:
    from faberflow.graph import (
        GATE_INTEGRATION,
        GATE_MERGE_CONFLICT,
        GATE_TASK_APPROVAL,
        GATE_VERIFICATION,
    )

    if node == GATE_TASK_APPROVAL:
        return _ask_task_approval(state, usage=usage)
    if node == GATE_MERGE_CONFLICT:
        return _ask_merge_conflict(state)
    if node == GATE_INTEGRATION:
        return _ask_integration(state, usage=usage)
    if node == GATE_VERIFICATION:
        return _ask_verification(state)
    return None


_GATE_STOP_EXIT = {
    "finished": 0,
    "gate": 10,
    "blocked": 11,
    "environment": 12,
    "aborted": 13,
}
_STATUS_SCHEMA = 1
_MAX_TEXT_FILE_BYTES = 64 * 1024
_MAX_DETAIL_CHARS = 4000


def _gate_name(node: str) -> str:
    from faberflow.graph import (
        GATE_INTEGRATION,
        GATE_MERGE_CONFLICT,
        GATE_TASK_APPROVAL,
        GATE_VERIFICATION,
    )

    return {
        GATE_TASK_APPROVAL: "task_approval",
        GATE_INTEGRATION: "integration",
        GATE_MERGE_CONFLICT: "merge_conflict",
        GATE_VERIFICATION: "verification",
    }.get(node, "")


def _headless_gates() -> tuple[str, ...]:
    from faberflow.graph import GATE_INTEGRATION, GATE_TASK_APPROVAL

    return (GATE_TASK_APPROVAL, GATE_INTEGRATION)


def _gate_actions(node: str, state: MasterState) -> list[str]:
    """Actions a gate accepts; shared by the prompts and the headless path."""
    from faberflow.graph import (
        GATE_INTEGRATION,
        GATE_MERGE_CONFLICT,
        GATE_TASK_APPROVAL,
        GATE_VERIFICATION,
    )

    if node == GATE_TASK_APPROVAL:
        if state.plan is None:
            return ["retry", "abort"]
        if not state.test_plans:
            # Approval needs a valid test plan for every task.
            return ["reject", "abort"]
        return ["approve", "reject", "abort"]
    if node == GATE_INTEGRATION:
        return ["approve", "abort"]
    if node == GATE_VERIFICATION:
        return ["retry", "abort"]
    if node == GATE_MERGE_CONFLICT:
        return _conflict_panel(state)[1]
    return []


def _stop_kind(state: MasterState, pending: tuple[str, ...]) -> str:
    from faberflow.graph import GATE_BLOCKED_TASKS, GATE_DECISION_FIELD
    from faberflow.graph.master_graph import environment_blocked
    from faberflow.state import MasterPhase

    if not pending:
        return "aborted" if state.phase is MasterPhase.ABORTED else "finished"
    node = pending[0]
    if node in GATE_DECISION_FIELD:
        return "gate"
    if node == GATE_BLOCKED_TASKS:
        return "environment" if environment_blocked(state.tasks) else "blocked"
    return "running"


def _gate_payload(rt: Runtime, state: MasterState, node: str) -> dict[str, Any]:
    from faberflow.doctor import redact
    from faberflow.graph import (
        GATE_INTEGRATION,
        GATE_MERGE_CONFLICT,
        GATE_TASK_APPROVAL,
    )

    def text(value: str) -> str:
        return redact(value, rt.config, rt.paths.root)[-_MAX_DETAIL_CHARS:]

    if node == GATE_TASK_APPROVAL:
        return {
            "plan": state.plan.model_dump(mode="json") if state.plan else None,
            "test_plans": [p.model_dump(mode="json") for p in state.test_plans],
            "plan_diagnostics": text(state.plan_diagnostics),
        }
    if node == GATE_INTEGRATION:
        return {
            "branch": state.integration_branch,
            "worktree": state.integration_path,
            "verified_commit": state.verified_commit,
            "merged": list(state.merged),
        }
    conflict = state.merge_conflict
    payload: dict[str, Any] = {
        "worktree": state.integration_path,
        "task_id": conflict.task_id if conflict else "",
        "files": list(conflict.files) if conflict else [],
        "details": text(conflict.details if conflict else ""),
    }
    if node != GATE_MERGE_CONFLICT:
        result = state.latest_test_result
        payload["outcome"] = str(result.outcome) if result else ""
        payload["details"] = text(result.output if result else "")
    return payload


def _task_node(graphs: Graphs, state: MasterState, task_id: str) -> str:
    from faberflow.graph import thread_config

    snapshot = graphs.task.get_state(
        thread_config(task_thread_id(state.session_id, task_id))
    )
    if not snapshot.values:
        return "-"
    return snapshot.next[0] if snapshot.next else "done"


def _status_document(
    rt: Runtime,
    graphs: Graphs,
    session_id: str,
    state: MasterState,
    pending: tuple[str, ...],
) -> dict[str, Any]:
    from faberflow.audit import session_usage
    from faberflow.doctor import redact

    node = pending[0] if pending else ""
    stop = _stop_kind(state, pending)
    cost = session_usage(rt.paths.session_logs(session_id)).cost_usd
    document: dict[str, Any] = {
        "schema": _STATUS_SCHEMA,
        "session_id": session_id,
        "objective": state.objective,
        "phase": str(state.phase),
        "active_node": node,
        "stop": stop,
        "gate": None,
        "integration": None,
        "tasks": [
            {
                "id": task_id,
                "status": str(record.status),
                "node": _task_node(graphs, state, task_id),
                "error": redact(record.error or "", rt.config, rt.paths.root)[
                    :_MAX_DETAIL_CHARS
                ],
            }
            for task_id, record in state.tasks.items()
        ],
        "usage": {"cost_usd": cost},
    }
    if stop == "gate":
        document["gate"] = {
            "name": _gate_name(node),
            "allowed_actions": _gate_actions(node, state),
            "headless": node in _headless_gates(),
            "payload": _gate_payload(rt, state, node),
        }
    if state.integration_branch:
        document["integration"] = {
            "branch": state.integration_branch,
            "verified_commit": state.verified_commit,
            "merged": list(state.merged),
        }
    return document


def _read_text_file(path: Path, what: str, *, required: bool = True) -> str:
    try:
        with path.open("rb") as handle:
            data = handle.read(_MAX_TEXT_FILE_BYTES + 1)
        text = data.decode("utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise typer.BadParameter(f"cannot read {what} {path}: {exc}") from None
    if len(data) > _MAX_TEXT_FILE_BYTES:
        raise typer.BadParameter(
            f"{what} {path} is larger than {_MAX_TEXT_FILE_BYTES // 1024} KiB"
        )
    if required and not text:
        raise typer.BadParameter(f"{what} {path} is empty")
    return text


@contextmanager
def _human_output_on_stderr() -> Iterator[None]:
    """Keep stdout free for the one JSON document of a headless run."""
    console.stderr = True
    try:
        yield
    finally:
        console.stderr = False


def _emit_stop(graphs: Graphs, session_id: str) -> None:
    rt = graphs.runtime
    assert rt is not None
    state, pending = _master_state(graphs, session_id)
    assert state is not None
    document = _status_document(rt, graphs, session_id, state, pending)
    typer.echo(json.dumps(document, indent=2))
    raise typer.Exit(_GATE_STOP_EXIT.get(document["stop"], 1))


def _apply_headless_decision(
    graphs: Graphs,
    session_id: str,
    state: MasterState,
    pending: tuple[str, ...],
    action: str,
    gate: str | None,
    feedback: str,
) -> None:
    from faberflow.graph import GATE_DECISION_FIELD
    from faberflow.progress import LiveActivity, format_node
    from faberflow.session import apply_gate_decision, continue_master
    from faberflow.state import HumanDecision

    node = pending[0] if pending else ""
    if gate and gate != _gate_name(node):
        raise typer.BadParameter(
            f"--gate {gate!r} does not match the pending gate "
            f"{_gate_name(node) or node or 'none (finished)'!r}"
        )
    if node not in _headless_gates():
        raise typer.BadParameter(
            f"no headless gate is pending (at {node or 'finished'}); "
            "only task_approval and integration accept --decision"
        )
    allowed = _gate_actions(node, state)
    if action not in allowed:
        raise typer.BadParameter(
            f"{action!r} is not allowed at {_gate_name(node)}; "
            f"allowed: {', '.join(allowed)}"
        )
    if action in ("reject", "retry") and not feedback:
        raise typer.BadParameter(f"--decision {action} needs --feedback-file")
    decision = HumanDecision.model_validate(
        {"action": action, "feedback": feedback}
    )
    apply_gate_decision(graphs, session_id, GATE_DECISION_FIELD[node], decision)
    with LiveActivity(
        console, graphs.runtime, f"Running after {format_node(node)}..."
    ):
        continue_master(graphs, session_id)


def _doctor_hint(session_id: str) -> str:
    """Point at the read-only diagnosis command for a paused session."""
    return f"[bold]faberflow doctor -s {escape(session_id)}[/]"


def _report_environment_block(
    state: MasterState, session_id: str, run_cmd: str = "faberflow run"
) -> None:
    from faberflow.state import RecoveryKind

    infra = {
        task_id: record.error
        for task_id, record in state.tasks.items()
        if record.recovery is RecoveryKind.INFRA
    }
    halted = [
        task_id
        for task_id, record in state.tasks.items()
        if record.recovery is RecoveryKind.HALTED
    ]
    body = "\n\n".join(
        f"[bold]{escape(t)}[/]: {escape(e)}" for t, e in infra.items()
    )
    if halted:
        body += (
            f"\n\nStopped before calling an agent: {escape(', '.join(halted))}"
        )
    body += (
        f"\n\nAfter fixing it, run [bold]{run_cmd} --resume[/].\n"
        f"For a diagnosis with suggested fixes, run "
        f"{_doctor_hint(session_id)}."
    )
    console.print(
        Panel(body.strip(), title="Tests cannot run", border_style="red")
    )


def _report_finished(
    session_id: str, state: MasterState, usage: str = ""
) -> None:
    from faberflow.state import MasterPhase

    console.print(
        f"[bold green]Session {session_id} finished[/] — phase: {state.phase}"
    )
    if state.error:
        console.print(f"[red]{state.error}[/]")
    if state.approved_commit:
        console.print(f"Approved commit: [bold]{state.approved_commit}[/]")
    if state.integration_branch:
        console.print(
            f"Integration branch: [bold]{state.integration_branch}[/]"
        )
    if usage:
        console.print(f"Usage: {escape(usage)}")
    if state.phase is MasterPhase.COMPLETED and state.integration_branch:
        console.print(
            f"Next: [bold]git merge --no-ff {state.integration_branch}[/]"
            " && [bold]faberflow gc -y[/]"
        )


def _drive_gate(
    graphs: Graphs,
    session_id: str,
    node: str,
    state: MasterState,
    run_cmd: str = "faberflow run",
) -> bool:
    from faberflow.graph import GATE_DECISION_FIELD
    from faberflow.progress import LiveActivity, format_node
    from faberflow.session import apply_gate_decision, continue_master

    usage = _session_usage_text(graphs.runtime, session_id)
    decision = _ask_gate(node, state, usage=usage)
    if decision is None:
        console.print(f"Paused. Re-run [bold]{run_cmd}[/] to continue.")
        return False
    apply_gate_decision(graphs, session_id, GATE_DECISION_FIELD[node], decision)
    with LiveActivity(
        console,
        graphs.runtime,
        f"Running after {format_node(node)}...",
    ):
        continue_master(graphs, session_id)
    return True


def _drive(
    graphs: Graphs,
    session_id: str,
    run_cmd: str = "faberflow run",
    headless: bool = False,
) -> None:
    from faberflow.graph import GATE_BLOCKED_TASKS, GATE_DECISION_FIELD
    from faberflow.graph.master_graph import environment_blocked
    from faberflow.progress import LiveActivity, format_node
    from faberflow.session import continue_master

    synced = False
    replayed = False
    while True:
        state, pending = _master_state(graphs, session_id)
        if state is None:
            return
        if not pending:
            usage = _session_usage_text(graphs.runtime, session_id)
            _report_finished(session_id, state, usage=usage)
            return
        node = pending[0]
        if node in GATE_DECISION_FIELD and headless:
            # A decision already recorded (a run died before continuing) is
            # continued, never asked for or applied again.
            if replayed or getattr(state, GATE_DECISION_FIELD[node]) is None:
                return
            replayed = True
            with LiveActivity(
                console, graphs.runtime, f"Resuming at {format_node(node)}..."
            ):
                continue_master(graphs, session_id)
        elif node in GATE_DECISION_FIELD:
            if not _drive_gate(graphs, session_id, node, state, run_cmd):
                return
        elif node == GATE_BLOCKED_TASKS:
            if synced:
                _print_tasks(graphs, state)
                if environment_blocked(state.tasks):
                    _report_environment_block(state, session_id, run_cmd)
                    if headless:
                        return
                    raise typer.Exit(1)
                console.print(
                    "Some tasks are blocked. "
                    f"Use [bold]{run_cmd} --resume[/] to unblock them, or "
                    "[bold]faberflow reset-worktree <task_id>[/] to restart "
                    "one from scratch. For a diagnosis with suggested fixes, "
                    f"run {_doctor_hint(session_id)}."
                )
                return
            synced = True
            with LiveActivity(
                console, graphs.runtime, "Synchronising task threads..."
            ):
                continue_master(graphs, session_id)
        else:
            with LiveActivity(
                console, graphs.runtime, f"Resuming at {format_node(node)}..."
            ):
                continue_master(graphs, session_id)


_RESUME_ALL = "__resume_all__"
_ENVIRONMENT_RECOVERIES = ("infra", "halted")


def _resume_one(
    graphs: Graphs, choice: BlockedTask, decision: HumanDecision
) -> None:
    from faberflow.progress import LiveActivity, format_task
    from faberflow.session import resume_task

    try:
        with LiveActivity(
            console,
            graphs.runtime,
            f"Running task {format_task(choice.task_id)}...",
        ):
            snapshot = resume_task(graphs, choice, decision)
    except (
        Exception
    ) as exc:  # child thread keeps its checkpoint; let user retry
        session_id = choice.thread_id.split(":task:", 1)[0]
        console.print(
            f"[red]task {choice.task_id} failed again:[/] "
            f"{type(exc).__name__}: {exc}"
        )
        console.print(
            f"For a diagnosis with suggested fixes, run "
            f"{_doctor_hint(session_id)}."
        )
        return
    status = (snapshot.values or {}).get("status", "")
    paused = f"(paused at {snapshot.next[0]})" if snapshot.next else ""
    console.print(f"Task {choice.task_id}: {status} {paused}")


def _blocked_choices(
    blocked: list[BlockedTask], environment: list[BlockedTask]
) -> list[questionary.Choice]:
    import questionary

    # Reasons can be multi-line; a newline would break the one-line menu entry.
    choices = [
        questionary.Choice(
            title=(
                f"{b.task_id} · {b.node} · {' '.join(b.reason.split())[:90]}"
            ),
            value=b,
        )
        for b in blocked
    ]
    if len(environment) > 1:
        choices.insert(
            0,
            questionary.Choice(
                title=(
                    f"Resume all {len(environment)} tasks paused by an "
                    "environment error"
                ),
                value=_RESUME_ALL,
            ),
        )
    return choices


def _prompt_and_resume_one(
    graphs: Graphs, saver: SqliteSaver, choice: BlockedTask
) -> None:

    from faberflow.session import scratchpad_text
    from faberflow.state import HumanDecision

    console.print(
        Panel(Text(choice.reason), title=f"Blocked: {choice.task_id}")
    )
    notes = scratchpad_text(graphs, choice)
    if notes:
        console.print(
            Panel(Text(notes), title=f"Builder's scratchpad: {choice.task_id}")
        )
    while True:
        action = _select_action(
            f"Action for {choice.task_id} ({choice.retries}):", choice.actions
        )
        if action is None:
            _report_suspended(graphs, choice)
            return
        if action != "sync-base":
            break
        # Syncing decides nothing: ask again so the task can be resumed.
        _sync_and_report(
            graphs, saver, choice.thread_id.split(":task:")[0], [choice.task_id]
        )
    feedback = ""
    if action == "replan":
        from faberflow.session import request_replan

        feedback = _ask_feedback(
            "Guidance for the architect (optional; the blocker is passed on):"
        )
        if feedback is None:
            return
        request_replan(graphs, choice, feedback)
        console.print(
            f"Revising the plan from {choice.task_id}. Every worktree is "
            "archived on a `superseded` branch; you approve the revised plan "
            "before anything is rebuilt."
        )
        return
    if action == "retry":
        feedback = _ask_feedback("Guidance for the agent (optional):")
        if feedback is None:
            return
    _resume_one(graphs, choice, HumanDecision(action=action, feedback=feedback))


def _report_suspended(graphs: Graphs, choice: BlockedTask) -> None:
    from faberflow.session import parse_task_thread_id

    parsed = parse_task_thread_id(choice.thread_id)
    paths = graphs.runtime.paths
    worktree = paths.task_worktree(*parsed) if parsed else "its worktree"
    console.print(
        f"Suspended {choice.task_id}: nothing changed. Inspect or commit in "
        f"{escape(str(worktree))}, then run [bold]--resume[/] again."
    )


def _sync_and_report(
    graphs: Graphs,
    saver: SqliteSaver,
    session_id: str,
    task_ids: list[str] | None,
) -> bool:
    """Sync the base branch into tasks; False if any task failed."""
    from faberflow.session import run_command_for, sync_base

    rt = graphs.runtime
    results = sync_base(rt, graphs, saver, session_id, task_ids)
    if not results:
        console.print("No blocked task can be synced.")
        return True
    styles = {"synced": "green", "current": "dim", "failed": "red"}
    for r in results:
        style = styles.get(r.outcome, "")
        console.print(f"[{style}]{r.task_id}: {r.outcome}[/] {r.detail}")
    if any(r.outcome == "synced" for r in results):
        console.print(
            "Synced tasks keep their work and notes. Choose resume or retry "
            "for each in "
            f"[bold]{run_command_for(rt.paths, session_id)} --resume[/]; "
            "they are verified and reviewed as usual."
        )
    return all(r.outcome != "failed" for r in results)


def _resume_blocked(
    graphs: Graphs, saver: SqliteSaver, session_id: str
) -> None:
    import questionary

    from faberflow.session import list_blocked_tasks
    from faberflow.state import HumanDecision, RecoveryKind

    blocked = list_blocked_tasks(graphs, saver, session_id)
    if not blocked:
        console.print("No blocked tasks.")
        return
    environment = [b for b in blocked if b.recovery in _ENVIRONMENT_RECOVERIES]
    choice: BlockedTask | str | None = questionary.select(
        "Select a blocked task:", choices=_blocked_choices(blocked, environment)
    ).ask()
    if choice is None:
        return
    if isinstance(choice, str):
        # The tasks that hit the error re-verify first; the rest follow.
        for task in sorted(
            environment, key=lambda b: b.recovery is not RecoveryKind.INFRA
        ):
            _resume_one(graphs, task, HumanDecision(action="resume"))
        return
    _prompt_and_resume_one(graphs, saver, choice)


ResumeOpt = Annotated[
    bool,
    typer.Option(
        "--resume", help="Unblock a paused task thread interactively."
    ),
]


def _ensure_session(
    paths: ProjectPaths, session: str | None, interactive: bool = True
) -> str:
    import questionary

    from faberflow.session import SessionError

    session_id = session or paths.read_current_session()
    if not session_id:
        if not interactive:
            raise SessionError("no session given; pass --session/-s")
        session_id = questionary.text("Session id:").ask()
    session_id = validate_identifier(session_id or "", "session id")
    paths.write_current_session(session_id)
    return session_id


def _start_new_session(
    graphs: Graphs,
    session_id: str,
    objective: str | None,
    interactive: bool = True,
) -> None:
    import questionary

    from faberflow.progress import LiveActivity
    from faberflow.session import SessionError, start_master

    if not objective and interactive:
        objective = questionary.text("Objective:").ask()
    if not objective:
        raise SessionError("an objective is required to start a session")
    with LiveActivity(
        console,
        graphs.runtime,
        "Planning (context → analyst → architect)...",
    ):
        start_master(graphs, session_id, objective)


@app.command(
    epilog=(
        'Example: faberflow run -s invoice-export -o "Export an invoice as '
        'CSV". Pauses at human gates; see: faberflow help gates. Headless: '
        "--non-interactive prints the status JSON and exits 0/10/11/12/13."
    )
)
def run(
    session: SessionOpt = None,
    objective: Annotated[
        str | None,
        typer.Option(
            "--objective", "-o", help="Feature objective for a new session."
        ),
    ] = None,
    objective_file: Annotated[
        Path | None,
        typer.Option(
            "--objective-file",
            help="Read the objective of a new session from a UTF-8 file.",
        ),
    ] = None,
    resume: ResumeOpt = False,
    non_interactive: Annotated[
        bool,
        typer.Option(
            "--non-interactive",
            help="Never prompt; stop at the next gate and print status JSON.",
        ),
    ] = False,
    decision: Annotated[
        str | None,
        typer.Option(
            "--decision",
            help="Answer the pending task_approval or integration gate "
            "(implies --non-interactive).",
        ),
    ] = None,
    gate: Annotated[
        str | None,
        typer.Option(
            "--gate",
            help="With --decision: fail unless this gate is the pending one.",
        ),
    ] = None,
    feedback_file: Annotated[
        Path | None,
        typer.Option(
            "--feedback-file",
            help="With --decision reject|retry: file with the feedback.",
        ),
    ] = None,
) -> None:
    """\\[sandbox] Start or continue a session; --resume unblocks tasks."""
    from faberflow.session import SessionError, run_command_for

    headless = non_interactive or decision is not None
    if objective and objective_file:
        raise typer.BadParameter(
            "--objective and --objective-file are mutually exclusive"
        )
    if resume and headless:
        raise typer.BadParameter(
            "--resume is interactive; it cannot be combined with "
            "--non-interactive or --decision"
        )
    if (gate or feedback_file) and decision is None:
        raise typer.BadParameter("--gate and --feedback-file need --decision")
    if decision is not None and (objective or objective_file):
        raise typer.BadParameter("--decision needs an existing session")
    if objective_file:
        objective = _read_text_file(objective_file, "objective file")
    feedback = (
        _read_text_file(feedback_file, "feedback file", required=False)
        if feedback_file
        else ""
    )

    with (
        _human_output_on_stderr() if headless else ExitStack(),
        _cli_errors(),
    ):
        paths = ProjectPaths.discover()
        if decision is not None:
            session_id = _resolve_session(paths, session)
        else:
            session_id = _ensure_session(
                paths, session, interactive=not headless
            )
        with _open(paths, with_llm=True, mutating=True) as (
            _rt,
            graphs,
            saver,
        ):
            if resume:
                _resume_blocked(graphs, saver, session_id)
            state, pending = _master_state(graphs, session_id)
            if state is None:
                if resume:
                    raise SessionError(f"session {session_id!r} does not exist")
                if decision is not None:
                    raise typer.BadParameter(
                        f"session {session_id!r} does not exist"
                    )
                _start_new_session(
                    graphs, session_id, objective, interactive=not headless
                )
            elif objective_file:
                raise SessionError(
                    f"session {session_id!r} already exists; "
                    "--objective-file starts a new session only"
                )
            elif decision is not None:
                _apply_headless_decision(
                    graphs,
                    session_id,
                    state,
                    pending,
                    decision,
                    gate,
                    feedback,
                )
            _drive(
                graphs,
                session_id,
                run_cmd=run_command_for(paths, session_id),
                headless=headless,
            )
            if headless:
                _emit_stop(graphs, session_id)


def _print_tasks(graphs: Graphs, state: MasterState) -> None:
    from faberflow.audit import task_usage
    from faberflow.graph import thread_config
    from faberflow.state import TDDTaskState

    rt = graphs.runtime
    show_usage = bool(rt and rt.config.llm.show_usage)
    table = Table(title=f"Tasks · {state.session_id}")
    columns = [
        "Task",
        "Status",
        "Node",
        "Retries b/r",
        *(("Usage",) if show_usage else ()),
        "Blocker / error",
    ]
    for column in columns:
        table.add_column(column)
    for task_id, record in state.tasks.items():
        snapshot = graphs.task.get_state(
            thread_config(task_thread_id(state.session_id, task_id))
        )
        node, retries = "-", "-"
        if snapshot.values:
            child = TDDTaskState.model_validate(snapshot.values)
            node = snapshot.next[0] if snapshot.next else "done"
            retries = f"{child.build_retries}/{child.reviews_used}"
        style = _STATUS_STYLE.get(record.status, "")
        usage_col: tuple[str, ...] = ()
        if show_usage:
            usage_str = task_usage(
                rt.paths.session_logs(state.session_id), task_id
            ).format_compact()
            usage_col = (usage_str or "-",)
        table.add_row(
            task_id,
            f"[{style}]{record.status}[/]",
            node,
            retries,
            *usage_col,
            (record.error or "")[:120],
        )
    console.print(table)


def _print_status_summary(
    session_id: str,
    state: MasterState,
    pending: tuple[str, ...],
    usage: str = "",
) -> None:
    from faberflow.graph import GATE_DECISION_FIELD

    summary = Table.grid(padding=(0, 2))
    summary.add_row("Session", session_id)
    summary.add_row("Objective", state.objective)
    summary.add_row("Phase", str(state.phase))
    summary.add_row("Active node", pending[0] if pending else "(finished)")
    if pending and pending[0] in GATE_DECISION_FIELD:
        summary.add_row("Pending approval", f"[bold yellow]{pending[0]}[/]")
    if state.integration_branch:
        merged = ", ".join(state.merged) or "-"
        summary.add_row(
            "Integration",
            f"{state.integration_branch} (merged: {merged})",
        )
    if usage:
        summary.add_row("Usage", escape(usage))
    console.print(Panel(summary, title="Faberflow status"))


@app.command(epilog="Blocked tasks: faberflow run --resume.")
def status(
    session: SessionOpt = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json", help="Print one versioned JSON document instead."
        ),
    ] = False,
) -> None:
    """\\[sandbox] Show active nodes, pending approvals and blocked tasks."""
    from faberflow.session import SessionError

    with _cli_errors():
        paths = ProjectPaths.discover()
        session_id = _resolve_session(paths, session)
        with _open(paths, with_llm=False) as (rt, graphs, _saver):
            state, pending = _master_state(graphs, session_id)
            if state is None:
                raise SessionError(f"session {session_id!r} not found")
            if as_json:
                document = _status_document(
                    rt, graphs, session_id, state, pending
                )
                typer.echo(json.dumps(document, indent=2))
                return
            usage = _session_usage_text(rt, session_id)
            _print_status_summary(session_id, state, pending, usage=usage)
            if state.tasks:
                _print_tasks(graphs, state)


_SEVERITY_STYLE = {"error": "red", "warning": "yellow", "info": "cyan"}


def _print_findings(findings: list[Finding]) -> None:
    table = Table(title="Findings")
    for column in ("Severity", "Rule", "Task", "Finding", "Fix"):
        table.add_column(column)
    for f in findings:
        fix = escape(f.remedy)
        if f.worktree:
            fix += f"\n[dim]{escape(f.worktree)}[/]"
        if f.command:
            fix += f"\n[bold]{escape(f.command)}[/]"
        table.add_row(
            f"[{_SEVERITY_STYLE[f.severity]}]{f.severity}[/]",
            f.rule,
            f.task_id or "-",
            escape(f.title),
            fix,
        )
    console.print(table)


@app.command(
    epilog=("Share a redacted report with --export. See: faberflow help logs.")
)
def doctor(
    session: SessionOpt = None,
    task: Annotated[
        str | None,
        typer.Option(
            "--task",
            help="Only report findings of this task.",
            autocompletion=complete_task,
        ),
    ] = None,
    all_runs: Annotated[
        bool,
        typer.Option(
            "--all-runs",
            help="Read logs of every run, not just the latest one.",
        ),
    ] = False,
    export: Annotated[
        bool,
        typer.Option(
            "--export",
            help="Write a redacted Markdown report to share for analysis.",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Export to this file (implies --export); '-' is stdout.",
        ),
    ] = None,
) -> None:
    """\\[sandbox] Check the last run for problems and suggest fixes."""
    from faberflow.doctor import (
        collect,
        default_export_path,
        examine,
        export_bundle,
        write_bundle,
    )
    from faberflow.session import SessionError, require_sandbox_state

    with _cli_errors():
        paths = ProjectPaths.discover()
        require_sandbox_state(paths)
        session_id = _resolve_session(paths, session)
        if task is not None:
            validate_identifier(task, "task id")
        if not paths.state_db.resolve().exists():
            raise SessionError("no sessions found")
        with _open(paths, with_llm=False) as (rt, graphs, _saver):
            evidence = collect(rt, graphs, session_id, all_runs=all_runs)
        findings = examine(evidence, task)
        to_stdout = output is not None and str(output) == "-"
        if not to_stdout:
            scope = (
                f"invocation {evidence.invocation}"
                if evidence.invocation
                else "all runs"
            )
            console.print(f"Session {session_id} · logs: {scope}")
            if findings:
                _print_findings(findings)
            else:
                console.print("[green]No problems found.[/]")
        if not (export or output is not None):
            if findings:
                console.print(
                    "Share a redacted report: [bold]faberflow doctor "
                    "--export[/]"
                )
            return
        bundle = export_bundle(evidence, findings)
        err_console.print(
            "[yellow]The report contains project paths and test output. "
            "Credentials are redacted, but review it before sharing outside "
            "your organisation.[/]"
        )
        if to_stdout:
            typer.echo(bundle, nl=False)
            return
        target = write_bundle(
            bundle, output or default_export_path(paths, session_id)
        )
        console.print("Report written to:")
        typer.echo(str(target))


def _format_session_tasks(item: SessionSummary) -> str:
    if item.total_tasks == 0:
        return "-"
    counts = f"{item.completed_tasks}/{item.total_tasks}"
    if item.blocked_tasks:
        return f"{counts} ({item.blocked_tasks} blocked)"
    return counts


def _print_sessions(items: list[SessionSummary]) -> None:
    table = Table(title="Sessions")
    for column in ("Session", "Phase", "Active node", "Tasks", "Objective"):
        table.add_column(column)
    for item in items:
        name = (
            f"[bold]{item.session_id} *[/]" if item.current else item.session_id
        )
        style = _PHASE_STYLE.get(item.phase, "")
        objective = " ".join(item.objective.split())[:80]
        table.add_row(
            name,
            f"[{style}]{item.phase}[/]",
            item.active_node,
            _format_session_tasks(item),
            objective,
        )
    console.print(table)


@app.command(
    "cost",
    epilog="Ledger: .faberflow/cost/ledger.jsonl. Guide: faberflow help logs.",
)
def cost_command(
    session: SessionOpt = None,
    all_sessions: Annotated[
        bool,
        typer.Option("--all", help="Every session in the ledger, not one."),
    ] = False,
    roadmap: Annotated[
        bool,
        typer.Option(
            "--roadmap",
            help="Per-feature view of every roadmap (or of --file).",
        ),
    ] = False,
    roadmap_file: Annotated[
        Path | None,
        typer.Option(
            "--file",
            help="With --roadmap: report on this roadmap file only.",
        ),
    ] = None,
    by: Annotated[
        str,
        typer.Option(
            "--by",
            help="Group by task, phase, agent, model or invocation (run).",
        ),
    ] = "task",
    cumulative: Annotated[
        bool,
        typer.Option("--cumulative", help="Add a running total column."),
    ] = False,
    fmt: Annotated[
        str,
        typer.Option("--format", help="Output: table, json or csv."),
    ] = "table",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write json or csv to a file instead of stdout.",
        ),
    ] = None,
) -> None:
    """\\[any] Show what LLM calls cost: per task, feature, phase or model."""
    from faberflow.cost import BY_CHOICES, FORMATS, load_records

    with _cli_errors():
        paths = ProjectPaths.discover()
        if by not in BY_CHOICES:
            raise typer.BadParameter(
                f"choose one of: {', '.join(BY_CHOICES)}", param_hint="--by"
            )
        if fmt not in FORMATS:
            raise typer.BadParameter(
                f"choose one of: {', '.join(FORMATS)}", param_hint="--format"
            )
        if output is not None and fmt == "table":
            raise typer.BadParameter(
                "use --format json or csv with --output", param_hint="--output"
            )
        if roadmap_file is not None and not roadmap:
            raise typer.BadParameter(
                "--file needs --roadmap", param_hint="--file"
            )
        if session and all_sessions:
            raise typer.BadParameter("use --session or --all, not both")
        if roadmap and (session or all_sessions or cumulative or by != "task"):
            raise typer.BadParameter(
                "--roadmap reports every feature; it takes no --session, "
                "--all, --by or --cumulative"
            )
        records = load_records(paths.cost_ledger)
        if roadmap:
            reports = _roadmap_cost_reports(paths, roadmap_file, records)
        elif all_sessions:
            reports = [
                _session_cost_report(
                    records, "All sessions", by=by, cumulative=cumulative
                )
            ]
        else:
            session_id = _resolve_session(paths, session)
            scoped = [r for r in records if r.get("session_id") == session_id]
            if not scoped and fmt == "table":
                console.print(
                    f"No billed calls for session {session_id} in the ledger "
                    "yet. The ledger starts with calls made after this "
                    "feature was installed; older spend is only in the logs."
                )
                return
            reports = [
                _session_cost_report(
                    scoped,
                    f"Session {session_id}",
                    by=by,
                    cumulative=cumulative,
                )
            ]
        _emit_cost(reports, fmt, output)


def _session_cost_report(
    records: list[dict[str, Any]],
    title: str,
    *,
    by: str,
    cumulative: bool,
) -> Any:
    from faberflow.cost import session_report

    return session_report(records, title, by=by, cumulative=cumulative)


def _roadmap_cost_reports(
    paths: ProjectPaths, file: Path | None, records: list[dict[str, Any]]
) -> list[Any]:
    from faberflow.cost import known_session_ids, roadmap_report
    from faberflow.session import roadmap_progress

    roadmaps = _load_roadmaps(paths, file)
    with _open(paths, with_llm=False) as (rt, graphs, _saver):
        progress = [
            (roadmap, roadmap_progress(rt, graphs, roadmap))
            for _path, roadmap in roadmaps
        ]
    known = known_session_ids(items for _roadmap, items in progress)
    return [
        roadmap_report(
            roadmap.milestone_id,
            f"Milestone {roadmap.milestone_id} · {roadmap.title}",
            items,
            records,
            known,
        )
        for roadmap, items in progress
    ]


def _emit_cost(reports: list[Any], fmt: str, output: Path | None) -> None:
    from faberflow.cost import render_rich, to_csv, to_json

    if fmt == "table":
        for report in reports:
            for item in render_rich(report):
                console.print(item)
        return
    text = to_json(reports) if fmt == "json" else to_csv(reports)
    if output is None:
        typer.echo(text, nl=False)
        return
    output.write_text(text, encoding="utf-8")
    console.print(f"wrote {output}")


@app.command(epilog="Details for one session: faberflow status -s <id>.")
def sessions() -> None:
    """\\[sandbox] List all sessions in state.db."""
    from faberflow.session import list_sessions, require_sandbox_state

    with _cli_errors():
        paths = ProjectPaths.discover()
        require_sandbox_state(paths)
        if not paths.state_db.resolve().exists():
            console.print("No sessions found.")
            return
        with _open(paths, with_llm=False) as (_rt, graphs, saver):
            items = list_sessions(paths, graphs, saver)
        if not items:
            console.print("No sessions found.")
            return
        _print_sessions(items)


@app.command()
def docs(
    session: SessionOpt = None,
    diagrams_only: Annotated[
        bool,
        typer.Option("--diagrams-only", help="Only render Mermaid diagrams."),
    ] = False,
) -> None:
    """\\[sandbox] Render the architecture document and diagrams."""
    from faberflow.docs import render_document

    paths = ProjectPaths.discover()
    target = paths.architecture_doc
    session_id = session or paths.read_current_session()
    if session_id:
        candidate = (
            paths.integration_worktree(session_id) / "docs" / "architecture.md"
        )
        target = candidate if candidate.is_file() else target
    if not target.is_file():
        console.print(f"[red]{target} not found[/]; run `faberflow init`.")
        raise typer.Exit(1)
    console.rule(str(target.relative_to(paths.root)))
    count = render_document(
        console, target.read_text(encoding="utf-8"), diagrams_only=diagrams_only
    )
    if count == 0:
        console.print("[dim]No Mermaid diagrams found.[/]")


def _print_orphans(paths: ProjectPaths, orphans: list[Orphan]) -> None:
    table = Table(title="Orphaned worktrees")
    for column in ("Path", "Reason", "Dirty"):
        table.add_column(column)
    for orphan in orphans:
        table.add_row(
            str(orphan.worktree.path.relative_to(paths.root)),
            orphan.reason,
            "[red]yes[/]" if orphan.dirty else "no",
        )
    console.print(table)


@app.command(epilog="Dirty worktrees are kept unless --discard-dirty is given.")
def gc(
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Skip confirmation.")
    ] = False,
    discard_dirty: Annotated[
        bool,
        typer.Option(
            "--discard-dirty",
            help="Also remove orphans with uncommitted or unknown changes.",
        ),
    ] = False,
) -> None:
    """\\[sandbox] Remove worktrees of finished/missing sessions."""
    import questionary

    from faberflow.session import find_orphans, find_stale, purge_orphans

    with _cli_errors():
        paths = ProjectPaths.discover()
        with _open(paths, with_llm=False, mutating=True) as (
            rt,
            graphs,
            _saver,
        ):
            for stale in find_stale(rt, graphs):
                rel = stale.worktree.path.relative_to(paths.root)
                console.print(
                    f"[yellow]kept[/] {rel}: {stale.reason} "
                    "(session still active)"
                )
            orphans = find_orphans(rt, graphs)
            if not orphans:
                rt.worktrees.prune()
                console.print("No orphaned worktrees.")
                return
            _print_orphans(paths, orphans)
            if (
                not yes
                and not questionary.confirm(
                    f"Remove {len(orphans)} worktree(s)?", default=False
                ).ask()
            ):
                console.print("Aborted.")
                return
            removed = purge_orphans(rt, orphans, discard_dirty=discard_dirty)
            for path in removed:
                console.print(
                    f"[green]removed[/] {path.relative_to(paths.root)}"
                )
            if len(removed) < len(orphans):
                console.print(
                    "Dirty worktrees were kept; inspect them and re-run with "
                    "[bold]--discard-dirty[/] to delete their changes."
                )


@app.command("reset-worktree")
def reset_worktree(
    task_id: Annotated[
        str,
        typer.Argument(
            help="Task id to wipe and restart.", autocompletion=complete_task
        ),
    ],
    session: SessionOpt = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Skip confirmation.")
    ] = False,
) -> None:
    """\\[sandbox] Discard a task's work and builder notes to restart it."""
    import questionary

    from faberflow.session import reset_task_worktree, run_command_for

    with _cli_errors():
        paths = ProjectPaths.discover()
        session_id = _resolve_session(paths, session)
        validate_identifier(task_id, "task id")
        if (
            not yes
            and not questionary.confirm(
                f"Discard all work and builder notes of task {task_id!r} "
                f"in session {session_id!r}? The work is kept on an "
                "archive branch.",
                default=False,
            ).ask()
        ):
            console.print("Aborted.")
            return
        with _open(paths, with_llm=False, mutating=True) as (
            rt,
            graphs,
            saver,
        ):
            archived = reset_task_worktree(
                rt, graphs, saver, session_id, task_id
            )
        _report_archived(archived)
        run_cmd = run_command_for(paths, session_id)
        console.print(
            f"Task {task_id} reset. Run [bold]{run_cmd}[/] to re-dispatch it."
        )


@app.command("sync-base")
def sync_base_cmd(
    task_ids: Annotated[
        list[str] | None,
        typer.Argument(
            help="Blocked tasks to sync (default: every blocked task).",
            autocompletion=complete_task,
        ),
    ] = None,
    session: SessionOpt = None,
) -> None:
    """\\[sandbox] Merge the base branch's fixes into blocked task branches."""
    with _cli_errors():
        paths = ProjectPaths.discover()
        session_id = _resolve_session(paths, session)
        for task_id in task_ids or []:
            validate_identifier(task_id, "task id")
        with _open(paths, with_llm=False, mutating=True) as (
            _rt,
            graphs,
            saver,
        ):
            ok = _sync_and_report(graphs, saver, session_id, task_ids or None)
    if not ok:
        raise typer.Exit(1)


def _report_archived(archived: list[str]) -> None:
    if archived:
        console.print(
            "Previous work kept on "
            f"{escape(', '.join(archived))}; inspect with `git log <branch>` "
            "and cherry-pick what you need."
        )


def _print_reset_table(title: str, rows: list[tuple[str, str]]) -> None:
    table = Table(title=title)
    table.add_column("Kind")
    table.add_column("Items")
    for kind, items in rows:
        table.add_row(kind, items)
    console.print(table)


def _reset_single_session(
    paths: ProjectPaths,
    config: FaberflowConfig,
    session: str,
    *,
    yes: bool,
) -> None:
    import questionary

    from faberflow.persistence import open_checkpointer, project_lock
    from faberflow.session import reset_session, session_reset_plan

    session_id = validate_identifier(session, "session id")
    with ExitStack() as stack:
        saver: SqliteSaver | None = None
        if paths.state_db.resolve().exists():
            saver = stack.enter_context(open_checkpointer(paths.state_db))
        stack.enter_context(project_lock(paths.state_db))
        splan = session_reset_plan(
            paths,
            saver,
            session_id,
            config.git.branch_prefix,
            config.git.base_branch,
        )
        if splan.empty:
            console.print(f"Nothing to reset for session {session_id!r}.")
            return
        _print_reset_table(
            f"Session {session_id!r} state to erase",
            [
                ("worktrees", str(len(splan.worktrees))),
                ("branches", "\n".join(splan.branches) or "0"),
                ("threads", str(len(splan.threads))),
                ("operations", str(len(splan.operations))),
                ("logs", "yes" if splan.logs else "no"),
                ("session pointer", "yes" if splan.session_pointer else "no"),
            ],
        )
        if (
            not yes
            and not questionary.confirm(
                f"Erase all state for session {session_id!r}? "
                "Uncommitted worktree changes are kept on an archive branch.",
                default=False,
            ).ask()
        ):
            console.print("Aborted.")
            return
        archived = reset_session(paths, saver, splan)
        _report_archived(archived)
    console.print(f"Session {session_id} erased.")


def _reset_all_sessions(
    paths: ProjectPaths, config: FaberflowConfig, *, yes: bool
) -> None:
    import questionary

    from faberflow.persistence import project_lock
    from faberflow.session import (
        reset_plan,
        reset_project,
        run_command_for,
    )

    with project_lock(paths.state_db):
        plan = reset_plan(
            paths, config.git.branch_prefix, config.git.base_branch
        )
        if plan.empty:
            console.print("Nothing to reset.")
            return
        _print_reset_table(
            "Faberflow state to erase",
            [
                ("worktrees", str(len(plan.worktrees))),
                ("branches", "\n".join(plan.branches) or "0"),
                ("state files", str(len(plan.state_files))),
                ("logs", "yes" if plan.logs else "no"),
                ("session pointer", "yes" if plan.session_pointer else "no"),
            ],
        )
        if (
            not yes
            and not questionary.confirm(
                "Erase all Faberflow state in this project? "
                "Uncommitted worktree changes are kept on archive branches.",
                default=False,
            ).ask()
        ):
            console.print("Aborted.")
            return
        archived = reset_project(paths, plan)
        _report_archived(archived)
    run_cmd = run_command_for(paths)
    console.print(f"Faberflow state erased. The next `{run_cmd}` starts fresh.")


@app.command(
    epilog=(
        "Keeps config, roadmap and the base branch. "
        'Next: faberflow run -s <id> -o "<objective>".'
    )
)
def reset(
    session: Annotated[
        str | None,
        typer.Option(
            "--session",
            "-s",
            help="Erase only this session instead of all sessions.",
            autocompletion=complete_session,
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Skip confirmation.")
    ] = False,
) -> None:
    """\\[sandbox] Erase all sessions (or one with --session)."""
    from faberflow.config import load_config
    from faberflow.session import require_sandbox_state

    with _cli_errors():
        paths = ProjectPaths.discover()
        config = load_config(paths)
        require_sandbox_state(paths)
        if session is not None:
            _reset_single_session(paths, config, session, yes=yes)
        else:
            _reset_all_sessions(paths, config, yes=yes)


@app.command()
def version() -> None:
    """\\[any] Print the Faberflow version."""
    console.print(format_version())


def _find_command(root: Any, words: list[str]) -> Any | None:
    command = root
    for word in words:
        children = getattr(command, "commands", None)
        if not children or word not in children:
            return None
        command = children[word]
    return command


@app.command("help")
def help_command(
    ctx: typer.Context,
    topic: Annotated[
        list[str] | None,
        typer.Argument(
            help="A help topic or a command name, e.g. 'workflow' or "
            "'roadmap run'.",
            show_default=False,
            autocompletion=complete_help_topic,
        ),
    ] = None,
) -> None:
    """\\[any] Show the user guide, a help topic or a command's usage."""
    from faberflow.docs import render_document

    words = topic or []
    if not words:
        render_document(console, topic_text(OVERVIEW))
        return
    if len(words) == 1 and words[0] in TOPICS:
        render_document(console, topic_text(words[0]))
        return
    root = ctx.find_root().command
    if _find_command(root, words) is not None:
        root.main(
            args=[*words, "--help"],
            prog_name=ctx.find_root().info_name,
            standalone_mode=False,
        )
        return
    console.print(f"[red]No help topic or command {' '.join(words)!r}.[/]")
    console.print(f"Topics: {', '.join(TOPICS)}. Commands: faberflow --help.")
    raise typer.Exit(2)


# ------------------------------------------------------------- completion

completion_app = typer.Typer(
    no_args_is_help=True,
    help="Install or print the shell tab-completion script.",
)
app.add_typer(completion_app, name="completion")

ShellArg = Annotated[
    Shell | None,
    typer.Argument(
        help="Shell to target (default: the current shell).",
        show_default=False,
    ),
]


def _resolve_shell(shell: Shell | None) -> str:
    if shell is not None:
        return shell.value
    import shellingham

    try:
        return shellingham.detect_shell()[0]
    except shellingham.ShellDetectionFailure:
        err_console.print(
            "[red]Cannot detect the current shell; pass one, e.g. "
            "`faberflow completion install bash`.[/]"
        )
        raise typer.Exit(2) from None


@completion_app.command("install")
def completion_install(shell: ShellArg = None) -> None:
    """\\[any] Install tab completion for the current shell."""
    from typer._completion_shared import install

    name = _resolve_shell(shell)
    installed, path = install(shell=name)  # nosec B604
    console.print(f"[green]{installed} completion installed in {path}[/]")
    console.print("Completion will take effect once you restart the terminal.")


@completion_app.command("show")
def completion_show(ctx: typer.Context, shell: ShellArg = None) -> None:
    """\\[any] Print the completion script instead of installing it."""
    from typer._completion_shared import get_completion_script

    prog_name = ctx.find_root().info_name or "faberflow"
    script = get_completion_script(
        prog_name=prog_name,
        complete_var=f"_{prog_name.replace('-', '_').upper()}_COMPLETE",
        shell=_resolve_shell(shell),  # nosec B604
    )
    typer.echo(script)


# ---------------------------------------------------------------- roadmap

roadmap_app = typer.Typer(
    no_args_is_help=True,
    help="Run a milestone: an ordered list of features, one session each.",
)
app.add_typer(roadmap_app, name="roadmap")

RoadmapFile = Annotated[
    Path | None,
    typer.Argument(
        help=(
            "Roadmap YAML (default: .faberflow/roadmap.yaml). "
            "`status` reports on every .faberflow/roadmap*.yaml unless given."
        )
    ),
]
_FEATURE_STYLE = {
    "not started": "cyan",
    "waiting": "dim",
    "in progress": "yellow",
    "awaiting merge": "magenta",
    "merged": "green",
    "aborted": "red",
}


def _load_roadmap(paths: ProjectPaths, file: Path | None) -> Roadmap:
    from faberflow.roadmap import load_roadmap

    return load_roadmap(file or paths.roadmap_file)


def _load_roadmaps(
    paths: ProjectPaths, file: Path | None
) -> list[tuple[Path, Roadmap]]:
    """The roadmaps to report on: the explicit file, or every discovered one.

    A broken file is reported and skipped so one typo cannot hide the rest of
    the project's milestones; when nothing loads its error is raised.
    """
    from faberflow.roadmap import RoadmapError, load_roadmap

    if file is not None:
        return [(file, load_roadmap(file))]
    loaded: list[tuple[Path, Roadmap]] = []
    owner_of: dict[str, Path] = {}
    error: RoadmapError | None = None
    for path in paths.roadmap_files:
        try:
            roadmap = load_roadmap(path)
        except RoadmapError as exc:
            error = RoadmapError(f"{path}: {exc}")
            console.print(
                f"[yellow]warning:[/] skipped {error}", soft_wrap=True
            )
            continue
        owner = owner_of.get(roadmap.milestone_id)
        if owner is not None:
            # Session ids are `<milestone_id>-<feature_id>`, so two files with
            # the same id would silently share state; keep the first.
            console.print(
                f"[yellow]warning:[/] skipped {path}: milestone_id "
                f"{roadmap.milestone_id!r} is already defined in {owner}",
                soft_wrap=True,
            )
            continue
        owner_of[roadmap.milestone_id] = path
        loaded.append((path, roadmap))
    if not loaded:
        raise error or RoadmapError(
            f"no roadmap found in {paths.dir} (expected roadmap*.yaml)"
        )
    return loaded


def _relative(path: Path, paths: ProjectPaths) -> str:
    try:
        return path.relative_to(paths.root).as_posix()
    except ValueError:
        return str(path)


def _run_command(paths: ProjectPaths, path: Path) -> str:
    """`roadmap run` for this file; the default roadmap needs no argument."""
    if path == paths.roadmap_file:
        return "faberflow roadmap run"
    return f"faberflow roadmap run {_relative(path, paths)}"


def _print_roadmap_summary(
    entries: list[tuple[Path, Roadmap, list[FeatureProgress]]],
    *,
    paths: ProjectPaths,
    show_usage: bool,
) -> None:
    from faberflow.audit import UsageTotals, session_usage
    from faberflow.roadmap import feature_counts, milestone_now, next_feature

    table = Table(title="Roadmaps")
    columns = [
        "Milestone",
        "Title",
        "File",
        "Features",
        *(("Usage",) if show_usage else ()),
        "Now",
        "Next",
    ]
    # Identifiers and statuses are short and must never be truncated, so the
    # prose columns (title, next feature) absorb a narrow terminal instead.
    no_wrap = {"Milestone", "File", "Features", "Now"}
    for column in columns:
        table.add_column(column, no_wrap=column in no_wrap)
    for path, roadmap, progress in entries:
        merged, total = feature_counts(progress)
        now = milestone_now(progress)
        upcoming = next_feature(progress)
        usage_col: tuple[str, ...] = ()
        if show_usage:
            totals = UsageTotals()
            for item in progress:
                totals = totals + session_usage(
                    paths.session_logs(item.session_id)
                )
            usage_col = (totals.format_compact() or "-",)
        table.add_row(
            roadmap.milestone_id,
            roadmap.title,
            # Every roadmap lives in `.faberflow/`; the name is unambiguous and
            # the run hint below carries the path to pass to `roadmap run`.
            path.name,
            f"{merged}/{total}",
            *usage_col,
            f"[{_FEATURE_STYLE[now]}]{now}[/]",
            upcoming.feature.feature_id if upcoming is not None else "-",
        )
    console.print(table)


def _print_summary_actions(
    entries: list[tuple[Path, Roadmap, list[FeatureProgress]]],
    base_branch: str,
    paths: ProjectPaths,
) -> None:
    from faberflow.roadmap import next_feature, pending_actions

    for path, roadmap, progress in entries:
        for action in pending_actions(progress, base_branch):
            console.print(f"{roadmap.milestone_id}: {action}")
        upcoming = next_feature(progress)
        if upcoming is not None:
            console.print(
                f"Next: [bold]{_run_command(paths, path)}[/] "
                f"({upcoming.feature.feature_id})"
            )


def _print_progress(
    roadmap: Roadmap,
    progress: list[FeatureProgress],
    *,
    paths: ProjectPaths | None = None,
    show_usage: bool = False,
) -> None:
    from faberflow.audit import session_usage

    with_usage = show_usage and paths is not None
    table = Table(title=f"Milestone {roadmap.milestone_id} · {roadmap.title}")
    columns = [
        "Feature",
        "Session",
        "Status",
        "Depends on",
        *(("Usage",) if with_usage else ()),
        "Detail",
    ]
    for column in columns:
        table.add_column(column)
    for item in progress:
        style = _FEATURE_STYLE[item.status]
        usage_col: tuple[str, ...] = ()
        if with_usage and paths is not None:
            usage_str = session_usage(
                paths.session_logs(item.session_id)
            ).format_compact()
            usage_col = (usage_str or "-",)
        table.add_row(
            item.feature.feature_id,
            item.session_id,
            f"[{style}]{item.status}[/]",
            ", ".join(item.feature.depends_on) or "-",
            *usage_col,
            item.detail[:100],
        )
    console.print(table)


def _print_next(progress: list[FeatureProgress], base_branch: str) -> None:
    from faberflow.roadmap import idle_reason, next_feature, pending_actions

    actions = pending_actions(progress, base_branch)
    for action in actions:
        console.print(action)
    upcoming = next_feature(progress)
    if upcoming is not None:
        console.print(
            "Next: [bold]faberflow roadmap run[/] "
            f"({upcoming.feature.feature_id})"
        )
    elif not actions:
        console.print(idle_reason(progress, base_branch))


@roadmap_app.command("init")
def roadmap_init(
    file: RoadmapFile = None,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing file.")
    ] = False,
) -> None:
    """\\[any] Write a lorem ipsum roadmap template to edit."""
    from faberflow.roadmap import ROADMAP_TEMPLATE, RoadmapError

    with _cli_errors():
        paths = ProjectPaths.discover()
        target = file or paths.roadmap_file
        if target.exists() and not force:
            raise RoadmapError(f"{target} exists (use --force to overwrite)")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(ROADMAP_TEMPLATE, encoding="utf-8")
        console.print(
            f"[green]created[/] {target}. Edit it, then run "
            "[bold]faberflow roadmap check[/]."
        )
        discovered = {p.resolve() for p in paths.roadmap_files}
        if target.resolve() not in discovered:
            console.print(
                "[yellow]note:[/] only "
                f"{_relative(paths.dir / 'roadmap*.yaml', paths)} files are "
                "discovered by [bold]roadmap status[/] and the default "
                "[bold]roadmap run[/]; name it roadmap*.yaml in "
                f"{_relative(paths.dir, paths)} or pass its path to each "
                "command.",
                soft_wrap=True,
            )


@roadmap_app.command("schema")
def roadmap_schema_command(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write to a file, not stdout."),
    ] = None,
) -> None:
    """\\[any] Print the roadmap JSON Schema, for an LLM to write against."""
    from faberflow.roadmap import roadmap_schema

    text = json.dumps(roadmap_schema(), indent=2)
    if output is None:
        typer.echo(text)
        return
    output.write_text(text + "\n", encoding="utf-8")
    console.print(f"wrote {output}")


@roadmap_app.command("check")
def roadmap_check(file: RoadmapFile = None) -> None:
    """\\[any] Validate a roadmap file; no state or LLM needed."""
    with _cli_errors():
        roadmap = _load_roadmap(ProjectPaths.discover(), file)
        console.print(
            f"[green]ok[/] {roadmap.milestone_id}: "
            f"{len(roadmap.features)} features"
        )
        for feature in roadmap.features:
            deps = ", ".join(feature.depends_on) or "-"
            console.print(f"  {feature.feature_id}  (after: {deps})")


@roadmap_app.command("status")
def roadmap_status(
    file: RoadmapFile = None,
    details: Annotated[
        bool,
        typer.Option(
            "--details",
            help="Also list every feature of every milestone.",
        ),
    ] = False,
) -> None:
    """\\[sandbox] Show every milestone's status and what to do next."""
    from faberflow.session import roadmap_progress

    with _cli_errors():
        paths = ProjectPaths.discover()
        roadmaps = _load_roadmaps(paths, file)
        with _open(paths, with_llm=False) as (rt, graphs, _saver):
            entries = [
                (path, roadmap, roadmap_progress(rt, graphs, roadmap))
                for path, roadmap in roadmaps
            ]
            base = rt.config.git.base_branch
            show_usage = rt.config.llm.show_usage
        if file is not None:
            # An explicit roadmap keeps the per-feature view operators know.
            _path, roadmap, progress = entries[0]
            _print_progress(
                roadmap, progress, paths=paths, show_usage=show_usage
            )
            _print_next(progress, base)
            return
        _print_roadmap_summary(entries, paths=paths, show_usage=show_usage)
        if details:
            for _path, roadmap, progress in entries:
                _print_progress(
                    roadmap, progress, paths=paths, show_usage=show_usage
                )
        _print_summary_actions(entries, base, paths)


def _start_roadmap_feature(
    rt: Runtime, graphs: Graphs, roadmap: Roadmap, target: FeatureProgress
) -> None:
    from faberflow.progress import LiveActivity, format_task
    from faberflow.roadmap import feature_objective
    from faberflow.session import start_master

    feature = target.feature
    rt.audit(target.session_id).master(
        "roadmap_feature_start",
        milestone=roadmap.milestone_id,
        feature=feature.feature_id,
        depends_on=feature.depends_on,
    )
    with LiveActivity(
        console,
        graphs.runtime,
        f"Planning {format_task(feature.feature_id)} "
        "(context → analyst → architect)...",
    ):
        start_master(
            graphs,
            target.session_id,
            feature_objective(roadmap, feature),
        )


@roadmap_app.command("run")
def roadmap_run(
    file: RoadmapFile = None,
    resume: ResumeOpt = False,
) -> None:
    """\\[sandbox] Continue the milestone: one feature per invocation."""
    from faberflow.roadmap import FeatureStatus, next_feature
    from faberflow.session import roadmap_progress

    with _cli_errors():
        paths = ProjectPaths.discover()
        roadmap = _load_roadmap(paths, file)
        with _open(paths, with_llm=True, mutating=True) as (rt, graphs, saver):
            base = rt.config.git.base_branch
            progress = roadmap_progress(rt, graphs, roadmap)
            target = next_feature(progress)
            if target is None or (
                resume and target.status is not FeatureStatus.IN_PROGRESS
            ):
                if resume:
                    console.print("No feature is in progress.")
                _print_next(progress, base)
                return
            session_id = target.session_id
            paths.write_current_session(session_id)
            if resume:
                _resume_blocked(graphs, saver, session_id)
            elif target.status is FeatureStatus.NOT_STARTED:
                _start_roadmap_feature(rt, graphs, roadmap, target)
            _drive(graphs, session_id, run_cmd="faberflow roadmap run")
            progress = roadmap_progress(rt, graphs, roadmap)
            current = next(p for p in progress if p.session_id == session_id)
            if current.status is not FeatureStatus.IN_PROGRESS:
                _print_next(progress, base)
