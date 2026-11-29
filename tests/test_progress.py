from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from rich.console import Console

from faberflow.agents import AgentRun, LLMAgentSuite
from faberflow.audit import Activity, AuditLog
from faberflow.config import default_config
from faberflow.paths import ProjectPaths
from faberflow.progress import (
    ActivityTracker,
    LiveActivity,
    format_node,
    format_retries,
    format_task,
)
from faberflow.prompts import PromptLibrary
from faberflow.providers import AgentSpec
from faberflow.state import (
    AmendmentVerdict,
    ArchitecturePlan,
    ProjectContext,
    Requirements,
    SyntaxIssue,
    TestPlanSet,
)
from faberflow.tools import ALL_TOOLS, describe_tool_call
from tests.conftest import add_task, plan_for


class _CapturingEngines:
    def __init__(self) -> None:
        self.specs: list[AgentSpec] = []

    def for_agent(self, _agent: Any) -> _CapturingEngines:
        return self

    def run(
        self,
        spec: AgentSpec,
        _instruction: str,
        _config: Any,
        schema: Any = None,
    ) -> AgentRun[Any]:
        self.specs.append(spec)
        if schema is Requirements:
            return AgentRun(output=Requirements(summary="ok"))
        if schema is ArchitecturePlan:
            return AgentRun(
                output=ArchitecturePlan(
                    overview="ok", tasks=[add_task("t-add", "add")]
                )
            )
        if schema is TestPlanSet:
            return AgentRun(
                output=TestPlanSet(plans=[plan_for(add_task("t-add", "add"))])
            )
        if schema is AmendmentVerdict:
            return AgentRun(
                output=AmendmentVerdict(approved=True, summary="ok")
            )
        return AgentRun(summary="ok")


def test_every_agent_and_tool_defines_activity_presentation(
    project: ProjectPaths,
) -> None:
    cfg = default_config("python", "demo")
    engines = _CapturingEngines()
    suite = LLMAgentSuite(
        engines,
        PromptLibrary(project),
        cfg.llm,
        cfg.limits,
    )
    ctx = ProjectContext(language="python")
    req = suite.business_analyst("obj", ctx)
    plan = suite.software_architect("obj", ctx, req, "", {}).output
    assert plan is not None
    task = plan.tasks[0]
    test_plans = suite.test_planner("obj", req, plan, "", {}).output
    assert test_plans is not None
    test_plan = test_plans.plans[0]
    suite.phase_red(task, [], test_plan, "", {})
    suite.phase_green(task, [], test_plan, "", {}, "", {})
    suite.syntax_recovery(
        task, SyntaxIssue(filepath="calc/add.py", message="err"), 1, 3, {}
    )
    suite.phase_refactor(task, {})
    suite.reconciliation([task], "failed", {})
    suite.technical_writer(plan, req, {})
    suite.amendment_review(task, test_plan, "diff", {})

    assert len(engines.specs) == 10
    for spec in engines.specs:
        assert spec.activity.emoji and spec.activity.emoji != "🤖"
        assert spec.activity.description

    for tool_name in ALL_TOOLS:
        desc = describe_tool_call(
            tool_name, {"filepath": "src/a.py", "query": "x"}
        )
        assert desc and not desc.startswith("🛠️ Running ")


def test_describe_tool_call_variants() -> None:
    assert "📖" in describe_tool_call("read_file", {"filepath": "calc/add.py"})
    assert "calc/add.py" in describe_tool_call(
        "read_file", {"filepath": "calc/add.py"}
    )
    assert "🔍" in describe_tool_call("search_codebase", {"query": "def add"})
    assert "'def add'" in describe_tool_call(
        "search_codebase", {"query": "def add"}
    )
    assert "Searching codebase" in describe_tool_call("search_codebase", {})
    assert "🔎" in describe_tool_call(
        "inspect_ast_exports", {"filepath": "calc/add.py"}
    )
    assert "Calc.add in calc/add.py" in describe_tool_call(
        "replace_ast_node",
        {
            "filepath": "calc/add.py",
            "parent_class": "Calc",
            "target_identifier": "add",
        },
    )
    assert "Replacing AST node in calc/add.py" in describe_tool_call(
        "replace_ast_node", {"filepath": "calc/add.py"}
    )
    assert "Replacing AST node" in describe_tool_call("replace_ast_node", {})
    assert "Inserting into Calc in calc/add.py" in describe_tool_call(
        "insert_ast_node",
        {"filepath": "calc/add.py", "target_class": "Calc"},
    )
    assert "Inserting AST node in calc/add.py" in describe_tool_call(
        "insert_ast_node", {"filepath": "calc/add.py"}
    )
    assert "Inserting AST node" in describe_tool_call("insert_ast_node", {})
    assert "Updating __all__ in calc/add.py" in describe_tool_call(
        "upsert_module_statement",
        {"filepath": "calc/add.py", "variable_name": "__all__"},
    )
    assert "Updating statement in calc/add.py" in describe_tool_call(
        "upsert_module_statement", {"filepath": "calc/add.py"}
    )
    assert "Updating module statement" in describe_tool_call(
        "upsert_module_statement", {}
    )
    assert "📥" in describe_tool_call("add_import", {"filepath": "calc/add.py"})
    assert "📝" in describe_tool_call(
        "write_whole_file", {"filepath": "tests/test_add.py"}
    )
    assert "🛠️ Running custom" in describe_tool_call("custom")
    long_path = "a/" * 40 + "file.py"
    assert "…" in describe_tool_call("read_file", {"filepath": long_path})


def test_activity_tracker_consumes_delegated_fields() -> None:
    changes = 0

    def on_change() -> None:
        nonlocal changes
        changes += 1

    tracker = ActivityTracker(
        f"Running after {format_node('gate_human_task_approval')}...",
        on_change=on_change,
    )
    assert tracker.lines() == []

    # Fallback when node_start has no Activity
    tracker.handle_event(None, "node_start", {"node": "custom_node"})
    assert "⚙️" in tracker.lines()[0]
    assert "Running custom_node" in tracker.lines()[0]

    # Agent start overrides emoji, description, and detail via Activity
    tracker.handle_event(
        None,
        "agent_start",
        {
            "agent": "software_architect",
            "activity": Activity(
                "🏛️",
                "Designing architecture & task plan",
                "💭 Thinking…",
            ),
        },
    )
    line = tracker.lines()[0]
    assert "🏛️" in line
    assert "Designing architecture & task plan" in line
    assert "💭 Thinking…" in line

    tracker.handle_event(
        None,
        "tool_start",
        {"activity": Activity(detail="📖 Reading README.md")},
    )
    assert "📖 Reading README.md" in tracker.lines()[0]

    tracker.handle_event(
        None,
        "tool_call",
        {"activity": Activity(detail="💭 Thinking…")},
    )
    assert "💭 Thinking…" in tracker.lines()[0]

    tracker.handle_event(
        None, "llm_turn", {"activity": Activity(detail="📦 Validating output…")}
    )
    assert "📦 Validating output…" in tracker.lines()[0]

    tracker.handle_event(
        None,
        "operation_reused",
        {"activity": Activity(detail="♻️ Reusing completed operation")},
    )
    assert "♻️ Reusing completed operation" in tracker.lines()[0]

    tracker.handle_event(
        None, "test_run", {"activity": Activity(detail="🧪 Tests: passed")}
    )
    assert "🧪 Tests: passed" in tracker.lines()[0]

    # Unrelated node_end does not clear current node
    tracker.handle_event(None, "node_end", {"node": "other"})
    assert len(tracker.lines()) == 1

    tracker.handle_event(None, "node_end", {"node": "custom_node"})
    assert tracker.lines() == []
    assert changes >= 7


def test_activity_tracker_parallel_tasks() -> None:
    tracker = ActivityTracker("Running...")
    tracker.handle_event(
        None,
        "task_dispatch",
        {
            "task_id": "t-mul",
            "activity": Activity("🚀", "Starting task worktree"),
        },
    )
    tracker.handle_event(
        None,
        "task_dispatch",
        {
            "task_id": "t-add",
            "activity": Activity("🚀", "Starting task worktree"),
        },
    )

    lines = tracker.lines()
    assert len(lines) == 2
    assert format_task("t-add") in lines[0]
    assert format_task("t-mul") in lines[1]
    assert "🚀" in lines[0]

    tracker.handle_event(
        "t-add",
        "node_start",
        {
            "node": "phase_red",
            "activity": Activity("🔴", "Writing failing tests"),
        },
    )
    tracker.handle_event(
        "t-add",
        "tool_start",
        {"activity": Activity(detail="📝 Writing tests/test_add.py")},
    )
    tracker.handle_event(
        "t-mul",
        "node_start",
        {
            "node": "verify_green",
            "activity": Activity("🧪", "Verifying green phase tests"),
        },
    )

    lines = tracker.lines()
    assert "🔴" in lines[0] and "phase_red" in lines[0]
    assert "📝 Writing tests/test_add.py" in lines[0]
    assert "🧪" in lines[1] and "verify_green" in lines[1]

    # Finalize node_end clears the task line
    tracker.handle_event(
        "t-add",
        "node_start",
        {"node": "finalize", "activity": Activity("🏁", "Completing task")},
    )
    tracker.handle_event("t-add", "node_end", {"node": "finalize"})
    assert len(tracker.lines()) == 1
    assert "t-mul" in tracker.lines()[0]

    # task_settled clears remaining task
    tracker.handle_event(None, "task_settled", {"task_id": "t-mul"})
    assert tracker.lines() == []


def test_format_retries_hides_unspent_counters() -> None:
    assert format_retries({}) == ""
    assert format_retries({"green": (0, 5), "syntax": (0, 3)}) == ""
    assert format_retries({"green": (2, 5)}) == "↻ g2/5"
    # Fixed order, independent of dict insertion order.
    assert (
        format_retries(
            {"syntax": (1, 3), "green": (2, 5), "red": (1, 3), "plan": (0, 3)}
        )
        == "↻ r1/3 · g2/5 · s1/3"
    )
    assert format_retries({"plan": (2, 3)}) == "↻ plan2/3"
    assert format_retries({"reconcile": (1, 3)}) == "↻ reconcile1/3"


def test_activity_tracker_renders_retries_and_keeps_them_across_events() -> (
    None
):
    tracker = ActivityTracker("Running...")
    tracker.handle_event(
        "t-add",
        "node_start",
        {
            "node": "phase_green",
            "activity": Activity("🟢", "Implementing solution"),
            "retries": {"red": [1, 3], "green": [2, 5], "syntax": [0, 3]},
        },
    )
    line = tracker.lines()[0]
    assert "↻ r1/3 · g2/5" in line
    assert "s0/3" not in line

    # Agent activity must not wipe the counters: they live outside `detail`.
    tracker.handle_event(
        "t-add", "tool_start", {"activity": Activity(detail="📝 Writing a.py")}
    )
    line = tracker.lines()[0]
    assert "📝 Writing a.py" in line
    assert "↻ r1/3 · g2/5" in line

    # A later node_start replaces them wholesale, so a reset counter disappears.
    tracker.handle_event(
        "t-add",
        "node_start",
        {
            "node": "verify_green",
            "activity": Activity("🧪", "Verifying green phase tests"),
            "retries": {"red": [1, 3], "green": [2, 5], "syntax": [0, 3]},
        },
    )
    tracker.handle_event(
        "t-add",
        "node_start",
        {
            "node": "phase_refactor",
            "activity": Activity("✨", "Refactoring implementation"),
            "retries": {"red": [0, 3], "green": [0, 5], "syntax": [0, 3]},
        },
    )
    assert "↻" not in tracker.lines()[0]


def test_activity_tracker_renders_master_plan_attempts() -> None:
    tracker = ActivityTracker("Planning...")
    tracker.handle_event(
        None,
        "node_start",
        {
            "node": "software_architect",
            "activity": Activity("🏛️", "Designing architecture & task plan"),
            "retries": {"plan": [2, 3]},
        },
    )
    assert "↻ plan2/3" in tracker.lines()[0]


def test_live_activity_binds_and_restores_runtime_sink(
    tmp_path: Path,
) -> None:
    seen: list[tuple[str | None, str]] = []

    def prev_sink(tid: str | None, ev: str, _f: dict[str, Any]) -> None:
        seen.append((tid, ev))

    class DummyRuntime:
        on_event: Any = staticmethod(prev_sink)

    rt = DummyRuntime()
    previous = rt.on_event
    sink = io.StringIO()
    con = Console(file=sink, force_terminal=False, width=100)

    with LiveActivity(
        con, rt, f"Running after {format_node('gate_human_task_approval')}..."
    ) as live:
        log = AuditLog(tmp_path, rt.on_event)
        log.master(
            "node_start",
            node="phase_setup",
            activity=Activity("🧱", "Committing interface contract stubs"),
        )
        log.task(
            "t-add",
            "node_start",
            node="phase_green",
            activity=Activity("🟢", "Implementing solution"),
        )
        log.task(
            "t-add",
            "tool_start",
            activity=Activity(detail="🔧 Replacing add in calc/add.py"),
        )
        active = live.tracker.lines()
        assert len(active) == 1
        assert "🟢" in active[0]
        assert "🔧 Replacing add in calc/add.py" in active[0]

    assert rt.on_event is previous
    assert (None, "node_start") in seen
    assert ("t-add", "tool_start") in seen


def test_activity_tracker_formats_and_gates_usage_display(
    tmp_path: Path,
) -> None:
    from faberflow.audit import UsageTotals, session_usage, task_usage

    assert UsageTotals().format_compact() == ""
    assert (
        UsageTotals(
            calls=2, cost_usd=0.25, input_tokens=1_500_000, output_tokens=500
        ).format_compact()
        == "$0.25 · 1.5M in / 500 out"
    )
    assert (
        UsageTotals(
            calls=3,
            cost_usd=0.05,
            premium_requests=1.0,
            input_tokens=500,
            output_tokens=100,
        ).format_compact()
        == "$0.0500 + 1 prem req · 500 in / 100 out"
    )
    assert UsageTotals(calls=1).format_compact() == "1 call"

    tracker = ActivityTracker("Planning...", show_usage=True)
    tracker.handle_event(
        None,
        "node_start",
        {
            "node": "business_analyst",
            "activity": Activity("📋", "Analyzing requirements"),
        },
    )
    tracker.handle_event(
        None,
        "llm_turn",
        {
            "usage": {
                "input_tokens": 2000,
                "output_tokens": 300,
                "cached_tokens": 1000,
                "cost": 0.0045,
            }
        },
    )
    assert "$0.0045 · 2.0k in (1.0k cached) / 300 out" in tracker.lines()[0]
    assert "$0.0045" in tracker._header_text()

    hidden = ActivityTracker("Planning...", show_usage=False)
    hidden.handle_event(
        None,
        "node_start",
        {
            "node": "business_analyst",
            "activity": Activity("📋", "Analyzing requirements"),
        },
    )
    hidden.handle_event(
        None,
        "llm_turn",
        {"usage": {"input_tokens": 2000, "output_tokens": 300, "cost": 0.0045}},
    )
    assert "$0.0045" not in hidden.lines()[0]
    assert hidden._header_text() == "Planning..."

    log = AuditLog(tmp_path / "s1")
    log.master(
        "llm_turn",
        usage={"input_tokens": 1000, "output_tokens": 100, "cost": 0.002},
    )
    log.task(
        "t-add",
        "llm_turn",
        usage={
            "input_tokens": 3000,
            "output_tokens": 400,
            "premium_requests": 1.0,
        },
    )
    assert (
        task_usage(tmp_path / "s1", "t-add").format_compact()
        == "1 prem req · 3.0k in / 400 out"
    )
    assert (
        session_usage(tmp_path / "s1").format_compact()
        == "$0.0020 + 1 prem req · 4.0k in / 500 out"
    )
