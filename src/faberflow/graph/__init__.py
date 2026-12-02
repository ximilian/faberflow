from __future__ import annotations

from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from faberflow.graph.master_graph import (
    GATE_BLOCKED_TASKS,
    GATE_DECISION_FIELD,
    GATE_INTEGRATION,
    GATE_MERGE_CONFLICT,
    GATE_TASK_APPROVAL,
    GATE_VERIFICATION,
    MASTER_GATES,
    build_master_graph,
)
from faberflow.graph.runtime import Runtime, master_config, thread_config
from faberflow.graph.task_graph import HUMAN_BLOCKER_GATE, build_task_graph


@dataclass(frozen=True)
class Graphs:
    runtime: Runtime
    master: CompiledStateGraph
    task: CompiledStateGraph


def build_graphs(
    rt: Runtime, checkpointer: BaseCheckpointSaver | None
) -> Graphs:
    task = build_task_graph(rt, checkpointer)
    return Graphs(
        runtime=rt,
        master=build_master_graph(rt, task, checkpointer),
        task=task,
    )


__all__ = [
    "GATE_BLOCKED_TASKS",
    "GATE_DECISION_FIELD",
    "GATE_INTEGRATION",
    "GATE_MERGE_CONFLICT",
    "GATE_TASK_APPROVAL",
    "GATE_VERIFICATION",
    "HUMAN_BLOCKER_GATE",
    "MASTER_GATES",
    "Graphs",
    "Runtime",
    "build_graphs",
    "master_config",
    "thread_config",
]
