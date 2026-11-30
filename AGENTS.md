# AGENTS.md

Faberflow: deterministic, config-driven SDLC pipeline (LangGraph + SQLite checkpoints) that runs a
TDD loop per task in isolated git worktrees and reconciles them via AST-aware structural merge.
See [README.md](README.md) for workflow, architecture and design decisions.

## Stack

- Python ≥ 3.14, managed with `uv` (`uv_build` backend). CLI entry point: `faberflow.cli:app` (Typer).
- LangGraph + `langgraph-checkpoint-sqlite`, langchain-core/openai, Pydantic v2, LibCST, Rich, questionary.
- LLM providers (OpenAI, OpenRouter, Copilot) live one class each in `src/faberflow/providers/`; the
  Copilot SDK is an optional extra (`copilot`) and is imported lazily.
- Go driver uses a bundled `go/ast` helper in `src/faberflow/drivers/goast/`.
- Kotlin driver uses a bundled Java helper (`src/faberflow/drivers/ktast/KtAst.java`) on the Kotlin
  compiler's PSI parser; `kotlin_helper.py` fetches the pinned jars and builds it on first use.

## Commands

```bash
make install       # uv sync
make test          # full suite
make test-fast     # skip tests marked `go`/`kotlin` (no Go toolchain or JDK needed)
make cov           # tests with branch coverage
make lint          # ruff check src tests
make typecheck     # pyright (standard) on src
make format        # ruff format src tests
make check         # lint + typecheck + format-check + test (run before committing)
```

## Layout

Module map is in the README ("Key modules"). Agent prompts live in `src/faberflow/templates/prompts/`;
the user guide behind `faberflow help` lives in `src/faberflow/templates/help/` (update it with any CLI
change; `commands.md` must list every command and option).
Shared test fixtures (`git_repo`, `project`, fake agent suite) are in `tests/conftest.py`.

## Architecture & Boundaries

- Durable state-machine orchestration lives in `graph/`; validated state contracts live in `state.py`.
- Keep language-specific parsing, formatting and test profiles behind `drivers/` interfaces;
  provider-specific SDK behavior belongs behind `providers/` engine contracts.
- `agents/` owns role prompts and execution; `policy.py` and `tools.py` enforce permissions,
  not prompts. One builder per task writes its declared test files and owned modules and nothing
  else; it cannot finish a task: `verify_task` (scope, interface, case coverage, tests, no model)
  and an independent `task_review` do. Preserve the writer/documentation write scope.
- Use `execution.py` for bounded subprocesses: allow-listed environments, timeouts, output caps
  and process-group cleanup. Keep SQLite state sandbox-local and preserve its shared-mount guard.

## Conventions

- Ruff: line length 80, rules `E,F,I,B,UP,SIM,RUF`. Keep imports sorted.
- Use `from __future__ import annotations` and full type hints; package ships `py.typed`.
- Use snake_case modules/functions, PascalCase classes and UPPER_SNAKE_CASE constants.
- Comment architectural decisions and non-trivial logic inline—explain *why*, not *what*.
- Tests use `tests/test_<area>.py`; reuse deterministic fake agents and temporary git repositories,
  not live providers or credentials. Add regression coverage for changed behavior, especially
  replay, interruption, permission checks and failure recovery.
- Tests needing Go must be marked `@pytest.mark.go`, tests needing the Kotlin helper `@pytest.mark.kotlin`
  (`--strict-markers` is on).
- `tests/conftest.py` autouse-sets `FABERFLOW_ALLOW_SHARED_STATE=1`; clear it explicitly when testing the mount guard.
- Subprocess calls use argv lists, never `shell=True`.
- Conventional Commits with optional scope: `feat(cli): ...`, `test(graph): ...`, `docs: ...`.

## Invariants (don't break)

- Every graph routing decision is read from a `route` state field, so `graph.update_state` at human gates never re-routes.
- Each task's TDD subgraph runs on its own thread `"{session_id}:task:{task_id}"`, isolated from the parent checkpoint namespace.
- Max fan-out is hard-capped at 3; scheduling must respect `mutates_modules` lock overlap.
- Agent tools must reject path traversal, symlink escapes, unauthorized hard-link aliases and
  access to `.git`, `.faberflow` and credential files.
- Agent writes require a trusted `AccessPolicy` built from the approved plan; never let model
  output choose permissions.
- Never write to the base branch: stubs go on the session setup branch after approval.
- Agent runs and phase commits go through `operations.py` / operation trailers so a replayed node
  reuses completed operations. Interrupted mutating agents require explicit retry authorization;
  provider-side effects are not exactly-once. A provider rejection before any tool ran is journaled
  `failed` and offers retry only, with no authorization needed.
- Infrastructure failures pause the exact verification step without consuming coding retries.
  `NO_TESTS` never counts as success.
- Escalate ambiguous structural merges to a human gate rather than guessing.
- A task is complete only after `verify_task` passed and `review_task` approved, or a human accepted
  the work at the review-exhausted gate. A builder `report_roadblock` pauses the task without
  spending a retry; the stub control (final tests against the original stubs) is evidence for the
  reviewer, never a gate.
- The builder's scratchpad and roadblock report live outside the worktree at paths the graph
  chooses and hands to the tools; the model supplies content only, and scratchpad sections stay
  size-bounded.
- Setup aborts the session before dispatch when the existing suite cannot run at all (collection
  error naming no test); task threads written by the retired red/green pipeline are refused, not
  migrated.
- Write documentation before final verification; integration approval is bound to that verified
  commit, and subsequent changes require re-verification.
- LLM credentials come only from each provider's fixed environment variables, never from the config,
  and no provider credential may reach tests or formatters (`CREDENTIAL_ENV` guards `pass_env`).
- Faberflow tools are the only tools an agent can use on any provider; a provider engine must never
  let the model or the SDK widen permissions.
