# AGENTS.md

Faberflow: deterministic, config-driven SDLC pipeline (LangGraph + SQLite checkpoints) that runs a
TDD loop per task in isolated git worktrees and reconciles them via AST-aware structural merge.
Workflow, architecture and design decisions: [README.md](README.md) ("Key modules" is the module map).

## Working Agreement

- Edit and test freely. **Never commit, amend or push**; leave that to the user.
- Ask before touching any item under "Invariants", adding a dependency, or adding a new module.
- Keep diffs focused. Small cleanups in files you are already editing are fine; no speculative
  abstractions or unrelated refactors. Mention unrelated problems instead of fixing them.
- Done means: behavior change has a regression test, docs are updated (see checklists), and
  `make check` passes. Report what you ran.

## Stack & Commands

Python ≥ 3.14, `uv` (`uv_build`), Typer CLI (`faberflow.cli:app`), LangGraph, Pydantic v2, LibCST.
Providers (OpenAI, OpenRouter, Copilot) are one class each in `providers/`; the Copilot SDK is an
optional extra imported lazily. Go and Kotlin drivers use bundled helpers (`drivers/goast/`,
`drivers/ktast/`; `kotlin_helper.py` fetches pinned jars on first use).

```bash
make install     # uv sync
make test-fast   # skips `go`/`kotlin` tests (no Go/JDK needed)
make test        # full suite
make check       # lint + typecheck + format-check + test; run before reporting done
make format      # ruff format src tests
```

Use `uv run`, never bare `pip`/`python`.

## Boundaries

- `graph/` = durable orchestration; `state.py` = validated state contracts.
- Language-specific parsing/formatting/test profiles stay behind `drivers/`; provider SDK behavior
  stays behind `providers/` engine contracts.
- `agents/` owns role prompts and execution; `policy.py` and `tools.py` enforce permissions, not prompts.
- Subprocesses go through `execution.py` (allow-listed env, timeouts, output caps, process-group
  cleanup). Argv lists only, never `shell=True`.
- SQLite state stays sandbox-local; preserve the shared-mount guard.

## Conventions

- Ruff: line length 80, rules `E,F,I,B,UP,SIM,RUF`. `from __future__ import annotations`, full type hints.
- snake_case modules/functions, PascalCase classes, UPPER_SNAKE_CASE constants.
- Comments: only *why* for non-obvious logic or architectural decisions; never narrate the code.
- Conventional Commits with optional scope (for messages you draft): `feat(cli): ...`.
- Tests: `tests/test_<area>.py`; use the fixtures in `tests/conftest.py` (`git_repo`, `project`, fake
  agents). Never live providers or credentials. Mark Go tests `@pytest.mark.go`, Kotlin
  `@pytest.mark.kotlin` (`--strict-markers`). `FABERFLOW_ALLOW_SHARED_STATE=1` is autoset; clear it
  explicitly when testing the mount guard.
- Cover changed behavior, especially replay, interruption, permission checks, failure recovery.

## Checklists

**CLI command/option:** implement in `cli.py` → test → update `templates/help/` (`commands.md` must
list every command and option) → README if user-visible.

**Graph node/route:** route via a `route` state field → keep state contract in `state.py` → mutating
agent runs/commits through `operations.py` → test replay and interruption → respect fan-out and
lock rules.

**Prompt change (`templates/prompts/`):** prompts guide, they don't grant; confirm `policy.py`/
`tools.py` still enforce the behavior → update fake-agent tests if the contract changed.

## Invariants (ask before touching)

Security
- Agent tools reject path traversal, symlink escapes, unauthorized hard-link aliases, and access to
  `.git`, `.faberflow` and credential files.
- Agent writes need a trusted `AccessPolicy` built from the approved plan; model output never
  chooses permissions. Faberflow tools are the only tools on any provider; no engine or SDK may widen them.
- Credentials come only from each provider's fixed env vars, never config; none reach tests or
  formatters (`CREDENTIAL_ENV` guards `pass_env`).
- Never write to the base branch; stubs go on the session setup branch after approval.
- Base-branch fixes reach task branches only through `session.sync_base`: blocked-gate tasks only,
  merged into both the task's `start_commit` (deterministic detached merge) and its branch, never
  auto-approved. No other path may move `start_commit` after dependency setup.

Graph & durability
- Every routing decision reads a `route` state field, so `graph.update_state` at human gates never re-routes.
- Each task's TDD subgraph runs on thread `"{session_id}:task:{task_id}"`.
- Max fan-out is hard-capped at 3; scheduling respects `mutates_modules` lock overlap.
- Agent runs and phase commits go through `operations.py` / operation trailers so replay reuses
  completed operations. Interrupted mutating agents need explicit retry authorization; a provider
  rejection before any tool ran is journaled `failed` and offers retry only.
- Infrastructure failures pause the exact verification step without consuming coding retries.
  `NO_TESTS` never counts as success. Setup aborts only on positive evidence the suite could not start.
- Escalate ambiguous structural merges to a human gate; never guess.

Task completion
- A task completes only after `verify_task` passed and `review_task` approved, or a human accepted at
  the review-exhausted gate. The builder cannot finish a task; it writes only its declared tests and owned modules.
- Builder `report_roadblock` pauses the task without spending a retry. Stub control is reviewer
  evidence, never a gate.
- Scratchpad and roadblock paths live outside the worktree, chosen by the graph; the model supplies
  content only; scratchpad sections stay size-bounded.
- Write docs before final verification; integration approval is bound to that verified commit.
