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

## Commands

```bash
make install       # uv sync
make test          # full suite
make test-fast     # skip tests marked `go` (no Go toolchain needed)
make lint          # ruff check src tests
make typecheck     # pyright (standard) on src
make format        # ruff format src tests
make check         # lint + typecheck + format-check + test (run before committing)
```

## Layout

Module map is in the README ("Key modules"). Agent prompts live in `src/faberflow/templates/prompts/`;
shared test fixtures (`git_repo`, `project`, fake agent suite) are in `tests/conftest.py`.

## Conventions

- Ruff: line length 80, rules `E,F,I,B,UP,SIM,RUF`. Keep imports sorted.
- Use `from __future__ import annotations` and full type hints; package ships `py.typed`.
- Tests needing Go must be marked `@pytest.mark.go` (`--strict-markers` is on).
- `tests/conftest.py` autouse-sets `FABERFLOW_ALLOW_SHARED_STATE=1`; clear it explicitly when testing the mount guard.
- Subprocess calls use argv lists, never `shell=True`.
- Conventional Commits with optional scope: `feat(cli): ...`, `test(graph): ...`, `docs: ...`.

## Invariants (don't break)

- Every graph routing decision is read from a `route` state field, so `graph.update_state` at human gates never re-routes.
- Each task's TDD subgraph runs on its own thread `"{session_id}:task:{task_id}"`, isolated from the parent checkpoint namespace.
- Max fan-out is hard-capped at 3.
- Agent tools must reject path traversal, symlink escapes and `.git` access.
- Agent writes require a trusted `AccessPolicy` built from the approved plan; never let model
  output choose permissions.
- Never write to the base branch: stubs go on the session setup branch after approval.
- Agent runs and phase commits go through `operations.py` / operation trailers so a replayed node
  never repeats an agent or commits twice.
- LLM credentials come only from each provider's fixed environment variables, never from the config,
  and no provider credential may reach tests or formatters (`CREDENTIAL_ENV` guards `pass_env`).
- Faberflow tools are the only tools an agent can use on any provider; a provider engine must never
  let the model or the SDK widen permissions.
