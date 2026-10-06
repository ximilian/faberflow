# Faberflow

Deterministic, local-first, config-driven SDLC pipeline. Faberflow plans a feature with LLM agents,
pre-stubs shared interfaces, runs a strict TDD loop per task in isolated git worktrees (max 3 in
parallel), reconciles the results through an AST-aware structural merge, and keeps docs in sync —
all orchestrated by LangGraph with SQLite checkpoints inside a Canonical Workshop sandbox.

```bash
uv tool install .            # or: uv run faberflow ...
```

## Workflow

| Where   | Command                              | Purpose                                                                 |
| ------- | ------------------------------------ | ----------------------------------------------------------------------- |
| host    | `faberflow init [-l python\|go]`     | Scaffold `.faberflow/config.yaml`, `project_style.md`, prompts, docs, README |
| host    | `faberflow bootstrap`                | Create/launch the Workshop, install `git`/`ripgrep`, link sandbox-local `state.db`, pre-flight orphan check |
| sandbox | `faberflow run -s <id> -o "<goal>"`  | Start/continue a session; prompts at human gates                        |
| sandbox | `faberflow run --resume`             | Pick a blocked task thread and resume / retry / abort it                |
| sandbox | `faberflow status`                   | Active node, pending approvals, per-task status table                   |
| sandbox | `faberflow docs [--diagrams-only]`   | Render `docs/architecture.md` + Mermaid diagrams (uses `mermaid-ascii` if installed) |
| sandbox | `faberflow gc [-y]`                  | Remove worktrees with no active thread, finished threads, or idle > 24h |
| sandbox | `faberflow reset-worktree <task>`    | Wipe a task's worktree, branch and thread; it is re-dispatched fresh    |

## Architecture

```mermaid
flowchart TB
    subgraph Planning
        CR[context_resolver] --> BA[business_analyst] --> SA[software_architect] --> PS[phase_setup] --> G1{{gate_human_task_approval}}
    end
    G1 -- reject --> SA
    G1 -- approve: Send ≤3 --> RT[run_task ×N]
    RT --> TB[task_barrier] -- next wave --> RT
    TB -- blocked --> GB{{gate_blocked_tasks}} -- synced --> RT
    TB -- all done --> PR[prepare_reconciliation] --> FI[task_fan_in] --> SM[structural_merge]
    SM -- conflict, git merge --abort --> GM{{gate_human_merge_conflict}} --> UT
    SM --> UT[run_unit_tests]
    UT -- fail, retries < 3 --> RA[reconciliation_agent] --> UT
    UT -- fail, retries ≥ 3 --> GM
    UT -- queue not empty --> FI
    UT -- queue empty --> GI{{gate_human_integration}} --> TW[technical_writer] --> F[finalize]
```

Each `run_task` invokes the TDD subgraph on its **own thread** `"{session_id}:task:{task_id}"`
(isolated from the parent checkpoint namespace), so an interrupt pauses only that task:

```mermaid
flowchart LR
    R[phase_red] --> VR[verify_red]
    VR -- rejected, retries < max --> R
    VR -- accepted --> G[phase_green] --> VG[verify_green]
    VG -- parse error, count < 3 --> S[syntax_recovery] --> VG
    VG -- tests fail, retries < 5 --> G
    VG -- syntax ≥ 3 / tests ≥ 5 / red ≥ max --> B{{human_blocker_gate}}
    B -- resume --> VG
    B -- retry --> G
    VG -- pass --> RF[phase_refactor] --> FN[finalize]
```

Human gates are `interrupt_before` breakpoints. Decisions are written with `graph.update_state`
to the exact target thread, and every routing decision is stored in a `route` field so updating
state never re-routes a paused graph.

### Key modules

| Module | Responsibility |
| --- | --- |
| `state.py` | Pydantic v2 contracts: `MasterState`, `TDDTaskState`, `TechnicalTask` (`mutates_modules` lock), agent outputs |
| `persistence.py` | `SqliteSaver` with WAL, `synchronous=NORMAL`, 30 s timeout, msgpack allow-list, host-mount guard |
| `sanitize.py` | Tool-output receipts for older turns, message windowing, compacting reducer |
| `tools.py` | Worktree-bounded tools + role access matrix (path traversal / symlink escape / `.git` rejected) |
| `drivers/` | Language strategies: Python (LibCST + ruff), Go (bundled `go/ast` helper + gofmt) |
| `harness.py` | Test execution, failure classification, PhaseRed two-pass protocol |
| `traceback_filter.py` | Language-aware traceback extraction capped at 1,500 tokens |
| `merge.py` | Three-way structural merge on top-level declarations |
| `scheduler.py` | Module-lock overlap validation and wave selection (fan-out ≤ 3) |
| `graph/` | Master graph, TDD subgraph, node audit logging |
| `session.py` | Resume, status, gc and reset operations |
| `workshop.py` | Host bootstrap against the `workshop` CLI |

### Logs

`.faberflow/logs/<session_id>/master.jsonl` records master transitions; each task agent writes
`{agent_name}_{task_id}.jsonl` (node lifecycle and tool calls) so parallel branches never share a file.

## Configuration (`.faberflow/config.yaml`)

```yaml
language:
  name: python                       # or go
  test_command: python -m pytest -q -p no:cacheprovider {targets}
  formatter: null                    # optional argv override (stdin -> stdout)
llm:
  model: gpt-4.1
  base_url: null                     # any OpenAI-compatible endpoint
  api_key_env: OPENAI_API_KEY
limits:
  max_fan_out: 3                     # hard ceiling of 3
  max_red_retries: 3
  max_green_retries: 5
  max_syntax_retries: 3
  max_reconcile_retries: 3
  traceback_token_budget: 1500
  message_window: 12
  stale_worktree_hours: 24
git: {base_branch: main, branch_prefix: faberflow}
sandbox: {name: faberflow, base: ubuntu@24.04, sdks: [uv], apt_packages: [git, ripgrep], mounts: []}
```

`{targets}` expands to the task's test files (Python) or packages (Go) as separate argv entries; no
shell is involved. `.faberflow/project_style.md` is appended to every agent system prompt;
`.faberflow/prompts/*.md` override the packaged prompt templates.

## Design decisions

- **Sandbox-local state.** `bootstrap` creates `~/.local/state/faberflow/<project>` inside the
  workshop and symlinks `.faberflow/state.db` to it, so the database (and its WAL files) never live on
  the host mount. Opening the DB refuses container bind mounts and virtio/9p/NFS shares
  (override: `FABERFLOW_ALLOW_SHARED_STATE=1`).
- **Valid Red state.** Assertion failures are accepted; so are failures that reach the pre-stubbed
  `NotImplementedError` / `panic("not implemented")`, since tests are written against stubs. Syntax,
  import/unresolved-symbol and other runtime errors are rejected. PhaseRed changes to production code
  are reverted.
- **Syntax ceiling.** `syntax_retries` counts consecutive parser failures and resets once the worktree
  parses; the exact parser error is injected into each recovery prompt.
- **Blocker resume** re-runs verification before refactoring, so a manual fix that still fails is not
  promoted. Failed refactors are hard-reset to the green commit.
- **Token budget** uses a deterministic 4 chars/token estimate (no tokenizer download in the sandbox).
- **Base branch safety.** PhaseSetup commits only the stubbed files, requires a clean `main`, and a
  rejected plan is undone with `git revert` (never a hard reset).
- **Structural merge** works on top-level declarations (functions, classes/types, methods, imports,
  assignments). Conflicting edits to the same declaration abort the git merge cleanly and escalate.

## Development

```bash
uv sync
uv run pytest --cov          # Go driver tests are skipped without a Go toolchain
uv run ruff check src tests
```
