# Faberflow

Deterministic, config-driven SDLC pipeline. Faberflow plans a feature with LLM agents,
pre-stubs shared interfaces, runs a strict TDD loop per task in isolated git worktrees (max 3 in
parallel), reconciles the results through an AST-aware structural merge, and keeps docs in sync —
all orchestrated by LangGraph with SQLite checkpoints inside a Canonical Workshop sandbox. It never
writes to your base branch; the result is an integration branch you merge yourself.

```bash
uv tool install .            # or: uv run faberflow ...
```

## Quickstart

```bash
faberflow init                # host: scaffold .faberflow/ (config, style guide, prompts, docs)
faberflow bootstrap           # host: create the Workshop, link sandbox-local state
workshop shell faberflow      # enter the sandbox
export OPENAI_API_KEY=...     # or OPENROUTER_API_KEY / COPILOT_GITHUB_TOKEN
faberflow run -s invoice-export -o "Export an invoice as CSV, one row per line item"
```

| Command | Purpose |
| --- | --- |
| `init`, `bootstrap`, `install`, `uri` | Set up a project and its Workshop sandbox, reinstall Faberflow into it, or print its VS Code Remote-SSH URI / hostname (host) |
| `run`, `run --resume`, `sessions`, `status` | Run, unblock, list and inspect sessions (sandbox) |
| `cost` | Billed LLM cost per task, phase, agent, model or run, per session or `--all`, and per feature of a roadmap (`--roadmap`) with a rough projection; table, JSON or CSV |
| `docs`, `gc`, `reset-worktree`, `reset` | Render docs, clean up, restart one task (`reset-worktree`), or erase one (`reset -s`) / all (`reset`) sessions (sandbox) |
| `roadmap init\|schema\|check\|status\|run` | Plan and run a milestone of features; `status` reports on every `.faberflow/roadmap*.yaml` milestone, `--details` adds their feature tables |
| `help`, `version` | The user guide and the version |

## Help

The user guide ships with the tool and is the reference for every command and option:

```bash
faberflow help                 # overview and topic list
faberflow help workflow        # step-by-step runbook
faberflow help <topic>         # gates, roadmap, commands, environment, config, providers, trust, logs
faberflow help roadmap run     # usage of one command (same as `faberflow roadmap run --help`)
```

The sources are in `src/faberflow/templates/help/`; change them together with the CLI.

Tab completion for commands, session ids and task ids: `faberflow completion install`.

## Architecture

```mermaid
flowchart TB
    subgraph Planning
        CR[context_resolver] --> BA[business_analyst] --> SA[software_architect<br/>read-only, plan validated] --> TP[test_planner<br/>cases per criterion] --> G1{{gate_human_task_approval}}
    end
    SA -- invalid, attempts < 3 --> SA
    SA -- 3 invalid: no plan --> G1
    TP -- invalid, attempts < 3 --> TP
    TP -- 3 invalid: approval refused --> G1
    G1 -- reject / retry --> SA
    G1 -- approve --> PS[phase_setup<br/>stubs + case marker on setup branch]
    PS -- Send ≤3 --> RT[run_task ×N]
    RT --> TB[task_barrier] -- next wave --> RT
    TB -- blocked --> GB{{gate_blocked_tasks}} -- synced --> RT
    TB -- all done --> PR[prepare_reconciliation] --> FI[task_fan_in] --> SM[structural_merge]
    PR -- a task failed --> X[aborted]
    SM -- conflict, git merge --abort --> GM{{gate_human_merge_conflict}} --> UT
    SM --> UT[run_unit_tests]
    UT -- fail, retries < 3 --> RA[reconciliation_agent] --> UT
    UT -- fail, retries ≥ 3 --> GM
    UT -- infra error / tests changed the tree --> GM
    RA & TW -- interrupted --> GM
    GM -- resume: re-run the paused step --> FV
    GM -- retry interrupted agent --> RA & TW
    UT -- queue not empty --> FI
    UT -- queue empty --> TW[technical_writer] --> FV[final_verification] --> GI{{gate_human_integration}}
    FV -- fail / infra error / tests changed the tree --> GM
    GI -- approve verified commit --> F[finalize]
    GI -- tree changed --> FV
```

Each `run_task` invokes the TDD subgraph on its **own thread** `"{session_id}:task:{task_id}"`
(isolated from the parent checkpoint namespace), so an interrupt pauses only that task:

```mermaid
flowchart LR
  D[prepare_dependencies] --> T[tdd_build<br/>one builder: tests, code, refactor] --> V[verify_task<br/>scope, interface, cases, tests, stub control]
  D -- dependency merge conflict --> B{{human_blocker_gate}}
  V -- a check fails, retries < max --> T
  V -- all checks pass --> RV[review_task<br/>independent reviewer] --> FN[finalize]
  RV -- rejected, retries < max --> T
  RV -- no verdict / allowance spent --> B
  T -- roadblock reported --> B
  V -- retries ≥ max / files outside the task changed --> B
  V -- infra error / tests changed the tree --> B
  T & RV -- agent interrupted --> B
  B -- resume: re-run the paused step --> V
  B -- retry: build again with guidance --> T
  B -- resume after a roadblock --> T
  B -- resume after an inconclusive review --> FN
```

Human gates are `interrupt_before` breakpoints. Decisions are written with `graph.update_state`
to the exact target thread, and every routing decision is stored in a `route` field so updating
state never re-routes a paused graph. A pause records its cause and the exact node to return to
(`recovery`), so resuming re-runs that step only:

| Pause | Resume | Retry |
| --- | --- | --- |
| Test command could not start (missing binary, cwd, permissions, resources) | re-runs the same verification; retry budgets untouched | refused: an agent cannot fix the environment |
| The test run changed the repository it was verifying | re-runs the same verification once the tree is restored | runs the builder again |
| The builder reported a roadblock (`report_roadblock`: a broken shared fixture, a missing dependency, a plan that cannot be built) | builds again with the scratchpad, after you fixed the cause | builds again with your guidance |
| The review could not conclude (allowance spent, no verdict, run failed) | accepts the work as it is | sends the task back to the builder with your guidance |
| Dependency branches cannot merge | merge the dependency branch in the task worktree, resolve and commit it, then re-runs setup | refused: dependency setup never calls an agent |
| An agent run started but never completed | refused | authorizes one new attempt on the current worktree |
| Provider rejected the request before any tool ran (HTTP 4xx) | refused | runs the agent again; no authorization needed because the worktree is unchanged |

### Key modules

| Module | Responsibility |
| --- | --- |
| `state.py` | Pydantic v2 contracts: `MasterState`, `TDDTaskState`, `TechnicalTask` (`mutates_modules` lock), agent outputs |
| `persistence.py` | `SqliteSaver` with WAL, `synchronous=NORMAL`, 30 s timeout, msgpack allow-list, host-mount guard |
| `sanitize.py` | Agent context: file working set, tool-output receipts, token-budgeted history |
| `tools.py` | Worktree-bounded tools; writes require a trusted `AccessPolicy` (symlink/hard-link aliases, `.git`, `.faberflow`, `.env` rejected) |
| `providers/` | One self-contained class per LLM provider (OpenAI, OpenRouter, Copilot) behind a generic `AgentEngine`; credentials from fixed env vars. Adding a provider is one class plus one `_PROVIDERS` entry |
| `policy.py` | Per-role write policies built from the approved plan, plan and test-plan validation, human-owned paths |
| `test_cases.py` | Binds tests to the approved test plan: case coverage, tagged tests, where each planned `expected` value is asserted |
| `scratchpad.py` | The builder's per-task memory (progress, decisions, roadblocks) and its roadblock report, kept outside the worktree |
| `contracts.py` | Module contracts: validates each symbol stub and builds/pre-stubs whole modules deterministically |
| `execution.py` | Bounded subprocesses: streaming output cap, process-group cleanup, allow-listed environment |
| `operations.py` | Durable attempt journal: completed agent runs are reused on replay, unfinished ones need an explicit retry |
| `audit.py` | JSONL debug trail (`faberflow help logs`), normalized LLM usage/cost aggregation (`UsageTotals`) and the cost-ledger record for each billed call |
| `cost.py` | Cost ledger reader and `faberflow cost` views: per task, phase, agent, model, run or feature, with totals that add up, the roadmap projection and table, JSON and CSV output |
| `progress.py` | Live terminal activity display for active master nodes, parallel task threads, agent tools and running LLM usage |
| `roadmap.py` | Milestone roadmap schema (ordered features, explicit `depends_on`), validation and per-feature status |
| `drivers/` | Language strategies: Python (LibCST + ruff), Go (bundled `go/ast` helper + gofmt), Kotlin/Android (bundled Kotlin PSI helper + ktfmt, Gradle/JUnit; local unit tests only, no emulators; `faberflow help android`) |
| `harness.py` | Test execution, failure classification, the builder's test report, guarded runs that detect repository changes |
| `traceback_filter.py` | Language-aware traceback extraction capped at 1,500 tokens |
| `merge.py` | Conservative three-way structural merge on top-level declarations |
| `replan.py` | Re-planning after execution started: spec fingerprints, kept tasks, test-plan reuse, archiving |
| `scheduler.py` | Module-lock overlap validation and wave selection (fan-out ≤ 3) |
| `graph/` | Master graph, TDD subgraph, stub-control and review evidence, node audit logging |
| `session.py` | Resume, status, gc and reset operations |
| `doctor.py` | `faberflow doctor`: rule-based diagnosis of a session's state and logs, plus an allow-listed, redacted Markdown export |
| `workshop.py` | Host bootstrap against the `workshop` CLI; sandbox-local state; installs Faberflow into the sandbox |
| `scaffold.py` | `init`: writes Faberflow's own files only |
| `helptopics.py` | Topic registry for the packaged user guide behind `faberflow help` (`templates/help/`) |
| `completion.py` | Shell-completion callbacks (sessions, tasks, help topics) that read logs/worktrees; keep `cli.py` and this module free of heavy top-level imports, as they run on every Tab press |

## Design decisions

- **Sandbox-local state.** `bootstrap` creates `~/.local/state/faberflow/<project>-<hash>` inside
  the workshop and symlinks `.faberflow/state.db` to it, so the database (and its WAL files) never
  live on the host mount. Opening the DB checks the mount of the symlink's *target* and refuses
  container bind mounts and virtio/9p/NFS shares (override: `FABERFLOW_ALLOW_SHARED_STATE=1`).
- **One builder per task.** A single `builder` agent owns a task end to end: it writes the tests,
  implements the modules and refactors, in batches of three to five planned cases (red, green,
  refactor, then the next batch). It runs the tests itself (`run_tests`), fixes its own syntax
  errors, and may correct its tests as the implementation teaches it more, so it never loses the
  reasoning behind its own tests. Its write policy is the task's `test_files` plus `mutates_modules`
  and nothing else. It stops only by finishing or by `report_roadblock`.
- **The builder cannot declare itself done.** `verify_task` re-checks, without a model: only owned
  files changed, every file parses, contracted signatures are intact, every planned case has a
  tagged test, and the tests pass. Any failure sends the same task back with a precise reason and
  costs a build retry (`limits.max_build_retries`). A build that gets through is committed, and the
  final tests are run against the task's original stubs in a disposable worktree (the *stub
  control*). It reports only named passing or failing executions. Skipped, unreported, or ambiguous
  cases are **not observed**, even if the suite exits successfully. For named passes as well as
  failures, use pytest `-rA`, Go `-v`, or Gradle test logging with `passed` events. The control is
  evidence for the reviewer, not a gate.
- **An independent review follows.** A read-only `task_review` agent sees the diff, the stub
  control, where each planned `expected` literal is asserted and mechanical test-quality notes
  (skipped or assertion-free tests). It rejects trivial passes, tests that only exercise stubs or
  mocks, implementations shaped to the tests and scope creep. A rejection sends the builder back
  with the reasons; `recovery.max_reviews` bounds the reviews per attempt, after which a human
  decides (`resume` accepts the work, `retry` sends it back).
  The evidence names the verified commit. Changes made while review is paused must go through
  verification and review again. Dependencies and integration merge the accepted commit even if
  the task branch moves later.
- **Memory is a scratchpad, not a summary.** Each task has a bounded scratchpad (progress,
  decisions, roadblocks) next to the audit logs, never in the worktree. It is shown to the builder
  on every model turn, survives a crashed or exhausted run, is shown at the human gate and is what
  a rebuilt run starts from. A retry is a fresh run seeded with the scratchpad, the feedback and the
  worktree, not a resumed conversation.
- **Roadblocks stop the loop instead of burning it.** A shared fixture that fails to import, a
  missing dependency or a plan that cannot be built is outside the builder's files. It calls
  `report_roadblock(kind, details, attempts)` and ends its turn. The task pauses with the builder's
  own diagnosis (no retry spent), `faberflow doctor` reports it, and a new `environment` roadblock
  stops dispatching dependants. Before any task starts, setup also aborts the session when the
  runner reports that the existing suite could not start testing, for example because pytest could
  not load `conftest.py`. A quiet run that reports only a failure count still proceeds to setup
  comparison and task dispatch if the stubs introduce no detectable regression.
- **The test plan is the reference.** After the architect, a `test_planner` agent lists the test
  cases of every task (`T1-empty-input`, each tied to an acceptance criterion `AC1`… and, where it
  has one, the exact `expected` literal). Coverage is checked deterministically and the human
  approves the plan and its cases together. Every test is tagged with its case (Python:
  `@pytest.mark.case("T1-…")`, registered in a root `conftest.py` on the setup branch; Go: a
  `t.Run("T1-…", …)` subtest or a `name: "T1-…"` table entry; Kotlin: a JUnit `@Tag("T1-…")` or a backticked test name starting with the id), and a build is sent back while a planned
  case has no tagged test or a tag names an unplanned case. Cases are grouped into `batch`es the
  builder works through in order. Unchanged tests from the task's starting commit are preserved;
  their tags neither count toward nor invalidate new coverage.
- **Contracts are data, not code fragments.** The architect writes one contract per module
  (`doc`, `imports`, `exports`, and one declaration per symbol). The language driver gives the
  fields their meaning (Python `__all__` vs Go capitalisation), validates that each symbol stub is a
  single not-implemented declaration, builds the module in a fixed layout and checks it. Python is
  checked statically (syntax, undefined names, exports); imports are never executed. Go is compiled
  (`go build -overlay`, without touching the repository); a missing toolchain or `go.mod`, or a
  build failure outside the contracts, stops planning with a resumable error instead of passing.
  Kotlin stubs are parsed (every body must be `TODO()`) but not compiled before approval.
  `symbols` may be empty for a module that only re-exports. Invalid contracts go back to the
  architect before approval; per-language rules for the architect live in
  `templates/contracts/<language>.md`.
- **Interfaces are enforced, not edit styles.** Agents may rewrite any file their role can write
  (AST tools return the updated file so it need not be re-read). Before the tests are judged and
  after reconciliation, each owned module is compared with the commit the task started from:
  contracted declarations (and members of contracted types) must keep their exact signature, and
  public declarations must not disappear. A task that breaks them is sent back to the builder as a
  normal retry; reconciliation stops at the merge-conflict gate.
- **Syntax errors are the builder's.** A file that no longer parses is one more failed check: the
  exact parser error goes back to the same builder, which can read the broken file and the notes it
  left, and which is told to rewrite it whole because the AST tools cannot parse it.
- **Blocker resume** re-runs verification before review, so a manual fix that still fails is not
  promoted. An infrastructure pause keeps the candidate for re-verification.
- **Infrastructure failures** (the test command could not start, or pytest/the toolchain is missing)
  never reach a coding or reconciliation agent and never consume their retry budgets. The first one
  stops the run: no further tasks are dispatched, parallel tasks stop before their next agent call,
  and `faberflow run` exits 1 until the human fixes the environment or `language.test_command` and
  resumes. Pending infrastructure pauses are reconstructed from child checkpoints after a restart,
  so a halted sibling cannot call an agent before the original verification succeeds. Malformed test
  commands are rejected when the config loads.
- **Task dependencies.** `depends_on` (earlier task ids, validated with the plan) gates scheduling:
  a task starts once its dependencies completed, from a checkpointed worktree setup step that merges
  their branches before any agent runs. A dependency merge conflict pauses that task; merge the
  dependency branch manually, resolve and commit the result in its worktree, then resume. A failed
  dependency strands its dependants and aborts the session at reconciliation.
- **Plan parsing is lossless.** Planning agents (business analyst, architect) are asked to end with
  a JSON object matching the output schema; that answer is validated directly and only falls back to
  a second structured-output call when it holds no matching JSON. Model calls have a wall-clock
  deadline (`llm.call_deadline_seconds`; on Copilot one send covers the tool loop, so it caps the
  whole agent run).
- **Coding agents report nothing.** The builder, reconciliation and writer agents return no
  structured answer: the worktree diff and the tests are the only evidence. Their
  summary is the closing message (or a digest of the files their tools edited). A run that stops at
  `llm.max_tool_iterations` is verified like any other and, if it fails, uses a normal retry with
  that fact in the feedback; only a run interrupted mid-loop needs a human retry.
- **Loop detection and bounded investigation.** Coding agents have bounded investigation windows
  (`limits.max_investigation_calls`, warning at `limits.investigation_warn_at`), total tool-call
  caps (`limits.max_coding_tool_calls`) and active run deadlines (`limits.max_coding_active_seconds`).
  Failed or no-op writes do not reset the investigation streak. Every run records a structured
  `AgentStopCause` (`completed`, `max_iterations`, `max_tool_calls`, `output_truncated`,
  `investigation_limit`, `stalled_turns`, `degenerate_turn`, `run_deadline`) so output-token
  truncation is never mislabeled as a tool-call limit. The builder owns a whole task, so it has its
  own larger ceilings (`limits.max_build_iterations`, `max_build_tool_calls`,
  `max_build_active_seconds`); running tests and keeping notes are neither investigation nor
  progress, so a normal red-green loop never looks stuck.
- **Token budget** uses a deterministic 4 chars/token estimate (no tokenizer download in the sandbox).
- **Reasoning effort** is set per agent with `reasoning_effort` (OpenRouter only). Reasoning tokens
  count against `max_tokens`; a low effort avoids truncated, empty answers from reasoning models.
- **LLM usage & cost tracking.** Every model call records token counts (input, output, cached,
  reasoning) and provider-native cost metrics (USD on OpenRouter via `usage.include: true`, premium
  request multipliers on Copilot via `assistant.usage` events) in the JSONL audit trail. When
  `llm.show_usage: true` (the default), cumulative usage is shown in the live activity spinner, at
  human gates, on session completion, and in `faberflow status` and `faberflow roadmap status`; set
  `llm.show_usage: false` in `.faberflow/config.yaml` to hide it from CLI output.
- **Cost ledger.** Each billed call is also appended to `.faberflow/cost/ledger.jsonl`, which `reset`
  does not erase. `faberflow cost` reads it: `-s <session>` (default) or `--all`, grouped by task
  (build, review and other phases side by side), `--by phase|agent|model|invocation`, `--cumulative`
  for a running total, `--roadmap` for per-feature spend with a projection, and `--format json|csv`
  for export. `status` splits its usage into tasks and planning/docs from the logs. The ledger starts
  with the first call after this feature was introduced; earlier spend is only in the logs.
- **Base branch safety.** Planning is read-only and the base branch is never written: after
  approval, stubs are committed on `<prefix>/<session>/setup` (task branches are
  `<prefix>/<session>/tasks/<id>`, integration is `<prefix>/<session>/integration`). The setup
  commit carries a `Faberflow-Operation` trailer, so a replay after a crash reuses it instead of
  committing twice.
- **Crash-safe replay.** LangGraph re-runs a node whose checkpoint was never written. Every agent
  run gets an operation id from a checkpointed counter and a durable journal entry inside the
  worktree's private git dir (`operations.py`), written *before* the agent starts. A completed run
  is reused instead of calling the agent again; phase commits carry the same id as a trailer. A run
  that started but never completed (crash, provider timeout, lost journal write) may have left
  edits, so it is never repeated automatically: the step pauses until a human inspects the worktree
  and authorizes one retry. A corrupt journal stops the step rather than being treated as empty.
  Planning agents are read-only, so their completed results are reused and interrupted calls simply
  run again. Provider-side effects are not exactly-once.
- **Bounded planning.** Each architect attempt is one journaled node run. Schema-invalid output
  (field errors only, never the model's input) and plans that break ownership rules are fed back to
  the next attempt; after three invalid attempts the session pauses with no approvable plan until
  the human retries with guidance or aborts.
- **Commit-bound approval.** Documentation is written before the final full-suite run; the human
  approves that exact verified commit, and any later change sends the session back to verification.
  `NO_TESTS` never counts as a pass, and a failed or aborted task aborts the session.
- **Agent context** is rebuilt for every model call: system prompt, task, a *working set* holding
  the latest content of each file the agent read or edited (refreshed after every edit, oldest
  evicted beyond `limits.working_set_tokens`), then the newest history that fits
  `limits.history_tokens`. Older tool output becomes short receipts, so the model sees one current
  copy of each file instead of re-reading it. Agent conversations are not persisted in checkpoints;
  the audit trail keeps every turn.
- **Copilot structured output.** The schema sent to the SDK is the Pydantic model made closed
  (`additionalProperties: false`) with every field required and validation keywords such as
  `minItems` removed (`providers/schema.py`); the full model validation still runs locally with one
  corrective retry. Transcripts and the audit trail keep the same shape as with other providers.
- **Structural merge** works on top-level declarations (functions, classes/types, methods, imports,
  assignments) and is conservative: one-sided changes are taken verbatim; competing edits to the
  same declaration, two-sided edits to anonymous statements (e.g. top-level `if`), repeated
  declarations (Go `init`), two-sided reorders, and Go files with free-standing comments/directives
  all escalate to the human gate rather than being guessed.

## Development

```bash
make install                 # uv sync (includes the Copilot SDK used by the tests)
make check                   # ruff lint + pyright + format check + full test suite
make cov                     # tests with branch coverage
```

Go driver tests are skipped without a Go toolchain; Kotlin driver tests are skipped without a JDK.
