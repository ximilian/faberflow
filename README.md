# Faberflow

Deterministic, config-driven SDLC pipeline. Faberflow plans a feature with LLM agents,
pre-stubs shared interfaces, runs a strict TDD loop per task in isolated git worktrees (max 3 in
parallel), reconciles the results through an AST-aware structural merge, and keeps docs in sync —
all orchestrated by LangGraph with SQLite checkpoints inside a Canonical Workshop sandbox.

```bash
uv tool install .            # or: uv run faberflow ...
```

## Workflow

| Where   | Command                              | Purpose                                                                 |
| ------- | ------------------------------------ | ----------------------------------------------------------------------- |
| host    | `faberflow init [-l python\|go] [--no-lib]` | Scaffold `.faberflow/config.yaml`, `project_style.md`, prompts, docs, README and, for Python, a src-layout uv library |
| host    | `faberflow bootstrap`                | Create/launch the Workshop, install `git`/`ripgrep`, link sandbox-local `state.db`, sync the sandbox-local venv, pre-flight orphan check |
| sandbox | `faberflow run -s <id> -o "<goal>"`  | Start/continue a session; prompts at human gates                        |
| sandbox | `faberflow run --resume`             | Pick a blocked task thread and resume / retry / abort it                |
| sandbox | `faberflow status`                   | Active node, pending approvals, per-task status table                   |
| sandbox | `faberflow docs [--diagrams-only]`   | Render `docs/architecture.md` + Mermaid diagrams (uses `mermaid-ascii` if installed) |
| sandbox | `faberflow gc [-y] [--discard-dirty]` | Remove clean worktrees of finished/missing sessions; reports idle ones, never deletes dirty work without `--discard-dirty` |
| sandbox | `faberflow reset-worktree <task>`    | Wipe a task's worktree, branch and thread; it is re-dispatched fresh    |
| any     | `faberflow roadmap init [file]`      | Write a roadmap template to edit                                        |
| any     | `faberflow roadmap schema [-o f]`    | Print the roadmap JSON Schema (with an example) for an LLM to write against |
| any     | `faberflow roadmap check [file]`     | Validate `.faberflow/roadmap.yaml` (or `file`); needs no state or LLM   |
| sandbox | `faberflow roadmap status [file]`    | Per-feature status: not started, waiting, in progress, awaiting merge, merged, aborted |
| sandbox | `faberflow roadmap run [file]`       | Continue the milestone: one feature (one session) per invocation        |
| any     | `faberflow version`                  | Print the Faberflow version                                             |

Every option of every command is listed in the [CLI reference](#cli-reference).

## Runbook: implementing a feature from scratch

A session is one feature: plan, TDD tasks, merge, docs, verification. Faberflow never writes to your
base branch; the result is an integration branch you merge yourself.

**0. Prerequisites**
- Host: `git`, `uv` and the `workshop` CLI (`snap install workshop`); a Go toolchain only for Go projects.
- A project repository on the base branch (`git.base_branch`, default `main`) whose test suite is
  **green**: the final full-suite run also covers existing tests, so a pre-existing failure ends at
  the merge-conflict gate.
- Credentials for every provider you use (see [LLM providers](#llm-providers)), exported **inside the
  sandbox** where `run` executes. They are read from fixed environment variables only, never from the
  config. Use scoped keys; they are never forwarded to tests.

**1. Set up once (host)**
```bash
faberflow init                # config, style guide, prompts, docs, Python library, .gitignore entries
$EDITOR .faberflow/config.yaml .faberflow/project_style.md   # test_command, model, limits
git add -A && git commit -m "chore: faberflow init"
faberflow bootstrap           # create/launch the Workshop, link state.db, sync the sandbox venv
git add uv.lock && git commit -m "chore: lock dependencies"   # written by the sync
workshop shell faberflow      # enter the sandbox (the name is sandbox.name in the config)
```
For Python, `init` also creates a library (see [Python library scaffold](#python-library-scaffold));
use `--no-lib` to keep your own layout. `faberflow` must be on `PATH` in the sandbox too. Confirm
the test command passes there before starting.

**2. Start the session (sandbox)**
```bash
export OPENAI_API_KEY=...     # or OPENROUTER_API_KEY / COPILOT_GITHUB_TOKEN, per llm config
faberflow run -s invoice-export -o "Export an invoice as CSV, one row per line item"
```
The session id is a slug (letters, digits, `-`, `_`; at most 64 characters) and names the
branches and worktrees. The objective is what the business analyst expands: say *what* and the
observable result, not which files to edit. Large objectives plan badly; one reviewable change per
session. Without `-s`/`-o`, `run` asks, and later calls continue the last session.

**3. Approve the plan.** Nothing is written to the repository before this gate. Check that:
- each task is small and testable on its own, with its own `test_files`;
- `Mutates (lock)` sets of different tasks are disjoint wherever work can run in parallel (tasks
  sharing a file run one after another, at most 3 at once);
- every symbol shared between tasks appears under *Interface contracts* (these get stubbed on the
  `<prefix>/<session>/setup` branch after approval);
- no build, dependency or CI file is touched (those are human-owned).

`reject` asks the architect again with your feedback; `abort` ends the session.

**4. TDD runs unattended.** Each task goes red → green → refactor in its own worktree
(`.faberflow/worktrees/<session>/<task>`). Watch it with `faberflow status` (active node, retries,
blockers). When the table shows blocked tasks, `faberflow run --resume` lists them:

| Blocker | What to do |
| --- | --- |
| Red rejected / green attempts exhausted / syntax ceiling | read the reason, inspect the worktree; `retry` with guidance, or fix the code yourself and `resume` (it is re-verified), or `abort` |
| Test command could not start, or tests changed the repository | fix the environment, `language.test_command` or the stray changes; `resume` re-runs only that verification |
| Agent run interrupted (timeout, crash) | inspect the edits it left; `retry` authorizes exactly one new attempt |

`faberflow reset-worktree <task>` wipes a task and restarts it. An aborted task aborts the session.

**5. Merge-conflict gate.** Competing edits to the same declaration, failing integration tests after
three reconciliation attempts, or a paused verification stop here. The panel names the files and the
integration worktree (`.faberflow/worktrees/<session>/_integration`). Resolve and commit there
(merge the task branch), then `resume`; for an interrupted agent choose `retry`.

**6. Integration gate.** Faberflow shows the **verified commit** (docs updated, full suite green).
Run your manual end-to-end checks in the integration worktree, then `approve`. Any change to that
worktree sends it back to verification, so the approved commit is exactly the one you tested.

**7. Land it (your step).** The finished work is on `<prefix>/<session>/integration`:
```bash
git merge --no-ff faberflow/invoice-export/integration   # or open a PR from that branch
faberflow gc -y                                          # drop finished worktrees
```
Branches are kept; delete them when you no longer need them. If the base branch moved meanwhile,
resolve as usual.

**8. When something is wrong,** look at the session logs (see [Logs](#logs)): `jq` for `node_error`,
failing `test_run` events, or one agent's `operation`. A "project busy" error means another mutating
command is running; a shared-state error means `state.db` is not sandbox-local (run `bootstrap`).

### Milestones: a roadmap of features

For several related features, write a roadmap and let Faberflow run one session per feature.

1. Export the schema and hand it to an LLM with your milestone description:
   ```bash
   faberflow roadmap schema -o roadmap.schema.json
   ```
   > Write `.faberflow/roadmap.yaml` for this milestone: *<goal>*. Output only YAML valid for the
   > attached JSON Schema (`roadmap.schema.json`). One feature is one reviewable change. List
   > features in execution order, and put in `depends_on` every earlier feature whose code a feature
   > uses or changes. Acceptance criteria must be observable and testable.
2. `faberflow roadmap check` validates it: unique ids, `depends_on` only naming *earlier* features,
   slugs short enough for session ids (`<milestone_id>-<feature_id>`). Fix what it reports.
3. In the sandbox, `faberflow roadmap run` starts the first feature (or continues the one in
   progress) and walks you through steps 3-6. It runs **one feature per call**.
4. Merge the feature's integration branch into the base branch (step 7). A feature counts as
   merged once its approved commit is an ancestor of the base branch (a merge commit or
   fast-forward; a squash merge is not detected).
5. Repeat `roadmap run`. `faberflow roadmap status` shows each feature as *not started*, *waiting*
   (a dependency is not merged yet), *in progress*, *awaiting merge*, *merged* or *aborted*.
   Independent features may start while others await their merge; dependants never see unmerged work.

An aborted feature's session id cannot be reused: rename its `feature_id` in the roadmap to run it
again.

## CLI reference

`faberflow --help` and `faberflow <command> --help` print the same options. Commands marked *host*
run on your machine, *sandbox* commands inside the Workshop. Mutating commands (`run`, `gc`,
`reset-worktree`) take the project lock; a second one fails with a "project busy" error.

`--session/-s <id>` is shared by several commands: a session id (letters, digits, `-`, `_`; at most
64 characters). When omitted, the last session used in this project (`.faberflow/session`) applies.

| Command | Option / argument | Default | Effect |
| --- | --- | --- | --- |
| `init` (host) | `-l, --language python\|go` | `go` if `go.mod` exists, else `python` | Language driver written to the config (test command, sandbox SDKs) |
| | `--name <name>` | directory name | Project name for the config and README; for Python it also names the distribution (lowercased, runs of other characters become `-`) and the import package (`-` becomes `_`). Rejected when no valid Python identifier results (empty, leading digit, keyword) |
| | `--force` | off | Overwrite existing Faberflow files (config, style guide, prompts, docs, README). Never overwrites `pyproject.toml` or the library files |
| | `--lib / --no-lib` | `--lib` | Python only: create the [library scaffold](#python-library-scaffold). Skipped when `pyproject.toml` already exists; ignored for Go |
| `bootstrap` (host) | none | | Write `.workshop/<name>.yaml` if missing, launch/start the Workshop, apply `sandbox.mounts`, install `sandbox.apt_packages`, link `.faberflow/state.db` to sandbox storage, sync the sandbox venv (Python projects with a `pyproject.toml`), report orphaned worktrees. Safe to repeat; run it again after changing dependencies |
| `run` (sandbox) | `-s, --session <id>` | last session, else asked | Session to start or continue |
| | `-o, --objective <text>` | asked for a new session | Feature goal for a new session |
| | `--resume` | off | List blocked task threads and resume / retry / abort one |
| `status` (sandbox) | `-s, --session <id>` | last session | Active node, pending approvals, per-task table |
| `docs` (sandbox) | `-s, --session <id>` | last session | Render the session's integration `docs/architecture.md` if present, else the project's |
| | `--diagrams-only` | off | Render only the Mermaid diagrams |
| `gc` (sandbox) | `-y, --yes` | off | Skip the confirmation prompt |
| | `--discard-dirty` | off | Also remove orphaned worktrees with uncommitted or unknown changes |
| `reset-worktree` (sandbox) | `<task_id>` | required | Task whose worktree, branch and thread are wiped |
| | `-s, --session <id>` | last session | Session the task belongs to |
| | `-y, --yes` | off | Skip the confirmation prompt |
| `version` | none | | Print the version |
| `roadmap init` | `[file]` | `.faberflow/roadmap.yaml` | Where to write the template |
| | `--force` | off | Overwrite an existing file |
| `roadmap schema` | `-o, --output <file>` | stdout | Write the JSON Schema to a file |
| `roadmap check` | `[file]` | `.faberflow/roadmap.yaml` | Roadmap to validate |
| `roadmap status` | `[file]` | `.faberflow/roadmap.yaml` | Roadmap to report on |
| `roadmap run` | `[file]` | `.faberflow/roadmap.yaml` | Roadmap whose next feature runs |

### Environment and paths

| Name | Where | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `COPILOT_GITHUB_TOKEN` / `GH_TOKEN` / `GITHUB_TOKEN` | sandbox | Provider credentials (see [LLM providers](#llm-providers)); never forwarded to tests |
| `FABERFLOW_ALLOW_SHARED_STATE=1` | any | Allow `state.db` on a shared mount (used by the test suite; unsafe otherwise) |
| `~/.local/state/faberflow/<project>-<hash>/` | sandbox | Sandbox-local storage holding `state.db` and `venv/`; `.faberflow/state.db` is a symlink into it |
| `~/.local/state/faberflow/<project>-<hash>/venv/` | sandbox | Environment created by `bootstrap` with `UV_PROJECT_ENVIRONMENT` set and `uv sync --no-install-project --group dev` run in `/project` |
| `VIRTUAL_ENV`, `PATH` | sandbox | Faberflow sets `VIRTUAL_ENV` and puts the venv's `bin/` first on `PATH` when it starts (if the venv exists), so the test command and `ruff` run in it; `language.test_command` stays `python -m pytest ...` |
| `XDG_CACHE_HOME` | any | Cache location for the built Go `go/ast` helper |

### Python library scaffold

`faberflow init` (Python, no existing `pyproject.toml`, unless `--no-lib`) creates a library that
`uv build` turns into a wheel and `uv tool install` / `uv add` can install:

| File | Content |
| --- | --- |
| `pyproject.toml` | `uv_build` backend; `name` = distribution name; `version = "0.1.0"`; `requires-python = ">=3.14"`; no runtime dependencies; `dev` dependency group (`pytest`, `ruff`) installed by `bootstrap`; pytest `testpaths = ["tests"]` and `pythonpath = ["src"]` |
| `src/<package>/__init__.py`, `py.typed` | Importable, typed package |
| `tests/test_package.py` | Smoke test that keeps the baseline suite green and non-empty |
| `.gitignore` | Adds `.venv/`, `__pycache__/`, `dist/`, `*.egg-info/` |

`pyproject.toml` and `uv.lock` are human-owned: agents cannot write them, so add dependencies with
`uv add` (host) and re-run `faberflow bootstrap`. `pythonpath = ["src"]` makes each task worktree
import its own `src/` rather than an installed (or editable) copy of the base checkout.

## Architecture

```mermaid
flowchart TB
    subgraph Planning
        CR[context_resolver] --> BA[business_analyst] --> SA[software_architect<br/>read-only, plan validated] --> G1{{gate_human_task_approval}}
    end
    SA -- invalid, attempts < 3 --> SA
    SA -- 3 invalid: no plan --> G1
    G1 -- reject / retry --> SA
    G1 -- approve --> PS[phase_setup<br/>stubs on setup branch]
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
    R[phase_red] --> VR[verify_red]
    VR -- rejected, retries < max --> R
    VR -- accepted --> G[phase_green] --> VG[verify_green]
    VG -- parse error, count < 3 --> S[syntax_recovery] --> VG
    VG -- tests fail, retries < 5 --> G
    VG -- syntax ≥ 3 / tests ≥ 5 / red ≥ max --> B{{human_blocker_gate}}
    VR & VG & VRF -- infra error / tests changed the tree --> B
    R & G & S & RF -- agent interrupted --> B
    B -- resume: re-verify the paused step --> VG
    B -- retry: run the agent again --> G
    VG -- pass --> RF[phase_refactor] --> VRF[verify_refactor] --> FN[finalize]
    VRF -- fails: reset to green commit --> FN
```

Human gates are `interrupt_before` breakpoints. Decisions are written with `graph.update_state`
to the exact target thread, and every routing decision is stored in a `route` field so updating
state never re-routes a paused graph. A pause records its cause and the exact node to return to
(`recovery`), so resuming re-runs that step only:

| Pause | Resume | Retry |
| --- | --- | --- |
| Test command could not start (missing binary, cwd, permissions, resources) | re-runs the same verification; retry budgets untouched | refused: an agent cannot fix the environment |
| The test run changed the repository it was verifying | re-runs the same verification once the tree is restored | runs the phase's agent again |
| An agent run started but never completed | refused | authorizes one new attempt on the current worktree |

### Key modules

| Module | Responsibility |
| --- | --- |
| `state.py` | Pydantic v2 contracts: `MasterState`, `TDDTaskState`, `TechnicalTask` (`mutates_modules` lock), agent outputs |
| `persistence.py` | `SqliteSaver` with WAL, `synchronous=NORMAL`, 30 s timeout, msgpack allow-list, host-mount guard |
| `sanitize.py` | Tool-output receipts for older turns, message windowing, compacting reducer |
| `tools.py` | Worktree-bounded tools; writes require a trusted `AccessPolicy` (symlink/hard-link aliases, `.git`, `.faberflow`, `.env` rejected) |
| `providers/` | One self-contained class per LLM provider (OpenAI, OpenRouter, Copilot) behind a generic `AgentEngine`; credentials from fixed env vars |
| `policy.py` | Per-role write policies built from the approved plan, plan validation, human-owned paths |
| `execution.py` | Bounded subprocesses: streaming output cap, process-group cleanup, allow-listed environment |
| `operations.py` | Durable attempt journal: completed agent runs are reused on replay, unfinished ones need an explicit retry |
| `audit.py` | JSONL debug trail (see Logs): one master file and one file per task |
| `roadmap.py` | Milestone roadmap schema (ordered features, explicit `depends_on`), validation and per-feature status |
| `drivers/` | Language strategies: Python (LibCST + ruff), Go (bundled `go/ast` helper + gofmt) |
| `harness.py` | Test execution, failure classification, PhaseRed two-pass protocol, guarded runs that detect repository changes |
| `traceback_filter.py` | Language-aware traceback extraction capped at 1,500 tokens |
| `merge.py` | Conservative three-way structural merge on top-level declarations |
| `scheduler.py` | Module-lock overlap validation and wave selection (fan-out ≤ 3) |
| `graph/` | Master graph, TDD subgraph, node audit logging |
| `session.py` | Resume, status, gc and reset operations |
| `workshop.py` | Host bootstrap against the `workshop` CLI; sandbox-local state and venv |
| `scaffold.py` | `init`: Faberflow files and the Python library scaffold |

### Logs

The trail exists to debug Faberflow itself, so it is complete rather than redacted: it holds
prompts, model replies, file contents and test output. `.faberflow/logs/` is gitignored; treat it as
sensitive. Each session has two kinds of JSONL file in `.faberflow/logs/<session_id>/`:
`master.jsonl` (master nodes, planning and reconciliation agents, human decisions, gc/reset) and
`task_<task_id>.jsonl` (everything a task's TDD thread did), so parallel tasks never share a file.

Every record has `ts`, `invocation` (one id per CLI process: a crash and its resumption differ) and
`event`. Events by source:

| Event | Emitted by | Notable fields |
| --- | --- | --- |
| `session_start` | first master node | `objective`, `planning_base`, full `config`, versions |
| `node_start` / `node_end` / `node_error` | every graph node | `node`, `thread_id`, `step`, `head` (worktree HEAD), `route`, full `update` (minus messages), `duration_s`, `traceback` |
| `operation_started` / `_completed` / `_failed` / `_uncertain` / `_reused` | agent runs (`operations.py`) | `operation`, `attempt`, `result`, `traceback` |
| `agent_start` / `llm_turn` / `tool_call` / `structured_output` | agent loop | system prompt, instruction, reply content, tool calls with full arguments, full tool output, token `usage`, schema errors with the raw rejected input |
| `test_run` | every verification | `command`, `outcome`, filtered `output`, `raw_output`, `tree_changes` |
| `human_decision` | gate nodes | `gate`, `action`, `feedback`, `recovery` |
| `task_dispatch` / `task_settled` / `task_error` | `run_task` | `thread_id`, `status`, `traceback` |
| `task_reset` / `worktree_purged` | `reset-worktree`, `gc` | `branch`, `status`, `dirty` |

Agent and test events carry `source` (the agent or node) and `operation`, the id used by the replay
journal (`faberflow-ops.json` in the worktree's git dir) and, for commits, by the
`Faberflow-Operation` trailer. `thread_id` plus `step` locate a node in the checkpoint history.

```bash
L=.faberflow/logs/<session>
jq -c 'select(.event=="node_error") | {node, error}' $L/*.jsonl           # what failed
jq -r 'select(.event=="test_run" and .outcome!="passed") | .raw_output' $L/task_<id>.jsonl
jq -c 'select(.operation=="<operation id>")' $L/*.jsonl                    # one agent run
git log --grep "Faberflow-Operation: <operation id>"                       # its commit
```

## Configuration (`.faberflow/config.yaml`)

```yaml
language:
  name: python                       # or go (go test -count=1 {targets})
  test_command: python -m pytest -q -p no:cacheprovider {targets}
  formatter: null                    # optional argv override (stdin -> stdout)
  test_timeout_seconds: 600
  max_output_bytes: 2097152          # test output beyond this fails the run
  pass_env: []                       # extra env vars for tests (never LLM credentials)
llm:
  default:                           # used by every agent without an override
    provider: openai                 # openai | openrouter | copilot
    model: gpt-4.1                   # provider-native model name, passed verbatim
    temperature: 0.0                 # omit for the provider default (not supported by copilot)
    seed: 7                          # omit for the provider default (not supported by copilot)
  agents: {}                         # per-agent overrides, see "LLM providers"
  options: {}                        # non-secret per-provider options, see "LLM providers"
  request_timeout_seconds: 120
  max_tool_iterations: 25            # tool-loop turns per agent run
limits:
  max_fan_out: 3                     # hard ceiling of 3
  max_red_retries: 3
  max_green_retries: 5
  max_syntax_retries: 3
  max_reconcile_retries: 3
  traceback_token_budget: 1500
  message_window: 12
  stale_worktree_hours: 24           # gc reports (never deletes) idle worktrees
git: {base_branch: main, branch_prefix: faberflow}
sandbox: {name: faberflow, base: ubuntu@26.04, sdks: [uv], apt_packages: [git, ripgrep], mounts: []}
```

`{targets}` expands to the task's test files (Python) or packages (Go) as separate argv entries; no
shell is involved. `.faberflow/project_style.md` is appended to every agent system prompt;
`.faberflow/prompts/*.md` override the packaged prompt templates.

## LLM providers

Every agent runs on a provider and model chosen in `llm`. `llm.default` applies to all agents;
`llm.agents` overrides it per agent, and may even switch provider:

```yaml
llm:
  default: {provider: openrouter, model: anthropic/claude-sonnet-4.5, temperature: 0.0}
  agents:
    software_architect: {provider: copilot, model: claude-opus-4.5}
    phase_green: {model: openai/gpt-5}               # same provider: inherits temperature
    technical_writer: {model: google/gemini-3-flash-preview}
  options:
    openrouter: {data_collection: deny}
```

Agent names: `business_analyst`, `software_architect`, `phase_red`, `phase_green`,
`syntax_recovery`, `phase_refactor`, `reconciliation`, `technical_writer`. Model names are passed to
the provider exactly as written (there are no aliases).

| Provider | Credential (environment, first one set wins) | `temperature` / `seed` | `llm.options.<provider>` |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | yes | `base_url` (any OpenAI-compatible endpoint) |
| `openrouter` | `OPENROUTER_API_KEY` | yes | `require_parameters`, `data_collection` (`allow`/`deny`), `zdr`, `structured_method` |
| `copilot` | `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN` | no | none |

- **Overrides.** An override that keeps the default provider inherits the unset fields of
  `llm.default`. An override that switches provider must set `model` and inherits nothing.
  Parameters a provider does not support are rejected when the config loads.
- **Credentials never live in the config.** Faberflow checks the variables of every provider in use
  before the first agent runs, and `language.pass_env` may not contain any of them.
- **OpenRouter** uses the OpenAI-compatible gateway; models are `vendor/model` slugs. Structured
  output defaults to tool calling (`structured_method: function_calling`) because it is routable on
  most endpoints. `require_parameters: true` restricts routing to endpoints supporting every request
  parameter, so combine it with `seed` only for models that accept it.
- **Copilot** needs the optional dependency (`uv sync --extra copilot`, or
  `pip install "faberflow[copilot]"`) and a Copilot subscription. The SDK downloads its runtime on
  first use, so the sandbox needs network access, or run `python -m copilot download-runtime`
  beforehand. A Copilot session runs the whole tool loop itself: Faberflow registers only its own
  worktree tools (every Copilot built-in tool is disabled, every other permission request is
  rejected) and its `AccessPolicy` still decides every write. Final answers use the SDK's strict
  structured output: the schema sent is the Pydantic model made closed (`additionalProperties: false`)
  with every field required and validation keywords such as `minItems` removed, while the full model
  validation still runs locally with one corrective retry. Context management is the SDK's, so
  Faberflow's message windowing and tool-output receipts apply to other providers only; transcripts
  and the audit trail keep the same shape. One agent run costs one Copilot prompt, and
  `max_tool_iterations` caps its tool calls.

Adding a provider means one class in `src/faberflow/providers/` and one line in its registry.

## Trust model

Workshop is the only isolation boundary: Faberflow, its state and the tests it runs share the
sandbox and its user. Inside it:

- **Agent tools** are restricted by a trusted, per-role `AccessPolicy` built from the approved plan:
  the architect is read-only, PhaseRed writes only its declared test files, PhaseGreen/refactor only
  its `mutates_modules`, reconciliation only the merged tasks' modules, the technical writer only
  `README.md` and `docs/**/*.md`. Build/dependency/CI configuration and hidden paths are human-owned.
  Missing policies deny writes.
- **Actual changes** are checked with `git status` before every commit, so out-of-band edits block
  the task instead of being committed. Every verification run also snapshots HEAD, the index and
  every tracked or non-ignored file before and after the tests: any persistent change (even to a
  task-owned file) pauses the step and is kept for inspection. Ignored artifacts such as caches are
  allowed. This observes command boundaries; it does not stop tests from touching files and
  restoring them, or from reaching outside the repository.
- **Executed code is not sandboxed from Faberflow.** Tests and formatters run with an allow-listed
  environment (no provider credential is ever forwarded), bounded output and runtime, and process-group
  cleanup, but they can still read anything the sandbox user can. Keep Workshop mounts minimal, don't
  forward SSH agents or cloud credentials, and use scoped LLM keys.
- One mutating command (`run`, `gc`, `reset-worktree`) may hold the project lock at a time.

There is no backward compatibility while Faberflow is in development: regenerate the config with
`faberflow init --force` and start new sessions after upgrading.

## Design decisions

- **Sandbox-local state.** `bootstrap` creates `~/.local/state/faberflow/<project>-<hash>` inside
  the workshop and symlinks `.faberflow/state.db` to it, so the database (and its WAL files) never
  live on the host mount. Opening the DB checks the mount of the symlink's *target* and refuses
  container bind mounts and virtio/9p/NFS shares (override: `FABERFLOW_ALLOW_SHARED_STATE=1`).
- **Valid Red state.** Assertion failures are accepted; so are failures that reach the pre-stubbed
  `NotImplementedError` / `panic("not implemented")`, since tests are written against stubs. Syntax,
  import/unresolved-symbol and other runtime errors are rejected. PhaseRed changes outside its test
  files are reverted.
- **Syntax ceiling.** `syntax_retries` counts consecutive parser failures and resets once the worktree
  parses; the exact parser error is injected into each recovery prompt.
- **Blocker resume** re-runs verification before refactoring, so a manual fix that still fails is not
  promoted. Refactors are verified in their own step: failing ones are hard-reset to the green
  commit, while an infrastructure pause keeps the candidate for re-verification.
- **Infrastructure failures** (the test command could not start) never reach a coding or
  reconciliation agent and never consume their retry budgets; the step pauses for the human to fix
  the environment or `language.test_command`. Malformed test commands are rejected when the config
  loads.
- **Token budget** uses a deterministic 4 chars/token estimate (no tokenizer download in the sandbox).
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
- **Message history** persisted in checkpoints is sanitized and windowed with
  `limits.message_window`, the same window agents use for their live context.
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

Go driver tests are skipped without a Go toolchain.
