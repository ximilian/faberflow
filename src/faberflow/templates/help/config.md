# Configuration (`.faberflow/config.yaml`)

Written by `faberflow init`; regenerate with `faberflow init --force`.

```yaml
language:
  name: python                       # or go (go test -count=1 {targets}), kotlin (./gradlew, see `faberflow help android`)
  test_command: uv run python -m pytest -q -p no:cacheprovider {targets}   # the sandbox has no bare `python`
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
    max_tokens: null                 # optional output token cap per call (not supported by copilot)
    # per-agent overrides also accept reasoning_effort (openrouter only), e.g. builder: {reasoning_effort: low}
  agents: {}                         # per-agent overrides, see `faberflow help providers`
  options: {}                        # non-secret per-provider options, see `faberflow help providers`
  show_usage: true                   # show LLM token and cost totals in live progress, gates and status
  request_timeout_seconds: 120       # HTTP timeout; resets whenever the server sends bytes
  call_deadline_seconds: 900         # wall-clock cap per model call, then the step pauses (copilot: per agent run)
  max_tool_iterations: 25            # tool-loop turns per agent run; a run that only re-reads known files stops earlier
limits:
  max_fan_out: 3                     # hard ceiling of 3
  max_build_retries: 3               # times verification or review may send a task back to its builder
  max_reconcile_retries: 3
  max_build_iterations: 80           # model turns per builder run (one run owns a whole task)
  max_build_tool_calls: 150          # total executed tool calls per builder run
  max_build_active_seconds: 1500     # wall-clock cap per builder run
  max_coding_tool_calls: 60          # total executed tool calls per reconciliation run
  max_investigation_calls: 12        # reads/searches allowed without a content-changing edit
  investigation_warn_at: 8           # warn the coding agent before hitting the investigation ceiling
  max_coding_active_seconds: 300     # wall-clock cap per reconciliation run
  max_planning_investigation_calls: 40  # reads/searches the architect may make before it must answer
  planning_investigation_warn_at: 24    # warn the architect to stop reading and plan
  max_planning_active_seconds: 900   # wall-clock cap per architect run
  traceback_token_budget: 1500
  history_tokens: 24000              # recent agent history kept per model call
  working_set_tokens: 16000          # latest copy of files the agent read or edited
  planning_working_set_tokens: 48000 # same, for the architect, which reads most of the repository
  stale_worktree_hours: 24           # gc reports (never deletes) idle worktrees
recovery:
  max_reviews: 2                     # task_review calls per attempt before a human decides
  review_max_active_seconds: 90      # wall-clock cap per task_review run
  review_max_tool_calls: 8           # read-only tool calls per task_review run
  review_max_turns: 8                # model turns per task_review run
git: {base_branch: main, branch_prefix: faberflow}
sandbox: {name: faberflow, base: ubuntu@26.04, sdks: [uv], apt_packages: [git, ripgrep], mounts: []}
```

`{targets}` expands to the task's test files (Python), packages (Go) or Gradle test tasks (Kotlin) as separate argv entries; no
shell is involved. `.faberflow/project_style.md` is appended to every agent system prompt;
`.faberflow/prompts/*.md` override the packaged prompt templates.

Malformed test commands, unsupported provider parameters and credentials listed in
`language.pass_env` are rejected when the config loads.

`uv run` creates `.venv/` in every worktree. `faberflow init` adds `.venv/` to `.gitignore`.

A config written for the earlier red/green pipeline still loads: `phase_green` (else `phase_red`) is
read as `builder`, `amendment_review` as `task_review`, and the retired agents and limits
(`syntax_recovery`, `phase_refactor`, `max_red_retries`, `max_green_retries`, `max_syntax_retries`,
`amendment_approval`, `max_amendment_reviews`) are dropped, each with a warning. Edit the file to
silence it; the compatibility will be removed in a later release.
