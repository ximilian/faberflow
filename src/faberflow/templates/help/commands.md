# Command reference

`faberflow --help` and `faberflow <command> --help` print the same options. Commands marked *host*
run on your machine, *sandbox* commands inside the Workshop, *any* in either. Mutating commands
(`run`, `gc`, `reset`, `reset-worktree`, `sync-base`, `roadmap run`) take the project lock; a second one fails with a
"project busy" error.

`--session/-s <id>` is shared by several commands: a session id (letters, digits, `-`, `_`; at most
64 characters). When omitted, the last session used in this project (`.faberflow/session`) applies.

| Command | Option / argument | Default | Effect |
| --- | --- | --- | --- |
| `init` (host) | `-l, --language python\|go\|kotlin` | `go` if `go.mod` exists, `kotlin` if `settings.gradle(.kts)` exists, else `python` | Language driver written to the config (test command, sandbox SDKs) |
| | `--name <name>` | directory name | Project name for the config and README |
| | `--force` | off | Overwrite existing Faberflow files (config, style guide, prompts, docs, README); `.gitignore` entries are added either way |
| `bootstrap` (host) | none | | Write `.workshop/<name>.yaml` if missing, launch/start the Workshop, apply `sandbox.mounts`, install `sandbox.apt_packages`, link `.faberflow/state.db` to sandbox storage, install Faberflow in the sandbox (`faberflow help environment`), report orphaned worktrees. Safe to repeat; re-run it to push a newer Faberflow into the sandbox |
| `install` (host) | none | | Install this Faberflow build into a running sandbox only; no launch, mounts, apt or state linking. Fails if the sandbox is not running (run `bootstrap` first) |
| `uri` (host) | `-H, --host, --ssh` | off | Print the VS Code Remote-SSH folder URI (`vscode-remote://ssh-remote+<hostname>/project`) of the running sandbox, or with `--ssh` / `--host` / `-H` only the sandbox SSH hostname (`<workshop>.<project>.wp`) |
| `shell` (host) | none | | Open `workshop shell` for the configured sandbox of the project containing the current directory (any subfolder works). Fails if the sandbox is not running (run `bootstrap` first); exits with the shell's exit code |
| `run` (sandbox) | `-s, --session <id>` | last session, else asked | Session to start or continue |
| | `-o, --objective <text>` | asked for a new session | Feature goal for a new session |
| | `--objective-file <file>` | | Read the objective of a new session from a UTF-8 file (at most 64 KiB, not empty). Cannot be combined with `-o`; fails if the session already exists |
| | `--non-interactive` | off | Never prompt (not even for a missing session id or objective). Runs to the next stop, prints the `status --json` document on stdout (human output goes to stderr) and exits with the code of the stop (table below). Gates are never answered |
| | `--decision <action>` | | Answer the pending `task_approval` or `integration` gate without a prompt, then drive as `--non-interactive`. Needs an existing session; implies `--non-interactive`. The action must be in the gate's `allowed_actions`, else exit 2 and nothing changes |
| | `--gate <name>` | | With `--decision`: exit 2, nothing changed, unless this is the pending gate (guards against answering a stale gate) |
| | `--feedback-file <file>` | | With `--decision`: UTF-8 feedback (at most 64 KiB); required for `reject` and `retry` |
| | `--resume` | off | List blocked task threads and resume / retry / replan / abort one, or `suspend` to leave it untouched (`replan` revises the plan and keeps unchanged finished tasks; see `faberflow help gates`); with several environment-blocked tasks, also *Resume all*. `run` exits 1 when tests cannot run |
| `status` (sandbox) | `-s, --session <id>` | last session | Active node, pending approvals, per-task table. The Usage line shows the session total, then tasks and planning/docs (logs-based; see `cost` for the ledger) |
| | `--json` | off | Print one versioned JSON document instead (`schema`, `session_id`, `objective`, `phase`, `active_node`, `stop`, `gate`, `integration`, `tasks`, `usage`); read-only |
| `sessions` (sandbox) | none | | List all sessions in `state.db` (`*` marks the current session), their phase, active node, task counts and objective |
| `cost` (any) | `-s, --session <id>` | last session | Billed LLM cost of one session from the ledger: one row per task (build, review, other phases), plus calls, tokens, cached reads and failed operations; rows add up to the total. Without a task it lists "(not in a task)" for planning and docs |
| | `--all` | off | Every session in the ledger, instead of one (cannot be combined with `-s`) |
| | `--by <view>` | `task` | Group by `task`, `phase`, `agent`, `model` or `invocation` (one `faberflow` process, i.e. a run or a resume) |
| | `--cumulative` | off | Add a running-total column, in the order the tasks started |
| | `--roadmap` | off | Per-feature view of every roadmap: status, cost, running total from the start of the milestone, the phase and model split, and a rough projection of the remaining cost. Takes no `-s`, `--all`, `--by` or `--cumulative`; needs the sandbox |
| | `--file <file>` | every roadmap | With `--roadmap`: report on this roadmap file only |
| | `--format <table\|json\|csv>` | `table` | Output format. `json` and `csv` carry every column, including the provider's `upstream_cost_usd` as reported |
| | `-o, --output <file>` | stdout | Write `json` or `csv` to this file (an existing file is overwritten) |
| `doctor` (sandbox) | `-s, --session <id>` | last session | Check the latest run for problems (retries exhausted, tests that cannot run, provider errors, conflicts, stray worktrees) and print a fix for each, with the worktree the fix belongs in when it is a file edit. Read-only: takes no lock and calls no LLM. Exit code `0` even when it reports problems |
| | `--task <id>` | all tasks | Only report findings of this task |
| | `--all-runs` | off | Read the logs of every run of the session, not only the latest one (a run is one CLI process) |
| | `--export` | off | Also write a Markdown report to `.faberflow/logs/<session>/doctor-<UTC time>.md` (owner-only) and print its full path, to paste into a chat or give to an external agent. Excludes prompts, model replies, file contents and raw test output; credentials are redacted and home and project paths shortened. Review it before sharing |
| | `-o, --output <file>` | | Export to this file instead (implies `--export`; refuses to overwrite); `-` prints the report to stdout |
| `docs` (sandbox) | `-s, --session <id>` | last session | Render the session's integration `docs/architecture.md` if present, else the project's; diagrams use `mermaid-ascii` if installed |
| | `--diagrams-only` | off | Render only the Mermaid diagrams |
| `gc` (sandbox) | `-y, --yes` | off | Skip the confirmation prompt |
| | `--discard-dirty` | off | Also remove orphaned worktrees with uncommitted or unknown changes |
| `reset-worktree` (sandbox) | `<task_id>` | required | Task whose worktree, branch, thread, scratchpad and pending roadblock are discarded; its work is first kept on `<prefix>-archive/<session>/<task>/<n>` branches |
| | `-s, --session <id>` | last session | Session the task belongs to |
| | `-y, --yes` | off | Skip the confirmation prompt |
| `sync-base` (sandbox) | `[task_id...]` | every blocked task | Blocked tasks that receive the base branch's current commit (merged into their start and branch; work and notes kept). Exit code 1 if any task could not be synced |
| | `-s, --session <id>` | last session | Session the tasks belong to |
| `reset` (sandbox) | `-s, --session <id>` | all sessions | Erase only `<id>` (its worktrees, branches, checkpoints, operation journal entries, logs and matching session pointer) instead of all sessions. Uncommitted worktree changes are first kept on `<prefix>-archive/<session>/<worktree>/<n>` branches, which `reset` never deletes |
| | `-y, --yes` | off | Erase all sessions (or `--session`): worktrees, `faberflow/*` branches, `state.db` (with WAL/SHM), the operation journal, logs and the session pointer, so the next `run` starts fresh. Keeps config, roadmap, prompts, the base branch and the `state.db` link. Asks for confirmation unless `--yes` |
| `version` (any) | none | | Print the version (with the git commit hash on development builds) |
| `help` (any) | `[topic or command...]` | overview | Show this guide; a topic name shows that topic, a command name shows its `--help`. Topics win over command names (`help roadmap` is the topic; use `roadmap --help` for the group) |
| `roadmap init` (any) | `[file]` | `.faberflow/roadmap.yaml` | Where to write the template; only `.faberflow/roadmap*.yaml` is discovered by `roadmap status` and the default `roadmap run`, other names print a hint |
| | `--force` | off | Overwrite an existing file |
| `roadmap schema` (any) | `-o, --output <file>` | stdout | Write the JSON Schema to a file |
| `roadmap check` (any) | `[file]` | `.faberflow/roadmap.yaml` | Roadmap to validate |
| `roadmap status` (sandbox) | `[file]` | every `.faberflow/roadmap*.yaml` | Roadmap to report on (one file restricts the report to it) |
| | `--details` | off | Also list every feature of every milestone (ignored with `[file]`, which already lists features) |
| `roadmap run` (sandbox) | `[file]` | `.faberflow/roadmap.yaml` | Roadmap whose next feature runs |
| | `--resume` | off | Unblock a paused task in the feature in progress (same as `faberflow run --resume`) |
| `completion install` (any) | `[shell]` | detected shell | Install tab completion (`bash`, `zsh`, `fish`, `powershell`, `pwsh`); restart the shell afterwards |
| `completion show` (any) | `[shell]` | detected shell | Print the completion script instead of installing it |

## Headless exit codes and status JSON

`run --non-interactive` and `run --decision` print exactly the `status --json` document and exit with:

| `stop` | Exit | Meaning |
| --- | --- | --- |
| `finished` | 0 | Session completed; the integration branch is at the verified commit |
| `gate` | 10 | Waiting at a gate; `gate.name` is `task_approval`, `integration`, `merge_conflict` or `verification` |
| `blocked` | 11 | Tasks are blocked; a person runs `faberflow run --resume` |
| `environment` | 12 | Tests cannot run; fix the environment, then `run --resume` |
| `aborted` | 13 | The session was aborted |
| (none) | 1 / 2 | Error / usage error (no JSON); a rejected `--decision` is a usage error |

`gate.headless` is true for `task_approval` and `integration`, the only gates `--decision` answers;
`merge_conflict` and `verification` are informational and need an interactive `run`. `gate.payload`
holds the plan and test plans (with `plan_diagnostics`) for `task_approval`, and the branch,
worktree, verified commit and merged tasks for `integration`. `phase` is the session phase
(`planning`, `awaiting_approval`, `executing`, `reconciling`, `documenting`, `awaiting_integration`,
`completed`, `aborted`). Free text taken from tool output is redacted; credentials are never included.
If a run dies after recording a decision, rerunning `run --non-interactive` continues it without
applying it again.

## Shell completion

Run `faberflow completion install` once. Tab completes commands, options and help topics anywhere. In a project, it also completes session ids
(`--session/-s`, `reset --session`), task ids (`reset-worktree <task_id>`, `sync-base`, `doctor --task`) and the
words after `help`. Sessions and tasks come from `.faberflow/logs/` and `.faberflow/worktrees/`, so they
work outside the sandbox too. Tasks belong to the `--session` typed before them, else to the last session.

Exit codes: `0` success, `1` an expected error (configuration, session, git, provider, lock), `2`
invalid usage.
