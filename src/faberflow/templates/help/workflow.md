# Workflow: implementing a feature from scratch

A session is one feature: plan, TDD tasks, merge, docs, verification. Faberflow never writes to your
base branch; the result is an integration branch you merge yourself. See `faberflow help gates` for
the approval steps and recovery.

## 0. Prerequisites

- Host: `git`, `uv` and the `workshop` CLI (`snap install workshop`); a Go toolchain only for Go
  projects, a JDK only for Kotlin projects (`faberflow help android`).
- A project repository on the base branch (`git.base_branch`, default `main`).
  Its test suite should be green, but Faberflow tolerates pre-existing
  failures: setup records a baseline before writing any stub, and only failures
  its own stubs introduce are rejected. The final full-suite run still needs a
  fully green tree, so a pre-existing failure ends at the merge-conflict gate.
- Credentials for every provider you use (`faberflow help providers`), exported **inside the
  sandbox** where `run` executes. They are read from fixed environment variables only, never from
  the config. Use scoped keys; they are never forwarded to tests.

## 1. Set up once (host)

```bash
faberflow init                # config, style guide, prompts, docs, .gitignore entries
$EDITOR .faberflow/config.yaml .faberflow/project_style.md   # test_command, model, limits
git add -A && git commit -m "chore: faberflow init"
faberflow bootstrap           # create/launch the Workshop, link state.db, install faberflow in it
workshop shell faberflow      # enter the sandbox (or: code --folder-uri $(faberflow uri))
faberflow version             # runs inside the sandbox
```

`init` only writes Faberflow's own files; your project's language, layout and dependencies are
yours. `bootstrap` makes `faberflow` runnable in the sandbox (`faberflow help environment`); re-run
it after changing Faberflow. Confirm the test command passes in the sandbox before starting.

## 2. Start the session (sandbox)

```bash
export OPENAI_API_KEY=...     # or OPENROUTER_API_KEY / COPILOT_GITHUB_TOKEN, per llm config
faberflow run -s invoice-export -o "Export an invoice as CSV, one row per line item"
```

The session id is a slug (letters, digits, `-`, `_`; at most 64 characters) and names the branches
and worktrees. The objective is what the business analyst expands: say *what* and the observable
result, not which files to edit. Large objectives plan badly; use one reviewable change per
session. Without `-s`/`-o`, `run` asks, and later calls continue the last session.

## 3-6. Approvals, TDD and merging

`run` pauses at the human gates: plan approval, blocked tasks, merge conflicts and the final
integration check. What to check and how to recover is in `faberflow help gates`. Watch progress
with `faberflow status`; `faberflow cost` shows what the calls of a session or feature cost.

## 7. Land it (your step)

The finished work is on `<prefix>/<session>/integration`:

```bash
git merge --no-ff faberflow/invoice-export/integration   # or open a PR from that branch
faberflow gc -y                                          # drop finished worktrees
```

Branches are kept; delete them when you no longer need them. If the base branch moved meanwhile,
resolve as usual.

## 8. When something is wrong

Look at the session logs (`faberflow help logs`): `jq` for `node_error`, failing `test_run` events,
or one agent's `operation`. A "project busy" error means another mutating command is running; a
shared-state error means `state.db` is not sandbox-local (run `bootstrap`).

To recover or start over at the right granularity:

| Goal | Command |
| --- | --- |
| Unblock / retry a paused task in place | `faberflow run --resume` (or `faberflow roadmap run --resume`) |
| Wipe and restart one blocked task from scratch (keeps the session's plan and other tasks) | `faberflow reset-worktree <task_id> [-s <session>]` |
| Erase one entire session and re-plan it from `business_analyst` | `faberflow reset -s <session>` |
| Erase all sessions in the project | `faberflow reset` |
