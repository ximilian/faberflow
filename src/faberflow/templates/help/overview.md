# Faberflow

Deterministic, config-driven SDLC pipeline. Faberflow plans a feature with LLM agents, pre-stubs
shared interfaces, runs a strict TDD loop per task in isolated git worktrees (at most 3 in
parallel), merges the results with an AST-aware structural merge and keeps the docs in sync. It
runs inside a Canonical Workshop sandbox. It never writes to your base branch: the result is an
integration branch that you merge yourself.

## Typical session

| Where   | Command                             | Purpose                                                   |
| ------- | ----------------------------------- | --------------------------------------------------------- |
| host    | `faberflow init`                    | Scaffold `.faberflow/` (config, style guide, prompts, docs) |
| host    | `faberflow bootstrap`               | Create the Workshop, link sandbox-local state, install Faberflow in it |
| host    | `faberflow install`                 | Reinstall this Faberflow build into the running sandbox only |
| host    | `faberflow uri`                     | Print the VS Code Remote-SSH URI (or `--ssh` hostname) of the sandbox |
| host    | `faberflow completion install`      | Install tab completion for commands, sessions and tasks   |
| sandbox | `faberflow run -s <id> -o "<goal>"` | Plan, approve, run TDD, merge, verify                     |
| sandbox | `faberflow sessions`                | List all sessions and their phase                         |
| sandbox | `faberflow status`                  | Active node, pending approvals, per-task table            |
| sandbox | `faberflow run --resume`            | Unblock a paused task                                     |
| sandbox | `faberflow reset-worktree <task>`   | Wipe and restart a single blocked task (keeps the plan)   |
| sandbox | `faberflow reset -s <id>`           | Erase one session (or omit `-s` to erase all sessions)    |
| host    | `git merge --no-ff <prefix>/<id>/integration` | Land the result yourself                        |
| sandbox | `faberflow gc -y`                   | Drop worktrees of finished sessions                       |

*host* commands run on your machine; *sandbox* commands run inside `workshop shell <name>`.

## Help topics

Run `faberflow help <topic>`:

| Topic | What it covers |
| --- | --- |
| `workflow` | Set up a project and implement a feature, step by step |
| `gates` | Human gates and how to recover from blocked or paused steps |
| `roadmap` | Run a milestone of several features |
| `android` | Kotlin and Android projects (Gradle, JUnit, apt toolchain) |
| `commands` | Every command, option and default |
| `environment` | Environment variables, paths and the sandbox install |
| `config` | The `.faberflow/config.yaml` reference |
| `providers` | LLM providers, models and credentials |
| `trust` | What agents may touch and what is not sandboxed |
| `logs` | The session audit trail and how to query it |

`faberflow help <command>` (for example `faberflow help roadmap run`) shows that command's
`--help`. `faberflow --help` lists all commands.
