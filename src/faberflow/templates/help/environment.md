# Environment and paths

| Name | Where | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `COPILOT_GITHUB_TOKEN` / `GH_TOKEN` / `GITHUB_TOKEN` | sandbox | Provider credentials (`faberflow help providers`); never forwarded to tests |
| `FABERFLOW_ALLOW_SHARED_STATE=1` | any | Allow `state.db` on a shared mount (used by the test suite; unsafe otherwise) |
| `~/.local/state/faberflow/<project>-<hash>/` | sandbox | Sandbox-local storage holding `state.db`; `.faberflow/state.db` is a symlink into it |
| `.faberflow/vendor/` | host, sandbox (`/project/.faberflow/vendor/`) | Wheel of a Faberflow source checkout built by `bootstrap`; gitignored |
| `~/.local/bin/faberflow` | sandbox | Executable installed by `uv tool install`; on the login shell's `PATH` |
| `XDG_CACHE_HOME` | any | Cache location for the built Go `go/ast` helper and the Kotlin parser helper |
| `FABERFLOW_KTAST_LIBS` | any | Directory with the pinned Kotlin compiler jars, to build the Kotlin helper offline |
| `JAVA_HOME`, `ANDROID_HOME`, `ANDROID_SDK_ROOT`, `GRADLE_USER_HOME`, `GRADLE_OPTS` | sandbox | Forwarded to test commands (`faberflow help android`) |

## Project files

| Path | Purpose |
| --- | --- |
| `.faberflow/config.yaml` | Configuration (`faberflow help config`) |
| `.faberflow/project_style.md` | Style guide appended to every agent system prompt |
| `.faberflow/prompts/*.md` | Overrides of the packaged agent prompts |
| `.faberflow/roadmap.yaml` | Default roadmap (`faberflow help roadmap`) |
| `.faberflow/roadmap*.yaml` | Further milestones; `roadmap status` reports on all of them, ordered by file name |
| `.faberflow/session` | Last session id used |
| `.faberflow/worktrees/<session>/` | Task and `_integration` worktrees |
| `.faberflow/logs/<session>/` | Audit trail (`faberflow help logs`); erased by `reset` |
| `.faberflow/cost/ledger.jsonl` | Cost ledger, one line per billed LLM call (`faberflow help logs`); kept by `reset`, gitignored |

## Faberflow in the sandbox

`faberflow bootstrap` installs the Faberflow that runs it into the sandbox with
`uv tool install --force --reinstall`, then runs `faberflow version` in a login shell to prove it is
on `PATH`. Which build is installed depends on how the host Faberflow was installed:

| Host install | Sandbox gets | Typical use |
| --- | --- | --- |
| Source checkout (`uv run faberflow`, `uv tool install --editable .`) | A wheel built with `uv build --wheel` into `.faberflow/vendor/`, installed from `/project/.faberflow/vendor/` | Developing Faberflow: edit, then re-run `faberflow bootstrap` |
| Any other install (`uv tool install faberflow`, `pip`) | The same release (`faberflow==<host version>`) from the package index | Using a released Faberflow |

The `copilot` extra is added when any agent in `llm` uses the `copilot` provider. The host needs
`uv` to build the wheel; the sandbox needs network access for the index and for the dependencies.
The wheel is rebuilt and reinstalled on every `bootstrap` or `install` and stamped with the git
commit hash (`faberflow version` prints `0.1.0.<hash>`). Nothing is installed into your project's
environment.
