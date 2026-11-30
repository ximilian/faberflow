# Trust model

Workshop is the only isolation boundary: Faberflow, its state and the tests it runs share the
sandbox and its user. Inside it:

- **Agent tools** are restricted by a trusted, per-role `AccessPolicy` built from the approved plan:
  the architect and test planner are read-only, the builder writes only its declared test files
  and its `mutates_modules` (it cannot finish a task by itself: deterministic checks, a stub
  control and an independent read-only review decide, and a roadblock hands control to a human),
  reconciliation only the merged tasks' modules, the technical writer only
  `README.md` and `docs/**/*.md`. Build/dependency/CI configuration and hidden paths are
  human-owned. Missing policies deny writes.
- **Actual changes** are checked with `git status` before every commit, so out-of-band edits block
  the task instead of being committed. Every verification run also snapshots HEAD, the index and
  every tracked or non-ignored file before and after the tests: any persistent change (even to a
  task-owned file) pauses the step and is kept for inspection. Ignored artifacts such as caches are
  allowed. This observes command boundaries; it does not stop tests from touching files and
  restoring them, or from reaching outside the repository.
- **Executed code is not sandboxed from Faberflow.** Tests and formatters run with an allow-listed
  environment (no provider credential is ever forwarded), bounded output and runtime, and
  process-group cleanup, but they can still read anything the sandbox user can. Keep Workshop mounts
  minimal, don't forward SSH agents or cloud credentials, and use scoped LLM keys.
- One mutating command (`run`, `gc`, `reset-worktree`, `roadmap run`) may hold the project lock at
  a time.
- The base branch is never written: stubs go on the session setup branch after approval.
- **The builder's memory and reports** (scratchpad, roadblock) are written through its own tools to
  paths the graph chooses, outside the worktree; the model supplies content only, sections are
  size-bounded, and the scratchpad is treated as the builder's own untrusted notes when it is shown
  to the reviewer or at the gate.
