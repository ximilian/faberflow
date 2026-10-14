# Human gates and recovery

`faberflow run` stops at four gates. Decisions are recorded in the checkpoint, so you can quit and
continue later with `faberflow run`.

## 1. Plan approval

Nothing is written to the repository before this gate. Check that:

- each task is small and testable on its own, with its own `test_files`;
- `Mutates (lock)` sets of different tasks are disjoint wherever work can run in parallel (tasks
  sharing a file run one after another, at most 3 at once);
- every symbol shared between tasks appears under *Interface contracts* (these get stubbed on the
  `<prefix>/<session>/setup` branch after approval);
- no build, dependency or CI file is touched (those are human-owned).

`reject` asks the architect again with your feedback; `abort` ends the session. After three invalid
plans the gate offers `retry` (with guidance) or `abort`.

## 2. Blocked tasks (TDD runs unattended until then)

Each task goes red, green, refactor in its own worktree
(`.faberflow/worktrees/<session>/<task>`). Watch it with `faberflow status`. When the table shows
blocked tasks, `faberflow run --resume` lists them:

| Blocker | What to do |
| --- | --- |
| Red rejected / green attempts exhausted / syntax ceiling | Read the reason and inspect the worktree. `retry` with guidance, or fix the code yourself and `resume` (it is re-verified), or `abort` |
| Test command could not start, or tests changed the repository | Fix the environment, `language.test_command` or the stray changes; `resume` re-runs only that verification |
| Agent run interrupted (timeout, crash) | Inspect the edits it left; `retry` authorizes exactly one new attempt |

`faberflow reset-worktree <task>` wipes a task and restarts it. An aborted task aborts the session.

## 3. Merge-conflict gate

Competing edits to the same declaration, failing integration tests after three reconciliation
attempts, or a paused verification stop here. The panel names the files and the integration
worktree (`.faberflow/worktrees/<session>/_integration`). Resolve and commit there (merge the task
branch), then `resume`. For an interrupted agent choose `retry`.

## 4. Integration gate

Faberflow shows the **verified commit** (docs updated, full suite green). Run your manual
end-to-end checks in the integration worktree, then `approve`. Any change to that worktree sends it
back to verification, so the approved commit is exactly the one you tested.

## What a pause means

A pause records its cause and the exact step to return to, so resuming re-runs that step only:

| Pause | Resume | Retry |
| --- | --- | --- |
| Test command could not start (missing binary, cwd, permissions, resources) | Re-runs the same verification; retry budgets untouched | Refused: an agent cannot fix the environment |
| The test run changed the repository it was verifying | Re-runs the same verification once the tree is restored | Runs the phase's agent again |
| An agent run started but never completed | Refused | Authorizes one new attempt on the current worktree |
