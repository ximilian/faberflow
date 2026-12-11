# Human gates and recovery

`faberflow run` stops at four gates. Decisions are recorded in the checkpoint, so you can quit and
continue later with `faberflow run`.

## Headless gates

An external tool can drive a session without a terminal: `run --non-interactive` stops at every gate
and prints the pending gate as JSON; `run --decision <action> [--gate <name>] [--feedback-file <file>]`
answers it. Only the plan (`task_approval`) and integration gates can be answered this way; the
actions are the ones listed below for each gate, and `reject` needs feedback. The merge-conflict,
verification and blocked-task gates stay interactive (`faberflow run`, `run --resume`). See
`faberflow help commands` for the exit codes and JSON.

## 1. Plan approval

Nothing is written to the repository before this gate. Check that:

- each task is small and testable on its own, with its own `test_files`;
- `Mutates (lock)` sets of different tasks are disjoint wherever work can run in parallel (tasks
  sharing a file run one after another, at most 3 at once);
- every symbol shared between tasks appears under *Interface contracts* (one contract per module,
  with its documentation, imports and exports; Faberflow builds the stub modules on the
  `<prefix>/<session>/setup` branch after approval);
- no build, dependency or CI file is touched (those are human-owned);
- the *Test plan* lists, for every task, the cases its tests must implement: each case (`T1-…`)
  covers an acceptance criterion (`AC1` is the task's first) and, where the outcome has one, the
  exact `expected` literal. Check the expected values: tests are written to them, and only you can
  change them later. Rejected cases and your guidance go back to the test planner.

The test plan is produced by `test_planner` after the architect and checked automatically (every
criterion covered, no unknown criterion, no placeholder text); invalid plans are retried up to
three times. If none is valid, the gate shows the plan without test cases and only offers `reject`
(re-plan with guidance) or `abort`.

`reject` asks the architect again with your feedback; `abort` ends the session. Plans with missing
contracts, stubs that are not a single not-implemented declaration, or modules that fail the
static (Python) or compile (Go) check are sent back to the architect automatically; so are
content-free plans whose tasks have a placeholder title or description, no acceptance criteria, or
files named after a stand-in (`tests/test_placeholder.py`), because a model that ran out of budget
otherwise returns one schema-shaped task that no agent can execute. A facade task (a Python
`__init__.py`) that does not depend on every task writing a module in its package is sent back
too: its tests reach those implementations, so run in parallel it could only block on their
stubs. A missing Go
toolchain or `go.mod` (or, for Kotlin, a missing JDK or parser helper) stops planning with an error instead; fix it and resume. An architect run
that spends its exploration budget (see `limits.max_planning_*` in `faberflow help config`) and
answers with stand-in text gets one tool-less retry, fed the files it read, without using up a
plan attempt. After three invalid plans the gate offers `retry` (with guidance) or `abort`; the
plan is then empty, so name the files and tasks you want in the guidance. A plan whose stubs break
the existing suite is sent back with the approved plan attached, to be revised rather than redone.

## 2. Blocked tasks (TDD runs unattended until then)

One builder agent owns each task in its own worktree
(`.faberflow/worktrees/<session>/<task>`): it writes the tests, implements the modules and
refactors in one run, then deterministic checks and an independent review decide whether the work
is done. Watch it with `faberflow status`. The live progress line shows the attempts already spent
against their ceilings (`↻ b2/3 · r1/2`: builds sent back, reviews used), so a task approaching a
limit is visible before it blocks. When the table shows blocked tasks, `faberflow run --resume`
lists them and shows the builder's scratchpad (progress, decisions, roadblocks) beside the reason:

| Blocker | What to do |
| --- | --- |
| Sent back to the builder N times and still failing | The reason names the last failed check (syntax, interface, case coverage, failing tests, or a review rejection) with its output. Inspect the worktree and the scratchpad. `retry` with guidance, or fix the code yourself and `resume` (it is re-verified, with fresh budgets), or `abort` |
| The builder reported an `environment` roadblock | For a missing dependency or broken toolchain, repair the environment and `resume`, or `retry` with guidance. If a tracked file outside the task needs a fix (for example a shared `conftest`, a missing resource, or an old test that pins a value the task changes), `resume` and `reset-worktree` cannot work, because the task cannot write it. If no task should own that file, commit the fix on the base branch, sync it into the task (see *Syncing base-branch fixes* below) and `resume`. If a task should own it, `replan` (see *Re-planning* below). |
| The builder reported a `plan` roadblock | The approved plan or a contract cannot be built as written (for example an expected value that contradicts its criterion, or an interface that cannot tell apart two outcomes a criterion needs). `retry` with guidance if the builder can settle it inside its own files; otherwise choose `replan` so the architect fixes the plan (see *Re-planning* below). Other independent tasks keep running |
| Tests do not match the approved test plan | A planned case has no test tagged with it (Python `@pytest.mark.case("T1-…")`, Go `t.Run("T1-…", …)`, Kotlin `@Tag("T1-…")`), or a tag names a case the plan does not have. The builder is told each time; if it keeps failing, `retry` with guidance, or tag the tests yourself and `resume` |
| Files outside the task changed | Something wrote a file the task does not own (the reason names it). If it was a stray write, revert it and `resume`. If the task genuinely needs that file changed, reverting just blocks it again: choose `replan` so the revised plan gives the file to a task |
| Task review could not conclude (allowance spent, no verdict, run failed) | `resume` accepts the commit shown in the evidence. If the task worktree or its HEAD changed, it goes through verification and review again. `retry` sends it back to the builder with your guidance. |
| Model output hit token limit (`output_truncated`) | The model exhausted `max_tokens` (often in reasoning tokens) before calling a tool or completing. Raise `llm.default.max_tokens` (or the agent's `max_tokens`) or `retry` with narrower guidance |
| Test command could not start (or the Python toolchain/pytest is missing), or tests changed the repository | Fix the environment, `language.test_command` or the stray changes; `resume` re-runs only that verification. A start failure stops the whole run with exit code 1 and no new tasks start; tasks that were still going stop before their next agent call (`halted`). After the fix, `faberflow run --resume` and pick *Resume all* |
| Accepted dependency commits cannot merge | In the dependant task worktree, run `git merge <commit>` with the SHA shown in the blocker, resolve the conflict and commit it. Then `resume` re-runs dependency setup; `abort` ends the task. No agent has run for this task yet. |
| Agent run interrupted (timeout, crash) | Inspect the edits it left; `retry` authorizes exactly one new attempt |
| Provider rejected the request before any tool ran (HTTP 4xx) | The gate shows the status and a redacted body excerpt. Only `retry` is offered: the worktree is unchanged, so the same call runs again without authorization. Fix the cause (model name, parameters, `llm.options`) first, or `abort` |

When a run stops with blocked tasks, `faberflow doctor -s <session>` reads the logs and state and
reports likely causes with a fix for each (read-only, no LLM).

A task whose `depends_on` tasks have not completed stays pending. If a dependency fails or is aborted,
its dependants never start and the session aborts at reconciliation.

Infrastructure pauses are rebuilt from child checkpoints when you restart Faberflow. A `halted`
sibling therefore remains paused until every task whose test command could not run has been
re-verified.

If the builder's own `run_tests` cannot start or changes the worktree, the tool loop stops
immediately. Inspect and restore any test side effects, or fix the environment, then `resume`.
Faberflow reruns the same selected test files before restarting the builder. An ordinary failing
assertion goes back to the builder as feedback; it does not spend a build retry at this step.

To discard a blocked task's worktree, branch and thread and re-run that task from scratch without
losing the session's approved plan or other tasks, run `faberflow reset-worktree <task_id> [-s <session>]`
and then `faberflow run`. This clears the task's scratchpad and pending roadblock but keeps its audit
log. The task's branch and uncommitted work are kept first on `<branch_prefix>-archive/<session>/<task_id>/<n>`
(the command prints it); cherry-pick from there to reuse any of it. Use `retry` instead to keep the builder's notes. (By contrast, `faberflow reset -s <session>` erases the whole session and
restarts from `business_analyst`.) An aborted task aborts the session.

### Suspending instead of aborting

Every interactive prompt (plan, integration, verification, merge conflict and blocked task) ends with
`suspend`. It exits without a decision: the worktree, checkpoint and scratchpad stay as they are, so you
can inspect or commit in the worktree and come back with `faberflow run` (gates) or `faberflow run
--resume` (blocked tasks). `abort` cannot be resumed; use `suspend` to stop and continue later.
Ctrl-C does the same. `suspend` is only a menu entry: `--decision` does not accept it.

### Syncing base-branch fixes

Task worktrees start from the base branch as it was when the session was planned, so a fix you
commit there later does not reach them by itself. While execution is blocked, bring it into the
blocked tasks you choose without re-planning:

- `faberflow run --resume`, pick the task and choose `sync-base` (the prompt returns so you can
  then `resume` it); or
- `faberflow sync-base [<task_id>...] [-s <session>]` (no task id: every blocked task).

For each task, the base branch's current commit is merged into the task's start (so the scope and
interface checks treat the fix as part of the starting point, not as the task's change) and then
into the task branch. The builder's committed and uncommitted work and its notes are kept. The base
branch is never written, and syncing twice is a no-op. Nothing is approved: choose `resume` or
`retry` for each synced task afterwards, and it is verified and reviewed as usual.

Only commits count: uncommitted edits on the base branch are not synced. `sync-base` is not
offered for infrastructure pauses, dependency-merge pauses or interrupted agent runs. Only tasks
paused at the blocker gate can be synced. Finished tasks keep their approved commit;
tasks that depend on a synced task receive the fix when they merge it. A merge conflict in a file
the task owns, or with its uncommitted edits, leaves the task unchanged and is reported; resolve it
(or `replan`) instead.

### Re-planning

A task can be blocked by the plan itself: a contract it cannot change, a criterion its dependencies
cannot support, a file no task owns. `resume` and `retry` keep that plan, so they block again.
For these blockers (`plan` and `environment` roadblocks, and checks that used up their retries),
`faberflow run --resume` also offers `replan`:

1. You can add guidance for the architect. The blocker's reason is always passed on.
2. Every worktree of the session (tasks, setup, integration) is archived on
   `<prefix>/<session>/superseded/r<N>/<name>`, uncommitted work included, and the task threads
   are dropped. The base branch is never written. New commits on it are picked up, so a fix you
   committed there is planned on.
3. The architect revises the approved plan, and the test planner plans the tasks again. Test plans
   of tasks whose specification is unchanged are kept as they were.
4. The plan gate shows a *Re-plan* column for each task:
   - **keep**: the task had finished, and its files, criteria, signatures, mocks, contracts,
     test plan and dependencies are unchanged. Its dependencies are kept too. Its accepted files
     are replayed onto the revised tree and re-verified (scope, interface, case coverage, tests,
     stub control) without an agent or a new review. If verification fails, the builder fixes it.
   - **rebuild**: the builder starts on the revised contracts and is shown its previous attempt's
     files as a starting point.
   - **new**: the task did not exist in the superseded plan.

Approving starts execution as usual. Rejecting sends the plan back with your feedback, and the
superseded work stays available.

## 3. Merge-conflict gate

Competing edits to the same declaration, failing integration tests after three
reconciliation attempts, or a paused verification stop here. The panel names the
files and the integration worktree (`.faberflow/worktrees/<session>/_integration`).
Resolve and commit there (merge the accepted task commit shown), then `resume`. For an
interrupted agent choose `retry`.

When the failing tests belong to a task still in the merge queue, the panel says
so instead: reconciliation may only write modules of merged tasks, so those
files are out of its reach. Merge the listed commits, then `resume`; no
reconciliation attempt is spent on it.

A plan whose stubs break an existing test never reaches this gate. Setup runs
the suite before committing, and sends such a plan back to the architect with
the offending tests listed (`faberflow help workflow`).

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
| Dependency branches cannot merge | Re-runs dependency setup after the manual merge is committed | Refused: dependency setup never calls an agent |
| An agent run started but never completed | Refused | Authorizes one new attempt on the current worktree |
