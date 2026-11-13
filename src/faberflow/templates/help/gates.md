# Human gates and recovery

`faberflow run` stops at four gates. Decisions are recorded in the checkpoint, so you can quit and
continue later with `faberflow run`.

## 1. Plan approval

Nothing is written to the repository before this gate. Check that:

- each task is small and testable on its own, with its own `test_files`;
- `Mutates (lock)` sets of different tasks are disjoint wherever work can run in parallel (tasks
  sharing a file run one after another, at most 3 at once);
- every symbol shared between tasks appears under *Interface contracts* (one contract per module,
  with its documentation, imports and exports; Faberflow builds the stub modules on the
  `<prefix>/<session>/setup` branch after approval);
- no build, dependency or CI file is touched (those are human-owned).

`reject` asks the architect again with your feedback; `abort` ends the session. Plans with missing
contracts, stubs that are not a single not-implemented declaration, or modules that fail the
static (Python) or compile (Go) check are sent back to the architect automatically; so are
content-free plans whose tasks have a placeholder title or description, no acceptance criteria, or
files named after a stand-in (`tests/test_placeholder.py`), because a model that ran out of budget
otherwise returns one schema-shaped task that no agent can execute. A facade task (a Python
`__init__.py`) that does not depend on every task writing a module in its package is sent back
too: its tests reach those implementations, so run in parallel it could only block on their
stubs. A missing Go
toolchain or `go.mod` stops planning with an error instead; fix it and resume. An architect run
that spends its exploration budget (see `limits.max_planning_*` in `faberflow help config`) and
answers with stand-in text gets one tool-less retry, fed the files it read, without using up a
plan attempt. After three invalid plans the gate offers `retry` (with guidance) or `abort`; the
plan is then empty, so name the files and tasks you want in the guidance. A plan whose stubs break
the existing suite is sent back with the approved plan attached, to be revised rather than redone.

## 2. Blocked tasks (TDD runs unattended until then)

Each task goes red, green, refactor in its own worktree
(`.faberflow/worktrees/<session>/<task>`). Watch it with `faberflow status`. The live progress line
shows the attempts already spent against their ceilings (`↻ g2/5 · s1/3`), so a task approaching a
limit is visible before it blocks. When the table shows blocked tasks, `faberflow run --resume`
lists them:

| Blocker | What to do |
| --- | --- |
| Red rejected / green attempts exhausted / syntax ceiling | Read the reason and inspect the worktree. `retry` with guidance, or fix the code yourself and `resume` (it is re-verified), or `abort` |
| Red rejected: tests reach not-implemented stubs of modules the task does not own | The tests exercise another task's work, which no change in this task can finish. `retry` asking for tests of the owned modules only, or merge the owning task's completed branch into the task worktree, commit, and `resume`. If the task really needs that work, the plan is missing a `depends_on` |
| PhaseGreen reports a defective test | The agent called `report_test_defect`: a test contradicts the task's acceptance criteria and it may not edit tests. When `recovery.test_defects: automatic` is set in `.faberflow/config.yaml`, Faberflow runs an independent failure review and one bounded test-only repair in a disposable worktree; otherwise fix the test (or the acceptance criteria) in the task worktree, commit it, then `resume` |
| PhaseGreen edited nothing twice, stopped at the investigation limit, or the same failure repeated | If the tests still fail on the untouched stubs (`NotImplementedError`), the agent never reached the writing step: check its log for repeated fruitless searches, raise `llm.max_tool_iterations` or `limits.max_investigation_calls`, or implement the owned modules yourself and `resume`. Otherwise Faberflow runs an independent read-only failure review (`failure_review`) and includes its verdict (`implementation_issue`, `suspected_test_defect`, `dependency_or_ownership`, `environment_issue`, or `inconclusive`) in the blocker message; inspect the worktree against the acceptance criteria, fix whichever is wrong, then `resume` |
| Model output hit token limit (`output_truncated`) | The model exhausted `max_tokens` (often in reasoning tokens) before calling a tool or completing. Raise `llm.default.max_tokens` (or the agent's `max_tokens`) or `retry` with narrower guidance |
| Test command could not start (or the Python toolchain/pytest is missing), or tests changed the repository | Fix the environment, `language.test_command` or the stray changes; `resume` re-runs only that verification. A start failure stops the whole run with exit code 1 and no new tasks start; tasks that were still going stop before their next agent call (`halted`). After the fix, `faberflow run --resume` and pick *Resume all* |
| Completed dependency branches cannot merge | In the dependant task worktree, run `git merge <dependency-branch>`, resolve the conflict and commit it. Then `resume` re-runs dependency setup; `abort` ends the task. No agent has run for this task yet. |
| Agent run interrupted (timeout, crash) | Inspect the edits it left; `retry` authorizes exactly one new attempt |
| Provider rejected the request before any tool ran (HTTP 4xx) | The gate shows the status and a redacted body excerpt. Only `retry` is offered: the worktree is unchanged, so the same call runs again without authorization. Fix the cause (model name, parameters, `llm.options`) first, or `abort` |

When a run stops with blocked tasks, `faberflow doctor -s <session>` reads the logs and state and
reports likely causes with a fix for each (read-only, no LLM).

A task whose `depends_on` tasks have not completed stays pending. If a dependency fails or is aborted,
its dependants never start and the session aborts at reconciliation.

Infrastructure pauses are rebuilt from child checkpoints when you restart Faberflow. A `halted`
sibling therefore remains paused until every task whose test command could not run has been
re-verified.

To discard a blocked task's worktree, branch and thread and re-run that task from scratch without
losing the session's approved plan or other tasks, run `faberflow reset-worktree <task_id> [-s <session>]`
and then `faberflow run`. (By contrast, `faberflow reset -s <session>` erases the whole session and
restarts from `business_analyst`.) An aborted task aborts the session.

## 3. Merge-conflict gate

Competing edits to the same declaration, failing integration tests after three
reconciliation attempts, or a paused verification stop here. The panel names the
files and the integration worktree (`.faberflow/worktrees/<session>/_integration`).
Resolve and commit there (merge the task branch), then `resume`. For an
interrupted agent choose `retry`.

When the failing tests belong to a task still in the merge queue, the panel says
so instead: reconciliation may only write modules of merged tasks, so those
files are out of its reach. Merge the named task branches, then `resume`; no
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
