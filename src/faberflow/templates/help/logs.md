# Logs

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
| `node_start` / `node_end` / `node_error` | every graph node | `node`, `thread_id`, `step`, `head` (worktree HEAD), `retries` (attempt counters and ceilings, on `node_start`), `route`, full `update` (minus messages), `duration_s`, `traceback` |
| `operation_started` / `_completed` / `_failed` / `_uncertain` / `_reused` | agent runs | `operation`, `attempt`, `result`, `traceback` |
| `agent_start` / `llm_turn` / `llm_usage` / `tool_call` / `structured_output` / `agent_end` | agent loop | system prompt, instruction, reply content, tool calls with full arguments, full tool output, token and cost `usage` (USD `cost` on OpenRouter, `premium_requests` on Copilot), schema errors with the raw rejected input, structured `stop_cause` and `execution` summary on `agent_end` |
| `investigation_limit` / `output_truncated` / `run_deadline` / `stalled_turns` / `degenerate_turn` / `max_iterations` | agent loop | specific stop-cause diagnostics when an agent stops before completing normally; `output_truncated` with `iteration: -1` is the final structured answer being cut off |
| `plan_offline_retry` | architect node | `files` (read by the exhausted run), `reasons`: the free tool-less retry |
| `test_run` | every verification | `command`, `outcome`, filtered `output`, `raw_output`, `tree_changes` |
| `human_decision` | gate nodes | `gate`, `action`, `feedback`, `recovery` |
| `task_dispatch` / `task_settled` / `task_error` | `run_task` | `thread_id`, `status`, `traceback` |
| `task_halted` | task agent step | `node`, `reason`: stopped before an agent call because another task could not run tests |
| `untagged_tests` | `verify_task` | `tests` that carry no planned case tag (accepted, recorded for review) |
| `roadblock` | `tdd_build` | `kind` (`environment` or `plan`), `details`, `attempts`: the builder stopped on something outside its files |
| `review_rejected` | `review_task` | `summary`, `reasons`: the independent review sent the task back to the builder |
| `contract_violation` | `verify_task` | `node`, `violations`: contracted signatures the build changed |
| `task_reset` / `worktree_purged` | `reset-worktree`, `gc` | `branch`, `status`, `dirty`, `archived` (reset only) |
| `roadmap_feature_start` | `roadmap run` (in `master.jsonl`) | `milestone`, `feature`, `depends_on` |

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

## Cost ledger

`.faberflow/cost/ledger.jsonl` holds one line per billed LLM call, written as the call happens, and
`faberflow cost` aggregates it. It is separate from the logs on purpose: `reset` and `reset -s` erase
the logs but keep the ledger, so spend on a feature that was reset or aborted still counts.

Each line has `kind`, then `call` (usage was reported) or `call_failed` (an operation failed with no
usage, so its cost is unknown and counted only as `failed`), plus `ts`, `invocation`, `session_id`,
`task_id` (null for planning and docs), `operation`, `source` (the agent), `model` (null for
structured calls, which do not report it), the token counts (`input_tokens`, `output_tokens`,
`cached_tokens`, `cache_creation_tokens`, `reasoning_tokens`), `cost_usd` (the billed cost),
`upstream_cost_usd` (the provider's own breakdown, as reported and never used for a figure),
`premium_requests` (Copilot) and `status_code` (failed calls).

The ledger starts with the first call made after this feature was installed: spend recorded only in
earlier logs is not imported. Phases are derived from the agent: `planning` (business analyst,
architect, test planner, structured calls), `build`, `review`, `docs` (technical writer), `other`.

```bash
jq -s 'group_by(.session_id) | map({session: .[0].session_id, usd: (map(.cost_usd) | add)})' \
  .faberflow/cost/ledger.jsonl
```

`faberflow doctor` reads these logs and the session state and reports likely problems with fixes.
`faberflow doctor --export` writes a report meant to be shared; unlike the logs, it is built from an
allow-list (findings, task facts, the worktree each fix belongs in, and excerpts of the errors and
failing test output they cite) and never includes prompts, model replies, file contents or raw test
output. Provider credentials and `language.pass_env` values are replaced by `[REDACTED:NAME]`, common
token shapes are scrubbed and home and project paths are shortened. Test output can still reveal
project details, so review the file before sending it outside your organisation.

The builder's scratchpad is `<task>.scratchpad.md` in the same directory (and `<task>.roadblock.json`
while a roadblock report is pending). They are plain files for you to read; the builder is the only
writer.
