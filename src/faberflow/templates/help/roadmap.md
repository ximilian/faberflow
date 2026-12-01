# Roadmaps: a milestone of features

For several related features, write a roadmap and let Faberflow run one session per feature. The
file defaults to `.faberflow/roadmap.yaml`; every roadmap command except `schema` accepts another
path. A project may hold several milestones as `.faberflow/roadmap.yaml` plus further
`.faberflow/roadmap*.yaml` files (for example `roadmap-billing.yaml`); each file is one milestone
and is run independently.

## Steps

1. Export the schema and hand it to an LLM with your milestone description:

   ```bash
   faberflow roadmap schema -o roadmap.schema.json
   ```

   > Write `.faberflow/roadmap.yaml` for this milestone: *<goal>*. Output only YAML valid for the
   > attached JSON Schema (`roadmap.schema.json`). One feature is one reviewable change. List
   > features in execution order, and put in `depends_on` every earlier feature whose code a feature
   > uses or changes. Acceptance criteria must be observable and testable.

   Or start from a template with `faberflow roadmap init`.
2. `faberflow roadmap check` validates it: unique ids, `depends_on` only naming *earlier* features,
   slugs short enough for session ids (`<milestone_id>-<feature_id>`). Fix what it reports.
3. In the sandbox, `faberflow roadmap run` starts the first feature (or continues the one in
   progress) and walks you through the gates (`faberflow help gates`; `--resume` unblocks a paused
   task in the active feature). It runs **one feature per call**.
4. Merge the feature's integration branch into the base branch. A feature counts as merged once its
   approved commit is an ancestor of the base branch (a merge commit or fast-forward; a squash merge
   is not detected).
5. Repeat `roadmap run`. `faberflow roadmap status` lists one row per milestone — features merged
   out of the total, the status it is at now and the feature `roadmap run` would pick next — with a
   `Next:` line naming the roadmap file to run. Add `--details` to print the feature table of every
   milestone below the summary; `roadmap status <file>` reports on one roadmap only. A feature is
   shown as *not started*, *waiting* (a dependency is not merged yet), *in progress*, *awaiting
   merge*, *merged* or *aborted*. Independent features may start while others await their merge;
   dependants never see unmerged work. A roadmap file that fails to parse is reported and skipped,
   so one typo does not hide the other milestones; when no roadmap loads, `status` fails.

Spend is reported by `faberflow cost --roadmap` (or `--roadmap --file <file>`): one row per feature in
roadmap order with its status, cost and running total from the start of the milestone, the phase and
model split, and a rough projection of the remaining cost from the merged features.

An aborted feature's session id cannot be reused as-is: run `faberflow reset -s <session>` (or
rename its `feature_id` in the roadmap) to run that feature again from planning. If only one task
inside the active feature needs a clean restart while keeping the approved plan, use
`faberflow reset-worktree <task_id> -s <session>` and then `faberflow roadmap run`.
