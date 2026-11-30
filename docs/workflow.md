# Faberflow: workflow, development graph and agents

## 1. End-to-end workflow

```mermaid
flowchart TB
    U([User]) -->|faberflow run -s name -o objective| CTX[context_resolver]
    subgraph PLAN[Planning - read-only]
        CTX --> BA[business_analyst<br/>requirements + acceptance criteria]
        BA --> SA[software_architect<br/>tasks, module contracts, mutates_modules, depends_on]
        SA --> TP[test_planner<br/>cases T1-... per criterion AC1...]
    end
    TP --> G1{{Human gate<br/>approve plan + test cases}}
    G1 -- reject / retry --> SA
    G1 -- approve --> PS[phase_setup<br/>stubs on setup branch]
    subgraph BUILD[Build - up to 3 parallel worktrees]
        PS --> W[scheduler waves<br/>module-lock + depends_on]
        W --> T1[TDD subgraph task A]
        W --> T2[TDD subgraph task B]
        W --> T3[TDD subgraph task C]
    end
    T1 & T2 & T3 --> BAR[task_barrier]
    BAR -- blocked --> GB{{Human gate<br/>blocked task}} --> W
    subgraph RECON[Reconciliation]
        BAR -- all done --> FI[task_fan_in] --> SM[structural_merge<br/>AST 3-way]
        SM --> UT[run_unit_tests]
        UT -- fail, retries < 3 --> RA[reconciliation_agent] --> UT
        UT -- more tasks queued --> FI
    end
    SM -- conflict --> GM{{Human gate<br/>merge conflict}}
    UT -- retries exhausted / infra --> GM
    GM --> UT
    UT -- queue empty --> TW[technical_writer]
    TW --> FV[final_verification<br/>full suite]
    FV -- fail --> GM
    FV --> GI{{Human gate<br/>approve verified commit}}
    GI -- tree changed --> FV
    GI -- approve --> FIN[finalize]
    FIN --> OUT([integration branch<br/>you merge it yourself])
```

Branches: `<prefix>/<session>/setup` -> `<prefix>/<session>/tasks/<id>` -> `<prefix>/<session>/integration`.
The base branch is never written.

## 2. Development graph (per-task TDD subgraph)

Thread: `"{session_id}:task:{task_id}"`, isolated from the parent checkpoints.

```mermaid
flowchart TD
    S((START)) --> D[prepare_dependencies<br/>merge dependency branches]
    D -- merge conflict --> B{{human_blocker_gate}}
    D --> T[tdd_build<br/>one builder: tests, code, refactor,<br/>per batch of planned cases]
    T -- report_roadblock --> B
    T --> V[verify_task<br/>no model: owned files only, parse,<br/>contract signatures, case coverage,<br/>tests pass, stub control]
    V -- a check fails, retries < max --> T
    V --> RV[review_task<br/>independent reviewer]
    RV -- rejected, retries < max --> T
    RV -- approved --> FN[finalize]
    V -- retries >= max / files outside the task --> B
    V -- infra error / tree changed --> B
    RV -- no verdict / allowance spent --> B
    T & RV -- agent interrupted --> B
    B -- resume: re-run the paused step --> V
    B -- retry or resume after a roadblock --> T
    B -- resume after an inconclusive review --> FN
    FN --> E((END))
```

Retry budget: `limits.max_build_retries` counts automatic returns to the builder from either
verification or review. A limit of `1` allows the initial build plus one retry. `recovery.max_reviews`
bounds reviews independently. A human decision resets both. Infrastructure
failures and roadblocks never consume a retry.

The builder keeps a **scratchpad** (progress, decisions, roadblocks) per task in the session's log
directory, outside the worktree. It is shown on every model turn and at the human gate, and a rebuilt
run starts from it. `report_roadblock` records a blocker outside the builder's files and ends its
turn: an `environment` roadblock (broken shared fixture, missing dependency) also stops dispatching
dependants, a `plan` roadblock waits for a human decision.

## 3. Agents

```mermaid
flowchart TB
    subgraph PL[Planning agents - read-only, structured JSON output]
        BA[business_analyst]
        SA[software_architect]
        TP[test_planner]
    end
    BLD[builder<br/>tests, code, refactor, scratchpad]
    TR[task_review<br/>read-only]
    REC[reconciliation]
    DOC[technical_writer]
    BA --> SA --> TP
    TP --> BLD --> TR --> REC --> DOC
```

| Agent (role) | Phase | Tools | Write scope | Output |
| --- | --- | --- | --- | --- |
| `business_analyst` | Planning | none/read-only | none | requirements, acceptance criteria (JSON) |
| `software_architect` (`ARCHITECT`) | Planning | `read_file`, `search_codebase`, `inspect_ast_exports` | none | plan: tasks, module contracts, `mutates_modules`, `depends_on` (validated, max 3 attempts) |
| `test_planner` (`TEST_PLANNER`) | Planning | readers | none | test cases per task in batches, tied to `AC*` and `expected` literals |
| `builder` (`BUILDER`) | TDD | all tools incl. `run_tests`, `read_scratchpad`, `update_scratchpad`, `report_roadblock` | the task's test files and owned modules | tests and implementation |
| `task_review` (`TASK_REVIEW`) | TDD | readers | none | approve / reject the finished task |
| `reconciliation` (`RECONCILIATION`) | Merge | all tools except the builder's task tools | merged code | fixes after merge test failures |
| `technical_writer` (`TECH_WRITER`) | Docs | `read_file`, `write_whole_file` | documentation only | docs, written before final verification |

The builder is one run per attempt, with larger ceilings than the single-purpose agents
(`limits.max_build_*`). Coding agents return no structured answer: the worktree diff and test
results are the evidence.

### Deterministic (non-LLM) components

| Component | Role |
| --- | --- |
| `policy.py` / `tools.py` | enforce permissions, not prompts (`AccessPolicy` built from the approved plan) |
| `contracts.py` + `drivers/` | validate and pre-stub module contracts (Python LibCST, Go `go/ast`) |
| `test_cases.py` | case coverage, tagged tests, where planned `expected` values are asserted |
| `scratchpad.py` | the builder's per-task memory and roadblock report |
| `harness.py` | run tests, classify failures, detect tree changes |
| `scheduler.py` | lock-overlap validation, waves (fan-out <= 3) |
| `merge.py` | conservative structural merge, escalates ambiguity to a human |
| `operations.py` | journal of agent runs for crash-safe replay |
| Human gates | `interrupt_before` breakpoints; decisions via `graph.update_state` to a `route` field |
