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
    D --> R[phase_red<br/>builder - Red turn: writes tests]
    R --> VR[verify_red<br/>fails on stubs or assertions,<br/>every planned case tagged]
    VR -- rejected, retries < max --> R
    VR -- accepted --> G[phase_green<br/>builder - Green turn: implements]
    G --> VG[verify_green<br/>tests + contract signatures]
    VG -- parse error, count < 3 --> SR[syntax_recovery] --> VG
    VG -- tests fail, retries < 5 --> G
    VG -- amend_test used --> VA[verify_amendment<br/>scope, structure, plan coverage,<br/>negative control vs stubs]
    VA -- ok --> RV[review_amendment<br/>independent reviewer]
    VA -- rejected: tests restored --> G
    RV -- rejected: tests restored --> G
    RV -- approved: committed --> VG
    VA -- changes planned expected value --> B
    VG -- pass --> RF[phase_refactor] --> VRF[verify_refactor]
    VRF -- pass --> FN[finalize]
    VRF -- fail: reset to green commit --> FN
    VG -- syntax >= 3 / tests >= 5 --> B
    VR & VG & VA & VRF -- infra error / tree changed --> B
    R & G & SR & RF & RV -- agent interrupted --> B
    B -- resume: re-verify --> VG
    B -- retry: rerun agent --> G
    FN --> E((END))
```

Retry budgets: syntax 3 (consecutive), green tests 5, red up to the configured max.
Infrastructure failures never consume a coding retry.

## 3. Agents

```mermaid
flowchart TB
    subgraph PL[Planning agents - read-only, structured JSON output]
        BA[business_analyst]
        SA[software_architect]
        TP[test_planner]
    end
    subgraph BL[Builder role - two turns, separate write policies]
        RED[phase_red]
        GRN[phase_green]
    end
    SYN[syntax_recovery]
    REF[phase_refactor]
    REC[reconciliation]
    DOC[technical_writer]
    AR[amendment_review<br/>read-only]
    BA --> SA --> TP
    TP --> RED --> GRN
    GRN --> SYN
    GRN -- amend_test --> AR
    GRN --> REF --> REC --> DOC
```

| Agent (role) | Phase | Tools | Write scope | Output |
| --- | --- | --- | --- | --- |
| `business_analyst` | Planning | none/read-only | none | requirements, acceptance criteria (JSON) |
| `software_architect` (`ARCHITECT`) | Planning | `read_file`, `search_codebase`, `inspect_ast_exports` | none | plan: tasks, module contracts, `mutates_modules`, `depends_on` (validated, max 3 attempts) |
| `test_planner` (`TEST_PLANNER`) | Planning | readers | none | test cases per task, tied to `AC*` and `expected` literals |
| `phase_red` (`PHASE_RED`) | TDD Red | readers + `write_whole_file` | test files only; other changes reverted | failing tagged tests |
| `phase_green` (`PHASE_GREEN`) | TDD Green | all tools incl. `amend_test` | owned modules; tests only through `amend_test(case_id)` | implementation |
| `syntax_recovery` | TDD Green | `read_file`, `write_whole_file`, AST mutators | owned modules | repaired parse errors |
| `phase_refactor` | TDD Refactor | builder tools | owned modules; reverted if it fails | cleaner code, tests still green |
| `amendment_review` (`AMENDMENT_REVIEW`) | TDD Green | readers | none | approve / reject test amendment |
| `reconciliation` (`RECONCILIATION`) | Merge | all tools except `amend_test` | merged code | fixes after merge test failures |
| `technical_writer` (`TECH_WRITER`) | Docs | `read_file`, `write_whole_file` | documentation only | docs, written before final verification |

Red and Green share one persona (`builder.md`) and Green receives Red's closing note.
Coding agents return no structured answer: the worktree diff and test results are the evidence.

### Deterministic (non-LLM) components

| Component | Role |
| --- | --- |
| `policy.py` / `tools.py` | enforce permissions, not prompts (`AccessPolicy` built from the approved plan) |
| `contracts.py` + `drivers/` | validate and pre-stub module contracts (Python LibCST, Go `go/ast`) |
| `test_cases.py` | case coverage and amendment scope |
| `harness.py` | run tests, classify failures, detect tree changes |
| `scheduler.py` | lock-overlap validation, waves (fan-out <= 3) |
| `merge.py` | conservative structural merge, escalates ambiguity to a human |
| `operations.py` | journal of agent runs for crash-safe replay |
| Human gates | `interrupt_before` breakpoints; decisions via `graph.update_state` to a `route` field |
