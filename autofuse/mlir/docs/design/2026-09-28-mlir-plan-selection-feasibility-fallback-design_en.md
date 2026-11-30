# MLIR Plan Selection Feasibility and Fallback

English | [简体中文](./2026-09-28-mlir-plan-selection-feasibility-fallback-design.md)

> **API migration note (2026-10-22)**: The `AF_MLIR_PINNED_*` / `AF_MLIR_ENABLE_PLAN_PINNING` mentioned in the main text are historical APIs, now removed. The current mechanism is ATT `AUTOFUSE_DFX_FLAGS`'s `--force_schedule_result` / `--force_tiling_case`. Candidate numbers must be checked against the schedule dump of the current shape.

> **Current implementation check (2026-10-22)**: The original design and historical acceptance records below are kept. Do not judge the current state from their 'current/today' wording.
> Static shapes still call `SelectStaticWinner` first. When the cost cannot be evaluated, all candidates are kept; dynamic shapes keep all candidates.
> Per-candidate lowering tolerance is currently not done: one candidate failing rejects the whole MLIR artifact, without rebuilding the tiling from survivors.
> Diagnostics carrying the capability-shortfall marker return `kNotSupported` and go to legacy; other failures return `kFailed`, with no automatic fallback.
> Sources of truth: `bridge/CodegenOrchestration/CodegenOrchestration.cpp` and `bridge/PlanSelector/PlanSelector.cpp`.
> The original MLIR pinning switches are removed. Current tests use `AUTOFUSE_DFX_FLAGS="--force_schedule_result=N;--force_tiling_case=M"`.


# Introduction

## Purpose

Let the MLIR backend switch to another plan when 'a plan is unusable on the current shape', instead of failing the whole graph.

When the original scheme was proposed, MLIR selected a **unique** plan at build time by the cost model under **static shapes**, and then generated the kernel
and host tiling only for it. When that plan could not solve the tiling at runtime, kernel initialization failed, with no second candidate to fall back to.
legacy is not like this: it generates all schedule results, tries host tiling one by one, silently skipping unsolvable ones,
and picks the best by perf. This scheme brings that semantics to the MLIR side.

## Scope

**In scope**: the static selection strategy of `bridge/PlanSelector`, the candidate lowering and
artifact assembly order of `bridge/CodegenOrchestration`, and the failure form of `artifact/KernelSource`'s dispatch default branch.

**Out of scope**: the ATT solver itself, RCore's splitting scheme (see 'Assumptions and Dependencies' below), and the dynamic shape path's
selection strategy (it already keeps all candidates. This scheme only converges the static path onto it).

# Overall Description

## Software Overview

### Project Introduction

The MLIR path of the Ascend NPU compiler backend: it takes the computation graph exported by the upper framework, produces several
**plans** through ASCIR / ATT automatic scheduling (different scheduling plans of the same subgraph, such as reduction's RCommon and RCore), and then lowers AFIR to AscendC.

### Product Environment Introduction

The main caller is torch inductor (`MlirCallerScene::kInductor`). In that scenario shapes are usually constants,
`ascgen_utils::IsStaticSchedResult` is true, and it goes exactly through the static branch this scheme changes. Building happens during model warmup,
once per shape.

## Software Functions

For one fused subgraph, the MLIR path must produce **at least one** usable kernel with matching host
tiling from the plan set ATT provides. 'Usable' means: MLIR can lower it to AscendC, and it can solve the tiling on the target shape.

## Design Constraints

1. **Do not modify ATT.** ATT's solver and `optiling::GetTiling` are existing stable components, and `autofuse/att/` has stability
   constraints. This scheme only changes what inputs the caller gives it.
2. **The lowered plan set must correspond one-to-one with the plan set tiling can select.** The two are linked by the plan numbers of the same
   `narrowed_result` (`NarrowFusedResultToSelections` renumbers them contiguously from 0). One
  extra or one missing on either side makes `graph<N>_tiling_key` point to a nonexistent branch.
3. **Failure must be rejection, not silence.** When the MLIR path fails, the whole graph falls back to legacy, which is safe. But the dispatch landing in an empty branch,
   or the lowered plans mismatching the tiling, are both **wrong results**, not failures.
4. Build duration must not degrade significantly—warmup building is on the critical path of the user program.

## Assumptions and Dependencies

- It depends on ATT's generated host tiling, under multi-plan input, keeping the semantics of `GenGetAllSchedulesResults`: try one by one,
  discard return values, and `GetResultSummary` fails only when all fail. **This must be proven or disproven with real-device artifacts as the first implementation step**
  (see test design T1). It is the foundation of the whole scheme.
- Assume 'plan unusable' has exactly two causes: MLIR cannot lower it (a capability gap, visible at build time), or the tiling cannot be solved
  (visible at runtime). The former is handled by this scheme's tolerant lowering, and the latter is left to ATT's multi-plan solver.
- RCore being unsolvable on large A is not a defect this scheme fixes (it is the splitting scheme's applicable domain, see
  the attribution correction in `2026-09-27-mlir-att-schedule-group-tiling-naming-alignment-design_en.md`). What this scheme
  does is make such unsolvability **no longer fatal**.

# Requirement Analysis and Design

## Overall Introduction

The key fact: **the multi-plan path already exists end to end, and the dynamic shape path walks it every day.**

- `SelectDynamicCandidates` → `BuildAllCandidateSelections` keeps all plans;
- `GenAggregateKernelEntry` already emits `scf.IndexSwitchOp` dispatch by `graph<N>_tiling_key`;
- The TilingData schema's `graph<i>_result<j>_g<k>_tiling_data` nesting was designed for multi-plan from the start;
- `AggregateLaunchDriverTest.ProducesArtifactsForMultiplePlans` already pins multi-plan assembly.

So this scheme **does not build a new fallback mechanism**. Instead: the static path stops narrowing, and the two assumptions
'true only with a single plan' on this path are fixed.

## Current Implementation Status (Checked 2026-10-22)

| Original design requirement | Current status |
|---|---|
| Static shapes keep all plan candidates | Conditionally kept. All are kept when the static cost cannot be evaluated; still narrowed when decidable |
| Per-candidate lowering tolerance | Currently not kept. Any candidate failing rejects the whole MLIR artifact |
| Rebuild the tiling from surviving candidates | Currently not adopted. ATT runs before candidate lowering and does not remove failed candidates |
| The dispatch default branch must fail | Implemented |
| The static cost model only diagnoses | Currently not adopted. It still participates in static selection |

Up to 'Requirement Analysis and Design', the historical evidence from 2026-10-07 is kept, describing that round's changes.
Its 'now/implemented' do not mean the current checkout. The current failure classification is at the top of this document, and the historical REFUSED statistics cannot explain the current PASS_FALLBACK.

### Requirement 1's Status Correction (2026-10-07)

This table once recorded 'implemented (`f2ff1c66`)'. Checking `f2ff1c66`'s actual content: it changed 'build-time selection failing' from an
**error** to **falling back to runtime dispatch**, but **did not** stop calling `SelectStaticWinner`—the static branch still tried
build-time selection first, lowering only that one plan when selected. Only the failure-path half landed.

The remaining half is the same change as requirement 5, completed together this time: `SelectPlanCandidates`'s non-pinned path uniformly goes through
`SelectDynamicCandidates`.

### Requirement 5's Check and Implementation (2026-10-07)

`SelectStaticWinner` has two paths:

1. When `HasUniqueCandidatePerSubgraph` is true → return all candidates as-is, **without narrowing**. The cost model is not even asked,
   and this path is harmless.
2. Otherwise → `GetModelInfoMap` + `SelectWinnersFromModels`, **picking one winner per subgraph and discarding the rest**.

So the cost model still **decides** today rather than only diagnosing, and requirement 5 was not implemented. Moreover the narrowing is more thorough than requirement 5's text describes:
`SelectTemplatesForPlan` also `push_back`s only one `template_id` per stage, while
`BuildAllCandidateSelections` goes through `MakeContiguousIds(impl_graphs.size())` (all templates)—
**both the plan and template layers are narrowed to one**.

The gate is in `ScoreModel`: every item of `model.objects` substituted with `head_cost` on a concrete shape must
be `IsConstExpr()`. `f2ff1c66`'s attribution was that `ModelInfo::objects` is the ATT solver's objective function and the free variables are the
split axes' sizes rather than the original shapes, so substituting still yields non-constants and the gate basically never holds.

**But 'basically never holds' is not 'never holds'**. There is one concrete path making it hold: in `ScoreModel`, when
`model.objects` is empty, that for loop never runs and `has_pipe_cost` stays false, so as long as
`head_cost` is constant the **scoring succeeds**. That is, when a plan's objective item set is empty, the cost model starts deciding.

This matters more after requirements 2 and 3 land: the length of the per-candidate tolerance's escape route is determined by the selections handed to it.
Once narrowed to one, there is no escape route—matching the measured failure form recorded in
[the master switch for pinning plan / pinning template](2026-10-03-mlir-plan-pinning-switch-design_en.md) (when pinning the RCore candidate,
multicore tiling is unsolvable, failing at runtime with only
`NPU kernel <path> init failed` reported). Same mechanism.

**Implementation**: keep the cost model but move it into `LogStaticCostModelOpinion`, with one `GELOGD` line stating 'which plan the static model considers optimal',
not participating in decisions. Its divergence from the runtime's actually selected `graph<N>_tiling_key` is the only clue for investigating
selection quality problems. This round does **not** introduce a top-K option.

The diagnostic is gated by a preceding `IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)` check: `SelectStaticWinner` calls
`GetModelInfoMap` for ATT modeling, and paying that cost for one debug log line disabled by default would degrade build duration, while warmup
building is on the user program's critical path (non-functional requirement 4). This is the repo's existing style (`shape_refiner.cc` and
`vector_func_partitioner.cpp` both guard this way).

**Measured**: behavior unchanged, as expected—the gate almost never holds today, so narrowing was not happening anyway.
910B `norm_fuzz.py` 46 cells **15/46**, cell-by-cell identical to before implementation (the passing ones are the same numbers);
the `reduce_op_fuzz` and `reduce_template_matrix` regressions have rc=0, and the CPU's three norm corpora are all green with flat durations
(no build duration degradation). Requirement 5's essence is **removing a latent path**, not fixing an active defect.

The UT `StaticShapeKeepsEveryCandidate` guards an invariant and **does not distinguish this change**: with two candidates, the old code's gate also
failed and also fell back to all candidates, so it passes before and after the change. Making the gate hold needs ATT to produce a model with empty `objects`,
which cannot be constructed in the UT. Its value: whoever reintroduces narrowing on the static path (e.g. adding top-K) turns this case red.

Requirement 4 had already landed before this round through `db5af3be`: `buildGraphDispatch` emits `ascendc.trap` in
`scf.IndexSwitchOp`'s default region instead of an empty `scf.yield`, guarded by tests on both sides—
`IsolatedPlanEntryTest` asserts exactly one `TrapOp` in the default region,
and `test/lit/conversion/afir-to-ascendc-gen-kernel-entry.mlir` has another `CHECK-NEXT: ascendc.trap`.
This table previously saying 'not implemented' was a failure to follow up after the 2026-10-02 check, **not** the real state.

### Measured Benefit (910B, `norm_fuzz.py` 46 cells, seed 20261004)

| Phase | Passed |
|---|---|
| Before requirements 2 and 3 | 11/46 |
| After requirements 2 and 3 | **15/46** |

The four flipped cells are rmsnorm / meansub's innermost (where `truediv` and the full-shape result share the `buf_id`, judging
`BindingConflict`). These cells **still each report one `BindingConflict`**, but the conflicting candidate is dropped and the other
candidate takes over, with the whole graph succeeding. This is exactly the form requirement 2 wants.

Another unexpected benefit: **'a cell fails' became a stronger statement**. Previously one candidate failing failed the whole graph, so
REFUSED could not say whether the gap was common or one candidate away. Now REFUSED means **all** of that subgraph's candidates failed.
The evidence is that some cells (softmax innermost, layernorm innermost) now show both `InvalidWorkspace` and
`BindingConflict` causes simultaneously—different candidates died of different causes, each tried.

Record the counterexample too: maxsub's outermost / middle / multi, 5 cells in total, still hang on the queue domain's
`BindingConflict` (the diamond's two paths each load the same input, with `load`/`load1` sharing
`queue buffer_id=0 reuse_id=0` but different shapes). It was once inferred from a single-shape `(256, 128)` dump that 'another candidate of the same
graph is clean and should recover once tolerance lands'. Measured: it did not—that conclusion was **shape-dependent** and cannot be extrapolated to the whole cell.

## Functional Requirements

### Functional Requirement 1: Static Shapes Keep All Plan Candidates

`PrepareMlirCandidates`'s static branch no longer calls `SelectStaticWinner` to narrow to one winner. It becomes same-source as the dynamic branch,
keeping the subgraph's full plan set. Which one to use is left to the runtime ATT solver—it picks by perf and naturally skips unsolvable ones.

`AF_MLIR_PINNED_PLAN_ID` / `AF_MLIR_PINNED_TEMPLATE_ID`'s **pruning behavior** is unchanged, but since 2026-10-02 they are
gated behind the master switch `AF_MLIR_ENABLE_PLAN_PINNING` and **default off** (see
[the master switch for pinning plan / pinning template](2026-10-03-mlir-plan-pinning-switch-design_en.md)).

The reason is exactly this section's 'which one to use is left to the runtime ATT solver': pinning a plan prunes the candidate set to one, and the length of ATT's
'try all, take the best, fail only when all candidates are unsolvable' escape route is exactly determined by the selections handed to it. Pruning to one
leaves no escape route. Measured: with `(41, 7, 2)` reducing dim=1 and the RCore candidate pinned, multicore tiling is unsolvable, failing at
**runtime** with only `NPU kernel <path> init failed` reported. Without pinning on the same shape, ATT switches to another `tiling_key` and passes directly.
So pinning is a debug-only capability that the production path should not touch. When the gate is off but a pin is set, report `option_error` for the contradictory configuration
instead of silently ignoring it (silent ignoring would turn a case that thought it pinned a template into testing ATT's chosen one, and the case stays green).

### Functional Requirement 2: Per-Candidate Lowering Tolerance

`BuildCandidateAfirModules` changes to: when a candidate's `PlanToAfir` or lowering pipeline fails, **record and drop that candidate**,
continuing to the next. Only when a subgraph's candidates all fail is the whole graph judged failed (falling back to legacy).

This is requirement 1's **precondition**, not a bonus. Today MLIR's per-plan lowering coverage is incomplete (e.g.
a pure full reduction with A=1 reports
`tensor SSA value crosses sibling/outer schedule scopes` right in `LoopGenerate`). Opening up the plan set without
tolerance turns 'some plan cannot lower' from 'pick another' into 'the whole graph falls back to legacy'—a **net degradation** for graphs that run today.

Dropping must leave a trace: `GELOGW` gives `subgraph/plan` and the failing stage. Otherwise 'why does this graph have only one plan left' is untraceable.

### Functional Requirement 3: Keep the Lowered and Tiling Plan Sets Consistent

Today's order is 'first `PrepareMlirCandidates` (selection + narrowing + ATT tiling generation) → then
`BuildCandidateAfirModules` (lowering)'. Requirement 2 drops candidates at the lowering stage, while the tiling has already been generated for the larger
set—`graph<N>_tiling_key` might then select a plan that does not exist in the kernel.

Reverse the order: **lower first, then generate the tiling from the survivors.**

Feasibility has been checked: lowering consumes only `narrowed_result` and `PlanLoweringSession`, not `bundle`;
`bundle` is used only in `FinalizeMlirCodegenResult`.

The numbering problem: `NarrowFusedResultToSelections` renumbers plans contiguously from 0, so once the survivor set is smaller than the
initial set, the numbering changes and the lowered modules' `#afplan.candidate` will mismatch. The handling is to **re-narrow and re-lower only when a drop actually happens**:
the normal path (no drops) pays zero extra cost, and the degenerate path pays one more lowering, in exchange for the numbering matching verbatim on both sides.
The 'leave holes' numbering scheme is not adopted—that would require ATT to generate tilings for nonexistent plans too.

### Functional Requirement 4: The Dispatch Default Branch Must Fail, Not Be a No-Op

`GenAggregateKernelEntry` puts an empty `scf.yield` in `scf.IndexSwitchOp`'s default region. With a single plan,
`tiling_key` is always 0 and never reaches it. With multiple plans it becomes a **silently wrong** path: the kernel returns without doing anything,
the output GM keeps its pre-call content, and the numerics are wrong with no error at all.

Change the default branch to emit an observable failure (`trap` / `assert` / print-then-error-code, whichever the device side offers),
making 'the tiling selected a plan the kernel does not have' exposed immediately. This is requirement 3's backstop: requirement 3 guarantees it does not happen,
and requirement 4 guarantees that when it happens, it is not silent.

### Functional Requirement 5: The Static Cost Model Degrades to Diagnosis

`SelectStaticWinner` / `SelectWinnersFromModels` / `AttCostEvaluator` no longer decide which plan to generate.
Keep them with the duty changed: giving in `GELOGD` 'which plan the static model considers optimal'. Its divergence from the runtime's actually selected
`tiling_key` is the only clue for later selection quality investigations.

Another reason not to delete: if the plan count ever grows to an unacceptable build duration, a top-K cap will be needed, and this cost model is
the ready-made sorting key. This round does **not** introduce the K option—an unsupported knob only becomes a second criterion to maintain.

## Non-Functional Requirements

### Maintainability

The static and dynamic selection paths merge into one, removing a branch from `PrepareMlirCandidates`. The cost model steps back from 'deciding'
to 'observing', net-reducing the criterion count.

### Testability

Requirements 2 and 3's failure forms are constructible at the UT layer: give one subgraph two plans and make one fail to lower, asserting the artifact contains only
the other and the tiling's plan set matches. Requirement 4 can be checked by lit that the default branch is no longer an empty yield. Requirement 1's benefit
needs real devices (the RCore large-A shape).

### Portability

No chip model or framework type judgments, no new hard-coding.

### Reliability

The core benefit is here: a single point of failure (the unique plan failing to solve the tiling) becomes degradable. Meanwhile requirements 3 and 4 eliminate the two
silently-wrong paths this scheme itself would introduce.

### Cross-Feature Impact

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python APIs | Not applicable | No Python package or option parsing involved |
| SuperKernel C++/AOT APIs | Not applicable | `libascendsk.so` and ABI not involved |
| Autofuse graph optimization | Not applicable | No change to the ASCIR graph structure or fusion passes. The input `FusedScheduledResult` is used as-is |
| Autofuse Codegen/Backend | **Applicable** | Changes the selection strategy, candidate lowering order, and artifact assembly. Kernels go from single-plan to multi-plan, and host tiling from single-plan solving to multi-plan solving |
| AscendC API / Runtime interaction | **Applicable** | Requirement 4 emits a failure in the device-side default branch, needing a means that does not violate AscendC lifecycle constraints |
| Python/C++ mixed bindings | Not applicable | No change to pyautofuse's exported surface |
| Build and packaging | Not applicable | No change to CMake or installation paths |
| Tests and coverage | **Applicable** | Adds UT and lit. See the test design |
| Performance and logs | **Applicable** | Build duration and artifact size increase, see the performance section. Added logs are `GELOGW`/`GELOGD` level, not on hot paths |
| Compatibility | **Applicable** | The generated kernel and TilingData structures change. See the compatibility check |

## Performance

### Build Duration

The plan count goes from 1 to N (reduction has N=2 today, elementwise N=1). Note that **the cost is sub-linear**: the aggregation stage
puts the N plans' mains into **one** kernel source, bisheng builds it once, and the file is just bigger. Host tiling likewise.
The increment is mainly the N lowering pipeline passes on the MLIR side.

Requirement 3's re-lowering triggers only when a drop happens; the normal path pays nothing.

The measured requirement is acceptance item 4: for N=2 graphs like `load_sum_store`, the end-to-end build duration must not degrade beyond 1.6× the existing
single-plan path.

### Execution Performance

One extra `tiling_key` dispatch (a switch) at runtime, negligible relative to the kernel body. Plan selection quality is decided by ATT's
perf model, same-sourced as legacy, expected no worse than today's static cost model.

### Memory and Artifact Size

The kernel binary and TilingData structures grow with the plan count. TilingData is one nested struct per (subgraph, plan, stage), roughly doubling at N=2.
It resides in GM, at KB scale.

## API Design

### New/Modified API Description

Internal APIs, not exported externally:

- `SelectStaticWinner` keeps its prototype, with the call site removed from `PrepareMlirCandidates` and moved to the diagnostic path.
- `BuildCandidateAfirModules`'s return value gains 'dropped candidate' information (or switches to returning the survivors' selections),
  letting the caller decide whether to re-narrow.
- `PrepareMlirCandidates` splits into two segments: selection + narrowing (before lowering) and ATT tiling generation (after lowering).

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is needed | No | All are `mlir::bridge` internal APIs |
| API description | Whether supplementary documents are needed | Yes | This document + the 'why the artifact has multiple plans' explanation in `AGENTS.md` |
| API compatibility | Whether behavior is compatible | Yes | The same graph's artifacts go from single-plan to multi-plan, with unchanged numerical results |
| API compatibility | Whether ABI/API is compatible | No | No external symbol changes |
| API constraints | Whether constraint violations error clearly | Yes | Requirement 4 is exactly this item |
| API tests | Whether standalone API cases are needed | Yes | See the test design |

## Software Design

### Key Data Structures

- `PlanSelection{subgraph_id, plan_id, template_ids_per_stage}`: unchanged. On the static path, `selections`'
  length changes from 'subgraph count' to 'all (subgraph, plan) pairs', matching the dynamic path.
- `MlirCandidatePreparation`: after the split, `bundle` is no longer produced together with `narrowed_result`,
requiring the struct's boundary to be redefined or split into two.
- `BuiltPlanModules`: gains the survivors' `selections` for requirement 3's re-narrowing decision.

### Key Technologies/Algorithms

No new algorithms. Selection changes from 'build-time cost minimization' to 'runtime feasibility first + perf minimization', with the latter being ATT's existing implementation.

### Flow Design

```
BuildAllCandidateSelections (all plans)
  → NarrowFusedResultToSelections (renumber N1)
  → Lower per candidate (tolerant, collecting survivors)
  → Survivors empty ⇒ whole graph fails, falling back to legacy
  → Survivors == all ⇒ go to the next step directly
     Survivors ⊂ all ⇒ re-narrow by survivors (renumber N2) and lower again
  → Generate the ATT host tiling by the final plan set
  → Aggregate and assemble (plan_entries / tiling_key dispatch / default branch fails)
```

### Changes to Submodules

| Module | Change |
|------|------|
| `bridge/PlanSelector/PlanSelector.cpp` | The static branch keeps all candidates. `SelectStaticWinner` becomes diagnostic |
| `bridge/CodegenOrchestration/CodegenOrchestration.cpp` | Splits `PrepareMlirCandidates`. `BuildCandidateAfirModules` gains tolerance and reports survivors. Inserts the re-narrowing branch |
| `artifact/KernelSource/GenAggregateKernelEntry.cpp` | The dispatch default branch changes from an empty `scf.yield` to an observable failure |

### Error Handling

#### System Errors

The original scheme envisioned per-candidate tolerance. Currently any candidate failing to lower ends MLIR orchestration. Only capability shortfalls return `kNotSupported` and fall back to legacy. `kFailed` is a hard failure with no fallback.

#### API Errors

- One candidate failing to lower: `GELOGW` records `subgraph/plan` and the failing stage, then drops it without interrupting.
- The runtime `tiling_key` pointing to a nonexistent plan: the device-side default branch fails (requirement 4). With requirement 3 holding, this path is
  unreachable, serving as a defensive assertion.

## Security Check

`docs/guidelines/编码红线.md` has been read. Item by item:

- **Sensitive information / public network addresses / chip or framework type hard-coding**: not involved. This scheme adds no type-judgment branches.
- **External input as indexes, lengths, offsets**: `tiling_key` comes from the TilingData written by the host tiling. It is external input read on the device side,
  used as the switch selector. Requirement 4 implements exactly this item—out-of-bounds must be observable, never landing in an empty branch.
- **Integer overflow / reversal / division by 0**: no new arithmetic involved.
- **Resource lifecycles and exception branch cleanup**: `BuiltPlanModules::owned` holds `OwningOpRef`. Dropping a candidate must drop
  `owned` and `views` together, not just remove from `views`—otherwise `views` keeps a dangling `ModuleOp`.
  This is the only memory-safety point in the tolerance change.
- **ABI/API compatibility**: no external symbol changes.
- **Graph-rewrite equivalence and determinism**: candidate traversal and dropping must follow a fixed order (ascending `subgraph_id`, `plan_id`),
  otherwise the same input may produce different plan numbering across two builds.
- **runtime/AscendC lifecycle constraints**: requirement 4's chosen failure means must be legal within the kernel context.

## Compatibility Check

- The generated kernel source and TilingData structures change (multi-plan), but both are per-build regenerated intermediate artifacts,
  with no persisted old artifacts needing compatibility.
- `AF_MLIR_PINNED_PLAN_ID`'s pruning behavior is unchanged. Since 2026-10-02 it requires ``
  to be honored (default off), with the in-repo debug scripts and e2e registrations synced accordingly. See
  [the master switch for pinning plan / pinning template](2026-10-03-mlir-plan-pinning-switch-design_en.md).
- Existing cases depending on fixed TilingData layouts (`afir-to-ascendc-gen-tiling-data.mlir`
etc.) are single-plan inputs and unaffected.

## Test Design

### Test Boundary

**Entries**: `RunMlirCodegen` (UT through `CodegenOrchestrationTest`'s existing fixtures), `af-opt`'s aggregation passes
(lit), and real-device e2e. **Exits**: the generated kernel source, TilingData structures, and `MlirCodegenStatus`.
**Stubbing**: make one plan fail to lower by constructing an MLIR-side certainly-unsupported form (without stubbing product code).

### Test Case Design

| Test category | Key test items | Test method | Case type |
|----------|------------|----------|----------|
| Function | T1: ATT's generated host tiling under multi-plan input indeed tries one by one and skips failures | Run the RCore large-A shape on a real device, dumping the host tiling source to confirm `GetTiling`'s multi-candidate loop | ST |
| Function | T2: static-shape artifacts contain all plans | `CodegenOrchestrationTest` asserts the `plan_entries` length | UT |
| Function | T3: `tiling_key` dispatch's case count matches `plan_entries` | lit: two-plan input, checking `scf.index_switch`'s case count | ST |
| Exception | T4: one candidate failing to lower ⇒ drop it, with the artifact containing only the other and the tiling plan set matching | UT | UT |
| Exception | T5: all candidates failing to lower ⇒ `kFailed`, producing no half-finished artifacts | UT | UT |
| Exception | T6: the dispatch default branch is not a no-op | lit: `CHECK-NOT` empty yield, `CHECK` the failure instruction | ST |
| Performance | T7: N=2 end-to-end build duration | Manual timing comparison | Benchmark |
| Compatibility | T8: single-plan graphs' artifacts verbatim identical to before the change | The full existing lit | ST |
| Cross-feature | T9: RCore large-A shapes change from 'whole graph fails' to 'runs (through RCommon)' | Real-device e2e with new shapes | E2E |
| Cross-feature | T10: `` + `AF_MLIR_PINNED_PLAN_ID` still produces only the pinned plan | The existing e2e registration | E2E |

### Test Commands

```bash
# Inside the container
cmake --build build -j 8
ctest --test-dir build/autofuse/mlir --output-on-failure -j 4
cmake --build build --target check-lit -j 8

# Real device (910B)
bash /mnt/workspace/run_npu.sh "" load_sum_store_rcore.py rcore-fallback
```

Expectation: ctest and lit all green in the container. On the real device, without specifying `AF_MLIR_PINNED_PLAN_ID`, the large-A shape is
taken over by RCommon and passes, and small-A shapes still pass through RCore.

## Acceptance Criteria

1. T1 confirms ATT's multi-plan solver tolerance semantics. If disproven, this scheme's foundation fails,
and the alternative 'run tiling at build time to judge feasibility' needs redesign.
2. ctest and lit fully pass in the container, with the five new T2–T6 cases.
3. On the real device **without** specifying `AF_MLIR_PINNED_PLAN_ID`, all shapes of `load_sum_store` and `load_sum_store_rcore` pass.
   The RCore large-A shape that previously failed the whole graph turns to passing.
4. N=2 graphs' end-to-end build duration is at most 1.6× before the change.
5. Single-plan graphs' generated artifacts are verbatim identical to before the change.
6. All changed C++ files pass `clang-format -i`.
7. This document merges with the code, and `AGENTS.md` adds 'why the artifact has multiple plans and how to see which one the runtime selected'.

# Alternative Schemes (Not Adopted)

**B: Run the host tiling once at build time to judge feasibility, then narrow.** Each plan's tiling code must be built before it can be called,
mutually dependent with 'select then generate'. Even if implemented, it only yields build-time feasibility knowledge while still losing ATT's pick-best-by-perf capability.
Costlier than scheme A with less benefit.

**C: Keep narrowing, and rebuild another plan after a runtime failure.** The failure happens at kernel init, past inductor's
build cache, so no rebuild path exists. It amounts to pushing a build-time problem into runtime retry.
