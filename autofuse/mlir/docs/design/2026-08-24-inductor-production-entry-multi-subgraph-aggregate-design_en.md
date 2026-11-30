# Inductor Production Entry Multi-Subgraph Aggregation and Assembly Design

- Status: In design
- Author: niuyuhu
- Related branch: feat/mlir-inductor-production-entry

## Design Document Check Results

### Cross-Feature Impact Self-Check (see `docs/guidelines/cross_feature_check.md`)

| Dimension | Involved | Description |
| --- | --- | --- |
| Scheduling strategy | Yes | The multi-subgraph rejection logic of `StaticPlanSelector` needs to be relaxed. See 5.4. |
| Tiling data | Yes | Reuse the existing `GenAggregateTilingData` to aggregate the Tiling Schema, without adding field layout rules. See 5.2. |
| Memory reuse/workspace | No | The workspace field deduplication logic is already handled by `GenAggregateTilingData::addWorkspaceFields`, and this design does not modify it. |
| Sync instructions | No | The handling logic of `ascendc.need_sync_all` stays unchanged. This design only moves the function body and does not rewrite its content. |
| Cube/CV scenarios | No | The existing Gen* passes all reject `afir.cube_type != -1`, and this design does not lift that restriction. |
| ABI/symbol naming | Yes | The aggregated entry function needs to be renamed according to the production naming rules. See 5.3 and 7. |
| Build pipeline integration | Yes | The new pass needs to be integrated into `addAFIRToAscendCPipeline`. See 5.3. |
| Test infrastructure | Yes | UTs for multi-subgraph scenarios need to be added. See 9. |
| Performance | Yes | See 4. |
| Compatibility | Yes | See 8. |

### Coding Red Line Self-Check (see `docs/guidelines/编码红线.md`)

All 19 red lines are confirmed item by item: the code added/modified by this design is all pass-internal logic (function body cloning, symbol renaming, and internal looping of `StaticPlanSelector`). It introduces no global mutable state, no dangling bare-pointer lifetimes, no uncontrolled recursion, and no thread-unsafe static variables, does not bypass the existing attribute contract checks (`afir.module_kind`/`ascendc.plan_entries`/`afir.cube_type` are still fully validated before cloning), and error paths uniformly use `LogicalResult`/`FailureOr` with `emitError`. It does not use `assert` in place of business validation, introduces no new third-party dependencies, and keeps naming consistent with the existing pass style. Chapter 9 lists concrete test cases covering the failure paths, satisfying the red line requirement that 'new functions must have corresponding failure path tests'.

### Test Design Self-Check

See chapter 9, covering five scenario types: single subgraph (regression), two subgraphs, inter-subgraph argument deduplication conflicts, invalid aggregation contracts, and multi-subgraph best-selection of `StaticPlanSelector`.

### Performance Evaluation Self-Check

See chapter 4: this design introduces no runtime overhead (the aggregated dispatch logic reuses the existing `scf::IndexSwitchOp` mechanism), and the build-time overhead is function body cloning linear in the number of subgraphs.

## 1 Introduction

### 1.1 Background

The Autofuse compilation chain is migrating from ASCIR (the legacy graph operator fusion IR and code generation system) to MLIR (the Autofuse compilation chain migration to MLIR, hereinafter 'MLIR migration'). In the MLIR migration, the AFIR dialect expresses the conversion of a concrete scheduling plan to AscendC. The current AFIR→AscendC conversion pipeline (the pass collection under `conversion/AFIRToAscendC/`) is already able to convert **the single scheduling plan of a single subgraph** into an independently compilable AscendC kernel entry, but it cannot yet **aggregate the selected plans of N (N≥1) subgraphs into one unified kernel entry**, while one Codegen request in the Inductor production scenario may contain multiple fused subgraphs at once.

### 1.2 Purpose

This design describes how to add the minimal necessary components on top of the existing AFIR→AscendC pass system, so that the plans of N subgraphs can be aggregated into a single AscendC kernel source that is independently compilable and directly callable by `AutofuseLaunch`, while keeping the N=1 (single subgraph) scenario bit-identical to the production behavior.

### 1.3 Scope

- Coverage: aggregation at the AFIR ModuleOp level, generation of the aggregated entry function body, assembly of the aggregated entry function into AscendC text, and the best-selection of `StaticPlanSelector` for multi-subgraph inputs.
- Not covered: Cube/CV fused scenarios (the existing Gen* passes explicitly reject them, and this design does not lift the restriction); runtime dependency scheduling between subgraphs (the plans of subgraphs are mutually independent, and aggregation only merges symbols without introducing inter-subgraph data dependency analysis); `AFIRKernelBodySignaturePass` and the 4-pass production pipeline (`AFIRLoopGenerate`/`AFIRPipelineSync`/`AFIRMemoryAllocate`/`ConvertAFIRToAscendC`) are not yet integrated into `Codegen::GenerateForInductor`. That integration is out of the scope of this design; this design only guarantees that the aggregated entry generation stage itself is correct and independently verifiable.

### 1.4 Terms

| Term | Meaning |
| --- | --- |
| Plan | A concrete scheduling plan selected by the scheduler for a subgraph, corresponding to one AFIR ModuleOp. The current code uses `afir.module_kind = "plan"` to mark plan modules and uses names such as `PlanInfo`/`plan_main`. The aggregated module uses `ascendc.plan_entries` to store the mapping of subgraphs, plans, and Tiling fields. |
| Subgraph | An independent computation graph partition participating in fusion in one Codegen request on the Inductor side, corresponding to the attribute `afir.subgraph_id`. |
| Entry Module | The single AFIR ModuleOp generated by this design, containing the aggregated Tiling Schema and the aggregated `main` function of the plans of N subgraphs. In the current code it corresponds to the attribute `afir.module_kind = "entry"`. |
| KernelEntry / KernelBody | Two values of the `afir::FunctionRole` enum, denoting 'a kernel entry callable by the external `<<<>>>`' and 'an ordinary function called inside the entry' respectively. |
| Ascend Target Profile | The target configuration describing the concrete running hardware (such as AI Core count and memory hierarchy parameters). This design does not involve its definition and only references its existing read method. |

## 2 Overall Description

### 2.1 Current State (Facts of the Current Code)

- `GenAggregateTilingData.cpp` can already correctly aggregate the Tiling Schemas of N plans into one `AutofuseTilingData` struct: when the subgraph count or plan count is greater than 1, it generates one `graph<N>_tiling_key` selection field per subgraph, deduplicates and aggregates the `workspace<id>` fields of all subgraphs, and embeds each plan's own Tiling struct (which already contains the per-Stage nested structure) whole, with the field name `graph<subgraph_id>_result<plan_id>_tiling_data`. The per-Stage-granularity Tiling data is preserved inside each plan's own Tiling struct, and the aggregation layer neither needs it nor loses it. This pass also writes the subgraph-plan coordinate relations into the `ascendc.plan_entries` attribute of the aggregated module for later consumption.
- `GenAggregateKernelEntry.cpp` can already correctly generate the dispatch skeleton for N subgraphs: for each `ascendc.plan_entries` entry it creates, inside the aggregated module, a **body-less private declaration** with the same signature as the corresponding plan's `<plan symbol>_main`, deduplicates and merges arguments by argument key into the argument list of the aggregated `main` function, and generates `scf::IndexSwitchOp` grouped by subgraph inside the aggregated `main` body (in the multi-subgraph scenario it generates N independent `IndexSwitchOp`s in sequence, degrading to a direct call when there is only one declaration). This dispatch skeleton is already a correct N-subgraph implementation and needs no redesign.
- In the aggregated modules generated by the preceding two passes, `<plan symbol>_main` are all **body-less private declarations** (`declaration.setPrivate()`, without cloning the function body). Depending on whether the current build pipeline has loaded the corresponding conversion patterns, the `func::FuncOp` printing logic in `externals/pyasc/lib/Target/AscendC/External/Func.cpp` does not distinguish 'with function body' from 'without function body': as long as the op exists, it prints a complete `{ ... }` function frame. For a zero-block declaration, the printed result is a **stub function with an empty body**, not a forward declaration or a link error. This means that calling `translateToAscendC` directly on the aggregated module currently produced by `GenAggregateKernelEntry.cpp` would silently generate semantically wrong (calling an empty body) AscendC source instead of failing to compile—this is the only functional gap in the current pipeline.
- The four functions `ValidateStaticSelectionInput`/`ValidatePlanSelection`/`SelectDynamicCandidates`/`SelectStaticWinner` of `StaticPlanSelector.cpp` currently all hard-code handling of only the single subgraph with index 0, through `fused_result.node_idx_to_scheduled_results.size() != 1U` or `.front()`/`model_infos.find(0U)`. For multi-subgraph inputs, the first three return the error `"multi-subgraph fusion is not supported by the MLIR candidate selector"`, and `SelectStaticWinner` fills the `selections` output only for that single subgraph.

### 2.2 Design Direction (Content of This Design)

Keep the existing implementations of `GenAggregateTilingData`/`GenAggregateKernelEntry` without rewriting them, add only one component, and make an equivalent internal generalization to `StaticPlanSelector`:

1. Add the `GenAggregateKernelBody` pass: run after `GenAggregateKernelEntry` finishes building the dispatch skeleton, replacing every `<plan symbol>_main` private declaration in the aggregated module with a **full clone of its function body** from the original plan module, making the aggregated module a translation unit that does not depend on external symbols and can be compiled independently.
2. After the function body cloning completes, promote the aggregated `main` function to `afir::FunctionRole::KernelEntry` (reusing `setAscendCKernelAttributes`) and rename it by the production rule `graph_name = CamelToLowerSneak(GenValidName(fused_graph_name))`—exactly the same renaming mechanism as the existing single-subgraph pipeline for a single plan's `main`, with the target changed from 'the main of a single plan' to 'the main of the aggregated Entry module'.
3. The four functions of `StaticPlanSelector` keep their signatures unchanged (`SelectStaticWinner` already takes a `std::vector<PlanSelection> &` output and naturally supports multiple subgraphs). Only the internal 'reject multi-subgraph' and 'hard-coded subgraph 0' logic is changed into a loop over `node_idx_to_scheduled_results`, appending one `PlanSelection` to the output after independently selecting for each subgraph.

In the single-subgraph (N=1) scenario, `GenAggregateTilingData` skips selection field generation due to `graphCount==1 && infos.size()==1`, `GenAggregateKernelEntry` degrades to a direct call due to the single declaration, and the loop body of `StaticPlanSelector` executes only one iteration—all three are bit-identical to the production behavior, with no regression risk.

### 2.3 Design Constraints

- C1: Do not modify the existing implementations of `GenAggregateTilingData.cpp`/`GenAggregateKernelEntry.cpp`; only add one post-pass on top of their output.
- C2: The new pass must not introduce inter-subgraph data dependency analysis—the plan of each subgraph is still an ordinary function body copy called independently at runtime, and aggregation is only the merge of symbols and call sites.
- C3: Cube/CV fused scenarios remain unsupported as today, and this design does not lift the `afir.cube_type` check.
- C4: The ABI of the aggregated entry function (argument order: input → output → workspace → TilingData) and the naming rules must stay consistent with the production single-subgraph pipeline, so that the call site generation of `AutofuseLaunch` does not need to distinguish single/multi-subgraph.
- C5: Plan modules uniformly use `afir.module_kind="plan"`, the aggregation contract uniformly uses `ascendc.plan_entries`, and the C++ internals use names such as `PlanInfo` and `PlanDeclaration` consistent with the four-level concepts.

### 2.4 Assumptions and Dependencies

- A1: The aggregation contract (`ascendc.plan_entries`: the triple array of `subgraph_id`/`plan_id`/`tiling_field`) and the `afir.subgraph_id`/`afir.plan_id`/`afir.module_kind` attributes of each plan module are already produced correctly by `PlanToAfir` in `AfirBuilder.cpp`.
- A2: The `<plan symbol>_main` function body of each plan module is already fully generated before aggregation (produced by the existing `GenKernelEntry.cpp`). This design only moves it and generates no new function body logic.
- A3: At aggregation time, all participating plan ModuleOps and the Entry ModuleOp are under the same `MLIRContext` (consistent with the same-Context validation assumption of the existing `GenAggregateTilingData::runGenAggregateTilingData`).

## 3 Requirement Analysis and Design

### 3.1 Functional Requirements

| ID | Requirement | Priority |
| --- | --- | --- |
| F1 | Support aggregating the selected plans of N (N≥1) subgraphs into one independently compilable AscendC kernel source. | P0 |
| F2 | The aggregated kernel entry function must be marked as `FunctionRole::KernelEntry` and named by the production rules. | P0 |
| F3 | In the N=1 scenario, the aggregation result is bit-identical to the production single-subgraph pipeline output. | P0 |
| F4 | `StaticPlanSelector` can select independently for N subgraphs and produce N `PlanSelection`s. | P0 |
| F5 | Contract errors found during aggregation (missing plans, mismatches between the aggregation contract and plan modules, and so on) must fail with `LogicalResult` and return locatable diagnostics, and must not silently produce wrong source. | P0 |

### 3.2 Key Design Points

#### 3.2.1 Function Body Cloning Instead of Regeneration

`GenAggregateKernelEntry.cpp` has already built the mapping from each `<plan symbol>_main` declaration to the aggregated arguments (`PlanDeclaration::argumentMapping`). The new `GenAggregateKernelBody` only needs to: for every private declaration with a corresponding aggregation contract relation in the aggregated module, find its actual definition in the original plan module (`planModule.lookupSymbol<func::FuncOp>(name)`), clone the whole Region of that definition through `IRMapping`/`clone` into the FuncOp of the declaration, and replace the zero-block declaration body. Because the argument signature was already guaranteed identical to the original function at the `createPlanDeclaration` stage, cloning does not need to rewrite any Value reference inside the function body.

#### 3.2.2 KernelEntry Promotion and Naming

After cloning, only one function in the aggregated module needs to be visible externally: the aggregated `main`. The `<plan symbol>_main` declarations with cloned bodies stay `private` with `FunctionRole` unset (or explicitly set to `KernelBody`, consistent with the existing 4-pass production pipeline's handling of `KernelBody`, which causes no conflict even though the pipeline is not yet in production). The aggregated `main` calls `setAscendCKernelAttributes(main, FunctionRole::KernelEntry, inputCount)` and is renamed to `graph_name`, following the existing single-subgraph pipeline rule: `CamelToLowerSneak(GenValidName(fused_graph_name))`.

#### 3.2.3 Looping `StaticPlanSelector`

The handling of `node_idx_to_scheduled_results` in the four functions is uniformly changed to:

```cpp
for (size_t subgraph_id = 0; subgraph_id < fused_result.node_idx_to_scheduled_results.size(); ++subgraph_id) {
  const auto &plans = fused_result.node_idx_to_scheduled_results[subgraph_id];
  // The logic previously targeting .front() / node_idx_to_scheduled_results[0] is replaced with subgraph_id parameterization
  ...
  selections.push_back(std::move(selection));  // SelectStaticWinner scenario
}
```

`model_infos.find(0U)` correspondingly becomes `model_infos.find(subgraph_id)`. On validation failure, the diagnostic drops 'multi-subgraph fusion is not supported' and instead reports the error locating the concrete subgraph index. The function signatures (including the `selections` output type `std::vector<PlanSelection> &`) stay unchanged.

## 4 Non-Functional Requirements

### 4.1 Maintainability

The new logic is concentrated in one new pass (`GenAggregateKernelBody`) and the internal loop body of `StaticPlanSelector`. The verified-correct `GenAggregateTilingData`/`GenAggregateKernelEntry` implementations are not modified, minimizing the maintenance surface.

### 4.2 Testability

The new pass and the generalized loop body of `StaticPlanSelector` can both be unit-tested independently of the production pipeline integration progress (continuing the existing `af-opt`/UT-driven test method).

### 4.3 Portability

No platform-specific code is introduced. Function body cloning and symbol renaming are standard MLIR API operations.

### 4.4 Reliability

Before cloning, the matching relations between the aggregation contract and each plan module are fully validated (count consistency, coordinate consistency, and symbol existence). Any validation failure returns `failure()` with `emitError`, producing no half-finished source.

## 5 Performance

### 5.1 Build Duration

The new function body cloning is linear in the subgraph count N, and the cost of one clone equals the size of the cloned body (no re-analysis or IR regeneration). The expected increment to the overall build duration is negligible.

### 5.2 Execution Performance

At runtime, the dispatch path of the aggregated kernel (`scf::IndexSwitchOp` + direct calls) is semantically and cost-wise identical to the per-subgraph independent kernels before cloning. This design introduces no extra runtime branches or data copies.

### 5.3 Memory and Artifact Size

After aggregation, one kernel source file contains all function bodies of N subgraphs, and the artifact size grows linearly with N. Compared with 'one kernel file per subgraph', the total size is the same; they are just merged into a single translation unit.

## 6 API Design

### 6.1 New APIs

| API | Description |
| --- | --- |
| `mlir::afir::createGenAggregateKernelBodyPass()` | New pass factory function, returning a `GenAggregateKernelBody` pass instance. |
| `mlir::afir::registerGenAggregateKernelBodyPass()` | New pass registration function, for `af-opt` and the production pipeline builder. |

### 6.2 Modified APIs

| API | Change |
| --- | --- |
| `StaticPlanSelector::ValidateStaticSelectionInput` | Remove the multi-subgraph rejection branch and validate in a loop over subgraphs. |
| `StaticPlanSelector::ValidatePlanSelection` | Same as above. |
| `StaticPlanSelector::SelectDynamicCandidates` | Same as above. |
| `StaticPlanSelector::SelectStaticWinner` | Remove the `.front()`/`find(0U)` hard-coding and fill the `selections` output in a loop over subgraphs, with the signature unchanged. |

### 6.3 API Check Items

| Check item | Conclusion |
| --- | --- |
| Whether it is an ABI-breaking change | No. The signatures of the four `StaticPlanSelector` functions are unchanged. |
| Whether new dependencies are needed | No. |
| Whether it affects the production single-subgraph behavior | No. At N=1 the behavior is bit-identical (see 3.2 and 8). |

## 7 Software Design

### 7.1 Key Data Structures

Reuse the existing `PlanDeclaration` (`GenAggregateKernelEntry.cpp`) and `AggregateContract`. The new pass introduces no new persistent data structures and only uses, inside the pass, a local mapping table of 'declaration symbol → original definition FuncOp' to locate clones.

### 7.2 Key Flow

```
GenAggregateTilingData(plan module set) -> EntryModule(tiling schema + aggregation contract)
GenAggregateKernelEntry(plan module set, EntryModule) -> EntryModule(aggregated main + N body-less <plan symbol>_main declarations)
GenAggregateKernelBody(plan module set, EntryModule)   [new]
  for each <plan symbol>_main declaration in EntryModule:
    locate the original definition in the matching plan module through the aggregation contract
    clone its body into the declaration
  promote EntryModule.main to FunctionRole::KernelEntry, rename to graph_name
translateToAscendC(EntryModule) -> independently compilable AscendC source
```

### 7.3 Changes to Submodules

- `conversion/AFIRToAscendC/`: Add `GenAggregateKernelBody.h`/`.cpp`, integrated into the `addAFIRToAscendCPipeline` builder, positioned after `GenAggregateKernelEntry`.
- `bridge/StaticPlanSelector/`: Internal loop refactoring of `StaticPlanSelector.cpp`. `StaticPlanSelector.h` is unchanged.

### 7.4 Error Handling

- No matching original definition found at the cloning stage (symbol missing, or aggregation contract coordinates not matching the actual plan module): return `failure()`, `emitError` at the declaration location, carrying the missing `subgraph_id`/`plan_id` information.
- A subgraph index of `StaticPlanSelector` has no entry in `model_infos`: return the error locating the concrete subgraph index, no longer using the unified 'multi-subgraph not supported' message.

## 8 Compatibility Check

- Single-subgraph input (N=1): The existing N=1 simplified paths of `GenAggregateTilingData`/`GenAggregateKernelEntry` are unchanged. The new `GenAggregateKernelBody` performs the same cloning on the single declaration, with behavior identical to 'directly performing KernelEntry promotion on a single plan'. The `StaticPlanSelector` loop body executes only one iteration, and the selection result matches production.
- The existing 4-pass production pipeline (`AFIRLoopGenerate`/`AFIRPipelineSync`/`AFIRMemoryAllocate`) only handles `FunctionRole::KernelBody`. Each subgraph function body produced by cloning in this design is unset or set to `KernelBody` by default, compatible with the existing handling of that pipeline, causing no conflict.

## 9 Test Design

### 9.1 Test Boundary

- Coverage: correctness of the aggregated Tiling Schema (N=1, N=2), correctness of the aggregated dispatch skeleton (continuing the existing `GenAggregateKernelEntry` UT), correctness of function body cloning, correctness of KernelEntry promotion and naming, correctness of multi-subgraph best-selection in `StaticPlanSelector`, and contract error paths.
- Not covered: Cube/CV scenarios (already rejected by existing checks, no new cases needed) and end-to-end performance testing after pipeline integration (the pipeline itself is not yet in production, out of the scope of this design).

### 9.2 Test Cases

| Case | Input | Expected result |
| --- | --- | --- |
| Single-subgraph aggregation regression | 1 plan module | The aggregation result is bit-identical to the production single-subgraph pipeline |
| Two-subgraph aggregation | 2 plan modules with different `subgraph_id`s | The aggregated `main` body no longer contains body-less declarations, and `translateToAscendC` produces complete compilable source |
| Argument key conflict | 2 plan modules with same-name different-type argument keys | Returns `failure()` |
| Aggregation contract mismatch with plan modules | A coordinate in the aggregation contract has no matching module in the plan module set | Returns `failure()`, with the diagnostic containing the missing coordinate |
| `StaticPlanSelector` multi-subgraph selection | `node_idx_to_scheduled_results.size() == 2` | The `selections` output contains 2 `PlanSelection`s, each matching the correct subgraph and best template |

### 9.3 Test Commands

```bash
cmake --build build --target af-mlir-unittests
./build/af-mlir-unittests --gtest_filter='*AggregateKernelBody*:*StaticPlanSelector*'
```

## 10 Acceptance Criteria

- In both the N=1 and N≥2 scenarios, the aggregated entry module can produce, through `translateToAscendC`, complete AscendC source without empty-body stub functions.
- At N=1, the output is bit-identical to the production single-subgraph pipeline (no behavior regression).
- The four `StaticPlanSelector` functions no longer return the 'multi-subgraph fusion is not supported' error for multi-subgraph inputs, and can select independently for each subgraph.
- All test cases listed in chapter 9 pass.
