# Design of the Bridge Organization from Schedule to MLIR-Codegen, the Low-Duration Compilation and Execution Scheme, and the ATT Interaction

English | [简体中文](./2026-08-18-schedule-space-att-mlir-inductor-architecture.md)

> Status: Functional requirement 1 (`TilingFieldSchema`), 2 (`AttSchemaAdapter`), 3 (`StaticPlanSelector`), 4 (dynamic/static candidate
> selection strategies), and 6 (structural fingerprint) are implemented with UT coverage; functional requirement 5 (changing the compilation driver to call bisheng directly) is not implemented and is deferred;
> "how the production entry assembles candidates" (originally functional requirement 2) remains an open dependency; the AFIR `node_id`→`subgraph_id` and
> variant→template renaming and the `PyStructType` validation convergence are complete, see the eighth-version notes.
> Date: 2026-08-19 (this version):
>   1. The `node_id` concept is renamed to `subgraph_id` (more accurate: it corresponds to one original `AscBackend` subgraph, not an IR node);
>   2. The over-designed `ScheduleResultView` type is removed; plan/stage/template numbering remains vector subscripts, with no special wrapper needed;
>   3. All new code is placed uniformly under the `autofuse/mlir/` directory, with legacy code gaining only a few call sites and no refactoring;
>   4. The original "att-bridge" is split into two components with clear responsibilities: `AttSchemaAdapter` (connecting ATT output with the unified schema) and
>      `StaticPlanSelector` (selecting the winner before compilation for static shapes);
>   5. "Pre-compiled shared runtime" is changed from "to be researched" to "confirmed infeasible within public interfaces per CANN public documentation", see "Assumptions and Dependencies".
> Fourth-version date: 2026-08-20 (review corrections, not changing the design conclusions):
>   1. Corrects the description of the field generation logic of `codegen::TilingData::Generate` in functional requirement 1 (it actually is
>      `ProcessSingleGroup`/`ProcessMultiGroup` traversing `GetAllSizeVar()`, not `impl_graphs[0].GetAllAxis()`);
>   2. Corrects the fictional section reference to "Section 4.2" of the 07-27 document into concrete section names;
>   3. Corrects the wording of the reference to Section 6.1 of the 08-12 document, changing "measured evidence" to "source-walk evidence" to avoid overstating the evidence strength;
>   4. The original "functional requirement 8" (`TilingDataType` convergence of duplicated validations) is compressed into one follow-up task note, no longer occupying the full four-part format;
>   5. The security check adds explicit conclusions for the two red lines of Python/C++ binding exceptions/GIL and incremental/offline builds.
> Fifth-version date: 2026-08-20 (scope adjusted because of PR `feat/mlir-tiling-data-header` (#19); work can proceed independently without waiting for its merge):
>   1. Found that PR#19 has implemented `GenTilingDataPass`/`runGenAggregateTilingData`/`runGenAggregateKernelEntry`/
>      `TilingDataHeaderEmitter`, highly overlapping with the original functional requirement 1's `ToPyStructType` and the original functional requirement 2's `BuildScheduleBundle`,
>      and has already modified `GenKernelEntry.cpp` (conflicting with this document's "do not modify" assumption), see "Assumptions and Dependencies";
>   2. The original functional requirement 1 is split: only the non-MLIR field schema part serving ATT and legacy `codegen_tiling_data.cpp` is kept,
>      removing `ToPyStructType`/`mlir/bridge/TilingSchemaToMlir/` (that output's equivalent is provided by PR#19's
>      `GenTilingDataPass`);
>   3. The original functional requirement 2 (the Bridge production entry and Bundle assembly) is demoted from detailed design to one "open dependency": only the
>      interface boundary of the `PlanSelection` list is declared; how to assemble compilable artifacts is not designed in this document, to be supplemented after the final shape of PR#19 (especially
>      its explicitly blank SR/Entry module final link/finalize scheme) is determined;
>   4. The original functional requirements 3/4/5/6/7 (`AttSchemaAdapter`, `StaticPlanSelector`, the dynamic/static shape compilation unit strategy,
>      switching the compilation driver to bisheng, and the structural fingerprint interface) do not conflict with PR#19, are renumbered as functional requirements 2-6, and can be designed and
>      delivered independently of PR#19's merge pace;
>   5. The renaming scope of `node_id`→`subgraph_id` is marked as "to be re-verified after PR#19 lands", because the files added by PR#19
>      (`GenAggregateKernelEntry.cpp`/`GenAggregateTilingData.cpp`) also use `node_id`, covering more files than the two
>      originally listed in this document.
> Sixth-version date: 2026-08-20 (development corrections on this branch): adds document navigation, coordinate mapping, the ATT/runtime layering, versioned cache keys, and the production MLIR pipeline seams.
> Seventh-version date: 2026-08-21 (review after development, not changing the design conclusions):
>   1. PR `feat/mlir-tiling-data-header` (#19) has been merged (`f63608a2`); the whole text changes "PR in flight/not yet merged" to "merged";
>   2. Functional requirements 1 (`TilingFieldSchema`, `mlir/common/tiling_schema/`), 2 (`AttSchemaAdapter`,
>      `mlir/bridge/AttSchemaAdapter/`), 3 (`StaticPlanSelector::SelectStaticWinner`), 4
>      (`SelectDynamicCandidates`), and 6 (`mlir/common/fingerprint/`) are all implemented per the interfaces of this document, with corresponding UTs
>      (`mlir/test/ut/schedule/`), and the corresponding sections add "implemented" annotations and file paths;
>   3. Functional requirement 5 (changing the compilation driver to call bisheng directly) is confirmed not implemented and deferred; the title notes "deferred for now", and this version does not change
>      that conclusion;
>   4. **The open dependency (originally functional requirement 2, how the production entry assembles candidates) is re-verified as still unresolved**: `Codegen::GenerateForInductor`
>      still only calls the `MaybeDumpAfirFromSchedule` diagnostic dump hook; PR#19's `runGenAggregateKernelEntry` only generates private forward declarations
>      (`declaration.setPrivate()`, empty bodies) for each SR module in the Entry module, and has not moved the SR function bodies into the Entry module's symbol table — that is, the step of "the final link/finalize of the SR module and the Entry module" is
>      still missing after PR#19's merge; this document keeps listing it as an open dependency and does not treat it as resolved just because PR#19 is
>      merged;
>   5. The renaming scope of `node_id`→`subgraph_id` is re-verified as consistent with this document's original prediction (`AfirBuilder.cpp`,
>      `ScheduleToAfir.cpp/.h`, and PR#19's new `GenAggregateKernelEntry.cpp`/`GenAggregateTilingData.cpp`
>      all still use `node_id`/`autofuse.node_id`), but the renaming itself has not been executed and remains a follow-up task, not completed in this phase.
> Eighth-version date: 2026-08-21 (naming and validation convergence):
>   1. The `node_id` in AFIR Modules, bridge DTOs, aggregate contracts, and tests has been unified as `subgraph_id`; the legacy
>      `node_idx_to_scheduled_results` field name stays unchanged;
>   2. `impl_graphs` is uniformly called template in AFIR, and the related attributes, DTOs, selectors, function names, and tests change from variant to
>      template;
>   3. The duplicated validation of `emitasc::PyStructType` and the ABI `TilingData` has converged into the `AscendCKernelABI` helper; the AFIR core adds
>      no isomorphic struct types, and EmitAsc types still belong only to the `AFIRToAscendC` backend boundary.
> Migration order: consistent with the 07-27 document, Codegen → the ATT interaction layer → Schedule; this version covers only the Codegen stage and the ATT interaction layer.

Reading navigation: read Chapters 1-2 first to understand the problem, scope, and status; then Chapter 3's functional boundaries and data flow; Chapters 4-6 describe performance,
APIs, and the software structure respectively; Chapters 7-10 give security, compatibility, testing, and acceptance conditions. Content marked "currently implemented" comes from existing source walks,
content marked "planned" is not yet implemented, and content marked "open dependency" is not a commitment of this implementation.

**Design Document Check Results**

- [x] Cross-feature impacts: checked item by item per `cross_feature_check.md` for SuperKernel, Autofuse graph optimization/Codegen, AscendC/Runtime, Python/C++ bindings, build packaging, testing, performance, and compatibility, see Section 3.3.5.
- [x] Coding red lines: checked per `编码红线.md` for external input index validation, integer overflow, resource lifecycles, ABI/API compatibility, graph rewrite determinism, and runtime interface lifecycles, see Chapter 7.
- [x] Test design: covers schema unification, ATT adaptation, static specialization pruning, compilation driver switching, and legacy fallback; the schema/ATT
  adaptation/candidate selection parts have landed UTs (`mlir/test/ut/schedule/`), and the production entry assembly part is to be supplemented after its detailed design is determined.
- [x] Performance evaluation: gives the evaluation criteria of compilation duration and execution performance by stage, without substituting design speculation for measured data.

# 1 Introduction

## 1.1 Purpose

Autofuse is migrating the Codegen module from ascir to MLIR (the AFIR dialect), with the overall chain still Inductor + Autofuse (Schedule + ATT) +
MLIR (Codegen). This document answers three concrete questions:

1. What organization form should the Bridge use when converting the `FusedScheduledResult` produced by `Schedule` into AFIR, so that it supports both MLIR
   Codegen and minimal changes to ATT?
2. How should the various templates finally generated by Codegen be compiled and executed, to significantly reduce compilation duration in the Inductor scenario without changing the current
   one-launch execution semantics?
3. How does the legacy ATT module interact with the new MLIR-Codegen module, that is, how is `TilingData` aligned on both sides?

The conclusions have been aligned with the owner, and this document turns them into an implementable design.

## 1.2 Scope

This design includes:

- the unified generation scheme of the `TilingData` field layout, shared by legacy Codegen and ATT (the non-MLIR part);
- the interface between ATT and the new MLIR-Codegen (without changing ATT's core solver);
- the candidate selection strategies for dynamic and static shape scenarios (which candidates are selected before compilation, not covering "how to assemble compilable artifacts");
- the scheme of switching the compilation driver from "one CMake configure per kernel" to calling bisheng directly;
- the structural fingerprint pre-positioning scheme for Inductor/torchair (interface level, without modifying the torchair repository);
- the directory ownership and dependency boundaries of new code (as much as possible under `autofuse/mlir/`, with legacy code receiving only minimal invasive calls).

This design does not include:

- re-designing ATT's solver, scoring formulas, or candidate enumeration algorithms;
- the MLIR migration of the VF and CV scenarios inside Codegen (migrated separately per the owner's request);
- the end-to-end integration of Inductor + Autofuse (Schedule+ATT) + MLIR (Codegen) (a separate task, depending on this document's components landing);
- changes to the scheduling algorithms inside `optimize::Optimizer`;
- immediately deleting legacy C++ types such as `FusedScheduledResult` and `codegen::TilingData`;
- a pre-compiled shared runtime (confirmed infeasible within public interfaces, see "Assumptions and Dependencies");
- support for `node_idx_to_scheduled_results.size() > 1` (multiple `AscBackend` subgraphs), continuing the legacy fallback, consistent with the 07-27 document's conclusion;
- **the production entry assembly scheme of the `FusedScheduledResult` → AFIR bridge** (originally functional requirement 2): highly overlapping with PR
  `feat/mlir-tiling-data-header` (#19, merged) and partially conflicting in architecture; this document does not pre-bind an implementation and only declares the interface
  boundary; after PR#19's merge, re-review confirms that its own blank "SR module and Entry module final link/finalize" is still unresolved, and the concrete scheme
  is to be designed separately, see "Assumptions and Dependencies".

# 2 Overall Description

## 2.1 Software Overview

### 2.1.1 Project Introduction

The current main chain:

```text
OriginGraph → optimize::Optimizer → FusedScheduledResult → ATT generates host tiling source code
  → legacy Codegen generates one AscendC kernel entry → bisheng compilation → kernel.so + wrapper.so
  → dlopen on the Inductor side, calling AutofuseTiling + AutofuseLaunch, one runtime launch
```

The four-layer structure of `FusedScheduledResult` (`common/schedule_result.h:23-63`):

```text
FusedScheduledResult
  node_idx_to_scheduled_results[node_index]     # the legacy field name is unchanged; this document calls the ID concept of this dimension subgraph_id
    ScheduledResult[result_index]                # one complete execution scheme ("plan" below)
      ScheduleGroup[group_index]                 # one execution stage in the scheme
        impl_graphs[template_index]                # one implementation template (af::AscGraph) of that stage
```

Naming note: the legacy field name `node_idx_to_scheduled_results` itself is not changed. But its subscript corresponds to one original
`AscBackend` subgraph (an independent subgraph before fusion), not an operator/IR node; this document and the new code uniformly use **`subgraph_id`**
to refer to this concept, not `node_id`, avoiding confusion with "node". The three names `plan_id`/`stage_id`/`template_id` are kept (corresponding to
`ScheduledResult`/`ScheduleGroup`/`impl_graph`); the real execution semantics of `GenMulGroupKernelWithRegTilingKey` has been checked, and the mapping is accurate. The current implementation has unified the AFIR attributes, contract keys, parameters, and local variables in
`AfirBuilder.cpp`, `ScheduleToAfir.cpp/.h`,
`GenAggregateKernelEntry.cpp`, and `GenAggregateTilingData.cpp` to
`subgraph_id`; this is only a semantic naming adjustment, not changing the legacy containers or execution behavior.

Coordinates are the only association key of all candidates, tiling fields, and dispatch, and pointer addresses, graph names, or `tiling_key` are not used instead:

| Coordinate | Legacy source | Semantics | Planned consumers |
|---|---|---|---|
| `subgraph_id` | The outer subscript of `node_idx_to_scheduled_results` | The stable position of the original `AscBackend` subgraph in the fusion result; Phase 1 accepts only one subgraph | AFIR Module attributes, error diagnostics, fingerprint |
| `plan_id` | The outer `std::vector<ScheduledResult>` subscript | One complete execution scheme; ATT may return its choice at runtime | `PlanSelection`, Entry dispatch |
| `stage_id` | The `ScheduledResult::schedule_groups` subscript | An execution stage in the scheme | `func.func`'s `afir.stage_id` |
| `template_id` | The `ScheduleGroup::impl_graphs` subscript | An implementation graph within the stage | `func.func`'s `afir.template_id` |

The following fields must keep the same semantics in the bridge and the ATT adapter; copying only the IDs while losing the scheduling constraints is not allowed:

| Legacy field | Target representation | Handling when missing |
|---|---|---|
| `ScheduleGroup::double_buffer` | `afir.double_buffer` of the AFIR graph function, also entering the tiling/schema input | Fails and falls back to legacy when the field cannot be encoded |
| `ScheduleGroup::graph_name_to_score_funcs` | Looked up by `impl_graph` name and written into `GraphInfo::score_func` | No match follows the current legacy default, but a diagnostic must be recorded |
| `ScheduledResult::var_relations` | `afir.var_relations`, keeping dst/src stage, variable names, and expressions | The plan is rejected when any relation cannot be serialized |
| `score_func`, `is_reduce_mem_reuse`, `enable_group_parallel`, `cube_type` | `afir.*` Module attributes, passed to the ATT model | An unsupported `cube_type` goes to an explicit Unsupported, not silently degraded to a default value |
| `origin_vars`, shape guards/asserts, workspace plan | AFIR Module/function attributes and `BufferDescDTO`, used by tiling and resource checks | The whole fusion falls back when workspace/expression overflows or is invalid |
| `input_nodes`, `output_nodes`, `workspace_nodes`, `gm_tensor_sizes`, `frontend_shape_vars` | Inputs of the tensor/buffer ABI, workspace descriptions, and the shape environment; cannot be re-derived from impl graphs | Fields not yet consumed by the current pipeline are kept as versioned opaque payloads, with structured mapping completed before production wiring; silent dropping is forbidden |

Legacy fields that cannot be structured immediately are saved as opaque payloads with a schema version, keeping the original expressions and order. The opaque payload must not
participate in device-side indexing or memory offset computation; downstream may consume it only after field validation is complete.

When `node_idx_to_scheduled_results.size() > 1`, multiple subgraphs must not be compressed into the same `subgraph_id`; Phase 1 returns
`Unsupported` and keeps the legacy path. This way, coordinates can be extended when multi-subgraph support is added later, without changing the meaning of already-cached artifacts.

Existing MLIR-side implementations directly relevant to this document:

- `mlir/bridge/ScheduleToAfir/ScheduleToAfir.cpp`: implements "one `ScheduledResult` → one AFIR `ModuleOp`";
  Module/func attributes already carry `subgraph_id`, `plan_id`, `stage_id`,
  `template_id`, `double_buffer`, workspace, and other information, but it triggers only when the unified dump prefix (`ascir::utils::GetDumpFilePrefix()`) is set — it is a debug
  dump hook, not a production entry (`ScheduleToAfir.h:11-21`).
- `mlir/conversion/AFIRToAscendC/GenKernelEntry.cpp`: implements the two-level
  dispatch of a multi-plan bundle → a unified `kernel_entry` (the outer level selects the plan by `afir.plan_id`, and within the plan selects the
  template by `afir.stage_id`/`afir.template_id`, using nested `scf.index_switch` instead of Cartesian expansion), and already expresses the tiling data layout as the typed
  `ascendc.tiling_schema` (`emitasc::PyStructType`) Module attribute.
- Gap: the set of independent Modules produced by `ScheduleToAfir` has never been assembled into the bundle Module expected by `GenKernelEntry` (with
  `autofuse.fused_entry_name`/`ascendc.tiling_schema`), and `ScheduleToAfir` itself has no production entry.
- **PR#19 (merged)**: `feat/mlir-tiling-data-header` (#19, author zqmin, directly based on the preceding code status, merged into
  `af-mlir`/this branch, 15 commits in total, `f63608a2`) implements one solution to this gap: `GenTilingDataPass` derives the single-SR schema from the bridged
  AFIR IR (producing `ascendc.tiling_schema`); `runGenAggregateTilingData`/
  `runGenAggregateKernelEntry` aggregate multiple independent SR Modules into one Entry module (the `autofuse.sr_entries`
  contract + cross-module declarations/dispatch); `TilingDataHeaderEmitter` recursively generates a C++ header from the schema. The cost is that it
  changed `GenKernelEntry.cpp` by 287 lines (dispatch changed from "three levels of plan/stage/template within a single module" to "stage/template within an SR module + an independent aggregation layer"). **Post-merge re-review confirms**: its multi-module aggregation scheme still leaves blank "the final link/finalize of the SR module and the Entry
  module" — `runGenAggregateKernelEntry` currently only generates private forward declarations (empty bodies) for each SR module in the Entry module, and has not moved the SR function bodies into the Entry module's symbol table; the step of "how multiple independent modules become a single `__global__` symbol compilable by bisheng" is still unsolved; meanwhile it does not cover the field unification between ATT and legacy
  `codegen/codegen_tiling_data.cpp` at all (the schema flows only inside the MLIR world). This document therefore keeps listing
  "production entry assembly" (originally functional requirement 2) as an open dependency, not treating it as resolved just because PR#19 is merged, and does not pre-design an implementation that conflicts with it,
  see "Assumptions and Dependencies".

The real calling convention of `AutofuseLaunch` (the signature is at `autofuse/codegen/codegen_kernel.cpp:4515`, the `<<<>>>` call sites at
`:4911-4914`, consistent with torchair `inductor_npu_ext`'s `_asc_codegen.py`/`revert_ascir.py`):

```cpp
extern "C" int64_t AutofuseLaunch(uint32_t blockDim, void* stream, /* tensor/workspace parameters */,
                                   AutofuseTilingData* tiling_data) {
  graph_name<<<blockDim, nullptr, stream>>>(/* parameter expansion */);
  return 0;
}
```

The ellipses above are not a variadic interface: the actually generated declaration expands per the fused graph into input pointers/counts, output pointers/counts, `workspace`,
and `AutofuseTilingData*`, with the order determined by `GetScheduledResultInputOutput`. MLIR Phase 1 must keep this
host C ABI byte for byte (including `uint32_t blockDim`, `void* stream`, the workspace pointer, and the tiling data pointer); a new
descriptor/`LaunchFrame` ABI is outside the scope of this design.

Likewise, the existing Inductor `AutofuseTiling` generation function returns `int64_t`, writes back results through `uint32_t *workspaceSize` and
`uint32_t *blockDim`, and reads inputs by the generated shape parameters; this document does not change these fields to `uint64_t` or an opaque
payload. If the descriptor ABI evolves in the future, an adapter, dual-path tests of the old and new ABIs, and manifest version validation must be added first.

`<<<blockDim, nullptr, stream>>>` is bisheng's triple angle bracket call to compile-time-determined symbols of AscendC `__global__ __aicore__` functions. CANN's official "Kernel Launch" operator development documentation ([hiascend.com](https://www.hiascend.com/document/detail/en/canncommercial/800/opdevg/Ascendcopdevg/atlas_ascendc_10_0056.html))
shows that besides `<<<>>>`, CANN also provides the macro form `ACLRT_LAUNCH_KERNEL(kernel_name)(...)`, but it likewise depends on the `aclrtlaunch_{kernel_name}.h` header generated automatically at project build time, and the call site must see the target kernel's declaration at **compile time**,
not resolving dynamically by handle/string at runtime. That is, both CANN public kernel calling styles require "one launch corresponding to one
`__global__` function with a compile-time-known name" — a hard constraint, not an implementation choice of Autofuse itself. Therefore "whether multiple struct candidates squeeze
into the same device kernel" is not a freely chosen implementation detail: either put all candidate branches inside the body of one `graph_name` function, with
the device side jumping internally by `tiling_key` (both legacy `AppendFuncCall` and `GenKernelEntry.cpp`'s `scf.index_switch`
follow this pattern), or write one `<<<>>>`/`ACLRT_LAUNCH_KERNEL`
call site for each differently named kernel in the host wrapper, with the host-side branch executing only one of them. Both satisfy the "one launch" constraint. This document adopts the former (reusing
the pattern already implemented in `GenKernelEntry.cpp`).

The term `AutofuseLaunchV2` has no independent definition in the repository; it refers to the calling scheme of the preceding `<<<>>>` + `AutofuseLaunch` supported by bisheng compilation, and the text below uses `AutofuseLaunch` uniformly.

The status quo of `TilingData` is two independent generations aligned by naming conventions, not one schema:

- `codegen::TilingData::Generate` (`codegen/codegen_tiling_data.cpp:161`) traverses the `GetAllSizeVar()` of **all** `impl_graphs[i]` under each `schedule_group` in `ProcessSingleGroup`/
  `ProcessMultiGroup` (`:521`/`:546`) (de-duplicated by size expression strings) to generate the C++ struct declaration; `impl_graphs[0].GetAllAxis()`
  is only a narrow branch around `:231` looking up a single `kAxisTypeTileInner` axis name in the CV scenario, not the main field generation logic;
- ATT's `att/generator/tiling_data_gen/tiling_data_generator.cpp` + `tilingdata_gen_utils.cpp` independently derive same-named fields per
  `AttAxis`/`ModelInfo::arg_list`, generating C++ source text calling `set_X`/`get_X`
  (`GenTilingImplAutoFuseV3` explicitly sets `generator_config.gen_tiling_data = false`, i.e. trusting that Codegen's copy has already
  generated the same-named struct).

There is an explicit comment in `att/gen_model_info/gen_model_info.cpp`: "ATT must use the same schedule result path as Codegen,
otherwise raw 1D nodes are scored by the 1D model, but Codegen finally generates the kUBFuse fixed 2D description" — showing that ATT is strongly coupled to the four-layer structure of
`FusedScheduledResult` and fields such as `cube_type`/`var_relations`/`score_func`, and requires walking the same traversal path as
Codegen. This is the concrete basis of "minimizing ATT changes": no refactoring may let ATT and Codegen walk different
traversal orders or field derivation logic.

### 2.1.2 Product Environment

- Depends on the bisheng compiler and the `<<<>>>`/`ACLRT_LAUNCH_KERNEL` kernel launch mechanism provided by the CANN Toolkit; this document does not change
  that ABI;
- The compilation driver depends on `autofuse/compiler/python/ascendc_compile.py` (calling bisheng directly, already used by the existing Inductor path)
  and `compiler/python/compile_adapter.py` (two-phase host/device compilation, PCH cache);
- No torchair/inductor-npu-ext repository code changes are involved; the fingerprint in Section 3.2.7 of this document is only an interface suggestion exposed to the torchair side, and the concrete integration is decided by torchair;
- When `ENABLE_AUTOFUSE_MLIR=OFF`, no MLIR/LLVM dependencies are introduced, and the behavior is fully identical to the current legacy.

## 2.2 Software Functions

1. **(Implemented)** Adds a unified `TilingData` field schema generator (the non-MLIR part, `mlir/common/tiling_schema/`),
   replacing the dual implementation of "independent C++ struct generation + ATT independently deriving by axis names", shared by legacy Codegen and ATT; the MLIR-side
   equivalent output (`ascendc.tiling_schema`) is provided by the merged PR#19's `GenTilingDataPass`, and this document does not re-implement it, see
   "Assumptions and Dependencies".
2. **(Implemented)** Adds `AttSchemaAdapter` (`mlir/bridge/AttSchemaAdapter/`): calls the existing ATT, aligns the results with the unified
   schema, and does not change ATT's core API.
3. **(Implemented)** Adds `StaticPlanSelector` (`mlir/bridge/StaticPlanSelector/`): in the static shape scenario, uses ATT's existing algebraic cost model to select the unique winner (or Top-N in the PGO scenario) before generating device code, compiling only the selected candidates.
4. **(Implemented)** Clarifies the candidate selection strategies for dynamic and static shape scenarios: dynamic shapes keep all candidates (the set after the existing
   structural pruning); static shapes go through `StaticPlanSelector` pruning into a single (or PGO Top-N) candidate.
   How candidates are finally assembled into compilable artifacts in both scenarios remains an open dependency, not designed in this document, see "Assumptions and Dependencies".
5. **(Not implemented, deferred)** The compilation of MLIR artifacts uniformly uses the driver style of calling bisheng directly (reusing the validated pattern of `ascendc_compile.py`,
   and integrating the `CMAKE_CXX_COMPILER_LAUNCHER`/ccache acceleration mentioned in the CANN official documentation), retiring the
   per-kernel CMake configure + make path.
6. **(Implemented)** Defines a structural fingerprint interface computable before Schedule runs (`mlir/common/fingerprint/`),
   for the Inductor/torchair adaptation layer to judge cache hits before generating source code.
7. **(Implemented)** New code is placed uniformly under the `autofuse/mlir/` directory, and legacy code (`att/`, `codegen/`) gains only a few
   call sites without refactoring existing function bodies; the new components of this document do not depend on MLIR and do not link LLVM/MLIR (`mlir/common/CMakeLists.txt` and
   `mlir/bridge/legacy/CMakeLists.txt` are verified to link only `intf_pub`/`metadef_protos_af`, without introducing LLVM/MLIR).

## 2.3 Design Constraints

- ATT's core solver (`GetModelInfoMap`, the internal algorithms of `GenTilingImplAutoFuseV3`, and the scoring formulas) is not changed;
- ATT's external function signatures are not changed; new content is integrated only through new adaptation components;
- The exported symbols, parameter order, and responsibility boundaries of `AutofuseTiling`/`AutofuseLaunch` are unchanged;
- The `<<<blockDim, nullptr, stream>>>` calling convention is unchanged, and one fused kernel still has only one runtime launch;
- The new components (schema generation, fingerprint, `AttSchemaAdapter`, `StaticPlanSelector`) are all compiled into independent CMake targets that do not link
  LLVM/MLIR, for legacy `att/` and `codegen/` to link directly, without introducing MLIR dependencies into them; this document adds no
  component depending on MLIR type construction (the original `TilingSchemaToMlir`/`ScheduleBundle` has been moved out of the scope of this document, see "Assumptions and
  Dependencies");
- The existing function bodies of legacy `att/` and `codegen/` are not refactored; at most a few lines calling the new components are added;
- Candidate selection (`StaticPlanSelector`) itself does no Cartesian expansion; how candidates are finally assembled for compilation is outside the constraint scope of this document;
- Graph rewrites and candidate numbering must be deterministic, not depending on pointer addresses or `unordered_map` traversal orders;
- All shape/tiling/workspace/block values are checked for range and overflow before use;
- `node_idx_to_scheduled_results.size() > 1` returns an explicit Unsupported in Phase 1 and falls back to legacy.

## 2.4 Assumptions and Dependencies

- **This document explicitly depends on the final shape of PR `feat/mlir-tiling-data-header` (#19, merged into `af-mlir`/this branch, `f63608a2`)**: that PR fully implements `GenTilingDataPass`/`runGenAggregateTilingData`/`runGenAggregateKernelEntry`/
  `TilingDataHeaderEmitter` (15 commits in total, see "Project Introduction"), highly overlapping with the original functional requirement 1's `ToPyStructType` and
  the original functional requirement 2's `BuildScheduleBundle`, and has already changed `GenKernelEntry.cpp` by 287 lines. This document therefore:
  (a) no longer designs `ToPyStructType`/`BuildScheduleBundle` itself, avoiding duplication or conflict; (b) lists "how the production entry assembles
  candidates and integrates `Codegen::GenerateForInductor`" as an open dependency — after PR#19's merge, re-review confirms that `Codegen::
  GenerateForInductor` still only calls the diagnostic `MaybeDumpAfirFromSchedule`, and PR#19's explicitly blank "SR module and
  Entry module final link/finalize" scheme is still undetermined, so this item remains open until it is determined; (c) the `node_id`→
  `subgraph_id` renaming has covered `AfirBuilder.cpp`, `ScheduleToAfir.cpp/.h`,
  `GenAggregateKernelEntry.cpp`, and `GenAggregateTilingData.cpp`, with legacy container names unchanged. The remaining functional requirements of this document (`AttSchemaAdapter`, `StaticPlanSelector`,
  the dynamic/static shape candidate selection strategies, and fingerprint) do not overlap with PR#19, are implemented per the interfaces, and are unaffected by its merge pace;
  the compilation driver (functional requirement 5) is not implemented and deferred;
- The CANN toolchain requires device-side branch selection to use `<<<>>>`/`ACLRT_LAUNCH_KERNEL` compile-time-determined symbols + internal `tiling_key` jumps,
  and does not require generating an independently callable symbol per candidate; this is already confirmed by the existing implementations of `AppendFuncCall`/`GenKernelEntry.cpp`
  and CANN's official "Kernel Launch" documentation, without separate validation;
- Whether to generate compile-time-constant `TILING_KEY_IS` branches for the device compiler (instead of runtime `scf.index_switch`/if branches) is to be confirmed by real-machine
  measurement; if needed, the `PlanDispatchSpecializePass` idea reserved by the 07-27 document can serve as a fallback, not blocking the rest of this document;
- **The pre-compiled shared runtime is confirmed infeasible within public interfaces**: both public kernel calling styles in CANN's official documentation
  (`<<<>>>` and `ACLRT_LAUNCH_KERNEL`) require the call site to see the target kernel's declaration at compile time (`aclrtlaunch_{name}.h`
  is generated at build time and included at compile time), not resolved dynamically by handle/string at runtime, which differs from CUDA driver API's
  `cuModuleLoad`+`cuLaunchKernel` (the caller code does not need recompilation). Red line 8 of `编码红线.md` also requires using only public
  interfaces. Therefore "one pre-compiled runtime launching any future-generated kernel" is impossible under the current public interfaces; this document no longer treats it as a research
  item and excludes it from scope directly. If a public handle-style launch API like `cuModule` exists at a lower CANN layer (not confirmed within the documents surveyed this time), it can be investigated in a separate later project, without blocking this document;
- `StaticPlanSelector` assumes that `att::GetModelInfoMap` (`att/gen_model_info/gen_model_info.h:32`, returning structured
  `ModelInfo` rather than generated code text) can evaluate the returned algebraic cost expressions directly against constant shapes without generating/compiling C++ source. This depends on whether ATT's internal `af::Expression` exposes an "evaluate directly given a variable substitution table" interface (similar to the AFIR-side
  `mlir::afir::Expression::Evaluate`). This document designs on this assumption, and **the concrete interface must be confirmed against the ATT source before implementation**; if
  `af::Expression` does not support direct evaluation, `StaticPlanSelector` needs to change to calling `GenTilingImplAutoFuseV3` to generate a tiny
  evaluation code segment, compile it, and execute it once on the host — costlier than the currently designed "pure in-memory evaluation" but still far smaller than compiling one
  device kernel; it does not affect the overall conclusion of functional requirement 3, only its specific quantitative expectation of "zero compilation overhead";
- The persistent artifact cache on the torchair side (`inductor_npu_ext/compiler/__init__.py`) currently keys on the MD5 of the generated source; the fingerprint suggestion in Section 3.2.7 of this document needs torchair-side cooperation to take effect, and this document is only responsible for exposing a computable interface; the final
  artifact key must also include the target, toolchain, pipeline, schema, and compilation option versions listed earlier in this section;
- The discussion of `emitasc::PyStructType`/backend-neutral struct-type IR representation (whether the AFIR dialect should add a public abstraction,
  reserved PTO-ISA enum values, etc.) moves out of this document together with `ToPyStructType`; the related constraints are maintained by PR#19 and
  `2026-08-05-afir-op-capability-architecture-design.md` themselves, not repeated here.

# 3 Requirement Analysis and Design

## 3.1 Overall Description

```text
FusedScheduledResult (unchanged, the legacy structure is not changed)
  │
  ├─ mlir/common/tiling_schema/ (new, does not link LLVM/MLIR)
  │    TilingFieldSchema: the C++ TilingData struct declaration + the ATT field name query interface
  │    (replacing the two implementations of codegen::TilingData::Generate and ATT's independent derivation by axis names)
  │
  ├─ mlir/common/fingerprint/ (new, does not link LLVM/MLIR)
  │    Structural fingerprint, shared by StaticPlanSelector's internal de-duplication and functional requirement 6's pre-positioned cache key with the same algorithm
  │
  ├─ mlir/bridge/AttSchemaAdapter/ (new, migration-phase component; depends on ascir + tiling_schema, no LLVM/MLIR linking needed)
  │    Calls the existing att::GenTilingImplAutoFuseV3; deleted after ATT completes MLIR migration, replaced by MLIR-native schema/tiling interfaces
  │
  └─ mlir/bridge/StaticPlanSelector/ (new, migration-phase component; depends on ascir + tiling_schema, no LLVM/MLIR linking needed)
       Called only in the static shape scenario: selects the winner with ATT's existing algebraic cost model before compilation; deleted or replaced after ATT completes MLIR migration

────────────────────────── The following is the open dependency, not designed in this document ──────────────────────────
The PlanSelection list produced by StaticPlanSelector/SelectDynamicCandidates
  → ??? (how the production entry assembles candidates into compilable artifacts; `feat/mlir-tiling-data-header` (#19) has landed but does not cover this step, to be designed separately)
      Current candidates: PR#19's four-phase pipeline GenTilingDataPass → GenKernelEntryPass → runGenAggregateTilingData →
      runGenAggregateKernelEntry (implemented, but the SR/Entry module final link/finalize is not covered)
  → AFIRToAscendC pipeline + direct bisheng compilation (the compilation driver reuses ascendc_compile.py + ccache; functional
    requirement 5 of this document, unrelated to what Module the above assembles into; whoever produces host/device source code can plug in)
  → kernel.so + wrapper.so, with the AutofuseTiling/AutofuseLaunch symbols unchanged
──────────────────────────────────────────────────────────────────────────
```

The seams of the production pipeline must be distinguished from the current dump hook. **The current implementation** allows only the following diagnostic path:
`ScheduleResultToAfir` constructs the `ModuleOp` → writing the unified dump prefix (`ascir::utils::GetDumpFilePrefix()`) on demand; it does not automatically call the
`PassManager`, nor generate `kernel.so`. **The planned path** is fixed as:

```text
ScheduleResultToAfir
  → PassManager.run (GenTilingData/GenKernelEntry/AFIRToAscendC and validation passes)
  → optional AFIR dump
  → deterministic aggregate/link/finalize (forming one compilable fused entry)
  → host/device emitter
  → ascendc_compile.py calls bisheng directly
  → kernel.so + wrapper.so
```

The ownership of `MLIRContext`/`ModuleOp` is held by a single fusion compilation task; candidates must not share a mutable
`MLIRContext` or write the same module across threads. The aggregation phase must put the called functions into the same symbol table, or establish legal references through explicit
proxy/custom symbol references; one module must not be used as the `func.call` symbol table of another module. The contract between the aggregate pass that PR#19 is responsible for and the final link/finalize is not frozen yet, so the concrete pass names and module
merging APIs remain marked as an **open dependency**; before the contract is frozen, dump results must not be claimed as executable artifacts.

Legacy-side changes: `codegen/codegen_tiling_data.cpp` adds one `mlir/common/tiling_schema` unified entry call (diagnostic,
not changing the original return value, see 3.2.1 "Output"); `att/generator/generator_utils/tilingdata_gen_utils.cpp` is not modified — that file's
utility functions only hold already-derived field name strings, with no `ScheduledResult` context, and integrating schema validation would require changing signatures and touching
multiple call sites in `tiling_code_gen_impl.cpp`, which is not achievable in "one or two lines"; the ATT-side field consistency validation is done at the text level on the generated artifacts in
`AttSchemaAdapter` (3.2.1 "Output", 3.2.3). The rest of `att/` and `optimize/` are not changed.

## 3.2 Functional Requirements

### 3.2.1 Functional Requirement 1: `TilingFieldSchema` — Unified TilingData Field Generation

**Implementation status: implemented.** `mlir/common/tiling_schema/tiling_field_schema.h/.cpp` provides
`BuildTilingFieldSchema`/`EmitTilingDataStructCpp`/`LookupFieldName` (consistent with the declarations in the "API Design" section), and has been integrated as a diagnostic call in
`TilingData::Generate` of `codegen/codegen_tiling_data.cpp` (inconsistencies only log `GELOGW`, without changing the
return value); the accompanying UT is in `mlir/test/ut/schedule/TilingSchemaTest.cpp`.

1. Introduction

   Merge "Codegen independently generating the C++ struct" and "ATT independently deriving field name text per `AttAxis`" into one shared generator, eliminating the hidden risk of the two sides aligning through naming conventions. Field names, field types, alignment, and the existing ABI are not changed (`block_dim`, `tiling_key`,
   and the `{axis}_size`/`{axis}_loop_num`/`{axis}_tail_size` naming rules are kept as-is).

2. Input

   One `ScheduledResult` (and its `plan_id`/`stage_id`, passed as ordinary function parameters, with no special wrapper type needed).

3. Processing

   - Adds `TilingFieldSchema`: an ordered list of fields, each with `name`, `type` (a pure C++ enum, not `mlir::Type`,
     referencing no `emitasc`/PyAsc types, staying independent of the MLIR and AscendC backends), and `path` (a hierarchical path such as
     `graph0_result<N>_tiling_data.g<S>_tiling_data.<field>`, doubling as the de-duplication scope key and
     the nesting key of `EmitTilingDataStructCpp`). **Implemented**: the `TilingFieldType` enum of (`mlir/common/tiling_schema/tiling_field_schema.h`)
     has the three values `kUInt32`/`kUInt64`/`kOpaqueStruct` (without `int64`, consistent with the existing field semantics of "non-negative input counts"), plus a `device_type_name` used only by opaque fields (the known device-side
     type name of API tiling nodes, left empty when unknown and output as a comment placeholder);
   - The generation rules are migrated as-is from the existing `ProcessSingleGroup`/`ProcessMultiGroup` traversal logic of
     `codegen::TilingData::Generate` (de-duplicating each `impl_graph`'s `GetAllSizeVar()` by expression string + type mapping, plus Tque/Tbuf/API tiling
     fields), without changing the produced field set; **note it is not** traversing `impl_graphs[0].GetAllAxis()` (that is
     the narrow branch looking up a single axis name in the CV scenario, unrelated to field generation, see "Project Introduction");
   - Two consumption styles are provided:
     1. `EmitTilingDataStructCpp(schema)` — generates the `BEGIN_TILING_DATA_DEF_T/TILING_DATA_FIELD_DEF_T`-style
        C++ struct declaration, replacing the current direct string assembly of `codegen::TilingData::Generate` (external behavior unchanged);
     2. `LookupFieldName(schema, semantic_key)` — lets files such as ATT's `att/generator/tiling_code_gen_impl.cpp`
        query field names when assembling `set_X`/`get_X` call text, replacing the current logic of independently re-deriving names from `AttAxis`;
   - **No MLIR conversion method is provided** (the original third consumption style `ToPyStructType`): PR#19's `GenTilingDataPass` already derives the equivalent `ascendc.tiling_schema` (`emitasc::PyStructType`) directly from
     AFIR IR; this document does not re-implement it, nor depend on it. `TilingFieldSchema` and PR#19's MLIR schema are two independent generation paths serving different consumers (the former serves
     ATT/legacy codegen, the latter serves the MLIR pipeline); their field sets should be semantically consistent, but this document does not enforce sharing
     the same code in engineering — this is the explicit boundary between this document and PR#19, avoiding mutual dependency where whoever merges first has to wait for the other;
   - This is a mechanical refactoring: converging the logic of "deriving field names from graph axes" into one place, without changing ATT's scoring/solving algorithms or the struct layout generated by Codegen; before implementation, the de-duplication and field sorting details must be fully migrated against `ProcessSingleGroup`/`ProcessMultiGroup`, and must not be
     simplified into "axis traversal" understanding only.
   - The ways the Codegen side and the ATT side integrate the unified entry differ, because the two sides are asymmetric in "whether they own the
     `ScheduledResult`/
     `FusedScheduledResult` context" (details in "Output"): the Codegen-side `TilingData::Generate` itself holds the
     `FusedScheduledResult` and can call `BuildTilingFieldSchema` directly; the ATT-side field names are passed into the utility functions of `tilingdata_gen_utils.cpp` (such as
     `WriteTilingDataElement`) only after being derived step by step inside `tiling_code_gen_impl.cpp`, and at that layer only the already-computed string set is available, with no `ScheduledResult`; integrating schema validation there would require changing these utility functions' signatures and touching
     multiple call sites in `tiling_code_gen_impl.cpp` — no longer
     "one or two lines with the rest untouched", and changing that deep is too risky without an available compilation environment for validation. Therefore the ATT side instead does the cross-validation at the
     `AttSchemaAdapter` (functional requirement 2) boundary, which already holds both the schema and the ATT generation artifacts, validating which fields the
     source text finally generated by ATT actually references, rather than intercepting some internal generation step — coverage no smaller than an internal hook,
     and no ATT-internal call signature needs changing.

4. Output

   Placement: `autofuse/mlir/common/tiling_schema/` (no MLIR dependency, an independent CMake target). The current implementation is a transition layer during the ATT/legacy
   Codegen migration; `BuildTilingFieldSchema` provides two overloads: one taking `FusedScheduledResult`
   (fusion-level input, since workspace fields and graph-level tiling keys are fusion-level data, not attributes of a single impl graph); the other
   taking `ScheduledResult`/`subgraph_id`/`plan_id` (serving legacy call sites that already traverse per `ScheduledResult`).
   This is not the input boundary of the final MLIR schema. When ATT starts migrating, the field model should be split from the legacy schedule traversal, changing to
   AFIR or backend-neutral DTO input; do not refactor this boundary prematurely before that.
   - Codegen side: `TilingData::Generate` of `codegen/codegen_tiling_data.cpp` adds one `BuildTilingFieldSchema` call after generating
     `elemwise_schedule_result`; failure only logs `GELOGW`, without changing
     `Generate`'s original return value, implementing "add one or two lines calling the unified entry, with the rest untouched" literally.
   - ATT side: `att/generator/generator_utils/tilingdata_gen_utils.cpp` is not modified (the originally planned integration point, see the explanation in "Processing" above). The field name consistency validation moves to `AttSchemaAdapter::RunAttForCandidates`
     (functional requirement 2, `mlir/bridge/AttSchemaAdapter/AttSchemaAdapter.cpp`): scan the `get_X`/`set_X`/`get_addr_X` accessor
     calls in the `tiling_func` source text generated by `att::GenTilingImplAutoFuseV3`, compare them one by one against `TilingFieldSchema`, and any missing field means failure without producing `TilingCodeBundle`.

### 3.2.2 Open Dependency (originally functional requirement 2, outside this document's detailed design scope): How the Production Entry Assembles Candidates

**Implementation status: still unresolved (re-verified after PR#19's merge).** For the chain of `FusedScheduledResult` → compilable AscendC artifacts,
this document does not design the concrete implementation of "how multiple candidates are assembled into one Module and integrated into `Codegen::GenerateForInductor`";
the reasons and status are in "Assumptions and Dependencies": PR#19 `feat/mlir-tiling-data-header` is merged, implementing the four-phase pipeline of `GenTilingDataPass →
GenKernelEntryPass → runGenAggregateTilingData → runGenAggregateKernelEntry`, but it does not cover "the SR
module and the Entry module's final link/finalize" (explicitly excluded by PR#19's own design document; post-merge re-review,
`runGenAggregateKernelEntry` still generates only private forward declarations without symbol table merging), nor is it integrated into the production entry —
`Codegen::GenerateForInductor` currently still only calls the diagnostic `MaybeDumpAfirFromSchedule`, does not trigger the
`PassManager`, and produces no `.so` (likewise explicitly excluding "default pipeline modification"). Therefore:

- The consumers of the `PlanSelection` list produced by this document's functional requirement 3 (`StaticPlanSelector`)/functional requirement 4 (the dynamic/static candidate strategy),
  and the interface they consume it through, are left blank as the input contract of the later wiring task, without pre-binding in this document;
- Whether `ScheduleToAfir` needs the `subgraph_id` renaming, and the concrete way to promote it to a production entry, remain to be designed separately (the covered
  file scope has been re-verified after PR#19 landed, see "Assumptions and Dependencies");
- PR#19 is merged, and its explicitly excluded "SR/Entry module final link/finalize" has not been filled by any later change; this document
  (or a new design document) needs to supplement the detailed design of this part, including: what Module organization form the candidates are assembled into,
  the input contract of `GenKernelEntry.cpp` after its changes, the SR/Entry module final link/finalize scheme, and how the ATT-generated tiling
  source code is integrated.

### 3.2.3 Functional Requirement 2: `AttSchemaAdapter` — Connecting ATT Output with the Unified Schema

**Implementation status: implemented.** `mlir/bridge/AttSchemaAdapter/AttSchemaAdapter.h/.cpp` provides `RunAttForCandidates`,
internally calling `att::GenTilingImplAutoFuseV3` and performing the `get_X`/`set_X` field reference scan validation; the accompanying UT is in
`mlir/test/ut/schedule/AttSchemaAdapterTest.cpp`.

1. Introduction

   Adds a thin adaptation component whose responsibility is "calling the existing ATT and aligning the results with the unified schema", without carrying ATT's algorithmic duties, without requiring ATT to
   output MLIR, and without depending on MLIR (depending only on `ascir::` and functional requirement 1's `TilingFieldSchema`).

   The adaptation results are divided into three layers, which must not be merged into one "ATT result" concept:

   - **host tiling program**: the `GetTiling`/model-evaluation host C++ source generated by ATT, responsible for reading runtime shapes and computing
     `tiling_key`, `block_dim`, workspace, and tiling fields;
   - **runtime tiling result**: the `TilingData` instance and selection result written by one `AutofuseTiling` call, with the lifecycle managed by
     the current wrapper/caller;
   - **device dispatch contract**: the `(plan_id, stage_id, template_id)` and field schema consumed by the MLIR/AscendC entry,
     describing only how to dispatch, without performing device selection in the host adapter.

2. Input

   `FusedScheduledResult`, the candidate set (the `PlanSelection` list, from functional requirement 4's dynamic candidates or functional requirement 3's
   static winner), the corresponding `TilingFieldSchema`, and `AttOptions`.

3. Processing

   - Calls the existing `att::GenTilingImplAutoFuseV3(op_name, fused_schedule_result, options, tiling_func,
     is_inductor)`, with the signature and internal implementation unchanged;
   - The field names referenced in the generated `tiling_func` (the C++ source text map) are provided by functional requirement 1's `TilingFieldSchema::
     LookupFieldName`, ensuring the ATT side and the legacy Codegen side reference the same field name source; whether the MLIR-side
     `ascendc.tiling_schema` (produced by PR#19) fields are consistent with them belongs to the integration work mentioned in the "open dependency"; this document
     only ensures the two non-MLIR consumers (ATT and legacy codegen) are consistent;
   - The tiling C++ source generated by ATT is still compiled separately per the status quo (the host phase), without being required to compile into the MLIR module; in the dynamic shape case the host program and runtime `tiling_key` selection are kept, and in the static shape case the selector only prunes candidates before compilation, without mistaking the
     host program for an already-executed runtime result;
   - `TilingCodeBundle` must carry the schema validation result and candidate coordinates, so downstream can validate whether
     `(subgraph_id, plan_id, stage_id, template_id)` is complete before generating the device entry.

4. Output

   `TilingCodeBundle`: the host tiling C++ source map generated by ATT (following the status quo), the mapping from candidate coordinates to the field schema,
   and a field consistency validation result against `TilingFieldSchema`. It does not contain the device-side runtime-selected tiling result;
   the latter is still produced by `AutofuseTiling` at execution time.

### 3.2.4 Functional Requirement 3: `StaticPlanSelector` — Selecting the Winner Before Compilation for Static Shapes

**Implementation status: implemented.** `mlir/bridge/StaticPlanSelector/StaticPlanSelector.h/.cpp` provides `SelectStaticWinner`,
internally calling `att::GetModelInfoMap` to evaluate the algebraic cost expressions and select the winner; the `PlanSelection` structure is consistent with this section's output, and the
UT is in `mlir/test/ut/schedule/PlanSelectorTest.cpp`.

1. Introduction

   **Called only in the static shape scenario**. Inductor specializes by concrete shapes by default, and the compiled artifact then serves only one known
   shape for its whole lifetime, making runtime dispatch pure waste. `StaticPlanSelector` moves ATT's existing algebraic cost scoring logic from "evaluating once per call at runtime" earlier to "evaluating once at compile time for the known constant shape", handing only the selected winner to subsequent candidate assembly and device
   compilation (the concrete assembly is an open dependency, see "Assumptions and Dependencies"), with the remaining candidates and branches not generated or compiled. This is a brand-new capability,
   with no legacy counterpart (legacy does not distinguish static/dynamic shapes,
   compiling all candidates into the same kernel), but what it **reuses** is ATT's existing scoring algorithm/expression evaluation code, not a newly written algorithm.

2. Input

   The candidate set of `FusedScheduledResult` (all plans and their stages/templates under one subgraph), the known constant
   `ConcreteShape`, and `AttOptions`.

3. Processing

   - Calls `att::GetModelInfoMap` (generating no code text, returning structured `ModelInfo` containing each candidate's algebraic cost expressions);
   - Evaluates the returned cost expressions against the known constant shapes (pure host-side arithmetic, no device compilation), compares the candidates, and selects the
     unique winner `(plan_id, [template_id...])`; the concrete evaluation interface of this step depends on the to-be-confirmed items marked in "Assumptions and Dependencies"; if
     `af::Expression` does not support direct evaluation, degrade to compiling a tiny evaluation code segment and executing it once, with cost still far smaller than compiling one
     device kernel;
   - When PGO real-machine re-verification is needed, selecting Top-N (instead of 1) candidates for subsequent device compilation and measurement is allowed; the measurement logic reuses the existing PGO
     callback mechanism, and after the winner is selected the remaining candidates and branches are pruned together, not entering the final artifact;
   - Returns failure when all candidates are invalid (unable to satisfy resource constraints), with the upper layer falling back to legacy.

4. Output

   ```cpp
   struct PlanSelection {
     size_t subgraph_id;
     size_t plan_id;
     std::vector<std::vector<size_t>> template_ids_per_stage;
   };

   bool SelectStaticWinner(const ascir::FusedScheduledResult &fused_result, const ConcreteShape &shape,
                           const AttOptions &options, std::vector<PlanSelection> &selections,
                           std::string *diagnostic = nullptr);
   ```

   The implemented signature uses a `bool` return value + output parameters + optional `diagnostic` (rather than `af::StatusOr`), consistent with the declaration in Section 5.1 of "API Design", see `mlir/bridge/StaticPlanSelector/StaticPlanSelector.h`.

   The subscript of `template_ids_per_stage[stage_id]` is the `stage_id`; a missing stage, duplicates, or out-of-range templates make
   `PlanSelection` invalid, and downstream must not guess default values.

   Placement: `mlir/bridge/StaticPlanSelector/`.

### 3.2.5 Functional Requirement 4: The Candidate Selection Strategies for Dynamic and Static Shapes

**Implementation status: implemented.** `SelectDynamicCandidates` is in the same
`mlir/bridge/StaticPlanSelector/StaticPlanSelector.h/.cpp` as `SelectStaticWinner`, with the UT in
`mlir/test/ut/schedule/PlanSelectorTest.cpp`.

1. Introduction

   Clarifies the different handling of "how many candidates should enter device compilation" in the two scenarios, producing only the candidate set
   (the `PlanSelection` list), without covering how these candidates are finally assembled for compilation (see the "open dependency"). The difference between the two paths is only the candidate
   subset size and whether functional requirement 3 is called.

2. Input

   All candidates (all plans and their stages/templates under one subgraph), plus the flag of whether the shapes are Inductor dynamic shapes
   (passed in by the Inductor adapter; Autofuse does not judge it itself).

3. Processing

   **Dynamic shapes** (shape symbols not resolved to constants at compile time, or Inductor `mark_dynamic`):

   - The compiled artifact must serve a batch of concrete shapes that appear only in the future; the compile time cannot know which candidate to select, so
     `StaticPlanSelector` is not called;
   - All candidates are kept (the set after the existing `StaticUbTemplateFilter`/`FilterComplexTilingDataScoreFuncs` structural pruning), expected to be covered by one compilation downstream (see the "open dependency"), with runtime selection of branches inside the device by `tiling_key` through the `AutofuseTiling` generated by ATT;
   - A previously mis-written judgment needs clarification: legacy `AppendFuncCall` (`codegen_kernel.cpp:3540-3564`) indeed expands all stage/template
     combinations into a flat `TILING_KEY_IS` branch chain (the branch count is the product of the template counts of the stages), but each branch
     is only a few statements calling already-generated functions, not re-expanding function bodies; the actual AscendC computation code itself
     (`kernel.Generate(...)`, `codegen_kernel.cpp:2735-2737`) was already generated only once per `(stage, template)`
     in legacy (the sum of counts). The organization of the dispatch glue code (flat branch chain vs nested `scf.index_switch`) affects only the text
     volume, and is expected not to be the main source of compilation duration (the main expected cost is the O(Σ) computation code itself); what really affects compilation duration is
     the second half of this section (static shape candidate pruning) and functional requirement 5 (the compilation driver).

   **Static shapes** (Inductor specializes by concrete shapes by default, and the compiled artifact serves only this one known shape):

   - Calls functional requirement 3's `StaticPlanSelector` to get the unique winner (or PGO Top-N);
   - Keeps only this (these) `PlanSelection`, with the remaining candidates and branches not entering downstream compilation;
   - Effect: the device compilation scale in the static shape scenario drops from "the sum of all candidates" to "1 (or PGO Top-N)",
     directly reducing bisheng compilation time and artifact size; this is one of this document's main fixes for "long compilation duration", with the other being functional requirement 5.

4. Output

   ```cpp
   bool SelectDynamicCandidates(const ascir::FusedScheduledResult &fused_result,
                                std::vector<PlanSelection> &selections, std::string *diagnostic = nullptr);
   ```

   The implemented signature likewise uses a `bool` return value + output parameters (rather than `af::StatusOr`), see
   `mlir/bridge/StaticPlanSelector/StaticPlanSelector.h`.

   (`SelectStaticWinner` is in functional requirement 3.) Both outputs are `std::vector<PlanSelection>`; the downstream consumers are to be
   determined by the "open dependency", and downstream code does not need to distinguish which path the caller took.

### 3.2.6 Functional Requirement 5: Change the Compilation Driver to Call bisheng Directly (Requires Modifying Legacy Code, Deferred for Now)

**Implementation status: not implemented, deferred.** `compiler/python/asc_codegen_compile.py` is still the path of `cmake -S . -B .` +
`make` per run, actively clearing `CMakeCache.txt`/`CMakeFiles`, and no compilation driver calling bisheng directly has been added under `mlir/`.
This section is kept as a later task, and the acceptance scope does not include this item, see "Acceptance Criteria".

1. Introduction

   The host/device source produced by MLIR Codegen uniformly goes through the direct compiler invocation style already validated by the existing Inductor path, no longer using
   the `asc_codegen_compile.py` path of `cmake -S . -B .` + `make` per run (that path actively clears
   `CMakeCache.txt`/`CMakeFiles` to force re-configuration every time, `asc_codegen_compile.py:1202-1209`).

2. Input

   The host tiling source and device AscendC source generated by MLIR Codegen.

3. Processing

   - Reuses `host_compile`/`kernel_compile` of `autofuse/compiler/python/compile_adapter.py` and
     `ascendc_compile.py`'s direct bisheng calls (`build_host_compile_cmd`/`compile_device_obj`/
     `link_shared`), without adding a second compilation driver;
   - Continues reusing the existing host PCH cache (`get_host_pch_key`/`global_pch_build`) and the CV wrapper shared cache
     (`get_shared_cv_wrapper_so_path`), both validated mechanisms that reduce repeated compilation overhead;
   - Uses the CMake standard mechanism `CMAKE_CXX_COMPILER_LAUNCHER=ccache` for host compilation steps still scheduled through CMake;
     uses an equivalent ccache compiler wrapper for steps calling bisheng directly. Both paths must fall back to the original compiler when ccache is unavailable,
     without mistaking ccache for a required dependency;
   - Does not modify the legacy TBE single-operator path (`asc_codegen_compile.py`); MLIR artifacts simply add no new dependency on it.

4. Output

   `kernel.so`/`wrapper.so` consistent with legacy (or `tiling.so`, with naming following the status quo); compilation duration removes the fixed overhead of CMake
   configure/generating CMakeLists, plus the ccache hit benefit.

### 3.2.7 Functional Requirement 6: Structural Fingerprint Pre-positioning (Interface Level)

**Implementation status: implemented (interface level).** `mlir/common/fingerprint/schedule_fingerprint.h/.cpp` provides
`ComputeScheduleFingerprint(FusedScheduledResult)`/`BuildArtifactCacheKey`, with the UT in
`mlir/test/ut/schedule/FingerprintTest.cpp`; torchair-side integration is not promised by this document, see the "Processing" section.

1. Introduction

   The current torchair `inductor_npu_ext` binary cache keys on the MD5 of the full generated source (`compiler/__init__.py`);
   even on a cache hit, the source generation process of Schedule and Codegen cannot be skipped (the 08-12 document's Section 6.1 already has the source-walk evidence:
   `NPUKernel.tracing_asc()`/`Autofuser.schedule()`/`Codegen::GenerateForInductor()` all execute synchronously in the main process,
   and asynchronous compilation is submitted only after the full artifacts are generated; there is no measured data yet, and acceptance still follows the measured results in the performance chapter). This section
   provides the pre-positioned fingerprint interface that the Autofuse side can offer and the torchair side may optionally integrate, without modifying the torchair repository code.
   The fingerprint algorithm reuses `mlir/common/fingerprint/` (the same implementation as `StaticPlanSelector`'s internal de-duplication).

2. Input

   The graph structure of the Inductor fusion (topology, shape symbol equivalence relations, target profile, compilation options), without concrete shape
   values. Ideally the input is the `FusionGraph` before Schedule runs; in Phase 1, if the Schedule cannot yet provide a stable
   pre-Schedule structural snapshot, degrading to computing the fingerprint over `FusedScheduledResult` (the Schedule output) is allowed, in which case
   only the Codegen stage can be skipped, not the Schedule stage; the implementation must honestly annotate this degradation, and must not claim externally that the Schedule has been skipped.

3. Processing

   - Exposes a structural fingerprint function computable as early as possible;
   - The fingerprint input excludes concrete shape values known only at runtime, so multiple calls with the same structure and different shapes get the same
     fingerprint (coordinating with functional requirement 4's dynamic shape path: the same fingerprint needs only one compilation);
   - This is an interface suggestion: the Autofuse side implements the computation logic, and the torchair side decides whether and when to call it to judge in advance whether the
     cache hits; this design promises no torchair-side changes.

   The fingerprint covers only the structural part; the final artifact cache must combine it with the following versioned fields into a versioned key, and must not use only the
   graph structure hash: `target_profile_version`, the CANN/bisheng toolchain version, the bridge/AFIR pass pipeline version, the ATT
   schema/strategy version, the Codegen/emitter version, compilation options, the constant set of static shapes, the dynamic/static shape mode, and
   the `TilingFieldSchema`/Entry ABI schema version. When any field is missing or cannot be serialized stably, the cache is treated as a miss and regenerated.

4. Output

   A stable, serializable, pointer-free structural fingerprint value, usable as the structural part of the versioned artifact cache key described above;
   the return value does not promise being alone sufficient to reuse `kernel.so`.

### 3.2.8 Follow-up Task (not required this time; PR#19 has landed, the total count is confirmed but concrete line numbers need re-verification when this task starts): Converge the Duplicated Validation of `emitasc::PyStructType`

The bare validation of `emitasc::PyStructType` + `getNameAttr() == "TilingData"` is duplicated in the same 5 files under
`AFIRToAscendC/`, counted as 8 sites based on the version before the `GenKernelEntry.cpp` changes (`AscendCKernelABI.cpp:76-77,112-115`,
`GenKernelEntry.cpp:44-55,63-64,141,172`, `AFIRKernelBodySignature.cpp:97,135,313`,
`AFIRMemoryAllocate.cpp:322,551`, `AFIRLoopGenerate.cpp:218`). **Post-PR#19-merge re-review**: after `GenKernelEntry.cpp`
changed by 287 lines, the bare validations in the 5 files grew to 17 sites in total, and the concrete line numbers need a new walk when this follow-up task starts; `GenKernelEntry.cpp`'s
`resolveField` also independently implements the nested field navigation once. It is suggested to add a validated wrapper type `mlir::afir::TilingDataType` in `AscendCKernelABI.h/.cpp`
(`get(Type)` doing the single `dyn_cast` + name validation, and
`resolveField(StringRef path)` converging the field navigation logic), with the 5 call sites changed to use it — a pure internal
refactoring that does not change pass output semantics. Relationship with functional requirement 1: `TilingFieldSchema` manages where fields "come from" (serving ATT/legacy codegen, generation time),
and `TilingDataType` manages "how to safely read the type when it already exists in the IR" (consumption time, MLIR side); the two do not overlap, and neither depends on
`ToPyStructType` — `TilingDataType::get` consumes the
`ascendc.tiling_schema` produced by PR#19's `GenTilingDataPass`, an independent path from this document's `TilingFieldSchema`.
This is a duplicated code problem inside the same backend, independent of the AFIR backend decoupling problem discussed in "Assumptions and Dependencies", not blocking functional requirements
1-6, and can be scheduled as an independent follow-up task outside this document's acceptance scope.

## 3.3 Non-functional Requirements

### 3.3.1 Maintainability

- New content is concentrated in new sub-directories under `autofuse/mlir/common/` and `autofuse/mlir/bridge/`, without changing `optimize/`
  or ATT's core algorithm files; `GenKernelEntry.cpp` is not involved (that file has been changed per PR#19's design, but its later SR/Entry
  module link/finalize direction is still undetermined, see the open dependency);
- `TilingFieldSchema` is a pure function generator, holding no resources requiring explicit lifecycle management;
- The dependency direction is one-way: legacy `codegen/` adds one diagnostic call pointing to `mlir/common/`; legacy `att/` adds no calls at all,
  with the ATT-side field consistency validation done read-only over ATT artifacts in `mlir/bridge/AttSchemaAdapter/`; components inside `mlir/` do not
  modify legacy code logic in reverse, only reading (`ascir::`, `att::GenTilingImplAutoFuseV3`/`GetModelInfoMap`).

### 3.3.2 Testability

- `TilingFieldSchema`: the UT compares the field names, types, and order of the new generator against `codegen::TilingData::Generate`/ATT's existing derivation logic on identical inputs for full consistency (the regression baseline uses existing test fixtures, such as
  `MakeFusedScheduledResultWithGraphs` of `tests/ut/optimize/test_buf_que_allocator.cpp`);
- `StaticPlanSelector`: the UT validates with fixed scoring/fixed shapes that the selected winner is consistent with the status quo (the PGO or model-score selection
  logic);
- Compilation driver switching: the ST validates that the exported symbols, tiling behavior, and legacy compilation artifacts of the `kernel.so`/`wrapper.so` produced by the new driver are consistent; both ccache hit/miss scenarios need correctness validation (not just performance);
- Every component of this document can have UTs independently of the "open dependency" (`TilingFieldSchema`/`AttSchemaAdapter`/
  `StaticPlanSelector`/the candidate selection strategies depend only on `FusedScheduledResult`, and the compilation driver depends only on the already-generated host/device
  source), without waiting for the production entry assembly scheme; the UTs of `TilingFieldSchema`/`AttSchemaAdapter`/`StaticPlanSelector`/the candidate
  selection strategies have landed (`mlir/test/ut/schedule/TilingSchemaTest.cpp`, `AttSchemaAdapterTest.cpp`,
  `PlanSelectorTest.cpp`, `FingerprintTest.cpp`), and the compilation driver's UT/ST are to be added after functional requirement 5 starts.
- This design adds no candidate-level parallel compilation protocol; before the final aggregate/link contract is frozen, the MLIR module construction and
  pass runs of a single fusion are serial per task. Cross-fusion asynchronous compilation continues to reuse Inductor's existing artifact process pool, avoiding shared
  `MLIRContext` or undefined cross-module symbol references.

### 3.3.3 Portability

- Target capabilities (UB/core/alignment etc.) are obtained through the existing Target Profile interface, without hard-coding chip models;
- When `ENABLE_AUTOFUSE_MLIR=OFF`, no MLIR dependencies from this document's new code paths are introduced (the new components of this document do not link MLIR);
- The fingerprint interface assumes no specific torchair version, being only an optional call point.

### 3.3.4 Reliability

- `SelectStaticWinner` returns explicit errors on invalid input (empty levels, out-of-range), without generating half-finished tiling source;
- Static shape winner selection failure (all candidates invalid) returns an error and falls back to legacy, without generating semi-valid artifacts;
- The new compilation driver cleans temporary directories on failure, leaving no half-finished `.so` that could be loaded by mistake.

### 3.3.5 Feature Cross-Impacts

| Scenario | Applicability | Analysis |
|---|---|---|
| SuperKernel Python API | Not applicable | No code, option parsing, or wheel content in `super_kernel/` is modified |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so` and the SuperKernel AOT ABI are not modified |
| Autofuse graph optimization | Applicable | The graph rewrite logic of `optimize/` is not changed; only the `node_id` semantic naming of the AFIR bridge and aggregate contract is unified as `subgraph_id`, with legacy container names unchanged |
| Autofuse Codegen/Backend | Applicable | Core scope: `TilingFieldSchema` replaces the internal implementation of `codegen_tiling_data.cpp`, ATT adaptation, candidate selection strategies, and compilation driver switching |
| AscendC API/Runtime | Applicable | The calling conventions and parameter order of `<<<>>>`/`AutofuseTiling`/`AutofuseLaunch` are unchanged, needing ST validation |
| Python/C++ mixed binding | Applicable | `compiler/python/compile_adapter.py` reuses the status quo, and it must be validated that exception propagation and the GIL boundary are unchanged |
| Build and packaging | Applicable | The new directories need CMake integration, MLIR dependencies remain isolated by the `ENABLE_AUTOFUSE_MLIR` switch, and it must be validated that the lightweight targets linked by legacy really do not pull in LLVM; no third-party download dependencies are added, and incremental/offline builds and the `--no-autofuse` scenario are unaffected, see the "Security Check" section |
| Testing and coverage | Applicable | See the "Testability" section |
| Performance and logging | Applicable | See the "Performance" section; the new components do not introduce default-on high-frequency logs |
| Compatibility | Applicable | The external `CodegenResult`, the `AutofuseTiling`/`AutofuseLaunch` symbols, and the `kernel.so`/`wrapper.so` artifact boundaries are unchanged |

# 4 Performance

## 4.1 Compilation Duration

Measure and compare against the legacy baseline separately:

- The build duration of `TilingFieldSchema` (expected to be one traversal of existing data, far smaller in magnitude than the Schedule itself);
- The duration comparison of the candidate dispatch glue code in the dynamic shape scenario (nested `scf.index_switch` vs legacy `AppendFuncCall` flat
  expansion): as described in "Project Introduction", both actually compile the same amount of AscendC computation code (both O(Σ)), differing only in the glue code's
  text volume, expected to be a secondary factor of compilation duration; who generates the `scf.index_switch` (PR#19's pipeline or a later scheme) belongs to
  the open dependency, and the measurement aims to confirm the expectation that "the glue code difference is not the main factor", without pre-judging the concrete implementation;
- The duration of `StaticPlanSelector` (expected to be pure arithmetic evaluation, far smaller than one device compilation; as described in "Assumptions and Dependencies",
  if it degrades to compiling a tiny evaluation code segment, the actual duration of this degraded path needs separate measurement), and the reduction of bisheng compilation duration after pruning to a single candidate compared with "compiling all candidates";
- The reduction of per-kernel compilation duration after switching the compilation driver from CMake to direct bisheng calls plus ccache (measured separately for cold cache and warm
  cache);
- No concrete numbers are promised; all of the above are to-be-measured items, with acceptance based on measured data, not design speculation.

## 4.2 Execution Performance

- The runtime behavior of the dynamic shape path is equivalent to the status quo: one `AutofuseTiling` + one `AutofuseLaunch`; the device-side
  `scf.index_switch` branch selection overhead is expected to be comparable to the existing `tiling_key` branch selection, needing A/B measurement confirmation, without introducing
  extra launches;
- After the static shape path prunes the unselected branches, the device-side execution path is shorter than the dynamic shape path (fewer dispatch checks),
  with execution overhead expected not to exceed the status quo, needing real measurement;
- The `<<<>>>` calling convention and current stream semantics are not changed, and no implicit synchronization is introduced.

## 4.3 Memory and Artifact Size

- In the static shape scenario the artifact size decreases because only the winner branches are kept; in the dynamic shape scenario the artifact size is of the same order as legacy's all-candidate compilation
  (`scf.index_switch` is smaller than Cartesian expansion, but still grows with the candidate count);
- ccache adds disk usage of a local cache directory, needing an evaluation of the capacity governance policy (following the existing PCH cache directory management);
- Temporary directories, CMakeCache, and similar files during compilation are in ignored directories per the existing rules.

# 5 API Design

## 5.1 Added/Modified API Description

The declarations of functional requirements 1, 2, 3, 4, and 6 have been implemented with the following signatures, consistent with the public ABI of the current checkout (see each function's implementation file
path); only `FusionGraphSnapshot`, `ArtifactVersionSet`, and `CompileOptions` remain planned interfaces, not yet implemented, requiring
the serialization fields to be frozen in the implementation task before deciding whether to expose them to torchair.

```cpp
// mlir/common/tiling_schema/tiling_field_schema.h —— no MLIR dependency, implemented
bool BuildTilingFieldSchema(const ascir::FusedScheduledResult &fused_result, TilingFieldSchema &schema,
                            std::string *diagnostic = nullptr);
bool BuildTilingFieldSchema(const ascir::ScheduledResult &scheduled_result, size_t subgraph_id, size_t plan_id,
                            TilingFieldSchema &schema, std::string *diagnostic = nullptr);
std::string EmitTilingDataStructCpp(const TilingFieldSchema &schema,
                                    std::string_view struct_name = "AutofuseTilingData");
std::optional<std::string> LookupFieldName(const TilingFieldSchema &schema, std::string_view semantic_key);

// mlir/common/fingerprint/schedule_fingerprint.h —— no MLIR dependency, implemented
ScheduleFingerprint ComputeScheduleFingerprint(const ascir::FusedScheduledResult &fused_result);
// Planned interface: used after a stable pre-Schedule snapshot exists, not yet implemented
ScheduleFingerprint ComputeScheduleFingerprint(const FusionGraphSnapshot &snapshot);
ArtifactCacheKey BuildArtifactCacheKey(const ScheduleFingerprint &structure,
                                        const ArtifactVersionSet &versions,
                                        const CompileOptions &options);  // implemented

// mlir/bridge/AttSchemaAdapter —— depends on ascir + tiling_schema, calling the existing att::GenTilingImplAutoFuseV3 without changing its signature, implemented
af::Status RunAttForCandidates(const std::string &op_name, const ascir::FusedScheduledResult &fused_result,
                                const std::vector<PlanSelection> &selections, const TilingFieldSchema &schema,
                                AttOptions options, bool is_inductor_scene, TilingCodeBundle &out,
                                std::string *diagnostic = nullptr);

// mlir/bridge/StaticPlanSelector —— depends on ascir, calling the existing att::GetModelInfoMap without changing its signature, implemented
bool SelectDynamicCandidates(const ascir::FusedScheduledResult &fused_result,
                             std::vector<PlanSelection> &selections, std::string *diagnostic = nullptr);
bool SelectStaticWinner(const ascir::FusedScheduledResult &fused_result, const ConcreteShape &shape,
                        const AttOptions &options, std::vector<PlanSelection> &selections,
                        std::string *diagnostic = nullptr);
```

The implemented signatures have several detail adjustments compared with this document's early drafts (not changing the behavioral intent): `RunAttForCandidates` additionally carries
the `op_name`/`is_inductor_scene`/`diagnostic` parameters, with `AttOptions` passed by value; `LookupFieldName`'s second parameter is
`std::string_view semantic_key`, not a dedicated `SemanticKey` type; `EmitTilingDataStructCpp` has one more
`struct_name` parameter with a default value. All are signature refinements, not affecting the behavioral contract described in this document.

Call order (within this document's scope): `SelectDynamicCandidates`/`SelectStaticWinner` (one of the two by shape mode) →
`BuildTilingFieldSchema` → `RunAttForCandidates` → **the open dependency** (how the `PlanSelection` list + `TilingFieldSchema`
are assembled into compilable artifacts; PR#19 is merged but does not cover this step, to be designed separately) → AscendC translation → functional requirement 5's compilation driver
(not implemented, deferred). On failure of any step,
the whole fusion region falls back to legacy Codegen, without generating half-finished artifacts.

`ComputeScheduleFingerprint(FusedScheduledResult)` is Phase 1's degraded entry, able to skip only Codegen; only when
`FusionGraphSnapshot` is stably serializable before the Schedule may skipping the Schedule be claimed. `ArtifactCacheKey` must consist of the
structural fingerprint, the version set, and compilation options together; the structural fingerprint must not be used alone as the shared-library cache key.

## 5.2 API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | The boundaries of the new schema/`AttSchemaAdapter`/`StaticPlanSelector` need review to confirm field and error semantics |
| API description | Whether supplementary documentation is needed | Yes | Need to explain the dependency boundary of "the directory is under mlir/ but does not link LLVM" under `mlir/common/`, avoiding accidental MLIR dependencies later |
| API compatibility | Whether behavior is compatible | Yes | The legacy path behavior is unchanged; whether the `PlanSelection`/`TilingFieldSchema` produced by this document's components are compatible with downstream (the open dependency) is re-checked after its design is determined |
| API compatibility | Whether ABI/API is compatible | Yes | `AutofuseTiling`/`AutofuseLaunch`/`CodegenResult` are unchanged; the signatures of `att::GenTilingImplAutoFuseV3`/`GetModelInfoMap` are unchanged |
| API constraints | Whether violations are reported clearly | Yes | Every new function has failure return values, without swallowing errors |
| API testing | Whether independent API cases are needed | Yes | See "Test Design" |

# 6 Software Design

## 6.1 Key Data Structures

- `TilingFieldSchema`: a value type, unchanged after compile-time generation, reusable in both C++ struct generation and ATT field queries (constructing no
  MLIR attributes; this document does not depend on MLIR);
- `PlanSelection`: a value type containing `subgraph_id`, `plan_id`, and template subscripts arranged by `stage_id`; in the dynamic shape
  scenario it is the candidate full set after structural pruning, and in the static shape scenario a single (or PGO Top-N) winner;
- `ScheduleFingerprint`: a value type without pointers, comparable and serializable, representing only the structural part; the final artifact key has additional
  target/toolchain/pipeline/schema/compilation option version fields.

## 6.2 Key Technologies/Algorithms

- Fingerprint computation: deterministic content hashing over the graph topology and the shape symbol equivalence classes, without pointer addresses;
- `StaticPlanSelector` selection: reuses ATT's existing algebraic cost expressions, evaluated under constant shapes, with no new graph traversal algorithms (the
  concrete evaluation interface is to be confirmed, see "Assumptions and Dependencies").

## 6.3 Flow Design

See the directory/dependency diagram in "Overall Description" and the processing steps of functional requirements 1-6. Exception paths uniformly return errors when adaptation components fail, with the caller
falling back to legacy Codegen, without attempting repair or generating partial artifacts; exception paths after candidates are assembled into compilable artifacts (including
the routing layer of `Codegen::GenerateForInductor`) belong to the open dependency, to be supplemented after its design is determined.

## 6.4 Changes to Submodules

| Directory | Change |
|---|---|
| `autofuse/mlir/common/` (new) | The pure field model of `fingerprint/` and the tiling schema; the current schema builder is still the ATT/legacy Codegen transition implementation, with the `af::AscGraph` input boundary replaced when ATT migrates; an independent CMake target without LLVM/MLIR linking |
| `autofuse/mlir/bridge/` (new) | Currently contains the migration-phase `AttSchemaAdapter/` and `StaticPlanSelector/`; both legacy adaptation directories are deleted after ATT completes MLIR migration, replaced by MLIR-native components. `bridge/legacy/CMakeLists.txt` adds the lightweight bridge target outside `ENABLE_AUTOFUSE_MLIR`; `AfirBuilder` remains controlled by the MLIR switch |
| `autofuse/mlir/bridge/AfirBuilder/AfirBuilder.cpp` | The AFIR Module attribute changes from `autofuse.node_id` to `afir.subgraph_id`, with template terminology synchronized |
| `autofuse/mlir/bridge/ScheduleToAfir` | The node/variant terminology in parameters, DTOs, generated function names, and diagnostics is unified as subgraph/template |
| `autofuse/mlir/conversion/AFIRToAscendC/GenKernelEntry.cpp` | Outside this document's scope; PR#19 is merged and changed this file by 287 lines per its design, but "the SR module and Entry module final link/finalize" is still unresolved, see the open dependency |
| `autofuse/codegen/codegen_tiling_data.cpp` | `TilingData::Generate` adds one diagnostic call to the `mlir/common/tiling_schema` unified entry (inconsistencies only log `GELOGW`), with the external return value unchanged |
| `autofuse/mlir/bridge/AttSchemaAdapter/AttSchemaAdapter.cpp` | Adds the field consistency validation: scans the `get_X`/`set_X` references in the `tiling_func` source text generated by ATT, comparing against `TilingFieldSchema`, and rejects producing `TilingCodeBundle` on mismatch |
| `autofuse/att/generator/generator_utils/tilingdata_gen_utils.cpp` | Not modified; that file's utility functions only hold already-derived field name strings and have no `ScheduledResult` context, and integration would require changing signatures and touching multiple call sites in `tiling_code_gen_impl.cpp`, with risk and benefit out of proportion; the consistency validation is done in `AttSchemaAdapter` instead |
| `autofuse/att/` (the rest) | Not modified |
| `autofuse/compiler/python/` | MLIR artifact compilation integrates the existing `compile_adapter.py`/`ascendc_compile.py`, adding ccache configuration, with no new compilation driver |
| `autofuse/optimize/` | Not modified |

## 6.5 Error Handling

### 6.5.1 System Errors

- bisheng subprocess compilation failure/timeout: clean temporary directories, fall back to legacy, or return an explicit error;
- Shared library loading failure: do not cache handles, and report the loading failure reason;
- ccache unavailable (not installed/mis-configured): fall back to direct compilation without cache, without blocking the build.

### 6.5.2 API Errors

- Invalid `TilingFieldSchema` input: return an `af::Status` error annotated with the source `(subgraph_id, plan_id, stage_id,
  template_id)`;
- `SelectStaticWinner` with all candidates invalid: return failure, with the upper layer falling back to legacy;
- Field names generated by `AttSchemaAdapter` inconsistent with `TilingFieldSchema`: return an explicit error without producing `TilingCodeBundle`.

# 7 Security Check

| Red line | Design measures |
|---|---|
| External inputs as indexes | `subgraph_id`/`plan_id`/`stage_id`/`template_id`/`tiling_key` are range-checked before use |
| Integer overflow/division by 0 | Fingerprint hashing, field offsets, and workspace/block computations use checked arithmetic |
| Resource lifecycles | The bisheng subprocess, temporary directories, shared library handles, and ccache directories have explicit cleanup paths |
| ABI/API compatibility | The signatures of `AutofuseTiling`/`AutofuseLaunch`/`CodegenResult`/`att::GenTilingImplAutoFuseV3`/`GetModelInfoMap` are unchanged |
| Graph rewrite determinism | plan/stage/template numbering is generated by vector subscripts rather than pointer/hash table traversal order |
| Non-open interfaces | The compilation driver calls only CANN's public bisheng/ccache command-line interfaces; kernel launch uses only the two public mechanisms `<<<>>>`/`ACLRT_LAUNCH_KERNEL`, without bypassing wrappers to call lower-level interfaces |
| Logging | The new components do not enable per-candidate/per-field high-frequency logs by default |
| Hard-coding | No chip model is hard-coded, and target capabilities are queried from the Target Profile |
| Python/C++ binding exceptions and the GIL | The new components of this document are all pure C++ layer, adding no `compiler/py_module/` binding code; reusing the existing `compile_adapter.py` call path does not change exception propagation or the GIL boundary, so the new risk is not applicable |
| Incremental/offline builds | The new CMake targets under `autofuse/mlir/common/` and `autofuse/mlir/bridge/` reuse the CMake organization of the existing MLIR sub-directories, introduce no new third-party download dependencies, and do not change `build.sh --pkg`/`--no-autofuse`/incremental build behavior; ccache is an optional accelerator, falling back to direct compilation per the "Error Handling" section when unavailable, without blocking offline builds |

# 8 Compatibility Check

- The exported symbols, parameter order, and responsibility boundaries of `AutofuseTiling`/`AutofuseLaunch` are unchanged;
- The `kernel.so`/`wrapper.so` artifact boundaries are unchanged;
- ATT's external signatures such as `att::GenTilingImplAutoFuseV3` and `GetModelInfoMap` are unchanged;
- When `ENABLE_AUTOFUSE_MLIR=OFF`, behavior and artifacts are fully identical to the current ones;
- The legacy TBE single-operator compilation path (`asc_codegen_compile.py`) is unaffected; MLIR artifacts simply stop depending on it;
- `node_idx_to_scheduled_results.size() > 1` continues falling back to legacy, without changing the current behavior;
- The MLIR attributes and aggregate contract keys of `autofuse.node_id`→`afir.subgraph_id` have been synchronized; this internal IR
  contract does not change the product's external ABI.

# 9 Test Design

## 9.1 Test Boundary

- Input boundary: single/multiple plans, single/multiple stages, single/multiple templates, empty levels, schema field inconsistency, static/dynamic shapes,
  constant evaluation failure, and all candidates invalid;
- Output validation: the fields generated by `TilingFieldSchema` are compared field by field against the legacy two independent generation results for consistency; the static shape winner
  is consistent with the existing model-score/PGO selection results; the exported symbols, tiling values, and execution results of the old and new compilation drivers' artifacts are consistent. Validation after candidates are finally
  assembled into compilable artifacts (such as bundle/Entry Module validation) belongs to the open dependency scope and is outside this document's test boundary.

## 9.2 Test Case Design

| Test category | Key test item | Test method | Case type |
|---|---|---|---|
| Function | Field-by-field comparison of `TilingFieldSchema` against the legacy two generation results | Reuse the existing golden `AutofuseTilingData` layout comparison | UT |
| Function | Four-level coordinates and legacy field mapping complete | Construct multi-stage/template results and compare AFIR attributes, ATT inputs, and opaque payloads item by item | UT |
| Function | Field names generated by `AttSchemaAdapter` consistent with `TilingFieldSchema` | Construct candidates and compare the field names referenced by `tiling_func` | UT |
| Function | `StaticPlanSelector` selection consistent with the status quo | Fixed scoring/fixed shapes, comparing the selected `(plan_id, template_id)` | UT |
| Exception | Empty levels, out-of-range indexes, schema inconsistency, all candidates invalid | Assert explicit errors and legacy fallback | UT |
| Compatibility | Versioned artifact key prevents cross-target/toolchain/schema false hits | Modify any version field and assert the key changes; missing fields are treated as misses | UT |
| Compatibility | Numeric/symbol/tiling consistency of legacy and new driver artifacts | Dual-path A/B | ST |
| Compatibility | Diagnostic dumps not mistaken for production artifacts | Assert only dumps and no `.so` are generated when production wiring is not set | ST |
| Performance | Candidate count difference before/after static shape pruning (the actual compilation duration/artifact size reduction needs measurement after the open dependency is integrated) | benchmark | Benchmark |
| Performance | Compilation duration of the CMake driver vs the direct bisheng driver (including ccache cold/warm) | benchmark | Benchmark |
| Feature cross-impact | Inductor E2E numerics and launch count consistent with legacy | End-to-end comparison (depending on the open dependency and later integration tasks) | E2E |

## 9.3 Test Commands

```bash
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8
```

Without a valid NPU environment, only the structure, code, and cache contracts are validated, without fabricating device performance results; E2E cases need a real CANN/NPU environment,
and must not be marked as passed without the environment.

# 10 Acceptance Criteria

Functional requirements 1, 2, 3, 4, and 6 are implemented per the following criteria with UT coverage (`mlir/test/ut/schedule/`); functional requirement 5 is not implemented and
deferred; the AFIR naming and `PyStructType` validation convergence are complete. The production entry assembly remains an open dependency, still marked as
outside this phase's acceptance scope.

- The field set generated by `TilingFieldSchema` is fully consistent with the legacy two independent implementations, and becomes the unique field name source on both
  the ATT and legacy codegen sides;
- The `(subgraph_id, plan_id, stage_id, template_id)` coordinates and the scheduling/resource fields of `FusedScheduledResult` map item by item,
  with non-structurable fields carrying versioned opaque payloads, and no silent dropping;
- The field names referenced by the `tiling_func` generated by `AttSchemaAdapter` are fully consistent with `TilingFieldSchema`;
- The `PlanSelection` lists produced by `StaticPlanSelector`/`SelectDynamicCandidates` follow this document's strategies (dynamic
  shapes full set, static shapes single/Top-N), with how downstream compiles them being the open dependency, outside this phase's acceptance scope;
- MLIR artifact compilation no longer depends on per-kernel CMake configure, and with ccache integrated the compilation duration has a measurable reduction compared with the legacy CMake path;
- The exported symbols of `AutofuseTiling`/`AutofuseLaunch`, the `<<<>>>` calling convention, the one-launch semantics, and the `kernel.so`/`wrapper.so`
  artifact boundaries all remain unchanged, with legacy compilation artifact numerics unchanged;
- The production wiring explicitly distinguishes `ScheduleResultToAfir → PassManager → aggregate/link/finalize → emitter`, with diagnostic dumps
  not treated as executable artifacts; the open dependency is kept until aggregate/link/finalize is frozen;
- The artifact cache key includes the structural fingerprint and the target/toolchain/pipeline/schema/compilation option versions, treated as a miss when any version field
  cannot be serialized stably;
- The UT/ST of all new components pass, and when `ENABLE_AUTOFUSE_MLIR=OFF` the behavior is fully identical to the current one; after `att/` and `codegen/` link
  the lightweight targets of `mlir/common/`, confirm no LLVM/MLIR dependency is introduced transitively;
- The pre-compiled shared runtime is confirmed infeasible under public interfaces, and is not acceptance content of this or later phases;
- Changing the compilation driver to call bisheng directly (functional requirement 5) is not implemented and deferred, outside this phase's acceptance scope;
- The open dependencies (how the production entry assembles candidates, and the actual compilation duration/artifact size reduction in the static shape scenario) remain outside this phase's acceptance scope,
  to be accepted separately after their design is determined.
