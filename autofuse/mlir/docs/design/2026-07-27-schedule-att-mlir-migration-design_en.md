# Design of Migrating the Autofuse Compilation Flow from ScheduledResult to MLIR

English | [简体中文](./2026-07-27-schedule-att-mlir-migration-design.md)

> **2026-10-22 status update**: The production MLIR Codegen routing, AFIR→AscendC, and the legacy/MLIR comparison entry have landed,
> with the switch `AF_ENABLE_MLIR_CODEGEN`; the complete ATT/Schedule migration and legacy retirement remain long-term goals.
> The following legacy dates' status and code inventory are the historical baseline, and must not be used to judge that the production chain has not been integrated. The current flow is in
> [Pass pipeline](2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md) and the [document index](../README_en.md).

> Status: Draft (the ScheduledResult → AFIR debug bridge is implemented; the Codegen/ATT/Schedule migration is not yet finished)
> Date: 2026-07-27
> Status re-check date: 2026-08-06
> Migration order: Codegen → ATT → Schedule
> Core decision: one ScheduledResult corresponds to one MLIR Module; the AF payload dialect does not define schedule, group, or result container ops
> Document type: Migration architecture design

> The current code has `ScheduleToAfir`/`AfirBuilder` constructing each legacy `ScheduledResult` into an independent AFIR Module, and outputs debug IR from the legacy Codegen path when the
> unified dump prefix (`ascir::utils::GetDumpFilePrefix()`) is set; that entry does not participate in production lowering. Module entry
> composition semantics, MLIR Codegen, the ATT Host Tiling Module, the Transform Sequence, and the Schedule migration remain planned content of this document.

### Design Document Check Results

- [x] Cross-feature impacts: checked item by item for Autofuse optimize, ATT, Codegen, Python/C++ interfaces, build delivery, and test paths
- [x] Coding red lines: ABI/API, graph rewrite determinism, Shape/tiling numeric safety, and runtime lifecycles have been checked
- [x] Test design: UT/ST/E2E coverage of the bridge, Codegen, ATT, Schedule, and static/dynamic Shapes is given
- [x] Performance evaluation: performance boundaries of IR scale, compilation duration, runtime dispatch, and static specialization are given

# Introduction

## Purpose

This document explains how to progressively migrate Autofuse from `ScheduledResult` to MLIR. The focus is not translating the existing C++ containers into Ops layer by layer, but first
distinguishing three concepts: the complete execution scheme, the generation process of the scheme, and the runtime tiling selection.

The whole document answers five questions:

1. What does each of the four layers of `FusedScheduledResult` represent?
2. Why does one `ScheduledResult` correspond to one MLIR Module?
3. How to integrate MLIR Codegen first while keeping legacy optimize and Codegen unchanged?
4. After ATT migrates, when do static Shapes and dynamic Shapes select the scheme and tiling respectively?
5. How does the Schedule finally generate the `Transform Sequence` and candidate Modules from `OriginGraph`?

If only the conclusions are needed, first read the terminology table in "Project Introduction", functional requirement 2, and the "Final Conclusion" at the end. The remaining chapters give the migration timing,
code evidence, and verification methods.

## Scope

This design covers:

- the data hierarchy in common/schedule_result.h;
- the current bridging defects of mlir/bridge/ScheduleToAfir;
- the ScheduledResult, ScheduleGroup, and tiling-key execution semantics of codegen;
- the actual responsibilities of optimize PartA/PartB;
- ATT's ModelInfo, solver, GetTiling, and optional PGO;
- the three-stage migration of Codegen → ATT → Schedule;
- the dynamic Shape generic path and the static Shape dedicated optimization.

Not done this time:

- The legacy definitions of FusedScheduledResult, ScheduledResult, and ScheduleGroup are not modified;
- legacy optimize/, att/, and codegen/ are not refactored;
- No schedule/group/result container ops are added to the AF dialect;
- No Autotune database, JIT tuning service, or remote cache is added;
- No promise that Phase 1 supports the FusedAscBackend special path of node_idx_to_scheduled_results.size() > 1.

# Overall Description

## Software Overview

### Project Introduction

The current main flow:

    OriginGraph
      → optimize::Optimizer
      → FusedScheduledResult
      → ATT generates the host tiling solver
      → codegen generates one AscendC kernel entry and several device functions
      → Ascend compiler

`FusedScheduledResult` has a four-layer data structure:

    FusedScheduledResult
      node_idx_to_scheduled_results[node_index]
        ScheduledResult[result_index]
          ScheduleGroup[stage_index]
            impl_graphs[template_index]

These layers are the legacy data organization, and container Ops need not be created layer by layer in MLIR. The following correspondence is used during migration:

| legacy layer | Real semantics | MLIR expression |
|---|---|---|
| node_index | The position of a logic graph to execute within one fused input | Phase 1 supports a single node only; no op is built |
| ScheduledResult | One complete execution scheme, also the compilation/dispatch unit of this design | One builtin.module |
| ScheduleGroup | One execution stage in the scheme | The stage_id attribute on the private func and the call order in the public entry |
| impl_graph | One implementation template of a stage | One private func.func |

The following three names are used repeatedly later:

| Name | Meaning | Lifecycle |
|---|---|---|
| Transform Sequence | A set of transformation records generating a scheme from the original graph | Exists only in the Schedule and tuning phases |
| Plan Module | The complete device execution scheme corresponding to one `ScheduledResult` | Used by ATT, Codegen, and device compilation |
| Host Tiling Module | The host-side logic selecting the Plan, stage template, and tiling parameters by concrete Shape | Static specialization or runtime execution |

### Product Environment

After migration, the following external contracts must still be kept:

- The upstream optimize still outputs FusedScheduledResult;
- The Python Codegen interface still outputs CodegenResult;
- The field layout of tiling data, block_dim, workspace, and tiling-key behavior stay compatible until ATT migration completes;
- ENABLE_AUTOFUSE_MLIR=OFF introduces no MLIR/LLVM/PyAsc dependencies;
- When the MLIR path fails, it can switch back to the legacy path for behavior and performance comparison.

## Software Functions

The migration has two states. During migration, legacy optimize is kept and its results are bridged into Plan Modules; after full migration, Plan Modules are generated directly from
`OriginGraph`.

    Migration period
    legacy optimize
      → FusedScheduledResult
      → ScheduleToMlir
      → Plan Module[]
      → MLIR Codegen
      → legacy ATT or MLIR ATT

    Final state
    OriginGraph
      → OriginGraphToMlir
      → DesignSpaceGenerator
      → Transform Sequence[]
      → Plan Module[]
      → MLIR ATT
      → MLIR Codegen

## Design Constraints

1. One ScheduledResult can generate only one Module, and the whole FusedScheduledResult must not be compressed into one Module.
2. af.schedule, af.group, and af.schedule_result must not appear inside the Module.
3. Each ScheduleGroup selects one impl_graph; all ScheduleGroups execute.
4. The public entry must express stage order, workspace passing, synchronization, and group parallel.
5. The bridge does no Cartesian expansion; the composite key is decoded in the entry and expanded by the trailing specialization pass when necessary.
6. Dynamic Shape plan selection happens in runtime GetTiling; only static Shapes can be pruned to a single winner after compilation/offline measurement.
7. Any candidate selection takes the complete ScheduledResult/Module as the unit; selecting a local optimum per Group and assuming the global optimum is not allowed.

## Assumptions and Dependencies

- `optimize::Optimizer::Optimize(AscGraph&, ...)` currently fixes the outer `node_idx` to 1, and Phase 1 supports only this input.
- `OptimizeFusedAscBackend` may produce multiple `node_index`s. Before the launch/link semantics of multiple Modules are clarified, this path continues using the
  legacy implementation.
- `score_func` is currently a C++ string. During the ATT migration it is treated as opaque metadata, without assuming it can be stably parsed into MLIR expressions.
- `ScheduleToAfir` is currently only a debug bridge, not a production Codegen entry.

# Requirement Analysis and Design

## Overall Description

This design separates "how to generate the scheme" from "how the scheme executes":

    Transform Sequence
      Records how to produce a scheme from the OriginGraph, existing only in the Schedule/tuning phases

    Plan Module
      Expresses how the scheme executes completely on the device, the common input of Codegen and ATT

    Host Tiling Module
      Expresses how to select the plan, stage template, and numeric tiling parameters under dynamic Shapes

The Plan Module no longer stores `ScheduleGroup` containers. The order of stages, template selection, workspace passing, and synchronization are all expressed by the public
entry's control flow.

## Functional Requirement 1: Confirm the Real Semantics of the Current Code

### 1. Introduction

First determine the real semantics of the four-layer structure from the current code, avoiding directly copying the C++ vector hierarchy into MLIR containers.

### 2. Input

- common/schedule_result.h;
- optimize/;
- codegen/codegen_kernel.cpp;
- att/.

### 3. Processing

#### 3.1 The Real Responsibilities of Schedule

OptimizeForHintGraph at optimize/optimize.cpp:890 performs:

1. Graph preprocessing, dtype consistency, and GraphPass;
2. Axis merging and graph legality handling;
3. ScheduleTaskGenerator::GenerateTasks;
4. Calling AutoScheduler for each ScheduleTask;
5. Finally unified Buf/Queue allocation, static UB template filtering, group parallel, and load order adjustment.

PartA's `GenerateTasks` generates structural candidates, not only selecting split axes. `optimize/platform/v1/platformv1.cpp:74` generates Split, Concat, Transpose, Reduce, and Recompute tasks in turn; Reduce may also generate the RCore two-phase `grouped_graphs`.

PartB corresponds to AutoSchedule::DoAutoSchedule:

- TilingGroup::GenTilingGroup generates axis groups;
- Enumerates TilingCases;
- Each case clones the graph;
- Scheduler::DoScheduler performs split, merge, reorder, bind, cache, and other transformations;
- Produces multiple AutoScheduleOutputs.

The non-Reduce-first-stage path puts multiple AutoScheduleOutputs into the same ScheduleGroup.impl_graphs at optimize/optimize.cpp:1020. The RCore first stage copies ScheduledResult per first-stage result at :520, then continues appending later stages.

Therefore, one `ScheduledResult` is a complete scheme; one `ScheduleGroup` is a stage in the scheme; one `impl_graph` is one implementation template of that stage.

#### 3.2 The Real Execution Semantics of Codegen

GenMulGroupKernelWithRegTilingKey at codegen/codegen_kernel.cpp:2616:

1. Traverses ScheduledResults;
2. Collects the function calls of all impl_graphs for each ScheduleGroup;
3. Calls AppendFuncCall.

AppendFuncCall is at codegen/codegen_kernel.cpp:3438. It recursively traverses per_group_func_calls, enumerating the Cartesian product. At the leaves, one tiling-key branch calls all functions in current.

Assuming two stages have 2 and 3 templates respectively, 6 combinations are generated:

    key 0 → stage0.v0 + stage1.v0
    key 1 → stage0.v0 + stage1.v1
    key 2 → stage0.v0 + stage1.v2
    key 3 → stage0.v1 + stage1.v0
    key 4 → stage0.v1 + stage1.v1
    key 5 → stage0.v1 + stage1.v2

So:

- It is not dispatched per Group independently;
- It is not dispatched per AscGraph independently;
- One dispatch executes one template selected per stage in one ScheduledResult;
- When workspace exists between stages, Codegen inserts SyncAll/PipeBarrier in between.

#### 3.3 The Concrete Problems of the Current MLIR Bridge

ScheduleResultToAfir at mlir/bridge/ScheduleToAfir/ScheduleToAfir.cpp:216 actually receives the whole FusedScheduledResult.

Its :223-231 traverses four layers directly and appends every impl_graph to the same KernelInfo.graphs:

    for node results
      for scheduled result
        for group
          for impl graph
            kernel.graphs.push_back(...)

The lost information includes:

- Which ScheduledResult the impl_graph belongs to;
- Which stage it belongs to;
- The template ordinal within the same stage;
- The ScheduledResult's score_func, var_relations, enable_group_parallel, and cube_type;
- The stage's double_buffer;
- How the public entry should select and execute each stage.

MaybeDumpAfirFromSchedule at codegen/codegen.cpp:392 is after legacy kernel, tiling_data, and tiling generation, and is controlled only by an environment variable for dumping. It is not the MLIR Codegen routing.

### 4. Output

The first change is making the bridge keep scheme boundaries, instead of adding container Ops:

    FusedScheduledResult
      → [Module(plan0), Module(plan1), ...]

and establishing a complete public entry for each Module.

## Functional Requirement 2: ScheduledResult Corresponds to Module

### 1. Introduction

One Plan Module contains at least:

- Module attributes: plan_id, legacy node/result coordinates, and shape mode;
- private funcs: one per impl_graph;
- private func attributes: stage_id, template_id, and double_buffer;
- One public kernel entry;
- The entry explicitly completing template selection, stage calls, synchronization, and workspace passing.

This information can be expressed with `builtin.module`, `func.func`, `arith`, `scf`, and backend compute Ops, without additionally defining AF container Ops.

### 2. Input

One ScheduledResult, plus the shared inputs, outputs, workspace, and origin_vars in FusedScheduledResult.

### 3. Processing

The following example represents a two-stage Reduce with two templates per stage. The example omits concrete AFIR compute ops, keeping only the control relationships:

    module @reduce_plan_1 attributes {
      afir.plan_id = 1 : i64,
      autofuse.legacy_node_id = 0 : i64,
      autofuse.legacy_result_id = 1 : i64,
      afir.stage_count = 2 : i64,
      afir.template_counts_per_stage = array<i64: 2, 2>,
      autofuse.shape_mode = "dynamic"
    } {
      func.func private @stage0_v0(
          %input: memref<?xf16>, %workspace: memref<?xf32>,
          %tiling: memref<?xi8>)
          attributes {
            afir.stage_id = 0 : i64,
            afir.template_id = 0 : i64,
            afir.double_buffer = true
          } {
        // The first Reduce splitting the AB axis
        return
      }

      func.func private @stage0_v1(...) attributes {
        afir.stage_id = 0 : i64,
        afir.template_id = 1 : i64
      } {
        // The first Reduce splitting the AC axis
        return
      }

      func.func private @stage1_v0(...) attributes {
        afir.stage_id = 1 : i64,
        afir.template_id = 0 : i64
      } {
        // The second Reduce over workspace, template 0
        return
      }

      func.func private @stage1_v1(...) attributes {
        afir.stage_id = 1 : i64,
        afir.template_id = 1 : i64
      } {
        // The second Reduce over workspace, template 1
        return
      }

      func.func public @kernel_entry(
          %input: memref<?xf16>, %output: memref<?xf32>,
          %workspace: memref<?xf32>, %composite_key: i32,
          %tiling: memref<?xi8>) {
        %c0 = arith.constant 0 : i32
        %c2 = arith.constant 2 : i32
        %stage0_template = arith.divui %composite_key, %c2 : i32
        %stage1_template = arith.remui %composite_key, %c2 : i32

        %s0_is_v0 = arith.cmpi eq, %stage0_template, %c0 : i32
        scf.if %s0_is_v0 {
          func.call @stage0_v0(%input, %workspace, %tiling) : (...)
        } else {
          func.call @stage0_v1(%input, %workspace, %tiling) : (...)
        }

        ascendc.sync_all

        %s1_is_v0 = arith.cmpi eq, %stage1_template, %c0 : i32
        scf.if %s1_is_v0 {
          func.call @stage1_v0(%workspace, %output, %tiling) : (...)
        } else {
          func.call @stage1_v1(%workspace, %output, %tiling) : (...)
        }
        return
      }
    }

This example expresses six rules:

1. The Module is the ScheduledResult;
2. Both stage0 and stage1 execute;
3. Each stage selects only one template;
4. Workspace dependencies are expressed through function parameters and call order;
5. SyncAll is a compute/synchronization op, not a container;
6. stage_id/template_id are only for analysis and validation; Codegen does not need to rebuild the legacy four-layer vectors.

#### 3.1 tiling-key Does No Cartesian Expansion in the Bridge

The current key encoding of AppendFuncCall is mixed-radix:

    key = v0 * (n1 * n2 * ... * nS-1)
        + v1 * (n2 * ... * nS-1)
        + ...
        + vS-1

The bridge writes only template_counts_per_stage, and the entry decodes with division/modulo. This way the IR size is:

    O(the sum of each stage's template counts)

rather than:

    O(the product of each stage's template counts)

If the Ascend compiler needs TILING_KEY_IS constant branches, add PlanDispatchSpecializePass at the end of AFIR lowering:

1. Read the allowed composite keys;
2. Clone kernel_entry;
3. Set the key as a constant;
4. canonicalize deletes unselected templates;
5. Emit the current TILING_KEY_IS form.

This guarantees a simple frontend IR while the backend still gets constant specialization.

#### 3.2 Precise Mapping with the Current Two tiling-key Paths

The current code has two different key semantics, and MLIR lowering must be compatible with both.

The dynamic/parse-tiling-data path:

    graph0_tiling_key
      = PlanId, i.e. the ScheduledResult subscript

    graph0_result<PlanId>_g<StageId>_tiling_data.tiling_key
      = StageTemplateId[StageId]

    The other fields of graph0_result<PlanId>_g<StageId>_tiling_data
      = That stage's TilingParams

Code evidence:

- codegen/codegen_kernel.cpp:2917 compares graphN_tiling_key with the ScheduledResult subscript i;
- att/generator/tiling_code_gen_impl.cpp:3883 also uses graphN_tiling_key to judge result_id;
- att/generator/tiling_code_gen_impl.cpp:3237 calls GetTiling of all Groups;
- :3253 reads get_tiling_key() from each group's tiling data.

Therefore MLIR ATT's PlanId + StageTemplateId[] can be packed directly into the existing fields, without modifying the runtime ABI.

The static/registered TILING_KEY_IS path compresses the plan and stage template tuple into one global key. For plan p:

    local_count[p] = product(template_counts_per_stage[p])

    key_base[p] = sum(local_count[q]), q < p

    global_key = key_base[p] + local_composite_key

For example, with plan0's template_counts_per_stage=[2, 3] and plan1=[2]:

    plan0 uses global keys 0..5
    plan1 uses global keys 6..7

This is consistent with the behavior in GenMulGroupKernelWithRegTilingKey where tiling_key is initialized outside all ScheduledResults and incremented by AppendFuncCall.

#### 3.3 How Multiple Modules Keep the Current Single Kernel Export

ScheduledResult-to-Module is a compiler-internal boundary, and does not require changing CANN's kernel packaging ABI on the first day of migration.

M1 adds PlanBundleLinker:

    Module(plan0).kernel_entry
    Module(plan1).kernel_entry
      → One compatible wrapper
      → The single extern "C" __global__ __aicore__ entry corresponding to the current fused_graph_name

Dynamic path wrapper:

    switch tiling_data.graph0_tiling_key
      case 0: call plan0.kernel_entry(
                plan0's per-stage sub tiling data)
      case 1: call plan1.kernel_entry(
                plan1's per-stage sub tiling data)

Static registered key path:

1. Find the plan by key_base;
2. Convert the global key into local_composite_key;
3. Constant-specialize the plan entry;
4. Emit the existing TILING_KEY_IS(global_key) branch.

So externally it is still the existing kernel symbol, tiling data, and tiling-key; the Module split only simplifies the MLIR internal structure.

#### 3.4 group parallel

enable_group_parallel must not be saved as an ineffective attribute only. The entry must be generated per the current Codegen semantics:

- Without data dependencies: stages execute per block range conditions;
- With var_relations/workspace dependencies: keep the order and insert synchronization;
- block_dim takes the maximum of the participating stages;
- Each stage uses its own block offset/valid core count.

Phase 1 does not redesign the parallel algorithm, and only translates legacy enable_group_parallel and the tiling fields generated by ATT.

### 4. Output

    FailureOr<SmallVector<OwningOpRef<ModuleOp>>>
    ScheduleToMlir(const ascir::FusedScheduledResult &result);

When node_idx_to_scheduled_results.size() != 1, return an explicit Unsupported and let the upper layer fall back to legacy; continuing to flatten and generate wrong IR is not allowed.

## Functional Requirement 3: Relationship with Industry Solutions

### 1. Introduction

The comparison focuses not on whether the names are the same, but on whether compilation units, search history, and runtime selection are layered.

### 2. Input

The public designs of TVM TensorIR/MetaSchedule, PyTorch Inductor, XLA, and the MLIR Transform dialect.

### 3. Processing

| System | Actual practice | Conclusion for Autofuse |
|---|---|---|
| TVM | IRModule/PrimFunc is the payload; Schedule/Trace records split, reorder, cache, and bind; tuning selects the trace of a complete workload | Do not make the schedule hierarchy a payload container; Module + Trace is reasonable |
| Inductor | The FX graph generates one or more Triton/C++ kernels through scheduler/fusion, with the wrapper expressing the full execution; static choices can be benchmarked, and dynamic Shapes use guard/symbolic code | A complete candidate may contain multiple functions/stages; a single Group must not be treated as a complete candidate |
| XLA | The HLO module/fusion is the compilation unit; selection over complete fusions or library configs; static Shapes strongly specialized | StaticExact should select the complete Module winner |
| MLIR Transform | Transform IR operates on independent payload IR with replayable traces; the search strategy is controlled by the upper driver | The Transform Sequence should not enter the AF payload Module |

One ScheduledResult corresponding to a Module is consistent with industry thinking, but note:

- The Module is the compilation/candidate unit, not requiring only one function inside;
- Autotune selects the complete Module;
- The Transform Sequence is the process producing the Module, not the Module's runtime structure;
- The industry generates legal traces with rules, and does not enumerate arbitrary permutations of transform ops.

### 4. Output

Adopt Module + Transform Sequence; do not adopt AF container ops; do not introduce a tuning database as a migration precondition.

## Functional Requirement 4: Codegen Phase 1 Migration

### 1. Introduction

legacy optimize and legacy codegen stay as-is. Add a parallel MLIR Codegen path, with off/on/compare selected at the orchestration layer.

### 2. Input

- FusedScheduledResult;
- CodegenOptions;
- The ENABLE_AUTOFUSE_MLIR and AF_MLIR_CODEGEN routing configuration.

### 3. Processing

Correct timing:

    legacy optimize
      → FusedScheduledResult
      → ScheduleToMlir
      → VerifyPlanModule
      → AFIR lowering
      → AscendC lowering/translation
      → CodegenResult

The wrong timing is the current dump hook:

    legacy optimize
      → legacy kernel/tiling fully generated
      → codegen.cpp:392 dumps MLIR afterwards

Therefore do not continue extending MaybeDumpAfirFromSchedule. The new path goes in the compiler orchestration layer, parallel to where compiler/py_module/pyautofuse.cpp:244 currently calls Codegen::GenerateForInductor:

    off     → legacy Codegen
    on      → MlirCodegenPipeline
    compare → Both sides generate, comparing schema/source/numerics, returning the legacy result

The steps of MlirCodegenPipeline must be fixed as:

1. ScheduleToMlir: one ScheduledResult generates one Module;
2. VerifyPlanModule: validates one public entry, continuous stages, unique templates, and complete workspace dependencies;
3. LowerAscGraphOps: converts the AscGraph inside each private func into AFIR;
4. LowerPlanDispatch: lowers the entry's key decoding, stage calls, and synchronization into AscendC;
5. PlanBundleLinker: assembles multiple Plan Modules into the current single exported kernel;
6. PackTilingData: keeps the existing two-level dynamic fields and static global key ABI;
7. TranslateToAscendC: outputs CodegenResult.kernel;
8. Before ATT migrates, tiling and tiling_data still call legacy ATT to generate results.

Phase 1 case order:

1. Single ScheduledResult, single stage, single template;
2. Single ScheduledResult, single stage, multiple templates;
3. Single ScheduledResult, multiple stages, single template per stage;
4. Multiple stages, multiple templates, workspace;
5. enable_group_parallel;
6. Multiple ScheduledResults;
7. cube/CV special paths;
8. multi-node FusedAscBackend, handled separately last.

### 4. Output

- Externally still CodegenResult;
- No code behavior change in legacy Codegen;
- compare mode can compare function counts, stage/template mappings, tiling-key mappings, and generated code per plan.

## Functional Requirement 5: ATT Phase 2 Migration

### 1. Introduction

ATT receives a set of Plan Modules and generates host tiling code. Dynamic Shapes select the Plan at runtime, and static Shapes can be pruned to a single Plan after compilation and measurement, so the timings of the two paths must be separated.

### 2. Input

- Plan Module[];
- Shapes, dtypes, layouts;
- Target capabilities such as UB and core num;
- Optional profiling callback.

### 3. Processing

#### 3.1 The Current ATT Code Loop

The current real call chain is:

    att/gen_tiling_impl.cpp::GenTilingImplAutoFuseV3
      → GetModelInfoMap
      → TilingCodeGenerator::GenTilingCode
      → GenScheduleGroupTilingBodies
      → TilingCodeGenImpl::GenGetTilingKey
      → root GetTiling
      → optional GenPGOSearchTilingKey
      → codegen::TilingLib generates the PGO wrapper
      → optional search/config file output

Corresponding code facts:

- att/gen_model_info/gen_model_info.cpp:468 explicitly parses the four-layer structure;
- :493 generates ModelInfo for each ScheduleGroup;
- att/generator/tiling_code_generator.cpp:265 generates solver bodies per Group;
- att/generator/tiling_code_gen_impl.cpp:2573 generates GetTilingKey;
- :2611 generates the optional PGOSearchTilingKey;
- :4491 assembles the solver and entry;
- codegen/codegen_tiling.cpp:2430 onwards connects the PGO callback, with SavePGOSearchTilingData/SavePGOConfigTilingData writing files.

The current ATT is not an Autotune database system, and this migration adds no database.

#### 3.2 The Concrete Artifacts of MLIR ATT

ATT does not modify the Device Plan Module, but additionally generates the Host Tiling Module:

    module @host_tiling {
      func.func private @solve_plan0_stage0(...)
      func.func private @solve_plan0_stage1(...)
      func.func private @score_plan0(...)

      func.func private @solve_plan1_stage0(...)
      func.func private @score_plan1(...)

      func.func public @autofuse_get_tiling(...) -> i1
      func.func public @autofuse_pgo_search(...) -> i1  // only when PGO is enabled
    }

Function mapping:

| Current ATT | MLIR ATT |
|---|---|
| GetModelInfoMap/GenerateModelInfo | BuildTilingModelAnalysis(ModuleOp) |
| GenTiling per Group | solve_planX_stageY per stage |
| ScheduledResult score_func | score_planX; during the compatibility period it may call an opaque legacy helper |
| root GetTiling | autofuse_get_tiling |
| PGOSearchTilingKey | autofuse_pgo_search |
| tiling data C++ setter | PackLegacyTilingData lowering |

The logic layer uniformly uses three distinct concepts:

    PlanId
      Which ScheduledResult/Module to select

    StageTemplateId[]
      Which private func each stage selects

    TilingParams[]
      The numeric values of each stage's block_dim, tile size, workspace, etc.

PackLegacyTilingData encodes them back into the current tiling data at the last step, avoiding continued mixed use of the term tiling_key inside MLIR.

The concrete encoding follows M1:

- Dynamic: graphN_tiling_key stores PlanId, and the tiling_key of result/group sub-structures stores StageTemplateId;
- Static registered keys: key_base[PlanId] + mixed-radix(StageTemplateId[]);
- TilingParams are written back to the corresponding result/group sub-structures;
- Field names, field types, and alignment are not changed.

#### 3.3 Dynamic Shapes

Dynamic Shapes cannot select the unique Module at compile time. The correct flow is:

    Compile time
    Plan Module[]
      → BuildTilingModelAnalysis
      → Generate and compile the Host Tiling Module
      → Compile all allowed Device Plans

    Runtime
    Concrete Shape + target runtime parameters
      → autofuse_get_tiling
      → Solve each stage of every legal Plan
      → Compute the complete Plan score
      → Select PlanId
      → Write StageTemplateId[], TilingParams[], block_dim, and workspace
      → The runtime dispatches the selected Device Plan

The runtime compares complete Plans:

- Sequential stages: including each stage's cost, synchronization, and workspace;
- group parallel: compute the overall duration per the concurrency model, without simple summation;
- If any stage has no legal tiling, the whole Plan is eliminated;
- If all Plans fail, return the current ATT-equivalent error, without generating semi-valid tiling.

#### 3.4 Static Shapes

Static Shape measurement must happen after Device Plans complete Codegen/Compile:

    Plan Module[]
      → Bind static Shapes
      → Static specialization
      → ATT solver constant evaluation
      → Compile Top-N Device Plans
      → Optional PGO callback measurement
      → Select one Module winner
      → Delete other Modules and the unselected templates in the winner
      → Package

Without PGO, select the winner by ATT model score. With PGO, follow the existing callback and search/config files; no database is added.

#### 3.5 The Position of PGO

PGO cannot be placed after Candidate Module generation and before Device compilation, because the callback needs runnable kernels.

The correct position:

    Static Shape:
      Device compile → PGO measure → winner

    Dynamic Shape:
      For the given representative shapes:
      Device compile → PGO measure → generate a limited set of shape/profile configurations
      Shapes not hit still go through autofuse_get_tiling

### 4. Output

- The Host Tiling Module;
- Host tiling functions compatible with the current C ABI;
- Dynamic Shapes: runtime PlanId, StageTemplateId[], and TilingParams[];
- Static Shapes: one pruned winner Module;
- Optional PGO search/config files;
- No Autotune database.

## Functional Requirement 6: Static Shape Dedicated Optimization

### 1. Introduction

Static optimization divides into the post-processing doable during migration and the complete search possible only after the Schedule migrates; the two must not be conflated.

### 2. Input

- Plan Modules with all key dimensions known;
- target capability;
- Compilation and optional measurement budgets.

### 3. Processing

#### 3.1 Achievable During the Codegen/ATT Migration

The legacy Schedule is already finished, so only specialization of existing candidates is possible:

1. BindStaticShape: replace symbolic dims with constants;
2. canonicalize + CSE: fold Shape/stride/index expressions;
3. PrunePlanTemplate: delete templates violating constraints;
4. ResolvePlanDispatch: make PlanId/StageTemplateId constant;
5. EliminateTail: delete tail branches only when divisibility is proven;
6. LoopCanonicalize/Unroll: unroll small constant loops;
7. ExactMemoryCheck: re-validate UB/workspace peaks;
8. Optional PGO winner selection after Codegen.

This stage cannot conjure split/reorder/templates that the legacy Schedule did not generate, so the performance ceiling is still bounded by the legacy design space.

#### 3.2 The Complete StaticExact After the Schedule Migrates

Static Shapes must be visible before DesignSpaceGenerator:

    OriginGraph + exact Shape
      → Static graph simplification
      → Structural scheme enumeration
      → Exact tile factor enumeration
      → Transform Sequence
      → Plan Module
      → Exact resource filtering
      → cost Top-K
      → compile Top-N
      → Optional PGO
      → winner

The static-only search dimensions:

| Layer | Search content |
|---|---|
| Structure | Single/multi-stage Reduce, Common/AllLoad/RCore, fusion/partition/recompute |
| Axes | merge, split factor, reorder, block bind, vector axis |
| Pipeline | double buffer, queue depth, load/compute/store overlap |
| Code | tail-free vectorization, fixed mask/repeat/stride, small loop unroll |
| Memory | Exact live ranges, buffer reuse, workspace and UB peaks |

Constraints:

- Tile factors prefer enumerating the Shape's factors, keeping a few legal tail schemes additionally;
- Divisibility must be proven before deleting tails;
- bufferization/allocation is a deterministic realization pass, not arbitrary transform permutations;
- Final performance is judged by the complete Plan's device duration.

### 4. Output

- Migration period: statically specialized versions of existing Plans;
- Final state: the single winner selected from the static-only design space.

## Functional Requirement 7: Schedule Phase 3 Migration

### 1. Introduction

The Schedule migration must not infer the Transform Sequence from FusedScheduledResult; it must start from the unscheduled OriginGraph.

### 2. Input

- OriginGraph MLIR;
- Shape constraints;
- target capability;
- Search budget.

### 3. Processing

New entry:

    OriginGraphToMlir(OriginGraph)
      → Payload Module

DesignSpaceGenerator uses rules to generate legal sequences, without arbitrary A/B/C/D/E permutations:

    normalize
      → choose algorithm/template
      → partition/decompose into stages
      → choose axis mapping
      → split/merge/reorder/bind
      → choose memory strategy
      → deterministic bufferization/memory planning
      → verify

The suggested Transform op granularity:

| Current optimize behavior | Transform/Pass ownership |
|---|---|
| Split/Concat/Transpose/Reduce/Recompute tasks | rule + decompose/partition transform |
| RCore two phases | decompose_reduce transform, producing two payload funcs |
| GenTilingGroup/GenTilingCase | DesignSpaceGenerator decisions |
| split/merge/reorder/bind | Atomic transform ops |
| cache/double buffer strategies | transform parameters |
| Buf/Queue allocation | Deterministic bufferization/memory planning pass |
| dtype consistency/toposort/legalization | Ordinary analysis/passes |
| ATT cost/measurement | The ATT driver, not a transform op |

Each Transform Sequence's result is one complete Plan Module. The two-stage Reduce is still one Module with two stages inside, not two candidates.

The Transform Sequence records at least:

- The rule name and version;
- The stable parameters of each decision;
- The stable match identifiers of payload ops;
- Shape/target preconditions;
- Failure reasons;
- The canonical trace hash.

Candidate generation:

    rule legality
      → apply trace to cloned Origin Module
      → verifier
      → resource check
      → canonical hash de-duplication
      → Plan Module[]

### 4. Output

- Transform Sequence[];
- Plan Module[];
- The MLIR-native path that no longer generates FusedScheduledResult.

# Non-functional Requirements

## Maintainability

- The payload contains only computation, memory, and control flow;
- stage/template use function attributes, without adding container layers;
- ATT analysis uses a typed C++ side table, without stuffing large C++ strings into attributes;
- Shape, target, and tiling-key ABI conversions are centralized in the adapter;
- The legacy and MLIR paths do A/B through the same input/output.

## Testability

Each layer has an independent validation entry:

- ScheduledResult → Module;
- VerifyPlanModule;
- mixed-radix key encode/decode;
- Module → AscendC;
- BuildTilingModelAnalysis;
- The Host Tiling Module;
- Transform Sequence replay;
- StaticExact specialization.

## Portability

- No chip model is hard-coded;
- UB, cores, vector width, and alignment come from target capability;
- ENABLE_AUTOFUSE_MLIR=OFF discovers no MLIR dependency;
- Missing PyAsc/AscendC ops return explicit Unsupported at the lowering stage.

## Reliability

- The bridge validates empty ScheduledResults, empty stages, and duplicate template ids;
- The key range is validated before composite key decoding;
- Shape/tiling multiplications, byte counts, and workspace offsets check overflow;
- Static optimization must have verifiable proofs before deleting guards/tails;
- MLIR candidate failures eliminate only the current candidate, without polluting the Origin Module;
- PGO failures fall back to model score;
- Dynamic Shapes keep the generic solver fallback.

## Feature Cross-Impacts

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python API | Not directly applicable | This phase does not change the Python API; existing E2E runs at delivery |
| SuperKernel C++/AOT API | Partially applicable | The kernel symbol, tiling ABI, and packaging layout must be kept |
| Autofuse graph optimization | Applicable | Replaced only at M3; M1/M2 freeze legacy optimize |
| Autofuse Codegen/Backend | Applicable | The core scope of M1 |
| AscendC API/Runtime | Applicable | Synchronization, workspace, block_dim, and the PGO callback lifecycle are kept |
| Python/C++ mixed binding | Applicable | Only the MLIR routing is added, without changing the CodegenResult Python form |
| Build and packaging | Applicable | MLIR dependencies are isolated by the switch, and the run package needs validation of new artifacts |
| Testing and coverage | Applicable | Adds bridge/ATT UTs and Codegen/Schedule E2E |
| Performance and logging | Applicable | Bridge Cartesian expansion is forbidden; the runtime solver needs benchmarks |
| Compatibility | Applicable | M1/M2 keep FusedScheduledResult and the tiling ABI |

# Performance

## Compilation Duration

- The bridge IR scale must be the sum of each stage's template counts;
- Specialize composite keys only at the trailing end when truly needed;
- StaticExact uses legality filtering → hash de-duplication → cost Top-K → compile Top-N;
- compare mode is only for development/CI, off by default;
- No default INFO logs are added per op/template.

## Execution Performance

- The dynamic entry has at most one template selection per stage;
- After canonicalize, the constant tiling-key path must not keep dynamic branches;
- group parallel's block range and block_dim are equivalent to legacy;
- StaticExact finally keeps no PlanId/template dispatch;
- Multi-stage performance is measured by the whole dispatch duration.

## Memory and Artifact Size

- No tuning database is stored;
- StaticExact packages only the winner;
- Dynamic Shapes package only legal Plans and necessary templates;
- Temporary MLIR, AscendC, kernel_meta, and PGO files go into ignored directories;
- Module ownership uses OwningOpRef, released automatically on failure paths.

# API Design

## Added/Modified API Description

Bridge:

    FailureOr<SmallVector<mlir::OwningOpRef<mlir::ModuleOp>>>
    ScheduleToMlir(mlir::MLIRContext &context,
                   const ascir::FusedScheduledResult &result);

Plan coordinates are stored in Module standard attributes, without adding AF container classes.

MLIR Codegen:

    FailureOr<codegen::CodegenResult>
    RunMlirCodegen(ArrayRef<mlir::ModuleOp> plans,
                   const MlirCodegenOptions &options);

    FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
    LinkPlanModules(ArrayRef<mlir::ModuleOp> plans,
                    const LegacyKernelAbi &abi);

ATT:

    FailureOr<TilingModel>
    BuildTilingModelAnalysis(mlir::ModuleOp plan,
                             const TargetCapability &target);

    FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
    BuildHostTilingModule(ArrayRef<mlir::ModuleOp> plans,
                          ArrayRef<TilingModel> models);

Schedule final state:

    FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
    OriginGraphToMlir(const ascir::HintGraph &origin);

    FailureOr<SmallVector<ScheduleCandidate>>
    GenerateCandidates(mlir::ModuleOp origin,
                       const ShapeConstraints &shape,
                       const TargetCapability &target);

ScheduleCandidate is a temporary object of the scheduling driver, owning only the Transform Sequence and the result Module, not a dialect op.

## API Checklist

| Check item | Involved | Description |
|---|---|---|
| API review | Yes | Module schema, tiling ABI adapter, and error semantics |
| Documentation | Yes | stage/template/key schema and the pass pipeline |
| Behavior compatibility | Yes | M1/M2 A/B against legacy |
| ABI/API | Yes | The external FusedScheduledResult and CodegenResult are unchanged |
| Invalid input | Yes | Empty levels, key out of range, illegal Shapes, workspace overflow |
| Independent API cases | Yes | bridge, verifier, ATT analysis, and host tiling |

# Software Design

## Key Data Structures

### Plan Module schema

Module attributes:

- afir.plan_id;
- autofuse.legacy_node_id;
- autofuse.legacy_result_id;
- afir.stage_count;
- afir.template_counts_per_stage;
- autofuse.shape_mode;
- Opaque score metadata during migration.

private func attributes:

- afir.stage_id;
- afir.template_id;
- afir.double_buffer;
- Necessary target/codegen metadata.

ScheduleGroup objects are not stored.

### TilingModel

The compile-time C++ analysis side table:

- Plan/stage/template coordinates;
- Shape vars;
- eq/leq/divisibility constraints;
- UB/core/workspace constraints;
- cost expressions;
- var relations;
- group parallel information.

The lifecycle ends when the Host Tiling Module generation completes.

### Transform Sequence

Exists only in the M3 Schedule driver. It can be released after being applied to the Origin Module clone; it can be serialized for debugging.

## Key Technologies/Algorithms

### Plan Integrity Validation

VerifyPlanModule must check:

1. Only one public kernel entry;
2. stage_id continuous from 0;
3. Each stage has at least one template;
4. template_id within the same stage is unique and continuous;
5. template_counts_per_stage consistent with the function set;
6. The entry calls each stage exactly once for every legal key;
7. workspace producers precede consumers;
8. group parallel does not conflict with var_relations.

### Determinism

- plan_id is generated in legacy result order;
- stage_id is generated in schedule_groups order;
- template_id is generated in impl_graphs order;
- No dependence on unordered_map traversal or object addresses;
- Transform hashes use stable serialization.

## Flow Design

### M1: Codegen

    legacy Schedule
      → ScheduleToMlir
      → Plan Module[]
      → MLIR Codegen
      → legacy ATT tiling
      → CodegenResult

Completion flag: the key mappings, call order, synchronization, and workspace of multi-stage, multi-template cases are consistent with legacy.

### M2: ATT

    Plan Module[]
      → BuildTilingModelAnalysis
      → Host Tiling Module
      → Static: compile → optional PGO → winner
      → Dynamic: runtime GetTiling → PlanId + templates + params

Completion flag: host tiling source is no longer generated from FusedScheduledResult, and PGO file behavior is kept.

### M3: Schedule

    OriginGraph
      → OriginGraphToMlir
      → DesignSpaceGenerator
      → Transform Sequence[]
      → Plan Module[]
      → M2 ATT
      → M1 Codegen

Completion flag: the MLIR-native path no longer constructs FusedScheduledResult.

## Changes to Submodules

| Directory | Change |
|---|---|
| mlir/bridge/ScheduleToAfir | Change to one Module per ScheduledResult, adding entries and attributes |
| mlir/pipeline or a new sibling directory | Adds MlirCodegenPipeline, VerifyPlanModule, PlanBundleLinker, and dispatch lowering |
| compiler/py_module | Adds the off/on/compare routing; the external returns are unchanged |
| att | M2 adds the MLIR analysis/host tiling path; legacy files are not refactored |
| optimize | M3 adds the MLIR-native Schedule; legacy files are not refactored |
| codegen | The legacy implementation is kept; the :392 dump hook is no longer treated as the migration entry |

## Error Handling

### System Errors

- MLIR context/module creation failure: return Failure;
- translation/backend compile failure: report plan_id, stage_id, and template_id;
- PGO callback/runtime failure: release resources and fall back to model score;
- File write failures: affect only explicit dump/PGO files, without swallowing main path errors.

### API Errors

- multi-node input returns Unsupported at M1 and goes to legacy;
- composite key out of range returns InvalidArgument;
- Plans are eliminated when Shape constraints are unsatisfiable;
- GetTiling returns failure when all Plans are invalid.

# Security Check

| Red line | Design measures |
|---|---|
| External inputs as indexes | node/result/stage/template/key ranges are checked before use |
| Integer overflow/division by 0 | mixed-radix products, tensor bytes, workspace, and tile factors all use checked arithmetic |
| Resource lifecycles | Modules use OwningOpRef; callbacks/streams/temporary files have explicit cleanup |
| ABI/API | M1/M2 do not change public struct layouts or Python returns |
| Graph equivalence | The entry validates each stage executing exactly once while keeping data/control dependencies |
| Graph determinism | Explicit stable numbering, without unordered_map order |
| Runtime lifecycles | The host/device buffers of asynchronous PGO callbacks are kept until the stream completes |
| Non-open interfaces | Only public AscendC/runtime interfaces are used |
| Logging | Template loops add no default high-frequency logs |

# Compatibility Check

- ENABLE_AUTOFUSE_MLIR=OFF: build and execution go fully legacy;
- AF_MLIR_CODEGEN=off: behavior unchanged;
- compare: returns the legacy result, recording only differences;
- M1/M2: FusedScheduledResult, CodegenResult, and the tiling data ABI are unchanged;
- Before M3 completes: legacy optimize is kept;
- multi-node, unsupported ops, and cube special paths: explicit fallback, without generating wrong Modules.

# Test Design

## Test Boundary

Input boundaries:

- 1 result/1 stage/1 template;
- 1 result/N stages/M templates;
- Multiple results;
- workspace/var_relations;
- enable_group_parallel;
- Static Shapes and dynamic Shapes;
- Empty levels, key out of range, resources exceeded;
- multi-node fallback.

Output validation:

- The Module count equals the ScheduledResult count;
- The private func count equals the impl_graph total;
- The key-to-template tuple mapping is consistent with AppendFuncCall;
- Every key executes all stages;
- AscendC, tiling_data, numerics, and performance are compared against legacy.

## Test Case Design

| Category | Key test item | Method | Type |
|---|---|---|---|
| Bridge | Module split, attributes, entry | Check MLIR text and the verifier | UT |
| Dispatch | The 6 keys of 2x3 templates | Compare with the AppendFuncCall golden | UT |
| Codegen | Multi-stage workspace/sync | Compare legacy and MLIR AscendC | UT/ST |
| ATT dynamic | Multi-Shape Plan/template selection | Compare tiling fields and numerics | UT/ST |
| ATT static | model/PGO winner and pruning | Check single Module/single dispatch | ST |
| Schedule | Transform replay determinism | hash, IR, and numeric consistency | UT/ST |
| Exception | Empty stages, key out of range, UB exceeded | Check errors and fallback | UT |
| Performance | Compilation duration, IR size, runtime duration | benchmark/legacy A/B | RDV |
| Cross | Python Codegen, run package | Existing E2E | ST/E2E |

## Test Commands

Execute by stage after implementation:

    sh build.sh -u --module=autofuse_framework -j 8
    sh build.sh -s --module=autofuse_e2e -j 8
    sh build.sh --pkg -j 8

The MLIR-specific target names are determined in the implementation plan, but all build parallelism is limited to 8.

# Acceptance Criteria

- [x] The implementation name changed from the planned `ScheduleToMlir` to `ScheduleToAfir`; currently one independent AFIR `ModuleOp` is generated per `ScheduledResult`, used only for debug dumps;
- [x] The AFIR dialect has no schedule/group/result container ops; schedule/group/result remain C++ structures on the bridge input side;
- [ ] The Module entry selects one template per stage for every legal key and executes all stages;
- [ ] The 2x3 template case is fully consistent with the current AppendFuncCall's 6 combinations;
- [ ] The production MLIR Codegen routing is separated from legacy `codegen.cpp`; currently there is only the debug bridge controlled by the unified dump prefix (`ascir::utils::GetDumpFilePrefix()`), which is not production lowering;
- [x] The current debug bridge does not modify legacy optimize/codegen results, and the `CodegenResult` external interface is unchanged;
- [ ] M2 dynamic Shapes GetTiling at runtime, and static Shapes select the winner after compile/optional PGO;
- [ ] The ATT migration adds no Autotune database;
- [ ] M3 generates legal Transform Sequences from OriginGraph, without inferring from FusedScheduledResult;
- [ ] Explicit fallback to legacy before multi-node is supported;
- [ ] UT/ST/E2E, performance, and packaging validation pass;
- [ ] mixed-radix, Shape, and workspace operations pass overflow and boundary checks.

# Final Conclusion

After migration, the compilation chain needs only three core objects:

    Transform Sequence
      Generates schemes

    ScheduledResult Module
      Expresses and compiles the complete scheme

    Host Tiling Module
      Selects the scheme and tiling statically or at runtime

`ScheduleGroup` does not become an MLIR container. The bridge converts it into `stage_id` and entry control flow. `AscGraph` is also not an independent dispatch task,
but one template of some stage. One actual execution selects one template per stage, then executes the complete `ScheduledResult`.

The migration order is Codegen, ATT, Schedule. The first two phases keep legacy optimize's output unchanged and validate the new implementation through the parallel MLIR path;
the third phase replaces the legacy Schedule with `OriginGraph + Transform Sequence`.
