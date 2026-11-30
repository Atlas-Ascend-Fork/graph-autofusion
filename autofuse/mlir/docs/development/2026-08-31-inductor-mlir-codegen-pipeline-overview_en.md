# Inductor MLIR Codegen End-to-End Flow Chart and Phase Description

> Status: Status description (not a new design, introducing no behavior change)
> Date: 2026-08-31
> Document type: Status overview

## Purpose

`2026-08-26-inductor-mlir-codegen-launch-pipeline-design.md` is the design document of this pipeline.

This document, based on the actual code after this PR landed, draws the complete call chain from `FusedScheduledResult` to `CodegenResult`, and describes the inputs, outputs, and responsibilities phase by phase. It does not repeat the decision background, alternative schemes, or historical evolution in the design document. For those, refer to the preceding design document.

## Overall Flow Chart

```mermaid
flowchart TD
    A["FusedScheduledResult"] --> B{"mlir_codegen_config enabled?<br/>Non-Cube fusion?"}
    B -- "No" --> Z["Caller runs the legacy path"]
    B -- "Yes" --> D["BuildPipelineSession<br/>The same TargetProfile determines the resource budget"]
    D --> C["PreparePlanGeneration"]
    subgraph C1["Full candidates and ATT preparation"]
        C1a["Enumerate candidates → schema"] --> C1b["RunAttForCandidates<br/>Generate the full ATT programs"]
        C1b --> C1e["Static / dynamic: all candidates and runtime ATT sources"]
    end
    C --> C1
    C1 --> E["BuildCandidateAfirModules"]

    subgraph E1["③ Per-candidate AFIR conversion + four-pass"]
        E1a["ScheduleToAfir::PlanToAfir<br/>ScheduledResult → AFIR ModuleOp"] --> E1b["addPlanCandidateLoweringPipeline"]
        E1b --> E1b1["AFIRKernelBodySignature"]
        E1b1 --> E1b2["AFIRLoopGenerate → AFIRMemoryAllocate<br/>→ SelectImplementation → ConvertAFIRToAscendC"]
        E1b2 --> E1c["GenTilingData → GenKernelEntry<br/>(single-candidate tiling schema + single-candidate dispatcher)"]
    end
    E --> E1
    E1 -->|"One fully passed module per selected complete plan"| F["④ FinalizeMlirCodegenResult<br/>runAggregateLaunchDriver"]

    subgraph F1["④ Multi-subgraph aggregation + text emission"]
        F1a["runGenAggregateTilingData<br/>Aggregate PyStructType"] --> F1b["validateAggregateContract"]
        F1b --> F1c["runGenAggregateKernelEntry<br/>→ AggregateArgumentLayout"]
        F1c --> F1d["runGenAggregateKernelBody<br/>Assemble the aggregated main dispatch body"]
        F1d --> F1e["translateToAscendC<br/>→ KernelBody text"]
        F1e --> F1f["emitTilingDataHeader<br/>→ tiling_data struct text"]
        F1f --> F1g["emitAutofuseLaunch<br/>→ AutofuseLaunch host wrapper text"]
    end
    F --> F1

    F1 --> G["CodegenResult<br/>kernel = KernelBody + AutofuseLaunch<br/>tiling = TilingCodeBundle.tiling_functions concatenated<br/>tiling_data = emitTilingDataHeader output"]
    G --> H["af::SUCCESS, the caller returns directly<br/>(kFailed likewise returns directly, no legacy fallback)"]
```

## Call Entry and the Three-State Return Code

The chain is carried uniformly by `mlir::bridge::RunMlirCodegen` (`autofuse/mlir/bridge/CodegenOrchestration/CodegenOrchestration.h`),
which `Codegen::GenerateForInductor` and `Codegen::Generate` (`autofuse/codegen/codegen.cpp:397`/`442`)
call before their respective existing legacy calls:

```cpp
enum class MlirCodegenStatus { kNotSupported, kFailed, kSucceeded };
enum class MlirCallerScene { kInductor, kTensorFlow };

MlirCodegenStatus RunMlirCodegen(const ascir::FusedScheduledResult &fused_schedule_result, MlirCallerScene scene,
                                 const std::string &soc_version, codegen::CodegenResult &result);
```

- `kNotSupported`: MLIR disabled, a Cube scope exclusion hit, or the outer `fallback` configuration turning failures into legacy fallback.
- `kFailed`: Failure in strict `mlir` mode, or an illegal configuration. The caller returns a failure directly.
- `kSucceeded`: The complete artifacts are generated successfully. On failure, no partial kernel/tiling is delivered.
- Internal exceptions also go through the same outer policy. PlanSelector does not decide fallback by itself.

## Detailed Phase Description

### Phase 0: Entry Guard (`RunMlirCodegen`)

- Reads `--mlir_codegen_config=none|mlir|fallback` from `AUTOFUSE_DFX_FLAGS`, defaulting to `none`.
- Calls `ascgen_utils::IsCubeFusedScheduled` to exclude Cube/CV fused scenarios (neither the existing `GenAggregate*` nor the four-pass
  supports that scenario).
- If either hits, return `kNotSupported` without entering any later phase.

### Candidates and ATT Preparation: `PreparePlanGeneration`

Inputs: the full schedule, static/dynamic mode, caller scene, and the physical core count and UB capacity of the same TargetProfile.

1. Uniformly enumerate candidates, build the schema, and generate the full ATT programs once. ATT and AFIR share the same resource budget, and the 256-byte UB reserve is deducted only once.
2. Both static and dynamic shapes keep all candidates and ATT sources. Codegen does not start the host compiler or run a standalone solver, and does not solve early even for a single candidate.
3. Lower all candidates without renumbering, and do not add `afplan.static_selection` for static shapes. Keep the original plan/template IDs, tiling keys, and template semantic information.
4. Generate the host tiling and device sources for the caller to build. Inductor can build host, device, and wrapper in parallel. Calling `AutofuseTiling` solves through `optiling::GetTiling` and computes the selected plan's workspace.

Output: `PlanGenerationResult{selections, tiling}`. In the production call chain, `tiling` is a `TilingCodeBundle`, and candidates and sources are delivered together on success. The standalone static solver and frozen artifact APIs still have separate tests, but are no longer called by `PreparePlanGeneration`.

This step only defers solving and does not guarantee faster kernel builds: keeping more candidates may increase device sources and build volume. The concrete parallelism remains controlled by the caller's compiler.

#### Current Candidate Strategy (updated 2026-11-03)

- **No template pre-filtering by MLIR capability.** The deleted transfer-contiguity, elementwise-broadcast, and queue/reuse view filters
  were there to avoid scenarios the backend could not handle at the time, not performance optimization. The selection layer no longer duplicates those support conditions, and does not delete
  templates or whole plans because of them. The corresponding legality and capability judgments belong to the bridge, resource validation, and lowering.
- **Keep all for both static and dynamic.** ATT solves within the generated host tiling, without early freezing.
- **Preserve failure attribution.** Capability shortfalls in ATT source generation or lowering are still handled by the outer configuration, and host build and tiling execution failures are reported by the caller. Candidates that cannot lower are not deleted and re-selected.
- **Accept the coverage requirement of the full candidate set.** When keeping multiple candidates, one candidate failing to lower means no successful MLIR
  result can be produced. Do not mask the coverage gap with the success of the remaining candidates.
- **Tests distinguish layers.** Synthetic inputs with rewritten node types only validate bridge capability diagnostics. End-to-end fallback uses the legal schedule generated by the optimizer from a real
  ArgMax graph, verifying that ATT succeeds and then returns `kNotSupported`.
  The legacy ATT template selection test capability is kept, and the MLIR-specific pinning is not restored.

Historical verification (the early static-selection version): 110 bridge items, 51 schedule items, 19 selection policy items, and 29 CPU regression items passed. This record does not represent the verification results after deferring the solve.

### Preparation: `BuildPipelineSession` (TargetProfile + Pass Session Construction)

Input: `soc_version` (such as `"Ascend910B2"`, from the `soc_version_` member of `Codegen`, passed in when `CodegenOptions`
is constructed).

1. An empty `soc_version` fails directly (clear error, no silent default).
2. `TargetSelection::builtinPlatform(soc_version)` → `TargetProfileLoader::load`, resolving
   `ascend::TargetProfile`.
3. `createAFIRToAscendCPipelineSession`: internally constructs and freezes `ImplementationRegistry`/
   `SelectionPolicyRegistry`, producing `AFIRToAscendCPipelineSession`.

This Session is **constructed only once** and shared by all candidate modules involved in this call (read-only after freezing; multiple `PassManager`s reusing the same
one is safe).

### Phase ③: `BuildCandidateAfirModules` (Per-Candidate AFIR Conversion + Four-Pass)

For each `(subgraph_id, plan_id)` candidate produced by phase ①:

1. `ScheduleToAfir::PlanToAfir` converts one `ScheduledResult` into an independent AFIR `ModuleOp`
   (marked `#afplan.candidate`, i.e. the candidate identity `(subgraph, plan)`).
2. Create a new `PassManager` for the module and call `addPlanCandidateLoweringPipeline` (
   `mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.cpp:67`), running in sequence:
   - `AFIRKernelBodySignature`: completes the canonical `TilingData` arguments and constructs the kernel body function boundary.
   - The four formal passes of `addAFIRToAscendCPipeline`:
     - `AFIRLoopGenerate`: materializes the scheduled `scf` loop tree (generating only axis values and loop structure, with no tensor/memory lowering).
     - `AFIRMemoryAllocate`: completes memory allocation.
     - `SelectImplementation`: selects a concrete implementation for each AFIR op by `TargetProfile` + the frozen `ImplementationRegistry`/
       `SelectionPolicyRegistry`.
     - `ConvertAFIRToAscendC`: converts AFIR ops with selected implementations into the AscendC/EmitAsc dialect.
   - `GenTilingData`: renames the canonical `TilingData` to this candidate's per-stage schema.
   - `GenKernelEntry`: synthesizes the plan-level dispatcher for this candidate.
3. On any sub-step failure: record the diagnostic with `subgraph_id`/`plan_id` and hand it to the outer strict/fallback policy.

Output: one `ModuleOp` per selected complete plan that has completed all preceding passes (`BuiltPlanModules`, with `owned` holding the lifetime,
and `views` being the non-owning views passed to the next phase).

### Phase ④: `FinalizeMlirCodegenResult` (Multi-Subgraph Aggregation + Text Emission)

Calls `runAggregateLaunchDriver` (`mlir/conversion/AFIRToAscendC/AggregateLaunchDriver.cpp`) with two internal segments:

**4a. `BuildAggregateEntryModule` (aggregation)**

1. `runGenAggregateTilingData`: aggregates the tiling-related attributes already marked by the four passes in each candidate module into a single
   `AutofuseTilingData` (`PyStructType`).
2. `validateAggregateContract`: validates the aggregation preconditions such as `ascendc.plan_entries` matching the candidate module count.
   On validation failure, it gives an earlier and more precise diagnostic than aggregation failing itself.
3. `runGenAggregateKernelEntry`: generates the aggregated `main` FuncOp, marking each argument with
   `mlir::afir::KernelArgumentIdentity{kind, index}` (`Input`/`Output`/`Workspace`), returning
   `FailureOr<AggregateArgumentLayout>` (`arguments` + `tiling_arg_index`).
4. `runGenAggregateKernelBody`: clones each candidate's real `<symbol>_main` function body into the corresponding empty function declaration in the aggregated module,
   and promotes the aggregated `main` to `FunctionRole::KernelEntry`.

**4b. `EmitArtifactsFromEntryModule` (text emission)**

1. Find the `FunctionRole::KernelEntry` function in the aggregated module and use its name as `graphName`.
2. `translateToAscendC`: translates the aggregated Entry Module into complete compilable AscendC device source text (`kernel_body`,
   including the tiling_key branches).
3. Takes the aggregated `PyStructType` from the `ascendc.tiling_schema` attribute and calls `emitTilingDataHeader` to render it as C++
   struct text (`tiling_data`).
4. `emitAutofuseLaunch`: based on the `AggregateArgumentLayout` produced by 4a, assembles the
   `extern "C" int64_t AutofuseLaunch(...)` function text (`autofuse_launch`) in the production ABI order of
   `blockDim → stream → input... → output... → workspace → tiling_data`, byte-compatible with
   the text generated by `codegen_kernel.cpp` in production, requiring no change to call sites (the Inductor/torchair side).

### Wrap-Up: Assembling `CodegenResult`

```text
result.kernel      = artifacts.kernel_body + artifacts.autofuse_launch
result.tiling      = bundle.tiling_functions concatenated item by item (the ATT artifact of phase ①; it and the aggregated tiling_data of phase ④ are two independent paths)
result.tiling_data = artifacts.tiling_data (the rendered result of the aggregated PyStructType of phase ④)
```

After full success, `RunMlirCodegen` returns `kSucceeded` and the caller returns `af::SUCCESS`. The produced `.so` can be consumed directly by
the existing bisheng build drivers `autofuse/compiler/python/ascendc_compile.py`/`compile_adapter.py`.

## Quick Reference of Involved Source Locations

| Phase | Component | Path |
|---|---|---|
| Entry/orchestration | `RunMlirCodegen` and its four sub-steps | `autofuse/mlir/bridge/CodegenOrchestration/CodegenOrchestration.{h,cpp}` |
| ① Candidate selection ⚠️legacy ATT | `StaticPlanSelector` (internally calling `att::GetModelInfoMap`) | `autofuse/mlir/bridge/StaticPlanSelector/StaticPlanSelector.{h,cpp}` |
| ① ATT tiling ⚠️legacy ATT | `AttSchemaAdapter` (calling the ATT C++ generator) | `autofuse/mlir/bridge/AttSchemaAdapter/AttSchemaAdapter.{h,cpp}` |
| ② TargetProfile/Session | `AFIRToAscendCPipelineSession` | `autofuse/mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.{h,cpp}` |
| ③ Single plan to AFIR | `PlanToAfir` | `autofuse/mlir/bridge/ScheduleToAfir/ScheduleToAfir.{h,cpp}` |
| ③ Four passes + single-candidate wrap-up | `addPlanCandidateLoweringPipeline` | `autofuse/mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.cpp` |
| ④ Aggregation + text emission | `runAggregateLaunchDriver` | `autofuse/mlir/conversion/AFIRToAscendC/AggregateLaunchDriver.{h,cpp}` |
| ④ AutofuseLaunch generation | `emitAutofuseLaunch` | `autofuse/mlir/conversion/AFIRToAscendC/Emit/AutofuseLaunchEmitter.{h,cpp}` |
| Call sites | `GenerateForInductor`/`Codegen::Generate` | `autofuse/codegen/codegen.cpp:397`/`442` |
| Command line equivalent entries | `af-opt --afir-plan-candidate-lowering-pipeline` / `--afir-aggregate-launch` | `autofuse/mlir/tools/af-opt/main.cpp` |

`af-opt` provides standalone command line entries equivalent to the preceding ③④ phases, allowing debugging the four passes of a single candidate
(`--afir-plan-candidate-lowering-pipeline`) or aggregated emission (`--afir-aggregate-launch`) outside the full Codegen call. The corresponding lit tests are
`autofuse/mlir/test/lit/conversion/afir-plan-candidate-lowering-pipeline.mlir`/`afir-aggregate-launch.mlir`.

## Known Limitations (Not Resolved Here; See Sections 1.3/3.2/3.7 of the Design Document)

- The hook points inside `Codegen::Generate` do not yet take effect for the production TensorFlow traffic going through `pyautofuse.cpp` (`HandleDeviceCodeGenForNonCVFusion`/
  `HandleHostCodeGenForNonCVFusion`), because these two functions call
  `GenerateTilingData`/`GenerateKernel`/`GenerateTiling` directly without going through `Codegen::Generate`.
- Phase ① running before phase ③ is a temporary dependency inversion: the old ATT has not yet migrated to consume the IR produced by MLIR, so currently ATT
  consumes `FusedScheduledResult` first, and the AFIR conversion and four passes run separately. The expected order will adjust after ATT completes its own MLIR migration.
