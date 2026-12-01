# AFIR Layering Refactoring Design: conversion Directory Ownership and Pipeline Phases

> Status: Six phases landed
> Date: 2026-09-14
> Document type: Directory layering and pass pipeline refactoring design

This document handles the layering problems recorded in 5.7 of the [AFIR public DSL architecture refactoring design](2026-09-09-afir-public-dsl-architecture-design_en.md):
`conversion/AFIRToAscendC/` today has 60 files and 8895 lines, housing four kinds of things with different responsibilities.

Excluding exiting `TQue`, op completion, the Schedule / ATT migration, and the performance baseline (see 5.7 of the preceding document).

# 1 Current State

## 1.1 Criterion

After a pass runs, does the function body contain `ascendc` / `emitasc` / `emitc` ops? If not, it belongs to the AFIR layer;
if yes, it belongs to the conversion layer. For artifacts mixing both, the analysis and emission are two things, so split them: analysis goes to the AFIR layer, and emission stays.
Therefore, this refactoring is mainly splitting, with moving as the supplement.

Statistics by backend symbol count / `afir::` symbol count:

| File | Backend | AFIR | Judgment |
|---|---:|---:|---|
| `Implementations/TransferPlan.cpp` | 0 | 24 | AFIR scheduling analysis, with the name in the wrong place |
| `MemoryAllocate/CanonicalBindings.cpp` | 0 | 55 | AFIR descriptor collection |
| `MemoryAllocate/CanonicalRewrite.cpp` | 0 | 2 | Pure rewriting |
| `AFIRVerifyKernelComplete.cpp` | 0 | 0 | C1–C3 are pure AFIR. C4 depends on `target/Ascend/Capability` |
| `AFIRKernelBodySignature.cpp` | 1 | 24 | The algorithm is general, and the types come from `AscendCKernelABI.h` |
| `MemoryAllocate/Canonical{Resources,Materialization}.cpp` | 12 | 15–39 | General analysis, backend emission |
| `AFIRPipelineSync.cpp` | 24 | 22 | The queue path necessarily emits `TQue`. See 2.4 |
| `Implementations/{BinaryElementwise,DataMovement,Synchronization}.cpp` | 12–54 | 3–13 | These belong here in the first place |

## 1.2 Four Families

| Family | Content | Size | conversion? |
|---|---|---:|---|
| A Lowering body | `AFIRToAscendC.cpp`, `Implementations/*`, `SelectImplementation`, `AscendC{KernelABI,Attributes}`, `TilingSchema` | ~2200 lines | Yes |
| B AFIR-layer passes wearing backend coats | `KernelBodySignature`, the `MemoryAllocate` family, `PipelineSync`, `VerifyKernelComplete` | ~3400 lines | Partly |
| C Host-side single-candidate artifacts | `GenTilingData`, `GenKernelEntry` | ~820 lines | No, immediately after conversion |
| D Multi-candidate aggregation and text emission | `GenAggregate*`, `AggregateLaunchDriver`, `Emit/*`, `AddKernelIncludes` | 1697 lines / 15 files | No |

Family D accounts for 19% and has 0 backend symbols. It merges multiple plan modules into one entry module and then emits three text segments,
and its caller is `bridge/CodegenOrchestration`. It depends **one-way** on family A (`AscendC{Attributes,KernelABI}` and
`TilingSchema`), and A/B/C do not depend on it, so it can be extracted as a whole block.

The destination is the newly created `artifact/`, which is at the same level as `conversion/` and downstream of it. It is not `target/Ascend/Launch/`—
`target/` is **upstream** of `conversion/` (`TargetProfile` / `Capability` are both depended on by conversion).
Putting a library that depends on conversion into it is exactly the reverse dependency this refactoring aims to eliminate. It is not called `codegen/` either:
`autofuse/codegen/` already exists and is exactly the legacy ATT codegen that this migration is to replace.

The positioning of `artifact/` is **deliverable assembly**—it receives the lowered plan modules and produces text for the external compiler.
This is the only layer in `mlir/` that produces no IR. The two members are divided by 'which source is produced', which is also the wording of
the consumers themselves (`result.kernel` and `assembleTilingSources` of `CodegenOrchestration`):

| Member | Artifact | Source |
|---|---|---|
| `KernelSource` | Kernel source code, TilingData header, and the AutofuseLaunch host wrapper | `conversion/AFIRToAscendC/` |
| `TilingSource` | Inductor host tiling ABI | `bridge/` |

The two names must fall on the same axis. The original `AscendLaunch` / `HostTiling` named one by target and one by
side, and readers could not see them as siblings. After changing to `KernelSource` / `TilingSource`, there is only one axis,
and `Source` exactly points out the positioning of `artifact/`—the exit is source text, not IR.

`TilingSource` is moved over together, because it and `KernelSource` are two halves of the same layer: both receive
`ArrayRef<ModuleOp>`, both emit `std::string`, and both are called one after another in `FinalizeMlirCodegenResult` of
`bridge/CodegenOrchestration`. Their previous separation was classified by caller, not by responsibility.
Moving only one would set up a whole layer for one member, which is speculative generalization (item 2 of 2.4).

`CodegenOrchestration` stays in `bridge/`: it is orchestration and the external entry, not an emitter.

`AFIRToAscendC.cpp` itself is 184 lines, accounting for 2% of the directory named after it.

## 1.3 Pipeline Phases

`addPlanCandidateLoweringPipeline` (`AFIRToAscendCPipeline.cpp:86`) has nine steps in four phase segments:

```
A Prepare      1 KernelBodySignature      Adds workspace/TilingData arguments and tags kernel_arg roles
             2 MaterializeTilingParams  Runtime size symbols → SSA values
B AFIR materialization  3 LoopGenerate             Axes → scf.for
             4 MemoryAllocate           Buffers → resources
             5 PipelineSync             Order → sync edges
C Lowering      6 SelectImplementation
             7 ConvertAFIRToAscendC
D Host artifacts  8 GenTilingData
             9 GenKernelEntry
```

The code splits as `1 │ 2..7 │ 8 9`, and none of the four phase boundaries matches. The middle-layer `addAFIRToAscendCPipeline`
name covers only two of its six steps, and it has no second caller besides UTs.

The order itself is right. Checking pair by pair, every adjacent edge has a real constraint (3→4 checks `hasGeneratedLoops`,
4→5 checks `hasPendingResourceMaterialization`, 5→6 is ADR-19 requiring sync ops to select the implementation first,
and 8 must come after the last `TilingDataType` consumer). The only exception is 2→3:
`materializeAscendCTilingDataBindings` and `CanonicalResources` both call `getOrCreateTilingParam`,
creating it on miss, and the RUN line of `test/lit/demo/afir_memory_allocate_buffer_form.mlir` can
CHECK `afir.tiling_param "s0"` even without running step 2. Step 2 is actually an optional normalization step (unifying the size prologue order and reporting bad expressions
once), but its name says producer, and the same op has two live production points (D2).

## 1.4 Two Defects

1. The A3 identity of TilingData was only half migrated: `getCanonicalTilingArgument` looks up the argument by `#afir.kernel_arg<role = tiling>`,
   but `TilingDataType::get` at `AscendCKernelABI.cpp:162` still requires the struct to be literally named `"TilingData"`.
   After step 8 renames it, they mismatch, so one ordering constraint of the whole pipeline hangs on a string comparison.
2. The dependent dialects at `AFIRToAscendCPipeline.cpp:119` are a manually built union, and the comment misses the later-added
   `MaterializeTilingParams` and `PipelineSync`. The session check at `:64` returns `failure()` without emitting a diagnostic.

# 2 Scheme

## 2.1 Three Tiers of Moving

**Tier 1, direct move** (430 lines): `Implementations/TransferPlan` → `dialect/AFIR/Analysis/TransferPlan`;
`hasPendingResourceMaterialization` of `LoweringStage.h` → `dialect/AFIR/Transforms/`
(`hasMaterializedAscendCResources` is a backend criterion and stays).

**Tier 2, one predicate** (293 lines): C4 of `AFIRVerifyKernelComplete` no longer receives a registry pointer,
but receives `ImplementationQuery{targetName, contains}`—the query is injected by the caller,
and `dialect/AFIR/` no longer needs to link `target/Ascend/`.

A struct instead of a bare `function_ref` is because one more `targetName` is missing: the diagnostic of C4 must say **which backend's**
implementation is missing, and hard-coding `"Ascend"` in the AFIR layer would amount to admitting that this criterion holds for only one backend. The two fields come in together,
the diagnostic stays verbatim (`no Ascend implementation is registered for ...`), yet the AFIR layer knows no target at all.

**Tier 3, class splitting**: `KernelBodySignature` (470 lines) and `MemoryAllocate` (1681 lines).

When landing, neither used a provider seam. The reason is the function-by-function measured ratio:

- In `KernelBodySignature`, only the ~80 lines of resource id collection are backend-independent. The other six functions (ABI validation,
  tensor → GM memref, workspace types, the TilingData struct, address space rewriting, and kernel attributes) are
  the AscendC ABI itself. Generalizing them requires **7 callbacks**, and there is no algorithm underneath—the argument order is a requirement of the
  C++ signature generated by AscendC. Compare with `LoopGenerate`: **one** callback, the general half is a real algorithm (axes → `scf.for`
  nesting), and the shell is 46 lines. The ratios are completely different. What was done is extracting those 80 lines (`Analysis/ResourceIds`).
- The boundary of `MemoryAllocate` is measured by state reads/writes: the Bindings phase touches only `values` / `valueOrder` /
  `nextOrdinal` and never touches `resourceBuilder` / `createdOps`. The whole phase moves into
  `Analysis/CanonicalBindings`, and the other three phases stay. No callback is needed—the collected product is a table, not a
  callback; the materializer just reads the table.

**One more criterion**: the benefit of a seam comes from 'the general half being an algorithm'. When the general half is just a series of target decisions,
the seam only changes direct calls into `std::function`, adding one hop for readers and one lost inline for the compiler, and the layering does not become right.

## 2.2 LIT Unchanged

The CLI pass names are read from the constructed passes (`registerPass([]{ return createAscendCLoopGeneratePass(); })`
still registers as `afir-loop-generate`), so this splitting changes none of the 91 LIT cases, and the tests serve as equivalence fixtures throughout.
Corollary: do not change any registered pass name.

## 2.3 `MemoryAllocate` Goes Last

`CanonicalBindings.cpp` with 0 backend symbols looks easiest to move, but the
`MemoryAllocate/CanonicalMemoryAllocator.h` shared by four TUs carries `ascendc::TPosition` (`:163`) and
`ascendc::LocalTensorType` (`:185`, `:189`) in class declarations. Moving any phase requires first splitting
`CanonicalFunctionMemoryAllocator` into AFIR-side state + a backend-side materializer.

## 2.4 What Does Not Move

1. `AFIRPipelineSync` is not moved as a whole. The queue path product is `TQueBind{Enque,Deque}TensorOp`,
   and moving it into `dialect/AFIR/` would be a reverse dependency on the backend dialect. Wait for exiting `TQue`.
2. No seam for every pass. Replace direct calls with `std::function` only when there is a real layering violation.
3. The name-content mismatch of `ConvertAFIRToAscendC` is not fixed. The real dialect boundary is at step 4: buffers must first land as AscendC resources
   before the ops referencing them can be converted. Moving the boundary back to step 7 waits for ADR-11/12.

   **The boundary of the debt can be measured, not guessed.** The type parameters of `AscendC_LocalTensor` are just `shape` + `elementType`
   (`api/ascendc/include/ascir/Dialect/Asc/IR/Core/Base.td:33`; `Types.td:71` has no extra parameters), while the AFIR
   `AFIR_SpaceEnum` covers GM/UB/L1/L2/L0A/L0B/L0C (`AFIREnums.td:56`) and the Bridge already attaches the type to the memref
   (`AfirBuilder.cpp:200`). That is,
   `!ascendc.local_tensor<?xf16>` and `memref<?xf16, #afir.space<ub>>` carry **equal information**.

   Two corollaries: (a) the overturning condition of ADR-1, 'memref cannot express some required semantics and has no extension point', **is not triggered**. The type replacement at step 4
   is not a counterexample of ADR-1 but justified technical debt. (b) Postponing materialization to step 7 would not hide any fact from the middle three passes—
   the placement information is always in `#afir.space`. Therefore, the real blocker for lifting this debt is only ADR-11/12 (exiting `TQue`), not type expressiveness.
   Passes belonging to the AFIR layer should not bind to the underlying APIs. This is a layering principle, and the status quo of step 4 is a known debt of this principle, not a revision of it.

## 2.5 Pipeline Phases

```cpp
LogicalResult addPlanCandidateLoweringPipeline(OpPassManager &pm, const Session &s) {
  if (!isUsableSession(s)) {
    return failure();
  }
  addKernelABIPreparation(pm);      // 1, 2
  addAFIRMaterialization(pm);       // 3, 4, 5
  addAscendCLowering(pm, s);        // 6, 7
  addHostArtifacts(pm);             // 8, 9
  return success();
}
```

The four `add*` functions return void instead of chaining `LogicalResult` values: they only push passes into the `OpPassManager`,
and no step can fail. The only failure is an incomplete session, which is the **entry** criterion, so it is promoted to `isUsableSession`
and asked once at the very front. Previously it hid inside `addAFIRToAscendCPipeline`, so when `addPlanCandidateLoweringPipeline`
returned a failure, a `KernelBodySignature` was already lying in the pm.

Four supporting items:

1. The `afir-to-ascendc-pipeline` registered name is kept (4 LIT cases use it) and redefined as B+C. After step 2 moves into A,
   none of the CHECK lines of the 4 LIT cases changed—the size prologue is created by consumers create-on-miss anyway,
   and the order does not depend on who runs first (see supporting item 4). The production path uses `addPlanCandidateLoweringPipeline`,
   and today only LIT and UT use this registered name.
2. The literal name matching of `TilingDataType::get` is replaced by `#afir.kernel_arg<role = tiling>` + schema validation.
   During landing, after removing the name criterion, this class turned out to be only a wrapper of `getTilingSchema`, so it was deleted entirely.
3. `getStaticDependentDialects` no longer hand-writes the union: each `add*` function provides its own dialect set, and the parent pass unions them.
4. `MaterializeTilingParams` states that it is optional and consumers create-on-miss. **No rename**: it does create
   ops, just not the only creator, and renaming it to 'normalization' would be less accurate. Changing the CLI name would also touch 2 LIT cases.

# 3 Gate

`tools/af-mlir-tools/check_afir_layering.py` today only forbids `afplan` in `dialect/AFIR/`. Two more rules are added:

- No `ascendc` / `emitasc` / `emitc` / `ascir/` appears in `dialect/AFIR/` sources.
- The `LINK_LIBS` of `AFIRTransforms` / `AFIRAnalysis` must not contain `MLIRAsc` / `MLIREmitAsc` /
  `MLIREmitCDialect` / `MLIRTargetAsc`.

`ascir/` is listed as a separate rule because it is the path prefix of backend dialect headers, and
the line `#include "ascir/Dialect/Asc/IR/Asc.h"` does not contain the word `ascendc`. Similarly, `#include` paths
**are** string literals and would be wiped together with the 'strip comments and strings' step, so include directives must be scanned separately before stripping—
this is a gap that even the original `afplan` rule cannot stop, and it is the main way dependencies enter.

The gate comes before the moving. Today's protection is implicit—`AFIRTransforms` does not link backend libraries anyway, and one CMake line change would remove it,
with no error at link time. The gate must be verifiably effective: manually inject one backend `#include` line into `dialect/AFIR/`,
and the script returns 1 and names the violation.

# 4 Phases

| Phase | Content | Acceptance |
|---|---|---|
| 1 | Two more gate rules | Returns 1 on manually injected violations. Already hooked into pre-commit |
| 2 | Family D moves out and merges with `HostTiling` into `artifact/` | All four test suites green, no LIT changes. Directory reduced by 19% |
| 3 | Tier 1 + tier 2 | Same as above. `AFIRVerifyKernelComplete` no longer links `AscendInstructionCapability` |
| 4 | Pipeline phases + the four items of 2.5 | The nine-step order stays verbatim. All 11 LIT cases of the two pipeline passes green |
| 5 | `KernelBodySignature` extracts `Analysis/ResourceIds` | Same as 2 |
| 6 | `MemoryAllocate` class splitting, with the Bindings phase going to `Analysis/CanonicalBindings` | Same as 2 |

All six phases have landed, with all four test suites green in each phase and **zero LIT changes**. `conversion/AFIRToAscendC/`
went from 8895 lines in 60 files to 6237 lines in 40 files.

Phase 4 and phase 6 each caught one existing defect of the same kind: deriving ABI arguments by assuming 'the second-to-last is a memref and the last is the tiling
struct' instead of asking `#afir.kernel_arg`. The dialect reconciliation case added in phase 4
(`DeclaredDependentDialectsCoverTheRealPipeline`) caught two existing missing declarations on its first run.

The discipline follows 5.3 of the preceding document: confirm that LIT does not need changes before touching production code. If a phase shows 'conveniently changing a CHECK line',
the move was not equivalent—stop and explain.

# 5 Relationship with the Preceding Document

This document replaces the layering description at the end of 5.7 of the preceding document. The five remaining items are unaffected. Exiting `TQue` and
items 1 and 3 of 2.4 of this document are prerequisites of each other—only after it lands can the queue path of `PipelineSync` and the resource emission of `MemoryAllocate`
return to the AFIR layer. The six phases of this document do not wait for it and reserve no structure for it.
