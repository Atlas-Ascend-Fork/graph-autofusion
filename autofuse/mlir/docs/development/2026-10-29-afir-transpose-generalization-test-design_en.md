# Transpose Generalization Test Design (P1-P5, Aligned with legacy Scenarios)

English | [简体中文](./2026-10-29-afir-transpose-generalization-test-design.md)

> Upstream design: [2026-10-19-afir-transpose-e2e-design_en.md](2026-10-19-afir-transpose-e2e-design_en.md) (parts one/two delivered,
> whose 'extension steps P1-P5' section is this design's input). This document centers on **testing**, including the MLIR schema/ATT adaptation and empty-include fixes exposed by verification. This phase is
> 'verify per form and register capability gaps'. This round's user explicitly delivered only the legacy Inductor migration, with TF excluded;
> that migration list has been verified as passed, and the historical P1–P5 extensions are not the same as this round's mandatory deliverables. Latest results in
> [Inductor case migration acceptance](2026-10-29-afir-transpose-generalization-test-design_en.md#inductor-case-migration-acceptance).
> The legacy line numbers in this document are the 2026-10-29 snapshot. Defer to the symbol names.

# Introduction

## Purpose

Provide executable case designs and acceptance standards for generalization routes P1-P5 (the elimination route's no-completion form, elementwise chain fusion, multiple transposes, interactive forms, and on-device runs). The core principle: **cases align with legacy's test scenarios**—forms with legacy cases directly
anchor to their shapes and assertion levels; forms without legacy cases anchor through 'same-graph legacy artifact comparison'
(see Methodology).

## Scope

- Included: the CPU E2E cases of P1-P5 (mainly the mem tier), lit synthetic matrix supplements, the reg tier alignment standard, a2/a3 on-device scripts
  and criteria, and the fixed loop and acceptance standard per graph.
- Not included: legacy ATT/v35 shared generator modifications. The MLIR adaptation boundary defects exposed by verification are fixed in this round. The nddma broadcast
  folding case family (a baseline broadcast feature whose A7 old attribution was withdrawn by the new baseline review) and the reg tier's e2e numerical acceptance (closed by acceptance item 9 of the upstream design:
  legacy has no numerical anchor at that layer).

# Overall Description

## Software Overview

### Project Introduction

The transpose/Pad migration (parts one/two of the upstream design) is complete: the `afir.transpose`/`afir.pad` dialects and bridge,
strided load/store segment geometry, the `TransposeExtend`/`ConfusionTranspose` lowering families, RemovePad/Pad,
and allocator fixes. The generalization route verifies the correctness of the MLIR lowering of the scheduler's existing capabilities under new forms.

### Product Environment Introduction

The same as the upstream design: the MLIR e2e CPU framework (`test/e2e/cpu`, tikicpulib emulation), lit
(`test/lit`), and the e2e NPU scripts (`test/e2e/npu`, npussh + torch comparison).

### Software Functions

Verification cases and criteria for the five P1-P5 form classes. Each graph follows a fixed loop (dump the schedule → compare against the legacy same-graph artifact → numerics green →
add to the lit matrix).

## Design Constraints

- **The two legacy test domains must not be confused** (measured layout, 2026-10-29):
  - **The a2/a3 domain (mem tier, 910B1 emulation)** = `tests/st/`: `backend_e2e/` (full-pipeline numerics, such as
    `sub_transpose_abs_test`), `codegen/e2e/` (codegen expected artifacts, such as
    `load_transpose_store_expect_code`), and `device_validation/` (the on-device framework, profile
    `ascend910_9362`).
  - **The v35 domain (reg tier, 950PR emulation)** = `tests/v35/`: `st/optimize/optimize_st_v2.cpp` (schedule-layer
    assertions), `st/backend_e2e_v2/` (full pipeline; for transpose only `transpose_bool_test`, whose numerical leg is GTEST_SKIP),
    and `ut/ascendc/api_regbase/test_transpose.cpp` (the TransposeExtend API numerical UT).
- This feature touches v35/ATT zero times (an upstream design red line). Cases build graphs only through public construction APIs.
- The reg tier's (950PR) numerics are not an acceptance gate (acceptance item 9 of the upstream design).

## Assumptions and Dependencies

- The scheduling rule facts (P0) follow the upstream design's records: scenarios 1/3 (tail-axis transpose or a small tail axis) → keep + UB rearrangement; scenario 2
  (non-tail-axis transpose with a large tail axis) → eliminate, folding into load. Multiple transposes are all pushed to load. When a Reduce exists,
  the original graph eliminates all transposes. The current entry is `platformv2.cpp:104` (`TransposeFusionCaseGeneratorV2::GeneratorTask`), and the folding mechanism is `ascendc_ir.cc:584` (`DoApplyTensorAxisReorder`).
- The a2/a3 real devices are available (npussh). 950 has no real device.
- **To confirm**: whether P4's broadcast+transpose graph will be scheduled into the brc→Nddma fold. Dump the schedule at startup to confirm,
  comparing with the legacy same graph. The new baseline has fixed the Store GM offset and enabled the baseline nddma cases,
  so hitting that path alone is no longer judged as an A7 blocker. When actual differences are found,
  attribute them by evidence.

# Requirement Analysis and Design

## Overall Introduction

### 2026-10-31 Migration Inventory and Execution Revision

This round reviews based on `8b6f5ba6`. The original MLIR `LegacyGraphGuardSt.cpp` relocation set does not include transpose graphs,
so transpose coverage cannot be inferred from elementwise/broadcast having been relocated. The following distinguishes graph migration, generated code verification,
and numerical execution, and does not present schedule STs or API UTs as whole-graph numerical evidence.

| legacy domain and entry | Original form | MLIR landing | Verification level |
|---|---|---|---|
| a2/a3 `backend_e2e/sub_transpose_abs_test` | `[32,64,512]`, sub→transpose `[1,0,2]`→abs | The new `sub_transpose_abs` CPU E2E, the same-named `LegacyGraphGuardMemSt`, and the NPU script | Generation guard + CPU numerics. Real device pending |
| a2/a3 `pgo_sub_transpose_abs_test` | The same graph as above with a different PGO selection method | Shared graph migration. PGO is not replaced by ordinary execution for verification | Graph coverage completed, with PGO recorded separately |
| a2/a3 `codegen/e2e/load_transpose_store_expect_code` | `[2,37,23]`, 021 | The existing `load_transpose_store_2x37x23` | Full-pipeline CPU numerics |
| v35 `NddmaCaseTranspose021OutputWithSingleRef` | `[32,64,16]`, 021 | The new same-named `LegacyGraphGuardRegSt` | Valid strict mode pre-check passes, pending full re-verification in the current build |
| v35 `LoadCastTransposeCase` | `[64,64]`, f16→f32→10 | The new same-named `LegacyGraphGuardRegSt` | Valid strict mode pre-check passes, pending full re-verification in the current build |
| v35 `LoadGEWhereTransposeCase` | `[41,54,38,55]`, GE→Where→0312 | The new same-named `LegacyGraphGuardRegSt` | The pre-check exposed the Ge VF gap. The shared mapping and numerical cases have been added, pending strict re-verification in the current build |
| v35 `TransposeTwoAxisSplitCaseNeedInputAlign` | `[347,15,49]`, transpose+broadcast+mul | `LegacyGraphGuardRegSt.*CandidateBoundary` keeps the original graph | Candidate rejection in valid strict mode. The positive migration is incomplete, and legacy optimizer success cannot substitute |
| v35 `backend_e2e_v2/transpose_bool_test` | bool `[4,8]`, numerical leg GTEST_SKIP | Explicitly record the unsupported boundary, without swapping to f32 and claiming the same case migrated | `afir-transpose-dtype-boundaries.mlir` explicitly validates the ODS rejection |
| Both domains' AscendC `test_transpose.cpp` | API argument enumeration and numerics | Supplement MLIR emission/emulation coverage against the API specialization surface | Not equivalent to backend graph migration |

**P1 correction**: legacy `sub_transpose_abs_test`'s perm is `[1,0,2]`, not `[0,2,1]`.
This round directly brings in the same chain, perm, and shapes, avoiding borrowing only the shapes without covering the elimination route. Also adds `[5,37,23]`
as a same-graph unaligned generalization cell. The existing 021 and 2D kept routes are not removed.

**Reproduced implementation gap**: the reg Compact stride should select ActualSize per legacy's
`GetVectorizedStrideActualSizeFlag` at tail blocks. The fix reuses the existing actual-size binding, adding
`afir-transpose-compact-tail.mlir` pinning the same actual SSA used for both dims and stride.

**Execution environment status**: v35 is strictly limited to CPU emulation. The a2/a3 real devices reuse NpuRunner, deployed per version consistency requirements
before execution. The current `npussh list` explicitly returns 'not logged in', so the new real-device scripts do not count as verified.
All 'pending run' items are closed only after this round's outputs are obtained. The task deadline is 2026-11-01 19:00 (UTC+8).

Each P step = a group of new e2e cases + lit supplements + legacy comparison. Case placement follows the existing harness conventions:
the mem tier goes to `test/e2e/cpu/cases/load_transpose_*` (default platform 910B1, **numerical acceptance**), and the reg tier uses
`PLATFORM reg_base` (950PR, **emission text alignment**, with numerics as reinforcement and not acceptance). On-device runs use `test/e2e/npu/*.py`.

**Methodology (the fixed loop per graph, inherited from the upstream design)**: add a CPU E2E → dump the schedule through `AUTOFUSE_DFX_FLAGS` →
**compare against the legacy same-graph artifact** (run the same graph through legacy's `backend_e2e` generator and compare arguments verbatim—
forms without existing legacy cases anchor through this step) → fill gaps through the same process as the upstream design → numerics green → add the new form to the lit
synthetic case matrix. **Facts first, not forcing the expected implementation**.

## Functional Requirements

### Functional Requirement 1: P1 Elimination Route · No-Completion Form (Scenario 2)

1. Introduction: For a non-tail-axis transpose with a large tail axis, the schedule folds the transpose into load (a pure strided fold with no Pad and no UB rearrangement), verifying
   the generality of segment geometry materialization.
2. Input: legacy `sub -> transpose[1,0,2] -> abs`, shape `[32,64,512]`, plus the `[5,37,23]` tail block.
3. Processing: mem-tier e2e numerics + comparison against the legacy `backend_e2e` same-graph artifact. The reg tier asserts the two
   template classes in the kernel text (following `CaseRegBase.cpp`'s standard).
4. Output: `sub_transpose_abs_32x64x512` and `sub_transpose_abs_5x37x23`, mapping the real output `[B,A,C]`'s coordinates `(b,a,c)` back to the input `(a,b,c)`.
   Store/Output explicitly use the transposed view,
   not passing empty repeats that the graph builder would fill back to the original shape. Whether the transpose is eliminated is decided by the final schedule artifact, not inferred from shapes.

   legacy anchors: the a2/a3 domain's `tests/st/backend_e2e/sub_transpose_abs_test` (`{32,64,512}`, with sub/abs on the chain,
   0-diff ICPU numerics), and the v35 domain's `optimize_st_v2.cpp` `NddmaCaseTranspose021OutputWithSingleRef`
   (`{32,64,16}`, pure form, asserting the impl graph emits Nddma).

### Functional Requirement 2: P2 Elementwise Chain Fusion

1. Introduction: The transpose fuses with the upstream elementwise chain into one kernel. The elimination route reorders the axis order of the whole predecessor path.
2. Input: The unary chain (cast→transpose) and the two-input chain (transpose→add).
3. Processing: mem-tier e2e numerics + legacy comparison. The reg tier's lit adds cast+transpose elimination-form emission anchors.
4. Output: Adds e2e `cast_transpose_64x64` (f16→f32 `{64,64}`, **aligned with the v35 domain's
   `LoadCastTransposeCase` form**) and `transpose_add_2x37x23` / `transpose_add_4x16x32` (two inputs, shapes
   `{2,37,23}`/`{4,16,32}`—**aligned with the existing NPU script** `test/e2e/npu/load_transpose_add_store.py`,
   where the unaligned shape incidentally covers the tail block path). lit adds chain-form synthetic cases.

   legacy anchors: the a2/a3 domain's `sub_transpose_abs_test` + `pgo_sub_transpose_abs_test` (chain-form full-pipeline
   numerics), and the v35 domain's `LoadCastTransposeCase` (cast+transpose schedule layer) and `LoadGEWhereTransposeCase`
   (`{41,54,38,55}` GE+Where+transpose schedule layer, usable as an advanced tier).

### Functional Requirement 3: P3 Multiple Transpose Cascades

1. Introduction: Cascade two transposes, verifying the 'all pushed to load' folding form.
2. Input: `load -> transpose(p1) -> transpose(p2) -> store`, with p1/p2's composition still a legal axis reorder.
3. Processing: legacy has **no existing case**—per the methodology, generate the legacy comparison artifact of the same graph through `backend_e2e` and compare verbatim.
4. Output: Adds `transpose_chain_2x3x4x5`, with perm `[0,2,1,3]` then `[0,3,1,2]`, final axis order
   `[0,3,2,1]`. A standalone output coordinate oracle verifies the full numerics. Schedule rule source: the upstream design's P0 fact (multiple transposes do not generate the keep template).

### Functional Requirement 4: P4 Interactive Forms

1. Introduction: broadcast + transpose (the practical case of the broadcast axis disappearing through `ShouldIgnoreDataCopyZeroAxis`), and the Reduce conflict
   (the whole-graph form where the original graph eliminates all transposes when a Reduce exists).
2. Input: The broadcast→transpose chain, and transpose+reduce on one graph.
3. Processing: First dump the schedule to confirm the form attribution (the transpose elimination path vs the brc→Nddma folding path), then compare against legacy.
   Follow the new baseline's nddma implementation, without suspending on the old A7 attribution.
   legacy has no combined-form cases (broadcast and reduce each have their own families), so anchor through same-graph comparison.
4. Output: mem tier `broadcast_transpose_8x37x23`: `(1,37,23)` brc→`(8,37,23)`→021;
   `transpose_sum_2x37x23`: 021→sum (last axis), output `[2,23,1]`. Both have standalone oracles.
   The legacy same-graph argument comparison and real-device results are recorded separately, not substituted by CPU oracle results.

   legacy anchors: the v35 domain's `NddmaCaseBrc*` family (6+ broadcast×nddma schedule-layer cases) and `ReduceNeedAlignment`;
   the a2/a3 domain's brc family (`broadcast_force_merge` etc.) and reduce family (`load_rsum_store` etc.) graph patterns.

### Functional Requirement 5: P5 On-Device

1. Introduction: Pick a representative graph from each of P1-P4, with a2/a3 following the same on-device standard.
2. Input: Representative graphs (one each of P1's elimination form, P2's add chain, P3's cascade, and P4's interaction).
3. Processing: `test/e2e/npu/*.py` scripts (npussh, torch 2.10. A pure permute gets degraded to the extern
   `aten.clone`, so composite graphs are required—following `load_transpose_add_store.py`'s comment standard). legacy vs MLIR
   two-route comparison (takeover evidence independently verified, not fallback fake green).
4. Output: New/reused scripts `sub_transpose_abs.py`, `load_transpose_add_store.py`,
   `transpose_chain.py`, `broadcast_transpose.py`, and `transpose_sum.py`. Criteria: bit-level equivalence + p50 (launcher synced per iteration, 3 rounds × 500 iters,
   best-of-3, failing if degraded >5%). Existing scripts: `load_transpose_store.py` (v1) and
   `load_transpose_add_store.py` (P2's representative graph, ready-made).

## Non-Functional Requirements

### Maintainability

Case directories/naming follow the existing `load_transpose_*` conventions. Each case's CMakeLists comment states the legacy anchor
(which domain, which case/shape) and 'what this item does not cover', preventing green from being mistaken as coverage.

### Testability

All cases run independently through `ctest`/`llvm-lit`/python scripts. Schedule dumps go through `AUTOFUSE_DFX_FLAGS`.

### Portability

No new platform dependencies. The reg tier uses only the existing 950PR emulation libraries.

### Reliability

No product code changes. Case numerical assertions follow the existing KernelTest style (0-diff for pure transfers/adds).

### Cross-Feature Impact

Per [cross_feature_check.md](../../../../docs/guidelines/cross_feature_check.md), item by item:

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python APIs | Not applicable | super_kernel/ untouched |
| SuperKernel C++/AOT APIs | Not applicable | Untouched |
| Autofuse graph optimization | Not applicable | v35/ATT zero-touch. Gaps found become separate requirements for later evaluation |
| Autofuse Codegen/Backend | Applicable | The MLIR opaque API fields keep the stage owner, with access bounded to the text ATT returns. An empty extension header list returns an empty set |
| AscendC API / Runtime interaction | Not applicable | No new runtime calls |
| Python/C++ mixed bindings | Not applicable | NPU scripts reuse the existing NpuRunner |
| Build and packaging | Applicable (light) | Adds e2e case directories and add_subdirectory lines. The `--no-autofuse` path is unaffected |
| Tests and coverage | Applicable | This design's main body. See the test design |
| Performance and logs | Applicable (light) | CI duration evaluation in the performance section |
| Compatibility | Applicable | No change to legacy ATT/v35 or external APIs/ABI. Fixes the MLIR generation access path and the test graphs' output views |

## Performance

### Build Duration

This round adds 9 CPU E2E instances (2 SubTransposeAbs, 6 for P2–P4, and 1 GE predicate). Incremental builds generate and
build an independent kernel per case. Fixes to the shared `Base.td` trigger recompilation of the AscendC dialect and related translation units,
and this recompilation duration must not be counted as steady-state build overhead. All builds limit `-j 8`.
The MLIR adapter's owner set construction is O(F log F), with field text scanning at worst O(F×S), where F is the schema
field count and S the generated text length. Build-time only, never called on kernel/launch hot paths. No new logs.

### Execution Performance

P5's on-device p50 criterion is in functional requirement 5 (≤1.05). The opaque owner adaptation only changes field
spelling before host build, adding no runtime calls. Compact stride's actual-size operation is a correctness fix. With no available
a2/a3 login state currently, runtime performance has not been re-verified, and structural analysis cannot substitute for p50 results.

### Memory and Artifact Size

No new delivery files, global caches, or resident state. New test binaries and local build-time sets. API tiling
still uses CANN's official structures, without duplicating layouts or changing the existing external ABI. Artifact size is not quantified separately.

## API Design

No new/modified product APIs. The test side reuses the existing `add_mlir_e2e_cpu_case` / lit / `NpuRunner.run` entries.

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is needed | No | No product API changes |
| API description | Whether supplementary documents are needed | No | This document is the test design |
| API compatibility | Whether behavior is compatible | Yes | Keeps legal graph semantics. Fixes field paths, Compact stride, and wrong test views |
| API compatibility | Whether ABI/API is compatible | No | No API changes |
| API constraints | Whether constraint violations error clearly | No | Follows the existing criteria |
| API tests | Whether standalone API cases are needed | Yes (internal) | UTs for adapter path adaptation, schema owners, and API field contracts |

## Software Design

### Key Data Structures

Follow `TilingFieldSchema`'s `(path,name,type)` field identity. Opaque API fields' paths always
keep the aggregate stage owner, and scalars keep an empty path under single-stage projection. Field sets and text live only
during the build call, adding no global state. Cases reuse `AscGraphBuilder`, `CaseConfig`, and `ShapeConfig`.

### Key Technologies/Algorithms

legacy same-graph artifact comparison: from the same `FusedScheduledResult` produced by the optimizer, call
MLIR and legacy `Codegen::GenerateKernel` separately to generate kernels, comparing transfer/computation APIs and argument expressions.
MLIR generates first, avoiding legacy's argument completion affecting its input. Different symbol names/SSA numbers or legal segmentation must be explained,
and the whole source differing byte-wise must not be taken directly as semantic difference. A standalone CPU oracle verifies numerics.
Real-device tiling, takeover, and performance results are recorded separately. Probes go only to `/tmp`, adding no test-side codegen routes or product switches.

### Flow Design

The fixed loop per graph (see Overall Introduction). The escalation path for gaps found: dump localization → legacy alignment → fill through the upstream design's same process
(requirement items + lit/UT).

### Changes to Submodules

| Directory | Changes |
|------|--------|
| `autofuse/mlir/test/e2e/cpu/cases/` | Adds `sub_transpose_abs` and `transpose_generalization`. Reuses the EQ/Where fixture to add a GE numerical cell |
| `autofuse/mlir/common/tiling_schema/`, `bridge/AttSchemaAdapter/` | Opaque owner paths and root-level access adaptation, keeping full stage arguments as relative access |
| `autofuse/mlir/api/ascendc/.../Autofuse/Base.td` | An empty extension header list returns an empty set, avoiding empty includes |
| `autofuse/mlir/conversion/AFIRToAscendC/` | Compact stride, canonical API field validation, and the reused comparison predicate mapping add GE |
| `autofuse/mlir/test/e2e/cpu/CMakeLists.txt` | Adds add_subdirectory lines |
| `autofuse/mlir/test/lit/conversion/` | Adds/extends synthetic lit (one per form) |
| `autofuse/mlir/test/e2e/npu/` | Adds on-device scripts (representative graphs of P1/P3/P4; P2 reuses existing) |
| `autofuse/mlir/docs/development/` | This document + the upstream design's generalization section status update |

### Error Handling

#### System Errors

Case failures are ctest reds with no special handling. On-device failures follow npussh's existing error standard.

#### API Errors

No new public APIs. Bare multi-owner metadata access explicitly fails instead of silently picking the first item.
Such schema inconsistencies are not marked as ATT capability shortfalls, and are not masked by fallback.

## Security Check

Checked per [Coding Redlines](../../../../docs/guidelines/codeing_redline_en.md): no new sensitive information,
external APIs/ABI, global resources, or graph rewrites. Owner matching uses the schema's stable field identity, not container
accidental order. Explicit failure on ambiguity. Test indexes only fix registered shapes, with GM buffers freed by RAII or
the existing fixture. Ge reuses the existing predicate/Select data flow, covering equality and both branches.

## Compatibility Check

No change to existing external script arguments and the delivery ABI. Fixes the existing test graphs' output views and the broken strict switch. The current baseline's
full E2E/lit/UT/ST is the regression gate, and the old baseline's 125/269 numbers are not reused.

## Test Design

### Test Boundary

Entries: e2e ctest (numerics), lit (emission/schedule text), and npu scripts (on-device). Exits: 0-diff numerics (pure
transfers/adds), kernel text assertions (template attribution), and bit-level + p50 (on-device). Stubbing: none (real schedule, real codegen).

### Test Case Design

| Test category | Key test items | Test method | Case type |
|----------|------------|----------|----------|
| Function-P1 | Elimination route with no completion ({32,64,512}) | e2e numerics + legacy same-graph comparison | E2E |
| Function-P2 | cast→transpose ({64,64} f16→f32) | e2e numerics + lit | E2E/lit |
| Function-P2 | transpose→add two inputs ({2,37,23}/{4,16,32}) | e2e numerics (tail block coverage) | E2E |
| Function-P3 | Double transpose cascade (4D) | e2e numerics + legacy same-graph comparison | E2E |
| Function-P4 | broadcast→transpose | e2e numerics + dump confirming form attribution | E2E |
| Function-P4 | transpose + reduce on one graph | e2e numerics + legacy same-graph comparison | E2E |
| Function-each P | One lit synthetic case per form | lit (emission text anchor) | lit |
| Exception-P4 | Graph scheduled into brc→Nddma fold with verification failing | dump and legacy same-graph comparison, attributing per actual differences | E2E |
| Performance-P5 | Representative graph p50 without degradation | npussh on-device, best-of-3 ≤1.05 | Benchmark |
| Compatibility | The current baseline's full E2E/UT/ST/lit without regression | Full regression, recording this round's actual counts | E2E/UT/ST/lit |
| Cross-feature | Takeover evidence (not fallback fake green) | Kernel name / dlsym execution chain verification | E2E |

### Test Commands

```bash
# Inside the container (CPU emulation)
cmake --build /workspace/build/autofuse/mlir/test/e2e -j 8
ctest --test-dir /workspace/build/autofuse/mlir/test/e2e -j 8          # Expect all green (including new cases)
/opt/llvm/bin/llvm-lit -j 8 /workspace/build/autofuse/mlir/test/lit    # Expect all green
ctest --test-dir /workspace/build/autofuse/mlir/test/ut -j 8
# a2/a3 on-device (after npussh login)
python3 autofuse/mlir/test/e2e/npu/load_transpose_add_store.py          # P2 representative graph
```

## Acceptance Criteria

1. Each of P1-P4's mem-tier e2e numerics green, with a lit synthetic case per form.
2. P3/P4's legacy same-graph artifact comparisons are on record (verbatim argument comparison passing or differences explained).
3. P5: each class's representative graph on a2/a3 with legacy/MLIR bit-level identity + p50 ≤1.05, with takeover evidence independently verified.
4. The current baseline's full E2E/lit/UT/ST without regression. The old baseline's 125/269 is a historical record only, not this round's count.
5. Each new case's CMakeLists comment states the legacy anchor and coverage boundary, with the upstream design document's generalization section status synced.
6. v35/ATT zero-touch throughout. Gaps found become separate items per the upstream design's process, not hard-fixed within this scope.

---

### Design Document Check Results
- [x] Cross-feature impact: Checked item by item against cross_feature_check.md. Codegen, compatibility, tests, build, and performance apply. SuperKernel, legacy ATT/v35, and binding APIs have no changes
- [x] Coding red lines: Checked field ownership, ABI/API, resource lifecycles, and determinism. Bare multi-owner access explicitly rejects, never silently picking the first item
- [x] Test design: P1-P5 cases/methods/types are in the test case design table, including exception attribution confirmation and compatibility regressions
- [x] Performance evaluation: Distinguished shared TableGen recompilation, build-time text adaptation, and runtime. The on-device p50 is pending verification


## Inductor Case Migration Acceptance


Auditing `autofuse/tests` by actual entry: among direct Inductor C++ calls and their shared graph-building helpers,
Transpose-specific items are the following 4. Python's `Autofuser.codegen` ultimately calls `GenerateForInductor`,
with UT/ST each containing the same group of 3. The two Python graph constructions' ASTs are identical, migrating as 3 shared tests.
Matmul's `transpose_x1/transpose_x2` attributes belong to Matmul and are not listed as Transpose op migrations.

| legacy source | MLIR migration landing | Verification result |
|---|---|---|
| `TestCodegenTiling.GetTilingDataReprShouldKeepSingleGroupApiTilingFieldInDeclarationOrder` | The same-named case in `LegacyInductorTransposeTest`; native GenTilingData + repr emitter | Pass |
| `TestCodegenTiling.GetTilingDataReprShouldKeepMultiGroupApiTilingFieldInDeclarationOrder` | Same as above, multi-stage canonical metadata | Pass |
| `TestCodegenTiling.SplitHeaderApiTilingSourceShouldIncludeApiHeaders` | The same-named MLIR ATT adapter case, keeping the original interleaved Transpose graph | Pass |
| `TestCodegenTiling.DisabledInductorPgoShouldOverrideAttPgoEnvironment` | The same-named adapter case, plus a real native Inductor integration test | Pass |
| Python UT/ST `TestAutofuseLoadTransposeStore.test_construct_graph` | `test/ut/python/test_legacy_inductor_transpose.py` | Pass |
| Python UT/ST `TestAutofuseLoadTransposeStore.test_autofuse_backend` | Same as above, keeping f16 `[100,200,300]`, 102, Store offset=1, and axis_map. Strict MLIR generation | Pass |
| Python UT/ST `TestAutofuseLoadTransposeStore.test_autofuse_backend_faild_dump_graph` | Same as above, keeping the invalid graph and checking `Optimize fail` | Pass |

The new C++ suite is 5/5 (4 migrated items + 1 native integration item), and Python is 3/3.
The Python migration removes the old positive test's swallowing of `RuntimeError`, and requires the artifacts to have `_subgraph0_plan` and
`GetTilingDataRepr`. Temporary overlays and dumps are stored only in this test's temporary directories.
The binding test target reuses production binding sources and links the production `aihac_codegen`, not the legacy UT's standalone codegen/ATT libraries.

Migration findings and completions: the native host tiling previously had no `GetTilingDataRepr`. The newly added representation function emits recursively from the same
canonical schema used by the header, keeping the full nested identity and declaration order, without re-scanning the legacy graph or adding a field vocabulary.
GenTilingData now collects size vars/APIs per template in order, then the shared q/b, avoiding moving s1 before the previous template's APIs.
The original legacy empty placeholder group is represented in the native fixture by an empty-field stage, with the test still covering multi-group nesting and the same field order.
The native Inductor for now has only the modeled tiling ABI, explicitly forbidding ATT environment variables from implicitly enabling its not-yet-integrated legacy PGO helper.

Reinforced verification: the two existing transpose CPU numerical instances pass, with the new repr function actually called to verify null pointers, nested API fields, and ordering.
On the local 910B3, with Torch 2.10.0 / torch_npu 2.10.0.post7 isolated and the current source overlay applied,
`load_transpose_add_store.py --mode both --steps 0` passes 4/4 numerics across both input shapes' legacy/MLIR routes,
with the MLIR route carrying the strict takeover marker and tolerances kept at rtol=0, atol=0. Only correctness is recorded here, without claiming performance or a3 as verified.
The original Python graph not covered on-device follows legacy's 'graph construction/generation' acceptance level, and is not written as device numerics passing.

This round's final regression: the full UT passes 14/14 CTest items, and the full lit passes 284/284.
The preceding original cases total 10 source test instances (4 C++, 3 each in Python UT/ST), deduplicated into 7 behavior tests,
plus 1 native PGO integration test, with all 8 direct migration/integration assertion cases passing.
The earlier GE/Cast optimizer-borrowing combination explorations are not in this list, and this round's passing does not claim those extra problems are fixed.


## Open Items of the Generalization Tests

The following are known issues from the supplementary generalization exploration, outside legacy Inductor's 7 migration acceptance items, but not claimable as fixed:

- Cast→Transpose: CPU numerical execution needs 256 bytes at the GM→UB transfer stage while only 128 bytes are allocated. It is not yet proven whether this is Cast arithmetic or a Transpose API defect.
- Transpose chain: CPU numerics inconsistent.
- Broadcast→Transpose: rejected at the element count proof stage.
- Transpose→Sum: rejected at the implementation selection stage.
- GE→Where→Transpose: the full strict ST still has stride adaptation failures.

The latest full UT/lit and the preceding generalization CPU/ST verification sets differ. Do not claim all generalization cases pass from UT/lit being green. The 910B3's 4 verifications are only legacy/MLIR Transpose→Add correctness for two shapes, excluding performance, a3, or the preceding failing combinations.

Later generalization gaps' cause analysis, fix schemes, and verification plans are centralized in [the generalization gap fix design](2026-11-02-afir-transpose-generalization-fix-design_en.md). That scheme is pending implementation and does not change this document's accepted Inductor migration conclusions.
