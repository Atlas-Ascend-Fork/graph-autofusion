# `afir.transpose` End-to-End Implementation and Generalization Design (transpose-family ops)

English | [简体中文](./2026-10-19-afir-transpose-e2e-design.md)

> **About this document**: this document describes the end-to-end design of transpose-family ops (`afir.transpose` / `afir.pad`) on the MLIR codegen
> path and the follow-up generalization route, covering: the op bodies (dialect definition, bridge integration, emitters),
> whole-graph enablement of strided movement, scheduling/ATT-side support, and the test and acceptance criteria. The old baseline passed regression; verification of the current patch follows the review document's latest record,
> and the old numbers must not be reused as this round's pass evidence; generalization routes P1-P4 have tests added, and P5 still awaits real-device verification of the current version. Line numbers in this document are snapshots from writing time; search by symbol name
> instead.
>
> **2026-11-02 acceptance scope correction**: this round migrates legacy Inductor only; TF is out of the delivery scope.
> The 7 migrated standalone behaviors and 1 native integration test passed; full UT 14/14 and lit 284/284,
> and on 910B3 the transpose→Add graph passed numerically 4/4 across two shapes on the legacy/MLIR two routes.
> The earlier P1–P5 generalization and optimizer-borrowing scenarios are not treated as debts of this Inductor migration; see
> [Inductor Migration Acceptance](2026-10-29-afir-transpose-generalization-test-design_en.md#inductor-case-migration-acceptance).
>
> **2026-11-03 reg simulation and migration recheck**: the existing 7 CPU graph groups now have mem/reg pairs at the same shapes, 14 cells passing element-wise numerically.
> reg compact movement uses the existing Compact wrapper of `datacopy_reg_base.h`; the strides/axis merging of the contiguous suffix vary with the tail block's actual size;
> the solver is not changed and tile alignment is not forced. The CANN 9.2 CPU capacity-check fix for Compact happens inside the build directory, keeping the real-span check,
> and the SDK installation directory is unchanged. NPU adds two `dynamic=True` manifest entries, legacy/MLIR × two shapes, 8 numerical verifications passing.
> The standalone Python ST and the native Inductor stage-contract/artifact-determinism/illegal-scheduling checks are all added. The TF fixed sources, PGO, and v35 IndirectLoad E2E that call `Generate` in the report
> do not count as mandatory native Inductor migrations; no claim that MLIR already has PGO/IndirectLoad capabilities.
>
> Upstream designs: [AFIR op elementwise slice completion design](../design/2026-09-17-afir-op-completion-elementwise-slice-design_en.md) (family group 7),
> [RemovePad wiring design](2026-09-30-afir-remove-pad-design_en.md) (the second landed member of the same family),
> [Vectorized axis collapse design](2026-09-28-afir-vectorized-axis-collapse-design_en.md).
>
> This document follows the sections of `docs/guidelines/design_document_template.md`.

# Introduction

## Purpose

Make transpose-family ops **land end to end on the MLIR codegen path and gain the ability to generalize to the entire transpose fusion
family**. Three stages (all delivered except the generalization route):

1. **The transpose op itself**: `afir.transpose`'s dialect definition, bridge integration, two lowering implementations
   (mem tier `ConfusionTranspose` / reg tier `TransposeExtend`), and the accompanying lit/UT.
2. **Whole-graph enablement**: the op works, but whole-graph E2E does not run — the transpose graph pushes two data forms never seen before
   in front of load/store/Pad: strided (multi-segment) movement and `Pad` nodes. This design completes both
   (ported from the existing legacy implementations, inventing nothing new), plus one crash bug fix found during debugging.
3. **Verification and generalization**: CPU E2E on both platforms (the 910B mem tier for a2/a3 plus the 950
   reg tier simulation for a5, switched by `PLATFORM reg_base`) → a2/a3 on-board measurement (compare results and speed against legacy;
   a5 has no real machine and stops at CPU simulation, see "not done" item 1) → generalize to other graphs of the transpose fusion family
   (elementwise chain fusion, multiple transposes, broadcast interaction).

Why stage 2 is the hard part (evidence in "Project Introduction"): the scheduler splits the transpose graph into two subgraphs; with static shapes
no cost constant can be computed and all candidates are kept — **if any one fails to lower, the whole graph fails**. Gap 1 is stuck on strided movement
(S0), gap 2 on Pad (S1); both must be completed.

Deliverables:

- Stage 2 implementation + lit/UT cases;
- All 4 transpose CPU E2E targets green;
- a2/a3 (910B2/910B3 real machines): same-graph comparison against legacy, identical results (bit-level) and no slower
  (p50 not degraded);
- a5 (950): no real machine; only code + CPU simulation verification.

## Terminology Quick Reference

| Term | Plain-language explanation |
|------|----------|
| GM / UB | GM = device memory (where tensors live, GB scale); UB = on-chip buffer (about 240KB, holds only one small block at a time) |
| tile (block) | The small chunk of data processed per loop iteration. A tensor does not fit into UB, so it is split into tiles; the kernel loops "move one tile, compute one tile, write one tile" |
| T axis / t axis | Paired names the scheduler gives each axis: T = which tile (outer loop variable); t = how many elements along this axis within a tile (a runtime tiling value, hence a symbol in the IR) |
| scheduler | The component that decides how to split the graph and move data (`autofuse/optimize/`). Its output is this design's input; this design does not modify it |
| subgraph | The scheduling unit from the scheduler's graph split: each has a name and a tiling scheme and generates its own code (plan); at runtime tiling_key picks one to execute |
| S0 / S1 | Shorthand for the two subgraphs in this example, see the table in "Project Introduction" |
| template / tiling case / plan | One complete implementation scheme of a subgraph; the case is the scheme number, the plan is the code generated for that scheme |
| desc | The "layout manual" of one end of a movement, attached as op attributes. operand_descs = the read-end manual; destination_descs = the write-end manual; result_descs = the result-value manual |
| axis merging / level (segment) | Compress the per-axis tile description into a "segment sequence". Axes are just paper partition lines for description; the data in memory does not know which axis it belongs to — when two adjacent axes have no hole between them (the outer axis's stride exactly equals the inner total length), they are already one longer contiguous run and count as one segment. Why merging is mandatory: hardware instructions recognize only the two levels "segment count × segment length"; without merging the shape cannot be expressed; after merging segments are longer and instructions fewer (example in Functional Requirement 1) |
| block form | The form of the hardware block-copy instruction: copy blockCount segments, blockLen elements each, srcStride between segments on the source side, dstStride on the destination side. The hardware recognizes only this "two-level" form |
| wrapper call | autofuse's helper functions wrapped around the official CANN APIs (such as `DataCopyPadExtend`, under `autofuse/ascendc/api/`); unit conversion happens inside the wrapper |
| Size / ActualSize | Two measures of tile size: Size = the size padded to 32B alignment; ActualSize = the true size (after tail-block correction) |
| materialize | Compute a symbolic expression into actual values/instruction parameters in the IR (the formal term used in the code) |
| align_num | How many elements one 32B block holds: f16=16, f32=8 |
| verbatim equivalence | The generated code is nearly word-for-word identical to legacy's: same functions, same parameter formulas, same branch conditions |
| perm | The axis permutation of a transpose. The transpose op **has no perm attribute** — the axis-order information is expressed entirely by the axis arrays of the two ends' descs, and perm is derived from the axis-ID correspondence between the two ends |
| mem tier / reg tier | Two lowering implementations: mem = 910B family (wrappers under `autofuse/ascendc/api/`); reg = 950 family (wrappers under `v35/ascendc/api_regbase/`). The tier is chosen by `afir.target`; no chip names appear in the code |
| ConfusionTranspose / TransposeExtend | The transpose's wrapper call in each tier (mem / reg) |
| bridge | The layer that translates scheduling artifacts into AFIR IR; a registry decides the "scheduling node → IR op" mapping |
| implementation | The component that lowers an IR op into AscendC calls; the capability layer first decides whether it is supported |
| ATT / TilingData / tiling_key | The runtime parameter-passing structure + the template-selection key; the kernel entry picks a template by `t.graph{i}_tiling_key == plan_id` |
| lit / UT / E2E | Three test layers: lit = text assertions on generated intermediate code; UT = C++ unit tests; E2E = generator + numerical comparison end to end |

## Scope

**In scope**:

Part one (the transpose op itself; see that section for details):

- `afir.transpose`'s ODS, the bridge registry row, `indexing_maps` (the explicit expression of perm), and
  the `api_tiling_field` attribute.
- Two AscendC dialect wrapper ops and handwritten emitters: `ascendc.confusion_transpose` (mem),
  `ascendc.transpose_extend_reg_base` (reg).
- Two implementations: `transpose.ub_ub_extend` (mem), `transpose.ub_ub_reg_base` (reg);
  >4D outer emission (the reg tier reuses `VectorizedLoops`).
- The official-header declaration mechanism: the third list segment of `ApiExtensionHeader` (reg depends on the official CANN header
  `kernel_reg_compute_datacopy_intf.h`).
- 7 accompanying lit files + UT counts + e2e case registration.
- phase A support: `AFIRKernelBodySignature.cpp` merges `afir.api_tiling_fields` into the canonical
  TilingData arguments.

Part two (whole-graph enablement):

- Segment-geometry materialization and unified emission for strided movement (`emitScheduledTransfer` + `DataCopyPadExtend`,
  parameter formulas identical to legacy `SetDmaParams`).
- The full `afir.pad` chain: dialect definition, bridge registry row, lowering implementation (equivalent to legacy `PadApiCall`:
  runtime choice between `AscendC::Pad` / `AscendC::DataCopy`, PadTiling fields, tmp_buf operand),
  and the AscendC dialect wrapper op and printer.
- RemovePad whole-window gather form and the relaxed Nddma criteria.
- The allocator failure-rollback double-free fix (so the error message is visible).
- a2/a3 on-board measurement (compare results and speed against legacy).

**Out of scope**:

1. a5 board measurement — no real machine; board testing is postponed (acceptance criterion 9). The reg side must run CPU numerical simulation;
   the movement wrapper selects Normal/Compact by the real layout, and lit or mem real-device results must not substitute for reg numerics.
2. Any change to scheduling policy — whatever the scheduler generates is what we lower (including the keep-vs-eliminate dual templates and scoring,
   the `GetPaddingMode` has_transpose branch, and API cache disabling, all as-is).
3. `Ub2ub`: another member of the family (an internal node of the sched stage, not exposed to Python graph building, the
   `ascir_builtin_ops_v1.cpp:642` comment).
4. Further changes to the nddma path: keep the new baseline's `afir.nddma` / `DataCopyNddma` capabilities;
   upstream has deleted the self-consistency criteria entirely and this branch no longer modifies `Nddma.cpp` (see the A7 recheck). The baseline's existing
   `load_broadcast_nddma_store` belongs to the nddma wiring/broadcast feature, not this feature's scope.
5. Equivalent rewrites or optimizations of cross-segment movement — no optimization legacy lacks is added.
6. Allocator refactoring beyond the rollback fix.
7. Pad's dtype table expansion — we support exactly what legacy supports.
8. `DT_BOOL` and i64 are not wired in for now; mem additionally narrows i32/ui32 deliberately (see the dtype boundary).
9. No "split into two calls" equivalent rewrite for mem-tier out-of-table perms (see "Things not done" item 9).
10. Any Python-side change (`ascir.ops.Transpose` and the `Transpose()` at `ascir_api.py:2266` already exist).

# Overall Description

## Software Overview

### Project Introduction

**Three peculiarities of the transpose op** (facts verified during part-one design):

1. It is the **only op in the layout family with its own scheduling path**: `ComputeType::kComputeTranspose`
   (`ascir_builtin_ops_v1.cpp:685`; v2 registration inherits via same-name merging, `ascir_registry.cc:266`),
   tiling goes through `GenTransposeTilingGroup`'s x/y dual split (`tiling_group.cpp:739`), essentially different from
   elementwise's one-sided split.
2. **It has no perm attribute**: the transpose semantics are expressed entirely by the output tensor view's axis order
   (`docs/zh/autofuse/design/features/transpose.md:36`), and codegen derives perm from the axis-ID correspondence between input/output
   `vectorized_axis`.
3. The two legacy sides are the **D2 tier** with the largest differences in the coverage matrix (all three of API name/extension header/tmp differ,
   `ascir_op_lowering_matrix.md:209`):

| | mem (910B family) | reg (950 family) |
|---|---|---|
| ApiCall | `TransposeApiCall` | `TransposeRegApiCall` |
| API | `codegen::ConfusionTranspose<T>(y[off], x[off], tmp_buf, transposeType, apiTilingData)` | `TransposeExtend<inner, total>(dst, src, tmp_buf, {dims}, {src_strides}, {dst_strides})` |
| perm expression | 21 fixed perms folded into 7 `AutoFuseTransposeType` enums; out-of-table perms fail compilation with `TRANSPOSE_INVALID` (`transpose_api_call.cpp:85-111`) | Any perm; dims/strides passed directly (`reg_transpose_api_call.cpp:53-68`) |
| axis count | Implicit ≤4D within the table | inner ≤3, total ≤4; **>4D emitted outward as `outer_for` loops** (`reg_transpose_api_call.cpp:156-169`) |
| tmp | The fixed value of `CalcDefaultTmpSize` | The exact value of `CalcTransposeTmpSizeV2` (Gather index buffer, `life_time_axis_id = -1` full lifetime) |
| host tiling | `ConfusionTransposeTiling` 18 fields (generated by ATT) | Not needed |
| trailing sync | `AscendC::PipeBarrier<PIPE_ALL>()` (`transpose_api_call.cpp:158`) | None |
| extension header | `transpose_base_type.h` + `transpose.h` | `transpose_reg_base.h` |
| official header | `basic_api/kernel_operator_vec_transpose_intf.h` | `basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h` |
| dtype | I16/UI16/I32/UI32/F16/F32 (`ascir_builtin_ops_v1.cpp:688`) | The above + **BF16/BOOL** (`ascir_builtin_ops_v2.cpp:1073`) |

**Part one's lit coverage**: `afir-transpose-{reg-base,reg-base-bf16,outer-loop,unsupported,
invalid,mem-extend}.mlir` + `target/ascendc-transpose-reg-base.mlir`; UT
`BridgeOperationRegistryTest` roster 47→48 and similar, all green.

**But whole-graph E2E did not run** (`AF_ENABLE_MLIR_CODEGEN=1` +
`MlirE2eCpu_load_transpose_store_2x37x23_generator`). After tracing to the end, the blocker sat at the **whole-graph**
level: not a transpose-op problem, but the transpose graph pushing two **data forms never seen in earlier E2E graphs** in front of
load/store/Pad.

**The scheduler split the graph into two subgraphs** (two competing schemes for the same transpose; scoring picks one at runtime):

| Shorthand | Name | Route | Graph content | tiling case |
|------|------|------|--------|-------------|
| S0 (subgraph0) | `mlir_load_transpose_store_2x37x23_0` | Keep the transpose: transpose inside UB | `Load → Transpose → Store` | 2 |
| S1 (subgraph1) | `group_transpose` | Eliminate the transpose: folded into the fetch patterns of load/store; the graph has no Transpose node | C0/C1: `Load → RemovePad → Pad → Store`; C2: `Load → Store` | 3 |

Numbering rule: `S0G0C0`, `S1C0`, and the like below = which subgraph / group / case.

Key fact: this graph cannot compute a cost constant under static shapes, so the scheduler's `SelectStaticWinner` cannot pick a
winner in advance, and **all 5 schemes are kept** (`PlanSelector.cpp:82-101`) — every one of them must pass MLIR lowering,
**and if any one fails to lower, the whole graph fails**. That is why both gaps must be completed.

What the two gaps are:

1. **S0's load/store are strided tiles**. Take the load: case shape `(2,37,23)` f16; the tile's
   fetch footprint on the GM side spans 5 axes with strides (the innermost axis is contiguous, holes exist between rows, row pitch
   `851=37×23`); after entering UB each row is padded to 32B alignment (row pitch `16*Ceil(z2t/16)`). The existing lowering
   (`DataMovement.cpp:88-91`) only emits a "one whole contiguous run" single-segment copy (`blockCount=1`), and the capability layer
   rejects once it judges "not a single segment". The code comment's original assumption was "multi-segment goes the ND-DMA route" — but this graph's
   load is an ordinary Load node that the scheduler did not fuse into Nddma, so that route does not exist for this graph.
2. **S1's C0/C1 carry Pad nodes**. Pad is missing at all three layers of the MLIR path: the bridge registry has no such row (the node
   cannot be translated into IR), the dialect has no `afir.pad`, and there is no lowering implementation. RemovePad has all three — so
   Pad is a copy of RemovePad's chain.

Legacy has ready answers for both gaps: the former in `load_api_call.cpp` / `store_api_call.cpp`
(+ `api_call_utils.cpp`'s axis merging and loop splitting), the latter in `pad_api_call.cpp`. This design ports them
equivalently into MLIR codegen.

### Product Environment

- The AscendC headers of CANN Toolkit 9.2.0 (`dav_c220`); CPU simulation and NPU use the same header files
  (verified per `AGENTS.md` experience 3.3).
- The generator / kernel compilation / numerical execution all live in the existing framework at
  `autofuse/mlir/test/e2e/cpu` (`AddCpuCase.cmake`'s `AF_ENABLE_MLIR_CODEGEN` build rules; both platforms ready: default runs
  the Ascend910B1 mem side, `PLATFORM reg_base` switches to 950), with no new environment variables or paths.
- `autofuse/att/` is untouched (stability constraint), and the Python side is untouched.
- The official-header mechanism was built in part one (the third list segment of `ApiExtensionHeader`): the op declares the official CANN header
  → a top-of-kernel `#include`, not inlined, resolved by the device compiler's `-I`.

**Platforms and verification environments** (the two-tier definitions are in `test/probe/CapabilityBoundaryProbe.cpp:62-76`):

| Tier | Chip | Real machine | How this design verifies |
|------|------|-----------|--------------|
| mem tier | a2/a3 = Ascend910B2/910B3 (NpuArch 2201 family) | **Yes** | Code + lit/UT + CPU E2E + **on-board measurement** (results and speed compared against legacy) |
| reg tier (v35 path) | a5 = Ascend950PR_9599 (NpuArch 3510) | **No** | Code + lit/UT + CPU E2E simulation (`*_reg_base` targets); **board testing postponed** |

Both parts' implementations are platform-shared (`afir.target` drives the tier; no chip names appear in the code). The mem-side wrapper
functions (`autofuse/ascendc/api/datacopy.h` and friends) compile and run on the 950 CPU simulation (per the existing
`*_reg_base` E2E precedent), so no reg-tier-specific lowering form is introduced.

### Software Functions

- F1: the full-chain lowering of `afir.transpose` from bridge to AscendC calls in both tiers, including >4D outer emission.
- F2: segment-geometry materialization and unified emission for strided load/store (`DataCopyPadExtend`), with artifacts matching legacy parameter by parameter.
- F3: the full-chain lowering of `afir.pad` from bridge to AscendC calls.
- F4: allocator failure rollback no longer crashes, and the real error message is visible.
- F5 (methodology): a2/a3 on-board side-by-side comparison against legacy + the generalization route.

### Design Constraints

1. **Verbatim equivalence with legacy** (the shared acceptance foundation of both parts). The generated kernel code must be nearly word-for-word identical to legacy's:
   - Call the **same** wrapper function (`ConfusionTranspose` / `TransposeExtend` / `DataCopyPadExtend`
     / `AscendC::Pad` / `AscendC::DataCopy`); do not switch functions or bypass the wrapper to call official APIs directly;
   - Compute every parameter with the **same formula** (for example `srcStride = row pitch − block length`); do not invent
     a "mathematically equivalent" algorithm — equivalent formulas can produce different numbers in edge cases such as integer overflow and tail-block correction;
   - Copy the **branch conditions of if statements verbatim** (for Pad, which two quantities are unequal); do not flip the comparison direction or
     swap the compared objects.

   Why this is required: the a2/a3 board acceptance is "results identical to legacy + no slower". With code word-for-word identical,
   both hold automatically without extra argument; any unauthorized change needs separate board evidence.
2. **Unit convention**. The four parameters at call sites are always passed as **element counts**; byte/alignment conversion happens entirely inside the wrapper
   functions (`datacopy.h:14-39`: GM side ×sizeof(T), UB side ÷align_num), and the lowering code performs no conversion
   (consistent with legacy call sites). The UB-side integer-division pitfall is item 2 of "Key Technologies".
3. **The desc is the single source of truth**. The analysis input is only the descs in op attributes (read-end/write-end manuals) +
   `indexing_maps`; it never goes back to the scheduler's C++ graph objects. Benefits: (a) once the IR is generated, the meaning is fixed
   (determinism); (b) the capability layer and the lowering layer read the same data, so "the capability layer says supported but the lowering cannot do it"
   cannot happen; (c) a lit test can hand-write an op with fake descs and run, without really driving the scheduler to build a whole graph.
   One detail: the axis-type table needed to identify TileInner lives in the `afir.asc_graph` op, which is itself inside the IR
   module; reading it is still "read-only IR" and does not violate this rule.
4. **Zero regression on existing paths**. The code generated for single-segment contiguous load/store (all existing green E2E) must be byte-for-byte
   identical — guaranteed by "the 1-segment parameter formulas are exactly the current ones"; regression is locked by full E2E.
5. **No hardcoded chips**: the two implementations are selected via the TargetProfile query by `ApiFamily` (`MemBased` / `RegBased`);
   stable ids contain no platform names; the axis-count caps 4/3 come from `TransposeExtend`'s template-specialization surface
   (`api_regbase/transpose.h:309-335`), an API capability rather than a chip discriminator.
6. **SuperKernel decoupling / no ATT migration**: `super_kernel/` is untouched; `TransposePerf`'s instruction-level
   modeling already exists and covers outer emission (`outer_count` multiplied into the total cost, `ascendc_regbase_perf.cpp:272-277,560`),
   and this requirement adds no performance modeling.
7. **Coding red lines**. The materialization of runtime parameters (blockCount/blockLen/stride) goes through the existing overflow-check mechanism
   (`materializeCheckedAdd/Mul` + `cf.assert`).

### Assumptions and Dependencies

**Fact table verified during part-one design** (still valid; no need to verify a second time):

| Premise | Status | Basis |
|---|---|---|
| Transpose has no perm attribute; the axis order is the perm | **Verified** | Neither v1 nor v2 registration has `.Attr` (`ascir_builtin_ops_v1.cpp:682-688`, `ascir_builtin_ops_v2.cpp:1070-1073`); perm is derived by `ReorderInputStrideByOutputAxisOrder` from the axis-ID correspondence of the two ends (`reg_transpose_api_call.cpp:53-68`); the test graph-building API `AscGraphBuilder::Transpose(name, input, axes)` just reorders `y.repeats`/`y.axis` (`easy_asc_graph/asc_graph_builder.cpp:290-310`) |
| The mem implementation dispatches by **byte width**; integers are "declared supported, never verified" | **Verified** | All 20 `if constexpr (sizeof(T)==sizeof(half)/sizeof(float))` sites in `transpose.h`; the branches are all address lists + `TransDataTo5HD<T>` + `DataCopy` with zero numerical semantics; but legacy UT instantiates only half/float and e2e runs only float. dtype stance: MLIR accepts all 6 + adds an int32 case (**revised**: the layout/formula mismatch makes int32 numerics necessarily wrong and legacy is equally wrong; the mem tier has removed i32/ui32, see acceptance criterion 2) |
| reg dtype boundary | **Declaration and numerical verification are separate** | MLIR ODS explicitly rejects i64/bool, guarded by `afir-transpose-dtype-boundaries.mlir`; legacy declaring i64 does not mean MLIR supports it. bf16 is wired into the registration matrix and emission lit, but its numerics remain uncovered; f32/f16 reg full-pipeline numerics have passed |
| The tmp buffer's `life_time_axis_id = -1` is accepted by the bridge | **Verified** | `CollectTmpBufferLifetimes` rejects only `< -1` (`ScheduleToAfir.cpp:832`); Transpose is the only legacy API using -1 (`transpose.md:61`) |
| The schema side of apiTilingData is fully ready | **Verified** | The bridge `GetApiTilingInfo` already has a Transpose branch (`ScheduleToAfir.cpp:745-751`, 18 `paramN`, field name = `<nodeName>_tilingData_<templateId>`) → func-level attribute → `GenTilingData.cpp:124` builds the nested TilingSchema struct; phase A's `AFIRKernelBodySignature.cpp` merges the same attribute into the canonical arguments so conversion can build `emitasc.member` by field name |
| The official-header mechanism (built in part one) | **Verified** | The third list segment of `ApiExtensionHeader` + the `officialHeaders` collection of `AddKernelIncludes.cpp`; keys the inliner cannot find are kept as-is |
| The MLIR counterpart of >4D outer emission already exists | **Verified** | `VectorizedLoops.h:11-24` self-describes as "the MLIR counterpart of legacy `CreateComputeNodeOuterFor`, with the same offset formula as `CalcInnerOffset`"; the broadcast segmented tier already uses it |
| CPU E2E works on both platforms | **Verified** | `AddCpuCase.cmake:57-96`: default 910B1 (mem); `PLATFORM reg_base` switches to 950 |

**Part two's assumptions**:

1. The desc's `vectorized_strides` unit is elements and already carries the aligned span (S0 load's
   `16*Ceil(z2t/16)` was self-consistently verified in memory-allocate). **To confirm**: whether legacy
   `Tiler::Size()` (near `codegen_kernel.cpp:843`) and the desc expressions' alignment semantics correspond one-to-one in every tail-block
   scenario — during implementation, use lit to compare all 5 templates of S0/S1 verbatim against legacy, and
   stop on any divergence.
2. S1's candidates really contain the Pad template (not a guess; two pieces of evidence: the keep-all-candidates mechanism at
   `PlanSelector.cpp:100` confirms it was not filtered out; Pad nodes were seen directly in the scheduling dumps `ascgraph_00015/00016`).
3. RemovePad's lowering already exists (`remove_pad.tensor.extend`); S1's RemovePad reuses it directly.
4. **Hardware availability**: a2/a3 real machines are available (npussh devices + the `AGENTS.md` 3.4 direct-call chain); a5 has no
   real machine — the reg tier does code + CPU simulation only, board testing postponed (acceptance criterion 6).
5. **Whether the reg-tier graph has Pad**: `group_transpose` is generated by the shared scheduler with no platform gating
   (`transpose_schedule_case_generator.cpp:138`), so the 950 side is expected to have Pad too; during implementation run
   `check-e2e-cpu-load_transpose_store_reg_base_2x37x23` and confirm from the dump. The legacy reg side
   has no Pad api call — if the reg graph really has Pad, then `pad.ub_ub_extend` is the reg tier's first
   Pad lowering, accepted on CPU simulation numerics.

# Requirement Analysis and Design

## Overall Introduction

The data flow is unchanged: the capability layer decides support by desc → tier selection → the lowering pattern emits AscendC calls.

```
afir.transpose ──────────┬─ mem tier: fold perm into the 21-entry table → enum + apiTilingData + PipeBarrier
(part one)               └─ reg tier: perm analysis → three arrays + <inner,total>; >4D outer emission scf.for

afir.load/afir.store ────┬─ capability layer+pattern shared: can the desc's segment geometry be materialized (VectorSegmentation classification)?
(part two)               │     ├ 1 segment  → single block(1, len, 0, 0)    [existing form, byte-for-byte unchanged]
                         │     ├ ≤2 segments → block(count, len, srcGap, dstGap)
                         │     └ >2 segments → outer loop consumes segments + inner per-segment copy
                         │               (segment geometry symbolically materialized by materializeScheduledAxisExtents)
afir.pad ────────────────┴─ capability layer: desc satisfies the Pad form → pattern emits the runtime two-way choice
(part two)                   (AscendC::Pad / AscendC::DataCopy, scf.if copied as-is)
```

Part two in one sentence: `DataCopyPadExtend` is itself the hardware's built-in two-level for loop (copy
blockCount segments, blockLen elements each, fixed inter-segment stride). Axis merging reduces the tile's shape into this form;
segment counts that cannot be reduced are consumed by explicit for loops.

---

## Part One: The Transpose Op Itself

> This section is a standing record of design decisions and verified facts, and the implementation basis of the generalization routes (P1-P5). File line numbers are
> snapshots from writing time; search by symbol name instead.

### A1. `afir.transpose` ODS and Verifier

- `Ops/Layout.td` adds `AFIR_TransposeOp`, base class `AFIR_BufferizableUnaryOpBase`, form
  **data movement**: the two ends have different shapes (axis-order permutation) and the same element count.
- Element type set `[I16, UI16, I32, UI32, F16, F32, BF16]` (the union of both registries minus BOOL; ODS
  being wider than the implementation follows the same rule as `RemovePad`).
- Three interfaces: `AFIRDataMoveInterface` (a transpose is "the same batch of elements rearranged"; its semantics are movement),
  `AFIRDestinationStyleInterface`, `AFIRIndexingMapInterface`. **Not attached**:
  `AFIR_TransferIn`/`AFIR_TransferOut` (both ends are on-chip, no GM boundary crossing; not attaching lands it on the compute
  pipe, consistent with legacy's AIV_VEC execution).
- `verifyIndexingMaps` uses `equalElementCount = true` (a transpose preserves the element count, same tier as `afir.load`);
  the verifier adds: input and destination have the same rank, no scalar input (corresponding to legacy
  `IsNodeValid` asserting only no scalar, `v2_ascir_codegen_impl.h:3750-3754`).

### A2. Bridge Integration

- One registry row: `M("Transpose", afir::TransposeOp, BridgeOpForm::Both)`; `isTransferNodeType`
  adopts `"Transpose"` — `indexing_maps` is generated by `makeTransferIndexingMapsAttr` (`:322-358`)
  from the two ends' `axis` arrays; **perm needs no new attribute**, and the axis-order difference between the two ends is the perm.
- The node-level attribute `api_tiling_field`: the field name is generated from the node name (`<nodeName>_tilingData_<templateId>`),
  and a func-level attribute cannot distinguish multiple Transpose nodes of the same template; attaching it to the op is the single source of truth, read directly by the pattern.
  Field-name sanitization must **follow the same function as the ATT host side** (`ascgen_utils::GenValidName`) — graph node
  names may contain `/` (torch_npu's `graph_hint/transpose`); if the two sides' sanitizers differ, the tiling struct
  field names will not match the host `tiling_func.cpp` references, and host compilation fails with `no member named ...`. CPU e2e
  cannot probe this (graph node names have no `/`, and the simulator path does not go through the host tiling_func compilation chain).
- The tmp buffer goes through the existing `makeTmpBufferAllocation`; the -1 lifetime is grouped by `CanonicalGroupKey`.
- `BridgeOperationRegistryTest` roster 47 → 48.

### A3. Official-Header Declaration Mechanism

- `ApiExtensionHeader<headers, preludes>` gains a third list segment `officials` (`Autofuse/Base.td:48`),
  generating `getExtensionOfficialIncludes()`; `AddKernelIncludes.cpp` collects and emits them (after the fixed block,
  before the extension headers, matching legacy include order).
- **Not part of** `ApiExtensionInliner`'s replacement expectations: the inliner replaces only keys present in the registry and keeps unfound ones
  as-is — official headers go exactly through this keep path. The first user: the reg tier's
  `basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h` (MicroAPI `Gather` declarations and friends).
- **The emission order of extension headers is declaration-chain topological order** (`AddKernelIncludes.cpp`): include order cannot be lexicographic only —
  `ConfusionTranspose`'s `["transpose_base_type.h", "transpose.h"]` happens to be reverse-lexicographic
  (`'.'` ASCII 46 < `'_'` 95, but the wrapper's enum must be inlined first). Sort by declaration-chain topology + lexicographic
  tie-breaking: existing include blocks (whose declaration chains happen to be lexicographic) stay byte-for-byte unchanged, reverse-lexicographic pairs are ordered by topology edges,
  and a cycle in two ops' declaration chains raises a diagnostic.

### A4. Two AscendC Wrapper Ops and Handwritten Emitters

Neither carries `AscFunc` (the automatic emitter cannot produce "stack arrays + dual template arguments + enum + struct passing"); the handwritten
printer lands in `lib/Target/AscendC/Autofuse/Transpose.cpp`:

- reg: `AscendC_TransposeExtendRegBaseOp`. Emitted text (aligned with
  `reg_transpose_api_call.cpp` + `GenDimensionParam`):

  ```cpp
  TransposeExtend<2, 4>(dst[off], src[off], tmp_buf, {static_cast<int16_t>(d0), ...},
                        {static_cast<int16_t>(s0), ...}, {static_cast<int16_t>(r0), ...});
  ```

  The three size groups are **brace lists inlined at the call** (legacy's original form); each element casts to `RangeType<T>`
  's index width (`int16_t` when `sizeof(T)≤2`, otherwise `int32_t`). The template arguments **emit only
  the two `<inner, total>`**: `T` is deduced from the `LocalTensor` parameter, and writing the third argument out would actually differ from legacy's
  text.
- mem: `AscendC_ConfusionTransposeOp`. Emitted text (aligned with `transpose_api_call.cpp:146-158`):

  ```cpp
  codegen::ConfusionTranspose<T>(dst[off], src[off], tmp_buf, AutoFuseTransposeType::TRANSPOSE_ND2ND_XXX, tiling.<field>);
  AscendC::PipeBarrier<PIPE_ALL>();
  ```

  The enum name is printed directly from the attribute (legacy's local-variable relay is omitted; semantically equivalent; add it back if review requires verbatim).
- Both enter `Autofuse/Ops.h`'s `PrintableOpTypes`, add rows to
  `pyasc_ascendc_op_inventory.csv`, and `check_ascendc_td_reachable.py` guards the include graph (new ODS file `Autofuse/OpVecTranspose.td`).

### A5. Reg-Tier Implementation `transpose.ub_ub_reg_base`

- Capability order: `hasCanonicalDescriptors` + the two indexing maps → execution-unit feature →
  `checkApiFamily(RegBased)` (undetermined does not lean either way) → `checkTmpBuffer(true)` →
  operand structure (1 input / 1 destination / 1 tmp) → 7 dtypes (BOOL excluded) → `buildTransferPlan` (must be
  `ScheduledContiguous`) → perm analysis. inner caps at 3, `total = min(number of vectorized axes, 4)`,
  and >4D goes through outer emission — capping and outer emission are both shape-absorbing, so this layer has no "axis count unsupported" rejection.
- **perm analysis** (this tier's core; the MLIR counterpart of `ReorderInputStrideByOutputAxisOrder` +
  `GetContinuousInnerAxisNum`): derive "which input axis corresponds to output axis i" from the `axis` orders of `indexing_maps` / the two ends' descs; take the input `vectorized_strides` in output axis order to get
  `src_strides[]`; the output `repeats` give `dst_dims[]`, and the output `vectorized_strides` give
  `dst_strides[]`. **Known deviation**: legacy emits `ActualSize` for the last two axes' strides (Compact mode),
  while MLIR emits the desc's original text — when strides contain no split-axis size symbols the two are verbatim identical; whether they diverge when they do is answered by the CPU E2E
  tail-block cases and the NPU comparison.
- **>4D outer emission**: `VectorizedLoops::materializeVectorizedSegments(op, rewriter, plan,
  transferPlan, tiles, /*apiWindowSize=*/4)` generates one `scf.for` level per segment beyond the innermost 4,
  with tile offset `Σ iv_j × stride_j` (the same formula as legacy `CalcInnerOffset`; different landing point: legacy modifies the
  inner offset, MLIR modifies the tile index, and the generated C++ is semantically equivalent).
- Enters the side table of `registeredFamilies()` (the reg row, modelable subset), and the mem/reg dual-side coverage assertion thereby reaches it.
- lit: `afir-transpose-reg-base.mlir` (f32 3D+4D), `afir-transpose-reg-base-bf16.mlir`
  (**reg accepts bf16**; the GM leg cannot take bf16 — the movement-family ODS element-type table lacks it, and real graphs cast
  it in), `afir-transpose-outer-loop.mlir` (5D outer emission; the same file on 910B is the counterexample of an out-of-table perm). **No 2D case** — reg's `ScheduledContiguous` requires the output-side split axis to be outermost,
  and a 2D transpose necessarily moves it away; that form is rejected at the reg tier's plan judgment and is mem-exclusive.

### A6. Mem-Tier Implementation `transpose.ub_ub_extend`

- capability: `checkApiFamily(MemBased)` → `checkTmpBuffer(true)` → 4 dtypes
  (f32/f16/i16/ui16; i32/ui32 removed, see acceptance criterion 2 and
  the "stance A revision" comment in `Implementations/Transpose.cpp`) → perm folding table lookup.
- **perm folding**: the position sequence of the output `vectorized_axis` within the input is looked up in the 21-entry table
  (`transpose_base_type.h:35-57` `kPermutationTable`: 1 for 2D, 5 for 3D, 15 for 4D,
  reduced to 7 `AutoFuseTransposeType` values). **Out-of-table perms always return `unsupported` and fall back to legacy**
  — legacy fails compilation with `TRANSPOSE_INVALID` here, and MLIR reporting unsupported lets the whole graph fall back,
  strictly no worse than legacy.
- **The apiTilingData access chain**: the pattern reads the op attribute `api_tiling_field` →
  one member access via `createTilingSchemaMember(rewriter, loc, tiling, "<field>")` yields the struct
  value → passed as an operand to the wrapper op. **No per-paramN extraction**: the call consumes the whole struct, and its 18 members are
  filled by ATT on the host side.
- The trailing `AscendC::PipeBarrier<PIPE_ALL>()` is emitted as-is (the emitter carries it). Per the `AGENTS.md` §3.5
  lesson, this barrier **must not be silently deleted** — CPU simulation is completely blind to synchronization semantics; verify with artifact-level A/B on NPU.
- lit: `afir-transpose-mem-extend.mlir` (the 3 representative enums ONLY/021/0321).

### A7. Nddma Descriptor Stance (New-Baseline Recheck, 2026-10-31)

- The old version misjudged `GenNddmaNode` keeping the input `strides` as a missed copy; that conclusion is retracted. A movement node's
  `strides` describes the GM input layout and `vectorized_strides` the on-chip layout; a broadcast input axis's zero stride
  and non-zero on-chip stride can legitimately coexist and must not cross-validate each other.
- The new baseline `4aa77dd6` already contains upstream `a3a534ec`: fixing Store's GM
  offset source in `TransferPlan`, and deleting `resultDescriptorIsSelfConsistent` entirely. On rebase this branch keeps
  the baseline implementation, removes the original zero/non-zero flip criterion change, and does not modify `Nddma.cpp` or the scheduling side.
- `afir-nddma-reg-base.mlir` keeps the scale-difference positive emission assertion and deletes the ZEROFLIP negative case that depended on the removed criterion. `load_broadcast_nddma_store` is enabled by the new baseline and belongs to the baseline broadcast
  feature; it is not a new acceptance item of this transpose feature.

---

## Part Two: Whole-Graph Enablement

### Functional Requirement 1: Segment Geometry and Unified Emission of Strided Load/Store

1. Introduction

   A strided tile's desc is described **per axis** (how many along each axis and the strides on both sides), while the hardware block copy
   `DataCopyPad` recognizes only the "two-level" form: copy blockCount segments, blockLen elements each, one fixed
   inter-segment stride per side. Reducing the per-axis description into this form is **axis merging (segment geometry)**:

   - **Why merging is mandatory**: hardware instructions have only the two levels "segment count × segment length"; a 5-axis tile cannot fit.
   - **Why merging is possible**: axes are only paper partition lines — when two adjacent axes have no hole between them (the outer axis's stride exactly equals the inner total length),
     "finish the inner axis then step the outer axis" and "walk one longer contiguous run" are the same thing; **a hole absolutely must not be merged** (merging
     would skip data).
   - **Broadcast-axis elimination**: an axis whose strides are 0 on both sides produces no copy (`ShouldIgnoreDataCopyZeroAxis`).
   - **More segments than two levels**: the innermost segment is the segment length, the second-to-last can be the segment count, and the remaining segments are consumed by an outer loop,
     re-emitting with a shifted start each iteration (one instruction has only one stride tier and cannot express two different strides).

   Example (S0's load, real numbers): the GM-side row pitch is 23 and the face pitch `851=37×23`; the UB-side row pitch is
   `16C` (C=Ceil(z2t/16), each row padded to 32B alignment). Inner to outer: z2t forms its own segment; z1 wants to merge in
   — GM side `23≠z2t` (equal only for full tail blocks), UB side `16C≠z2t` (the padding gap is always there) → cannot merge,
   start a new segment; z0t wants to merge into the z1 segment — GM side `851==37×23` ✓, UB side `592C==37×16C` ✓ →
   merges in. The result is 2 segments: `[(z0t×37, 23, 16C), (z2t, 1, 1)]`.

2. Input

   The op's descs (GM side: axis/repeats/strides; UB side: vectorized_axis /
   vectorized_strides) + `indexing_maps` + the axis-type table (the axes of `afir.asc_graph`, used to identify
   TileInner, corresponding to legacy `tpipe.tiler.GetAxis(...).type`). The desc is the single source of truth;
   no going back to the scheduler's C++ graph objects — the capability layer and the lowering layer read the same data and cannot conflict.

3. Processing (the current emission chain)

   - The segment geometry is not pre-compressed into a table; at lowering time `materializeScheduledAxisExtents`
     (symbolic stride materialization) materializes it axis by axis from the desc, and `emitScheduledTransfer`
     (`Implementations/DataMovement.cpp` / `TransferPlan.cpp`) emits uniformly on that basis
     `DataCopyPadExtend`: 1 segment is the existing single-block form (block's four parameters `1, len, 0, 0`, byte-for-byte unchanged);
     2 segments emit one block form; >2 segments wrap an outer loop.
   - The capability layer and the pattern share `VectorSegmentation`'s classification — "the capability layer says supported but the pattern cannot do it"
     cannot occur.
   - The parameter formulas are identical to legacy `SetDmaParams` (`api_call_utils.cpp:175-208`); call sites always
     pass element counts, and byte/alignment conversion happens inside the wrapper functions:

   | Parameter | 1 segment | 2 segments (i = second-to-last axis) |
   |------|------|--------------------------|
   | blockCount | `1` | `ActualSize(repeat[i])` (after tail-block correction) |
   | blockLen | `ActualSize(repeat[last])` | `ActualSize(repeat[last])` |
   | srcStride | `0` | load: `ActualSize(gmStride[i] − repeat[last])`; store mirrored (the src side becomes UB) |
   | dstStride | `0` | `Size(ubStride[i]) − ActualSize(repeat[last])` |

   `Size(x)` = the size after 32B alignment (the desc's ubStride expressions already carry aligned values); `ActualSize(x)` =
   the runtime value after tail-block correction. Continuing the example above: `(blockCount=z0t×37, blockLen=z2t,
   srcStride=23−z2t, dstStride=16C−z2t)`; substituting the full tail block z2t=23 (z0t=1) gives
   `(37, 23, 0, 9)` — GM-side rows are adjacent (gap 0), and each UB-side row has 9 padding elements.

     - **The row pitch is interpreted per the actual API mode**: Normal mode pads each row to 32B; reg's compact row layout should follow
       legacy's `PaddingMode::Compact` and must not reuse Normal's strides. The earlier out-of-bounds attribution of `z2t=6` was
       misrecorded as a solver constraint; this round's reproduction confirmed MLIR was missing the Compact wrapper choice. After fixing the emission mode,
       the contiguous suffix's actual strides, and the axis merging, the original unaligned shape passes numerically; ATT/solver are not modified.
       CANN 9.2 CPU's Compact capacity check still computes per Normal; the tests use a private header to fix its
       boundary formula to the real `blockCount * blockLen`; the Normal check and DMA execution are unchanged, and the SDK installation is unchanged.
       The `RegBaseSdkPreparation` UT verifies that the original checks in both directions are retained and that SDK refresh and repeated configuration are stable.

4. Output

   One or more `DataCopyPadExtendOp` (plus `scf.for` when >2 segments); the GM side carries
   `GlobalTensorSubIndexOp(tileOffset)`. If the segment geometry cannot be judged → the capability layer reports unsupported → the whole graph falls back
   to legacy, without emitError.

### Functional Requirement 2: `afir.pad` Dialect Definition and Bridge Integration

1. Introduction

   Let the Pad nodes the scheduler emits enter the IR. Pad is a UB→UB layout-padding op (restoring the 32B-aligned layout back to the
   last axis's true length, or the reverse), the dual of RemovePad.

2. Input

   The Pad nodes in the scheduling `ScheduledResult` (forms seen in dumps: `.y.axis = {z0TB, z0Tb,
   z0t, z2, z1}`, `.vectorized = {z0t:920, z2:40, z1:1}` and the like, `.tmp_buf = {{id=0,
   size=1024, life_cycle=-1}}`).

3. Processing

   - Dialect definition: `AFIR_PadOp : AFIR_BufferizableUnaryElementwiseOp<"pad",
     AFIR_RemovePadElementTypes>` (the dtype set matches RemovePad's `[I16,UI16,I32,UI32,F16,F32]`;
     legacy `PadApiCall` goes through `BlkAlign<T>` with no wider dtype path). The verification rules are isomorphic to RemovePad's
     (two descs, equal element counts, tmp buffer rules).
   - bridge: add one registry row `M("Pad", afir::PadOp, BridgeOpForm::Both)` (the three consistency points of `AfirBuilder.cpp`
     are locked by `AfirBuilderTest`); the node-level tiling fields go through the existing
     `GetApiTilingInfo("Pad")` (`ScheduleToAfir.cpp:757-764` already holds the PadTiling 25-field
     list; this requirement adds none).
   - `isTransferNodeType` does not adopt Pad (UB→UB, same treatment as RemovePad).

4. Output

   `afir.pad` appears in the plan module's IR; `BridgeOperationRegistryTest` roster 48→49,
   and `AfirBuilderTest`'s three consistency counts update in step.

### Functional Requirement 3: The `pad.ub_ub_extend` Lowering Implementation

1. Introduction

   Lower `afir.pad` into calls; the legacy counterpart is `PadApiCall::Generate` (`pad_api_call.cpp:26-88`).

2. Input

   The op's two descs + the tmp buffer operand (the `tmp()` precedent of `Transpose.cpp`) + the tiling member
   `t->{node}_tilingData_{id}` (a PadTiling struct whose 25 fields are declared by Functional Requirement 2's func-level
   `api_tiling_fields`).

3. Processing

   Legacy is a **runtime two-way choice**, ported as `scf.if`:

   - Branch condition: `Size(vec_strides[n-2]) != ActualSize(last_axis_size)` — the second-to-last
     vectorized axis's aligned span ≠ the last axis's actual length (`pad_api_call.cpp:64-69`), that is, "does the layout really have
     padding";
   - With padding: `AscendC::PadParams padParams = {0, (uint16_t)(Size(vec[n-2]) -
     ActualSize(last)), 0};` + `PadTiling apiTilingData = t->{field};` +
     `AscendC::Pad(dst[vecOffset], src[vecOffset], padParams, tmp_buf_{id},
     apiTilingData);`
   - Without padding: `AscendC::DataCopy(dst[vecOffset], src[vecOffset],
     BlkAlign<T>(axis_size_product));` (the product of each vectorized axis's actual size, `pad_api_call.cpp:38-48`);
   - The materialization of both sides' vectorized offsets uses the same facility as Functional Requirement 1's offsets, applied to the vectorized axes;
   - Add the AscendC dialect wrapper op (`OpVecPad.td`, modeled on `OpVecRemovePad.td`'s structure) + printer; register
     `ApiExtensionHeader` (Pad-related official headers inlined per legacy's include list,
     locked by `checkFamilyMatchesHeader`'s key-text consistency validation).

4. Output

   `select-implementation` selects `pad.ub_ub_extend` on both 950/910B (or as limited by the capability layer);
   the C++ artifact contains the `scf.if` two branches; the 950 side is verified only by CPU E2E simulation (no real machine). The capability layer's criteria:
   the desc form is decidable (both vectorized lists present, tmp buffer present) + the dtype is in the set; undecidable →
   unsupported (via the existing `no supported` message).

### Functional Requirement 4: RemovePad's Whole-Window Gather Form

1. Introduction

   The transpose graph (S1's C0/C1) pushes in front of us a form the existing RemovePad lowering has never seen: the TileInner
   axis **splits the vectorized region into 2 segments**, and the outer segment's stride is provably equal to the inner segment pitch × span. For this form,
   `Implementations/RemovePad.cpp` adds the `gatherWholeWindow` emission branch.

2. Criteria and emission

   - Holding condition (symbolically decidable; undecidable → unsupported fallback): outer segment stride == inner segment pitch ×
     outer segment span, that is, the window is laid out at equal intervals in memory.
   - Emission: one gather call covers the whole window, `repeatCount = outer segment actual value × inner segment nominal value`
     (aligned with legacy's `is_last_axis_align` stance).
   - Ranked alongside the existing three forms (direct copy / single-segment block copy / per-row block copy), mutually exclusive judgment.

3. Output

   `afir.remove_pad` no longer falls back for this form; `S1`'s C0/C1 templates are all green. The form's synthetic lit is
   `afir-remove-pad-whole-window.mlir` (only testable when the func carries `afir.asc_graph` to trigger the axis-merging guardrail).

### Functional Requirement 5: The Allocator Rollback Double-Free Fix

1. Introduction

   Actually located during debugging (gdb backtrace + per-phase breakpoints): when any phase of
   `AFIRMemoryAllocate` fails and enters `rollback()` (`AFIRMemoryAllocate.cpp:98-109`), it
   `erase()`s an **already-freed op** once more → `double free or corruption` crashes the process, and the real error message is swallowed (symptom:
   on failure it crashes with no `error:` output at all). Trigger chain: the greedy rewrite's built-in DCE cleared an op with empty use from the record table,
   and the rollback did not know it was already gone.

2. Input

   Reproduction: take the post-loop-generate IR of any multi-subgraph case +
   `af-opt --pass-pipeline="builtin.module(afir-memory-allocate)"`.

3. Processing

   Locate the concrete source of the double free (primary hypothesis: a race between DCE and the record table); fix based on the **minimal** change: either let
   rollback erase only ops that are still alive and in the record table, or remove the record when the op is deleted. Do not refactor
   the allocator's phase structure.

4. Output

   Failure-injection case (lit: construct IR whose one phase always fails): the process does not crash, `error:` prints, exit code 1.

## Non-functional Requirements

### Maintainability

- Adding an op still takes the three changes (ODS, one bridge row, implementation registration); ops emitting extension wrappers
  take a fourth (target-dialect def + emitter), the same count as RemovePad/Nddma.
- Cross-segment movement's segment-geometry materialization, parameter formulas, and emission are centralized in `Implementations/DataMovement.cpp` /
  `TransferPlan.cpp` (classification in `VectorSegmentation`); each comment points to legacy's file:line
  (precedent: `RemovePad.cpp`'s header comment).
- The third list segment of `ApiExtensionHeader` is reused by all later ops depending on official headers.
- No chip names appear in any new code (`afir.target` is the single source of truth).

### Testability

- lit is the primary judgment entry; `BridgeOperationRegistryTest` / `CodegenOrchestrationTest` /
  `ElementTypeMatrixTest` pick up new rows automatically by table; CPU E2E is ready on both platforms.
- UT covers the axis-merging pure-function surface (fed constructed descs).
- CPU E2E is itself the end-to-end verification entry; no new stubs needed.

### Portability

- No new platform branches. Both-tier selection goes entirely through `ApiFamily` + TargetProfile; the axis-count caps and `RangeType`
  width are API capability constants.

### Reliability

- Everything "undecidable" (out-of-table perm, unsupported dtype, missing tmp, missing indexing map, segment-count materialization failure, undecidable axis
  merging) returns `unsupported` → the whole graph falls back to legacy, without emitError (here emitError is a hard
  failure, not a fallback). The only exception: verifier-layer errors (scalar input, rank mismatch) are graph-building hard
  failures without fallback — they are graph-building errors in legacy too.
- Runtime parameter materialization: movement's blockCount/blockLen and the two sides' gaps are runtime arithmetic (the gap is
  `SubI(row pitch, blockLen)`, bound to actual sizes on the GM side and to the nominal layout on the UB side); resource-size classes go through
  `materializeCheckedAdd` + overflow assertions. The segment geometry's defensive criteria (UB-side negative gap, row pitch not divisible
  — load strict, store gap-0 exempt) are rejected by `blockDmaSegmentGeometryIsSound` on the plan side,
  shared by the capability layer and the pattern.
- After the rollback fix, any phase failure is a clean error + failure return, without crashing the process.

### Cross-Feature Impact

Checked item by item against [cross_feature_check.md](../../../../docs/guidelines/cross_feature_check.md):

| Scenario | Applicable | Analysis |
|------|--------|----------|
| SuperKernel Python API | No | `super_kernel/` and the Python package untouched |
| SuperKernel C++/AOT API | No | `libascendsk.so` / AOT / RDV untouched |
| Autofuse graph optimization | Untouched | Zero scheduling-side changes; Nddma's two-side layout stance follows the new baseline, see the A7 recheck |
| Autofuse Codegen/Backend | Yes | The main body of this design; legacy's `TransposeApiCall`/`TransposeRegApiCall`/`LoadApiCall`/`PadApiCall` unchanged, the two routes coexist |
| AscendC API / Runtime interaction | Yes | Only kernel-internal AscendC calls change (ConfusionTranspose/TransposeExtend/DataCopyPadExtend/Pad/DataCopy); no new rt*/aclrt* calls; the mem tier's trailing `PipeBarrier<PIPE_ALL>()` is verbatim identical to legacy — per the `AGENTS.md` §3.5 lesson **must not be silently deleted**, verified by artifact-level A/B on NPU |
| Python/C++ mixed binding | No | No external API emission |
| Build and packaging | No (light) | Two CMake source files; installation paths and artifact names unchanged |
| Testing and coverage | Yes | Several lit files + three UT counts + CPU E2E + NPU E2E + probe; the bug fix carries a reproduction case (Functional Requirement 5); a2/a3 measured on the board, a5 accepted by simulation |
| Performance and logging | Yes | See "Performance"; no new default logging |
| Compatibility | Yes | See "Compatibility Check" |

## Performance

### Compilation Time

Part one: one perm analysis per `afir.transpose` (O(axis count)) + one
`collapseVectorizedAxes` in the reg tier + O(segment count) array materialization; capability and pattern each compute it once (×2), same convention as
RemovePad/Nddma. Part two: axis merging performs one O(axis count ≤5) symbolic comparison per load/store.
The impact on whole-graph compilation time is negligible (<1%).

### Execution Performance

**a2/a3 on-board p50 non-degradation is an acceptance item** (method in the test design's "NPU cases"). Structural-equivalence basis: the same
wrapper call, the same parameter formulas, Pad's same two branches, the outer-emission loop's same offset formula
(`Σ iv × stride`) — with the code identical to legacy, results and speed naturally match. Two risk points, both explicitly covered in the NPU
comparison: (1) whether the reg tier's outer-emission `scf.for` is value-for-value equivalent to legacy `outer_for` in loop bounds/offsets; (2) the mem tier's PipeBarrier trade-off (**not saved** this round, emitted as-is; if saving is evaluated, it must be measured A/B per the §3.5 method). The strided block form inherently uses fewer instructions than "one single copy per segment" (legacy's original choice), and MLIR
adds no extra loop level. The reg tier (a5 has no real machine) does no performance comparison — CPU simulation has no execution-performance meaning,
postponed until an a5 environment is available.

### Memory and Artifact Size

No new resident structures. The tmp buffer goes through the existing `b{id}_size` aggregation (reg `CalcTransposeTmpSizeV2` /
mem `CalcDefaultTmpSize` are both computed on the ATT side; MLIR only references them). The kernel size increment is comparable to legacy's same-graph
artifacts.

## API Design

### New/Modified API Description

No external APIs (Python/C++/CLI all unchanged). Internal additions:

- `afir.transpose` (with the attribute `api_tiling_field?: StrAttr` — written by the bridge, read by conversion),
  `afir.pad`.
- `ascendc.transpose_extend_reg_base` / `ascendc.confusion_transpose`;
  the `OpVecPad.td` wrapper op.
- The third list segment of `ApiExtensionHeader<headers, preludes, officials>` (a TableGen class extension).
- `registerTransposeImplementations(...)`;
  `Implementations/{Transpose,Pad,RemovePad,Nddma}.cpp` (Pad is a new file, RemovePad/Nddma
  are form extensions), `Analysis/TransferPlan.*` / `VectorSegmentation.*` (segment geometry).

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | No | No external APIs |
| API description | Whether supplementary documentation is required | Yes | This design document + the coverage matrix's MLIR status column + the inventory csv + the matrix CSV's Pad row |
| API compatibility | Whether behavior is compatible | Yes | The legacy path is unchanged; existing single-segment load/store emission is verbatim unchanged (locked by regression); MLIR previously fell back directly on graphs containing Transpose and now has one more viable route |
| API compatibility | Whether ABI/API is compatible | No | Pure codegen internals, no exported-symbol changes |
| API constraints | Whether violations are reported clearly | Yes | Everything goes through `CapabilitySupport::unsupported` (distinguished by reason code); out-of-table perm diagnostics carry the perm sequence; undecidable axis merging → the existing `no supported` |
| API testing | Whether standalone API cases are required | Yes | Several lit files + emitter lit |

## Software Design

### Key Data Structures

```cpp
// The form of an afir.transpose after perm analysis.
// Each array records "which item of which axis"; capability judges only the form, the pattern does the materialization.
struct TransposeRegShape {
  unsigned source = 0;        // index into VectorPlan::tensors
  unsigned destination = 0;
  SmallVector<unsigned> srcStrideAxes;  // input-axis indices in output axis order (the perm itself)
  uint8_t innerDim = 0;       // number of inner contiguous axes, ≤3
  uint8_t totalDim = 0;       // number of axes in the call, ≤4 (outer segments go through VectorizedLoops)
  unsigned innerSegment = 0;  // innermost segment index (for ActualSize judgment)
};
struct TransposeMemShape {
  ascendc::TransposeType type;   // one of the 7 values
  StringRef tilingField;         // the op attribute api_tiling_field as-is
};
```

Cross-segment movement has **no** pre-compressed plan structure — the segment geometry is symbolically materialized axis by axis from the desc at lowering time by
`materializeScheduledAxisExtents`, consumed directly by `emitScheduledTransfer`
(see Functional Requirement 1). Lifetime: all the form structures above are function-local, enter no IR, cross no pass, and the capability layer and the
pattern each judge once (idempotent).

### Key Technologies/Algorithms

Part one: perm analysis (A5), 21-entry enum folding (A6), `VectorizedLoops` outer emission (A5), the official-header
third list segment (A3), the apiTilingData member-access chain (A6) — each expanded in its corresponding subsection.

Part two:

1. **Segment-geometry materialization**: see Functional Requirement 1. Field mapping to legacy:

   | legacy | MLIR counterpart |
   |--------|---------------|
   | `ub_tensor.vectorized_axis/strides` | The UB-side desc's `vectorized_axis` / `vectorized_strides` |
   | `gm_tensor.axis_size/axis_strides` (paired by axis id) | The GM-side desc's `repeats` / `strides` |
   | `tpipe.tiler.GetAxis(axis).type == TileInner` | The `axis_type` of `afir.asc_graph`'s axes |
   | `StaticCheckEq` (af::Expression) | SymEngine parsing + structural equality (`SymbolicExpression`) |
   | `Tiler::Size / ActualSize` | desc expressions already carry aligned values / materialized by `materializeTailAwareTileSize` |

2. **Units and 32B alignment**: call-site units are always elements; conversion happens inside the wrapper (GM side ×sizeof(T), UB side
   ÷align_num, all integer arithmetic). **The UB-side segment-start pitch** (the row pitch in the desc, such as S0's
   `16*Ceil(z2t/16)`) must be an integer multiple of align_num — the scheduler's aligned layout already guarantees this; the segment geometry reports unsupported for
   forms that do not satisfy it (defensive; legacy equally relies on the scheduling guarantee). Note that "pitch − segment length" (the actually passed
   dstStride, such as S0's full tail block `32−23=9`) **may** be a non-multiple: `DataCopyPad` auto-pads each segment to the 32B boundary, and after integer-division rounding it exactly equals the real inter-segment gap.
3. **The external-type table of the TilingData header** (`TilingDataHeaderEmitter.cpp`): api tiling structs
   (`ConfusionTransposeTiling` / `PadTiling`) are **referenced but not defined** — member declarations +
   `#include "kernel_tiling/kernel_tiling.h"` headed, otherwise redefinition in the same TU as the official header (legacy's
   generated header `codegen_tiling_data.cpp` uses the same approach).
4. **Pad's two branches**: conditions and arguments in Functional Requirement 3; the `uint16_t` truncation point (padParams' second member) materializes as
   `arith.trunci` + a `cf.assert` range check.

### Flow Design

Part one's main flow (the first half shared by both tiers): `queryLowering` → `hasCanonicalDescriptors` →
`checkApiFamily` → `checkTmpBuffer(true)` → operand partitioning → element types → in-tier judgment →
`supported()`. pattern: the same judgment chain recomputed → `orderTilesForPlan` → both tiles emit `LocalTensorSubIndexOp` with offset 0 → tmp materialization → (reg: outer-segment `scf.for` + three arrays / mem: enum +
struct value) → wrapper op.

Part two's main flow: the capability layer runs Functional Requirements 1/3's judgments → the pattern emits IR → the existing
`GenTilingData`/`GenKernelEntry` unchanged.

Exception flow (shared): any step failing → `notifyMatchFailure`; dialect conversion rolls back this pattern;
after `AFIRSelectImplementation` aggregates, the whole graph falls back to legacy (no fallback within this path's E2E). After Functional Requirement 5's
fix, the allocator failure path = clean error + failure return.

### Changes to Submodules

| Directory | Changes |
|---|---|
| `dialect/AFIR/IR/Ops/Layout.td` | `AFIR_TransposeOp` / `AFIR_PadOp` |
| `bridge/AfirBuilder/AfirBuilder.cpp` | Two registry rows + one word in `isTransferNodeType` + `api_tiling_field` attachment |
| `bridge/ScheduleToAfir/ScheduleToAfir.cpp` | `GetApiTilingInfo` field-name pass-through (sanitization follows `GenValidName`) |
| `api/ascendc/.../Autofuse/OpVecTranspose.td` + `OpVecPad.td` + `Base.td` | Wrapper op defs; the third list segment of `ApiExtensionHeader` |
| `api/ascendc/lib/Target/AscendC/Autofuse/Transpose.cpp` (and the Pad printer) | Handwritten printer |
| `artifact/KernelSource/AddKernelIncludes.cpp` | `officialHeaders` collection and emission; reuses the baseline `ApiExtensionOrder` declaration-chain topological sort |
| `artifact/KernelSource/Emit/TilingDataHeaderEmitter.cpp` | External-type table (api tiling structs referenced but not defined) |
| `conversion/AFIRToAscendC/Implementations/Transpose.{h,cpp}` | The two-tier implementations + registration |
| `conversion/AFIRToAscendC/Implementations/Pad.{h,cpp}` | `pad.ub_ub_extend` |
| `conversion/AFIRToAscendC/Implementations/RemovePad.cpp` | Whole-window gather form (Functional Requirement 4) |
| `conversion/AFIRToAscendC/Implementations/Nddma.cpp` | Follows the new baseline, no changes from this feature; the self-consistency criteria were deleted upstream |
| `conversion/AFIRToAscendC/MemoryAllocate/AFIRMemoryAllocate.cpp` | rollback double-free fix (Functional Requirement 5) |
| `dialect/AFIR/Analysis/{TransferPlan,VectorSegmentation}.*` | Segment-geometry materialization/classification (shared by the capability layer and the pattern) |
| `bridge/AttSchemaAdapter/` | `ExtractReferencedFieldNames` recognizes only member accesses immediately after get_/set_ — bare lambdas (such as `set_semantic_fallback()`) are no longer misjudged as field accessors |
| `test/e2e/cpu/cases/load_transpose_store{,_2d}/` + `AddCpuCase.cmake` (the HOST_TILING_API keyword) | e2e cases and framework integration |
| `test/e2e/npu/load_transpose_add_store.py` | a2/a3 on-board: legacy/MLIR dual-path codegen + direct call + numerical comparison + p50 timing |
| `docs/guides/ascir_op_lowering_matrix.csv` | Pad row + load/store strided-form annotation |
| 7 lit files + UT counts + probe case + inventory csv | Accompanying tests |

### Error Handling

System errors: materialization failure (an expression cannot be evaluated) → `notifyMatchFailure` → the `no supported` classification,
no new error codes. API errors: capability shortfalls uniformly go through the existing `no supported Ascend implementation` message
and fallback classification (the `CapabilityShortfall` marking mechanism); out-of-table perm diagnostics carry the perm sequence. Verifier-layer
errors (scalar input, rank mismatch) are graph-building hard failures without fallback. After Functional Requirement 5's fix, an allocator phase failure prints
that phase's MLIR `error:` (`emitError` already existed; it was just swallowed by the crash).

# Security Check

Read and checked against [Coding Redlines](../../../../docs/guidelines/codeing_redline_en.md):

- **Hardcoded sensitive info/public addresses**: none. New literals: the axis-count caps 3/4 (the API template-specialization surface), the 21-entry
  perm table (moved verbatim from legacy `kPermutationTable`; algorithm data, not sensitive values), official header names.
- **External input as index/length/offset**: perm analysis's indices all come from the desc `axis` arrays, with
  length and bounds checked before use; blockCount/blockLen/strides all come from the graph descs' symbolic expressions, materialized with
  `cf.assert` overflow/range checks (Functional Requirements 1/3); the window segment count corresponds one-to-one with Variadic
  (AttrSizedOperandSegments pins the count consistency); no user raw-pointer input.
- **Integer overflow/flip/division by 0**: the `materializeCheckedAdd/Mul` precedent is reused; `RangeType` width discrimination only
  compares `sizeof(T)` and emits no division; `padParams`'s truncation point is explicit `trunci`+a range assertion; the symbolic layer's
  rational-coefficient division is **allowed only as Mul wrapped by Ceiling/Floor** (exactly lowered to `CeilDivU(p*x/q ...)`,
  e.g. `Ceiling(Rational(1,16)*x)` → `ceildivu(x, 16)`); Rational in a bare Mul is still rejected
  (index-profile exactness semantics); tmp sizes do not enter AFIR (referencing `b{id}_size`).
- **Resource release covering exception branches**: Functional Requirement 5 is this item (the rollback double free); the tmp buffer lifetime goes through
  TPipe's existing mechanism; the pattern manages no memory itself and holds no resources (pattern failures are rolled back by conversion).
- **Size checked before allocation/validated after**: no new raw allocations.
- **Undefined behavior**: Functional Requirement 5's fix eliminates the dereference of a freed `Operation*` (UB).
- **ABI/API compatibility**: no exported-symbol changes.
- **No unjustified scope expansion**: the single-segment path is verbatim unchanged; scheduling/ATT/Python untouched.
- **Graph-rewrite determinism**: AscGraph is not modified; scheduling and ATT (`v35/`, `att/`) untouched; segment-geometry materialization
  has no iteration-order dependence; `AddKernelIncludes`' official-header set has a deterministic order (declaration-chain topology + lexicographic tie-break).
- **Hot-path logging**: no GELOG added.
- **runtime/aclrt/AscendC lifecycle**: only kernel-internal AscendC calls change, same form as legacy;
  the tmp buffer is a full-lifetime TBuf with `life_time_axis_id=-1`, already grouped by -1
  via `CanonicalGroupKey`, no new cross-op dependency.
- **Build increment/offline**: only new source files and .td files, in existing directories.

# Compatibility Check

- Script parameters, configuration, installation directories, dynamic library names, the Python package, and historical artifacts are unaffected. The legacy codegen path
  is not changed by a single word (`TransposeApiCall` / `TransposeRegApiCall` / `LoadApiCall` / `PadApiCall`
  as-is); the two routes coexist.
- Scheduling and ATT (`v35/`, `att/`) untouched: legacy scheduling/tiling behavior is verbatim identical to pre-merge,
  verified by full regression.
- Existing E2E (the nddma/broadcast/elementwise families): single-segment load/store emission is verbatim unchanged, locked by full
  regression.
- Existing lit: the `afir-load-*`/`afir-store-*` series' rejection messages are the generic `no supported`; after opening cross-segment forms
  there is no assertion drift (full regression green).
- `ascir_op_lowering_matrix.csv`: adds the Pad row; load/store rows gain the strided-form annotation (existing cells unchanged).
- The official-header mechanism has zero impact on ops without declarations (when `officialHeaders` is empty the include block is byte-for-byte unchanged).

# Test Design

## Test Boundary

**Entry**: lit (`af-opt --target=... --afir-...pipeline`), the UT binary (gtest), CPU E2E
generator (`Optimizer::Optimize → GenerateForInductor`, asserting the kernel name contains
`<case>_subgraph0_plan0` to guard against legacy's silent fallback), a2/a3 real machines (the `AGENTS.md` 3.4 direct-call chain /
`test/e2e/npu/` scripts). **Exit**: IR/generated C++ text assertions, CPU numerical comparison, NPU numerical comparison and
p50 timing. **Stubbing**: CPU E2E uses tikicpulib (per-platform libraries, managed by `AddCpuCase.cmake`); the real machine
walks the real tiling library, and the legacy control uses bare `AutofuserOptions()` (see the 3.4 pitfall list). **Fallback semantics
note**: the CPU E2E harness's tiling library is an always-false stub (`support/TilingStub.cpp`) —
no usable legacy fallback exists in that environment, and any graph MLIR cannot take is red in the harness (the real product path's
fallback is verified by the NPU comparison and the capability probe). **Verification data**: the dump
forms of all 5 scheduling templates of S0/S1 (`AUTOFUSE_DFX_FLAGS='codegen_compile_debug=true;debug_dir=...'` dumps) as the factual source for constructed
cases.

**E2E shape discipline** (mandatory per the `AGENTS.md` §3.1/§3.3 lessons, followed by both parts):

- **Large shapes are mandatory** (element counts ≳ several hundred thousand, to probe in-block offsets with `a0Tb_size > 1` and multi-pass repeat-type
  bugs — small-shape cases are completely blind to such bugs).
- Cover aligned/unaligned last axes, 2D/3D/4D/5D, and multiple perms.
- **Shape selection must avoid the scheduling elimination route**: for non-last-axis transposes with a last axis >512B, scheduling folds the Transpose into
  Load/NDDMA (the `transpose_schedule_case_generator.cpp:26` threshold) and the graph no longer has a Transpose
  node — the main cases use last-axis transposes (score=1 keeps them); the elimination route does not depend on e2e numerical coverage: the criterion is
  anchored by `afir-nddma-reg-base.mlir` (with this design), and the emission by the existing `ascendc-data-copy-nddma-reg-base.mlir`
  anchor; the reg tier now also has an independent numerical E2E (see acceptance criterion 9), and the candidate enumeration in text does not mean every candidate executes.

## Test Case Design

Part-one cases (regression baseline):

| Test category | Key test item | Test method | Case type |
|----------|------------|----------|----------|
| Function | reg tier 2D/3D/4D select `transpose.ub_ub_reg_base` with correct array contents/template arguments | `afir-transpose-reg-base.mlir` (IR+CPP+SELECT) | lit |
| Function | >4D outer emission: outer `scf.for` + innermost 4D call + `Σ iv×stride` offsets | `afir-transpose-outer-loop.mlir` | lit |
| Function | mem tier's 3 representative enums select `transpose.ub_ub_extend` with `tiling.<field>` argument + PipeBarrier | `afir-transpose-mem-extend.mlir` | lit |
| Function | Emitter text and include lines (extension header+official header) | `test/lit/target/ascendc-transpose-*.mlir` | lit |
| Function | bf16 (reg accepts) and 5D outer emission | `afir-transpose-reg-base-bf16.mlir` and friends | lit |
| Exception | Out-of-table perm (5D form) / unsupported dtype / missing tmp / missing indexing map | `afir-transpose-outer-loop.mlir` `not` run on 910B; `afir-transpose-unsupported.mlir` (`NOSUPPORT-COUNT-3`) | lit |
| Exception | Scalar input / rank mismatch (verifier layer) | `afir-transpose-invalid.mlir` (`INVALID-COUNT-2`) | lit |
| Compatibility | bridge whitelist ↔ conversion coverage set equality; header roster; dtype set snapshot | `BridgeOperationRegistryTest` / `CodegenOrchestrationTest` / `ElementTypeMatrixTest` | UT |

Part-two cases:

| Test category | Key test item | Test method | Case type |
|----------|------------|----------|----------|
| Function | Segment-geometry end-to-end numerics (1/2-segment load, 2/3-segment store, the whole-window gather RemovePad chain) | CPU E2E: `load_transpose_store_2x37x23` / `4x16x32` (mem), `load_transpose_store_2d_64x64`; all three cells also have `reg_base` numerical versions | E2E |
| Function | >2-segment outer loop | Same as above (2x37x23's store = 3 segments) | E2E |
| Function | Pad's two branches (with/without padding) | `afir-pad-ub-ub.mlir` (SELECT/IR/CPP/950, four sides) | lit |
| Function | RemovePad forms (direct copy/single-segment block copy/per-row/whole-window gather) | `afir-remove-pad{,-symbolic-pitch,-unsupported,-whole-window}.mlir` (the whole-window tier needs the func to carry asc_graph to trigger the axis-merging guardrail) | lit |
| Function | NPU numerical equivalence: MLIR vs legacy same-graph element-wise comparison (pure movement; bit-level identity expected; any difference is a defect) | a2/a3 on-board: `load_transpose_add_store.py` dual paths with the same input, aclrt-copied back for element-wise comparison | NPU |
| Performance | NPU p50 non-degradation: same graph legacy vs MLIR | Same as above: launcher-synchronized timing per run (≥500 iters/round × multiple rounds), alternating within a round; p50(MLIR) ≤ p50(legacy)×1.05 | NPU |
| Exception | Undecidable segment geometry (UB-side negative gap/non-divisible) → clean fallback | The `no supported` message + the capability probe's DRIFT bucket = 0; `afir-transfer-segment-geometry-unsupported.mlir` three shards (load negative span / load non-divisible / store non-divisible) | lit/probe |
| Exception | Allocator failure injection | lit: IR whose one phase always fails; process does not crash + `error:` printed | lit |
| Compatibility | Existing single-segment path unchanged | Full lit + full e2e regression | lit/E2E |
| Cross-feature | Registry/header roster/dtype set snapshots | `BridgeOperationRegistryTest` / `CodegenOrchestrationTest` / `ElementTypeMatrixTest` / `AfirBuilderTest` | UT |

**Coverage debts paid off**: the synthetic parameter-assertion lit for cross-segment load/store (`afir-load-store-strided-block.mlir`,
from real dump corpora), the synthetic lit for RemovePad's whole-window gather (`afir-remove-pad-whole-window.mlir`),
and the synthetic lit for Nddma's scale difference (`afir-nddma-reg-base.mlir`'s `@scaled_stride_tile` positive case;
the old ZEROFLIP negative case was deleted together with the upstream self-consistency criterion). The negative lit of the segment-geometry defensive criteria
(`afir-transfer-segment-geometry-unsupported.mlir`) and the criterion implementation
(`blockDmaSegmentGeometryIsSound`) landed together — at registration time the criterion was mistakenly believed to exist, and in fact
"negative span rejected at the axis-merging layer" had never been implemented. The criterion uses the UB-side block-advance model
`AlignUp_g(row length) + g·trunc((row pitch − row length)/g)` (g = 32B/element, probe-verified) as its basis: advance exactly equal to the
nominal row pitch ⟺ row pitch ≡ 0 (mod g); it judges only the UB side (a GM-side negative gap is a legal uploading form of transpose read/write) and
splits by direction — load strictly judges row-pitch divisibility (the layout is produced by this DMA), while store exempts the gap-0 form (the physical
row pitch is decided by the producer; the scheduler emits this form for unselected candidates, which must compile as dead code).

## Test Commands

```bash
# MLIR full UT/ST/lit (container or local, see autofuse/mlir/README.md)
bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 8

# lit (point at the build directory's site config, not the source directory)
llvm-lit -j 8 <build>/autofuse/mlir/test/lit

# e2e CPU full (including the 4 transpose cases); run only the transpose cases
ctest --test-dir autofuse/mlir/test/e2e -j 8
ctest --test-dir autofuse/mlir/test/e2e -R load_transpose_store -j 8

# UT / ST
ctest --test-dir autofuse/mlir/test/ut -j 8
ctest --test-dir autofuse/mlir/test/st -j 8

# legacy (v35 scheduling) regression — this design touches no scheduling/ATT; kept as a fallback confirmation
sh build.sh -u --module=autofuse_framework -j 8

# a2/a3 on-board (after npussh connection; RUN_DIR per environment guideline 2.4.1, temporary artifacts stay out of the source directory)
python3 autofuse/mlir/test/e2e/npu/load_transpose_add_store.py   # numerical equivalence + p50
```

On-board execution conventions (`AGENTS.md` 3.4/3.5): the MLIR path explicitly passes `soc_version` (910B2/910B3) and
CPU e2e's empty tiling stub; the legacy control uses bare `AutofuserOptions()`; `ResLimit{aiv, ub_size}` takes per-board values; timing uses the launcher
synchronized per run with multi-round alternation, numerics before performance; the real machine is verified in stages in the order eager → legacy
→ MLIR (2.4.8).

# Acceptance Criteria

Part one:

1. Both tiers' lit covers all function/exception items of the part-one case table; UT counts and rosters update in step (47→48).
2. The dtype stance is honored: MLIR capability matches the registered modelable projection. mem supports f16/f32/i16/ui16;
   reg additionally supports i32/ui32/bf16. i64/bool are explicitly rejected by ODS.
   **The mem tier deliberately removes i32/ui32** — the root cause is the mismatch between legacy's layout (`SetAlignWidth` gives only DT_FLOAT
   transposes 64B, folding 4-byte integers into 8 elements) and the ConfusionTranspose formula (hard-coding the last axis at 16
   elements); legacy produces the same wrong result (verified by measurement). The reg tier is unaffected (regbase passes strides explicitly).
   Landing points: the "stance A revision" comment in `Implementations/Transpose.cpp`, `ElementTypeMatrixTest`
   's `kKnownNarrower` (`transpose.ub_ub_extend`), and `afir-transpose-unsupported.mlir`
   's `@i32_tile` shard. Restoration conditions: after legacy's layout/formula stances are aligned,
   `kTransposeMemElementTypes` adds back kI32, the kKnownNarrower row is deleted, and the e2e case is restored.
3. nddma: follows the new baseline implementation with no `Nddma.cpp` changes from this feature; lit `afir-nddma-reg-base.mlir`
   keeps the scale-difference positive coverage. The baseline-enabled `load_broadcast_nddma_store` belongs to the broadcast feature
   cases and is not new acceptance for this feature.

Part two:

4. transpose CPU E2E: 3D aligned/unaligned, 2D f16, Sub→Transpose→Abs with two shapes,
   Transpose→Add with two shapes — 7 mem and 7 reg numerical cells in total; all must be actually registered and pass element-wise.
5. Full lit / UT / ST regression passes (including the new roster count 48→49).
6. Existing E2E full regression green (zero change on the single-segment path).
7. The allocator failure-injection case: no crash, error printed, exit code 1.
8. **a2/a3 on-board (mem tier; the figures below are the historical baseline; the current patch still awaits re-verification)**: same-graph MLIR vs legacy numerics element-wise identical (bit-level, pure movement);
   p50 not degraded (alternating measurement within a round; degradation beyond 5% fails); the PipeBarrier A/B conclusion archived.
   - Scope: a2 exempted (same code as a3; only 910B3 measured).
   - **Numerics**: legacy / MLIR two routes × 2 shapes (2x37x23, 4x16x32) 4/4 bit-level identical; takeover
     evidence independently verified (kernel name / dlsym `AutofuseLaunch` execution chain), not a fallback fake-green.
   - **p50** (launcher-synchronized per run, 3 rounds × 500 iters, best-of-3):
     (2,37,23) MLIR/legacy = **0.986**, (4,16,32) = **1.000** — both ≤1.05, passing.
   - **PipeBarrier conclusion**: emitted as-is (verbatim identical to legacy); measured with the barrier, it causes no performance disadvantage,
     and evaluating the benefit of a "save the barrier" variant is outside this design (if done, it must be measured A/B per the `AGENTS.md` §3.5 method).
9. **a5/reg acceptance layering**: the CPU's 7 numerical cells have passed; a5 real-machine verification still awaits the device, and the two are not conflated.
   The original reason "legacy has no same-shape cases so reg is commented" is retracted: generalization over legal input graphs cannot be excluded merely because old cases are missing.
   dtype acceptance remains independent: this round's numerics cover f32/f16, and this does not expand into claiming bool/i64/bf16 numerics have all passed.
10. The matrix CSV, `pyasc_ascendc_op_inventory.csv`, and this document stay in sync.

**Full regression snapshot at the old baseline's landing** (does not represent the verification result after rebasing to `4aa77dd6`; the new baseline's rebuild and regression are in progress): e2e CPU 125/125 (the reg numerics were not yet registered then; current status in acceptance criterion 9),
lit 269/269, UT 13/13, ST 1/1, capability probe
passed (DRIFT bucket = 0), NPU e2e 4/4 bit-level + p50 0.986/1.000.

# Things Not Done (and Why)

1. **No structural rewrite of cross-segment movement**: no layout merging, no loop-invariant hoisting — no optimization legacy lacks is added,
   comparison equivalence comes first.
2. **`Ub2ub`**: an internal node of the sched stage, not exposed to Python graph building (the `ascir_builtin_ops_v1.cpp:642`
   comment); stays unwired.
3. **Judging the scheduling-side "elimination route" (group_transpose)**: whatever the scheduler generates is what we lower; this
   design does not evaluate that route's benefit. Opening condition: when ATT migrates in the future, the "keep vs eliminate" scoring function
   (the `v35`-side `GenerateScoreFuncForUbReorder`, currently emptied) migrates with it.
4. **Allocator refactoring beyond the rollback**: fix only the one actual defect, the double free.
5. **Pad's dtype table expansion**: matched with RemovePad; dtypes legacy lacks are not wired.
6. **a5/950 on-board comparison**: no real machine; board verification postponed (see acceptance criterion 9); reg CPU numerics must be verified,
   and the wrapper choice has been verified by same-graph, same-shape mem/reg simulation.
7. **Other graphs of the transpose fusion family** (elementwise chain fusion, multiple transposes, broadcast interaction,
   Reduce-conflict forms): this design covers only the `load_transpose_store` touchstone; extension steps are in
   the "Generalization Route" section.
8. **`DT_BOOL` not wired; i64 also sits at the unwired boundary**: the reg-side registry has BOOL, but legacy e2e
   's `transpose_bool_test` is `GTEST_SKIP` on CPU simulation (DT_BOOL instructions do not support CPU simulation);
   on the MLIR side **the I1 element-type path does not exist** (no I1 in AFIR ODS, no Bool in ascendc `Types.td`,
   no precedent for `memref<i1>` anywhere in the lowering chain). Adding it = building an I1 channel across three layers, disproportionate for a dtype that even CPU simulation cannot
   verify. Opening condition: when the layout family really develops a bool tensor end-to-end need, build the I1 channel first as a
   separate small requirement.
9. **No "split into two calls" equivalent rewrite for out-of-table mem-tier perms**: technically an out-of-table perm can be decomposed into
   a cascade of two in-table transposes, but legacy fails outright here, and MLIR reporting unsupported with fallback is already strictly no worse than
   legacy; the cascade rewrite changes the kernel structure, making the performance non-degradation acceptance impossible to explain. Opening condition: first produce a case where
   "the cascade is faster than legacy's whole-graph fallback".
10. **The `GenNddmaNode` attribute-completeness defect gets its own fix, and the fix does not change `AddTransposeNodeAfter`'s
    insertion behavior**: inserting the Transpose node is scheduling's established behavior (compensation for NDDMA broadcast layouts), and the MLIR side
    just catches it, without changing the insertion condition or position.

# Generalization Route (transpose fusion family extensions, follow-up work)

`TransposeFusionCaseGenerator` is a **generic graph pattern** (the `transpose_schedule_case_generator.cpp:104-114`
comment, i.e. the P0 fact): a transpose can fuse with any upstream elementwise chain into the same kernel (the elimination route applies
`ApplyTensorAxisReorder` over the whole predecessor path, folding the transpose into the load's fetch pattern); a single transpose
generates keep/eliminate dual templates and picks by score (scenario 1/3 = last-axis transpose or last axis ≤512B → keep + UB reorder;
scenario 2 = non-last-axis transpose with last axis ≥512B → eliminate, no UB reorder); multiple transposes generate no keep template and
push all onto the load; with a Reduce present, all transposes are eliminated directly in the original graph. After this design completes, the **node-level capability
closes the loop** (the transpose body + strided load/store + RemovePad/Pad + elementwise chains all have MLIR lowerings);
follow-up extensions are expected to be mostly "capability ready, forms awaiting verification", following the steps below.

## Extension Steps (by increasing risk)

1. **P0 prerequisite**: this design fully done (including a2/a3 board testing). **Achieved** (full e2e CPU + NPU board
   bit-level + p50 no worse than legacy).
2. **P1 elimination route · no-padding form** (scenario 2): a fully aligned 3D case (such as f16 `(32,64,128)` non-last-axis
   transpose) — a purer strided folding than group_transpose (no Pad), verifying the generality of segment-geometry materialization by
   regression.
3. **P2 elementwise chain fusion**: `load_cast_transpose_store` (unary first) →
   `load_transpose_add_store` (the desc form of dual-input tiles) → confirm the desc form of elementwise
   **after axis-order permutation** in the elimination route.
4. **P3 multiple transposes**: cascade two transposes and verify the "all pushed onto the load" folding form.
5. **P4 interaction forms**: broadcast + transpose (the field form of the broadcast-axis elimination judgment
   `ShouldIgnoreDataCopyZeroAxis`); Reduce conflict (the whole-graph form of eliminating all transposes in the original graph).
6. **P5 on-board**: pick a representative graph per class from P1-P4 and run on a2/a3 with the same standard (bit-level equivalence + p50).

## Per-Graph Fixed Loop (Methodology)

Add a CPU E2E case → generator + `AUTOFUSE_DFX_FLAGS` dump the schedule → compare artifacts against legacy's same-graph output
(parameter-by-parameter verbatim comparison) → fill any gap through the same process as this design (dump locating → legacy alignment → requirement entry +
lit/UT) → numerics green → add the new form to the lit synthetic case matrix. **Facts first; do not implement against expectations.**

## Generalization Engineering Requirements (the acceptance stance of "generalizing well")

- The cross-segment movement capability must work for **any** desc form; special-casing known dump forms is forbidden: lit covers the synthetic
  form matrix — 1/2/3/4-segment axis merging, zero spans, broadcast-axis elimination, last-axis virtual-segment padding, UB-side negative-gap rejection
  (row pitch < row length), UB-side non-divisible row-pitch rejection (load strict, store gap-0 exempt; a GM-side negative gap
  is a legal uploading form of transpose read/write and is not judged).
- The capability layer and the pattern share the same set of judgment functions (carried by `VectorSegmentation`'s classification; the lesson "the capability layer says
  supported + the pattern fails = the whole graph fails outright" applies to later graphs).
- Every new form stepped on by a new E2E graph must enter the lit/UT synthetic matrix; "this E2E is green" does not mean "the form is
  covered" — cases must express general rules, not replicate a single dump.

**Coverage debts paid off**: the synthetic parameter-assertion lit for cross-segment load/store (`afir-load-store-strided-block.mlir`),
the synthetic lit for RemovePad's whole-window gather form (`afir-remove-pad-whole-window.mlir`, with the func carrying
`afir.asc_graph` to trigger the axis-merging guardrail), and the Nddma scale-difference positive synthetic lit
(`afir-nddma-reg-base.mlir`; the old zero-flip negative case was deleted with the upstream self-consistency criterion).
The segment-geometry defensive criteria and their negative lit (`afir-transfer-segment-geometry-unsupported.mlir`, three shards)
landed in the same batch — the criteria had never been implemented before; the basis of the advance model and direction split is in the test section's coverage-debt paragraph.

The cause analysis, fix plan, and verification plan of follow-up generalization gaps are centralized in [the generalization gap fix design](2026-11-02-afir-transpose-generalization-fix-design_en.md). That plan awaits implementation and does not change this document's accepted Inductor migration conclusion.
