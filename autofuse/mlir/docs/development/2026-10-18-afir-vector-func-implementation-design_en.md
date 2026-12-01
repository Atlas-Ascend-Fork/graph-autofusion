# Introduction

English | [简体中文](./2026-10-18-afir-vector-func-implementation-design.md)

## Purpose

Wire the secondary fusion that A5 (reg-base) scheduling performs during buffer allocation — `VectorFunc` — into the
MLIR codegen route, so that graphs containing `VectorFunc` nodes no longer fall back to legacy as a whole.

This document is the **implementation design of Functional Requirement 4** of the 2026-10-16 "elementwise / broadcast closeout design". That section did only the
evaluation and measurement and stated that "implementation gets its own document"; the measurement closed on 2026-10-17 with these conclusions:

- Among the reg-side 200 legacy cases, **110 cases (55%) have `VectorFunc` in their scheduling artifacts**
  (`docs/development/2026-10-17-vf-node-census-reg.txt`);
- Of those, **17 cases are "only VF missing"**, while the other 93 contain VF but were blocked earlier by other gaps;
- So VF is a **necessary condition** for that 55%: without wiring it, adding ops and dtypes would not win back a single case.

*Re-measured (2026-10-26, see `docs/development/2026-10-26-vf-node-census-reg.txt`)*: **the 110 figure is unchanged, but the second and third conclusions above both need correcting.**

- **110 / 90 match one by one**, so the regression stance "110 must not change because of this design" holds (this round changed the input graphs of 12 bf16
  cases, so this pass was not a copy — it was genuinely re-measured).
- **"Only VF missing" went 17 → 8 cases.** M1 / M2 landing together with this round's op / dtype additions pushed the other 9 cases elsewhere:
  4 became `takeover` directly (`add_abs` / `cast_abs` / `cast_abs_float16_float` / `div_abs`),
  and 6 remain `fallback` but with the primary cause switched to `afir.load`, int8 / bool dtypes, and `afir.mul` having no reg form.
- **The third conclusion, "VF is a necessary condition for that 55%", is disproven by measurement.** Of the 48 cases won back by this round's op / dtype additions,
  **24 contain VF**. The cause is the stance: with MLIR off, the census measures "does legacy scheduling fuse VF", while with MLIR on,
  plan selection may pick another plan without VF. **"Legacy's side contains VF" ≠ "the MLIR route must wire VF"** — that sentence was this design's scheduling
  basis, and it does not hold.
- The remaining 8 cases have only two causes: **6 stuck on VF's dtype whitelist** (4 bf16, 2 uint8) and
  **2 stuck on unmodeled `Scalar` nodes inside the VF subgraph**.

*Attribution of those 6 whitelist cases (re-measured after the 2026-10-26 relaxation)*: the whitelist's comment attributes them all to "whether movement can switch
dtype", and that basis was measured before `6a525700`. After relaxing bf16 / uint8 and re-measuring, it **partially holds**:

| Case | After relaxation | True primary cause |
|---|---|---|
| `abs_bf16` / `add_exp_bf16` / `truediv_bf16` / `relu_uint8` | **Hard failure** | `'afir.store' op transfer source and destination must have the same element type` |
| `abs_fma_bf16` | Fallback | The `Fma` node type is not wired in the bridge (Functional Requirement 5) |
| `abs_uint8` | Fallback | The VF boundary is still missing the **int16** slot |

So of the 6 cases **only 4 really are "movement switching dtype"**; the whitelist shields them from hard failures and is still necessary today; the other
2 cases' blocker is not dtype, and using the whitelist as their cause would schedule the work at the wrong layer.

**The probe side's profile is different; do not read them together**: after the same relaxation, the probe's reg side gained +17 `ok` and +5 hard failures; those 5 cases'
diagnostic is `DescriptorCountMismatch: 'afir.destination_descs' expected 2 element but found 1`,
all **dual-output VFs** fused out of T5c (diamond with two consumers), with the bridge attaching only one destination desc. That is
a defect of the VF route itself, outside the original M1–M4 phasing.

### Landing those 8 cases (2026-10-26)

Pushing all 8 cases through in one go yielded **4 takeover / 4 clean fallback / 0 hard failures**:

| Case | Result | What landed / what is still missing |
|---|---|---|
| `abs_bf16` | **takeover** | The case template's `Output` dtype filled in + the whitelist opened for bf16 |
| `abs_uint8` | **takeover** | Same (both the uint8 and int16 slots needed) |
| `relu_uint8` | **takeover** | Same |
| `truediv_bf16` | **takeover** | The VF op table gains an `afir.truediv` row (the reg side uses the same call as `div`) |
| `add_exp_bf16` | Fallback | `afir.add` has no implementation on bf16 — the Any/Shared families take the intersection of two columns; that implementation must first be split into mem / reg copies |
| `abs_fma_bf16` | Fallback | The `Fma` node type is not wired in the bridge (the op-completion recipe of Functional Requirement 5; reg-only, 3 inputs 1 output, no tmp buffer) |
| `abs_brc_add` | Fallback | The `Scalar` inside the VF subgraph (M4 of this design) |
| `load_compare_scalar_where_store` | Fallback | Same |

Four changes, recorded separately by "who is the primary cause":

1. **The case template gains 5 lines filling in `Output`'s dtype** (`tests/framework/share_graph/src/share_graph.cc`).
   `6a525700` filled the same line for 12 others and noted at the time that "the `add_exp_bf16` kind is also missing, but they are blocked first by
   the VectorFunc gate" — after opening that gate this time, they did hit the same
   `'afir.store' op transfer source and destination must have the same element type`.
   **This is not relaxing the verifier**: those graphs really are self-contradictory (`Output` defaults to f32 while Store is bf16),
   the fix is booked on the case-template side, the same approach as `6a525700`.
2. **The VF boundary dtype whitelist opens up bf16 / uint8 / int16.** Previously it accepted only f32 / f16.
3. **Multi-output VFs get one descriptor per output** (`AfirBuilder.cpp`). Previously only the first was attached, and dual-output
   VFs hit `DescriptorCountMismatch` — a verifier hard failure. After the fix it becomes an honest capability-layer rejection
   (`afir.vector_func with 2 destinations has no register-form lowering yet`), and 5 probe cases
   turn from hard failure into clean fallback. **The lowering of multi-output VFs itself is still unimplemented**; that is a separate item.
4. **The op table gains an `afir.truediv` row**, with one lit case (`afir-vector-func-reg-base-truediv.mlir`).

Measured, with both gauges run:

- **Probe**: reg-side `ok` 210 → **227 (+17)**, hard failures **75 → 75 unchanged**; per-case migration goes only in the
  `unsupported → ok` direction with 0 cases worse; none of the three mem-side numbers moved (V1 produces no VF).
- **Takeover table** (all 200 reg cases, see `2026-10-26-legacy-takeover-table-reg-vf8.txt`):
  `takeover` 63 → **67 (+4)**, `fallback` 69 → 65, **`hard-failure` 66 → 66 unchanged**
  — the "not even one case may worsen" criterion of Functional Requirement 6 passed. Row-by-row comparison: only the 4 cases in the table above
  moved `fallback → takeover`; the other **196 cases' status / gate / primary-cause columns are verbatim unchanged**.

**One process lesson**: midway only 4 `Output` dtype lines were filled and `abs_uint8` was missed, so after opening int16 it
turned from a clean fallback into a **hard failure** — "before opening a gate, also settle the accounts of the layer behind it"; missing one
shows up in the hard-failure bucket.

Target readers: implementers and reviewers on the Autofuse MLIR route. Expected output: an implementation path that can land in phases,
with acceptance means per phase. The four pre-kickoff confirmations all completed on 2026-10-18, with conclusions in "Assumptions and Dependencies".

## Scope

**Included**:

- Bridge: translate the `VectorFunc` node in scheduling artifacts and its attached nested subgraph into AFIR;
- AFIR: add a region-carrying op `afir.vector_func` (AFIR's first region op);
- Lowering: lower the region body from tile-level `ascendc.*` ops to a register-level (`AscendC::Reg`, i.e.
  `MicroAPI`) sequence;
- Capability decision: ops that cannot lower in reg form must report a **capability shortfall** and fall back cleanly, never becoming hard failures;
- Gauges and cases: add multi-node reg-base E2E, lit, and UT, plus the regression stance of the VF census gauge.

**Excluded**:

- Not one change on the scheduling side. The partitioner (`v35/optimize/partition/vector_func_partitioner.cpp`),
  the fusion threshold `kMinVfNodesNum`, and the VF-capable check (`AscIrCodegen::IsVectorFunctionSupported`)
  are all unchanged — this design is "catching what it produces", not "changing what it produces".
- Not one change in legacy's `v35/codegen/vec_func_call/`; it keeps serving the fallback path.
- The following VF forms are **explicitly out of this stage** (phasing in Functional Requirement 5): single-node `Arange` VF,
  `IndirectLoad` entering VF, VF under CV/UBFuse (`cube_type == kUBFuse`), reduce inside VF,
  and the axis reordering and `RemovePad` of brc-inline.
- SuperKernel, packaging/delivery, and Python APIs: not involved (item-by-item conclusions in "Cross-Feature Impact").

Components involved: Autofuse (`autofuse/mlir/{bridge,dialect,conversion,artifact,test}`,
vendored `autofuse/mlir/api/ascendc`) and the test framework.

# Overall Description

## Software Overview

### Project Introduction

In `BufQueAllocator::ProcessSingleImplGraph`
(`autofuse/optimize/buffer_allocate/buf_que_allocator.cpp`), A5 scheduling calls `PlatformV2::PartitionSubFunctions` **unconditionally for every impl graph**,
clustering adjacent all-VF-capable nodes (≥
`kMinVfNodesNum = 2`) into a small subgraph, replacing it in the parent graph with a `VectorFunc` node, and hanging the subgraph off the impl graph as a
**sibling AscGraph** (`impl_graph_.AddSubGraph`; the node attribute
`sub_graph_name` records the name, around `vector_func_partitioner.cpp:1582`).

Legacy codegen emits an independent function for this node:

```cpp
inline __simd_vf__ void VFCall<node>(__local_mem__ float *out, __local_mem__ float *in0, ...,
                                    uint32_t output_dims_0, uint32_t out_stride_0, ...)
```

Inside the function it loops element-wise by `AscendC::GetVecLen()`, keeping intermediate results **in vector registers**
(`RegTensor` / `MaskReg`, `LoadAlign` / `StoreAlign`, `UpdateMask`), and the kernel body emits one call.

Today the MLIR side rejects it right at the bridge's node-type gate (the
`emitCapabilityShortfall` at `ScheduleToAfir.cpp:1087`, diagnostic `does not support node '...' of type 'VectorFunc'`),
and the whole graph falls back to legacy cleanly.

### Product Environment

| External component | Relationship | This design's dependency surface |
|---|---|---|
| The AscendC reg APIs of CANN Toolkit 9.2.0 | `AscendC::Reg` (`namespace MicroAPI = Reg`, see `x86_64-linux/asc/impl/basic_api/kernel_macros.h:131`) provides `RegTensor` / `MaskReg` / `LoadAlign` / `StoreAlign` / `UpdateMask` / `CreateMask` and the compute APIs (`asc/include/basic_api/reg_compute/`) | Use only the APIs declared in the external headers; they are marked `__simd_callee__` and can only be called from `__simd_vf__` functions or `__VEC_SCOPE__` blocks |
| The tikicpulib `Ascend950PR_9599` CPU simulator | The verification environment of the existing reg-base E2E and UT | All functional acceptance of this design runs on it; **no board testing needed** (basis: the measurement in "Assumptions and Dependencies" item 1 below) |
| PyAsc (vendored at `autofuse/mlir/api/ascendc`; upstream originals at `/home/zhe/code/pyasc`) | The vendored `Asc` dialect carries **complete register-level ops and types** (`IR/Basic/OpReg.td`, `IR/Core/Types.td`), the `EmitAsc` dialect carries `vec_scope` / `vf_for`, and the emitters support all three | This design reuses them; upstream `experimental/asctile/lib/Dialect/AscVF`'s `vf_group` and `LowerToReg` are the porting sources |
| External APIs | No change | No new environment variables, no `Codegen::Generate*` signature changes, no run-package layout changes |

## Software Functions

1. The bridge can translate `VectorFunc` nodes and their nested subgraphs into AFIR, no longer rejecting at the node-type gate.
2. AFIR can express "a subgraph computed lane-by-lane entirely in registers", and that expression has explicit boundaries against AFIR's existing four materialization passes
   (loop generation, resource materialization, pipeline synchronization, cache guarding).
3. The subgraph body reuses the existing AFIR ops, implementation selection, and dtype supply table — **no separate op inventory**.
4. The lowering produces register-level AscendC code whose numerics match legacy on the CPU simulator.
5. Op / dtype combinations that cannot lower in reg form are judged capability shortfall, fall back cleanly, and can be counted by the gauges.

## Design Constraints

- **Layer gating**: the three layers `dialect/AFIR/`, `bridge/`, `artifact/` **must not contain SoC names, NpuArch
  enums, or NpuArch numbers** (`scripts/check_platform_agnostic_layers.sh`, banning the literals `2201/3510/5102/9202`).
  Only `conversion/` and `target/` may name platforms. This directly rules out the approach of copying legacy's
  `#if defined(__DAV_C310__) || __NPU_ARCH__ == 3510` architecture gate — see Functional Requirement 3.
- **Schedule untouched** (inherited from the closeout design's constraint). The UB queue and tmp capacities are decided by legacy's
  buffer allocation and ATT; the MLIR side only consumes the tiling's `q*_size` (evidence: in MLIR-generated kernels
  the `InitBuffer` sizes come from `tiling_data.q0_size`). **MLIR must not increase UB usage for its own needs.**
- **Rejection may only happen at the capability layer**: verifier failures are hard failures (see the existing records in
  `docs` and the invariant that `af-capability-probe`'s `DRIFT` bucket stays 0). Any "cannot do" newly added by this design
  must go through `emitCapabilityShortfall` or plan selection's template filtering.
- **Build parallelism**: `-j 8` on this machine gets killed by the OOM killer; always use `-j 6`.
- **The two build modes are mutually exclusive**: the MLIR test mode and the legacy ST mode share one `build/`; switching modes requires deleting
  `build/CMakeCache.txt`. The legacy takeover table / VF census used for measurement run in the legacy ST mode, and MLIR's
  UT/ST/lit/E2E run in the MLIR mode.
- ABI/API: no external API changes, hence no compatibility burden (see "Compatibility Check").

## Assumptions and Dependencies

**All four pre-kickoff confirmations completed on 2026-10-18, conclusions below** (each backed by a gauge or file:line, not by reading code and feeling convinced).

1. **The in-place `__VEC_SCOPE__` form works on the reg-base target — holds, and stronger than expected.**

   Gauge: `test/probe/vf_emission_form/` (both modes, `run.sh` and `run.sh --device`). The two forms compute the same thing `y = |a + b|`, 256 f32, with the output buffer pre-seeded with the sentinel `-12345.0f`.

   | Mode | What it asks | Result |
   |---|---|---|
   | CPU simulator (`g++` + tikicpulib `Ascend950PR_9599`) | Is the computation right | Both forms give `mismatches=0` |
   | The real NPU compiler (`ccec --cce-aicore-arch=dav-c310`) | Does it compile, and are the results vector instructions | Both forms compile, with **item-by-item identical instruction histograms** |

   Histogram (disassembly grouped by symbol): both forms get outlined by the compiler into a `.vector.thread` function whose core is
   `VAG_V310` 1 / `VLOOPV2_V310` 1 / `VLD` 2 / `PLT.b32` 1 / `VADD.f32` 1 / `VABS.f32` 1 /
   `VST` 1 / `SEND` 1, with the scalar side issuing one `VF` instruction each to launch it. **In other words the two forms differ only at the source level,
   not the instruction level** — the `__simd_vf__` outlined function is hand-written by us, while `__VEC_SCOPE__` has the compiler
   do the same outlining.

   So **B1 is finalized**, and B2 is no longer a fallback but "another way of writing the same result"; there is no reason to pay the three extra costs of the outlining pass,
   the parameter list, and the architecture gate.

   **Still unverified**: on-board measurement (real timing and power), and whether the two forms remain equivalent on more complex subgraphs (multi-output, cross-dtype, predicates into
   `Select`) — that must be verified case by case by each phase's E2E in M1–M4, not extrapolated from this one case.

2. **The vendored `api/ascendc` matches upstream `AscVF`'s interface — holds, no blocking drift.**

   Compared file by file (`diff -w --strip-trailing-cr`, 216 `.td` / `.h` / `.cpp` files):

   - **195 verbatim identical**, 21 with differences, 37 absent upstream (our own Autofuse ops/attributes);
   - Among the 21 differences, `AscVF`'s dependency surface touches only 4 (`Asc.h`, `Base.td`, `Ops.td`,
     `Core/Attributes.td`) **and all are our one-way additions** (added includes, added defs);
   - The only two-way difference is one op-building line in `ConstantOpBuilder.h`
     (upstream `builder.create<ConstantOp>(...)` versus our `ConstantOp::create(builder, ...)`).
     **That line carries no migration cost**: our own MLIR code still has 181 old-style `X.create<...>` calls,
     which compile on LLVM 21.1.8, so the old style remains usable.

   Symbol availability: the **85 `ascendc::` / `emitasc::` symbols referenced by `AscVF`'s IR and `LowerToReg` / `MaterializeLoadStore` all exist in our tree**, and their `.td` files are all in
   `Asc/IR/Ops.td`'s include graph (`OpReg.td` line 42, `OpSysVar.td` line 46,
   `Adv/Reduction.td` line 21, `Basic/OpVecReduce.td` line 57).

   The migration surface of the op-building style was also measured: the porting set has 88 op-building sites, of which 74 go through `LowerToReg.cpp:100`
   's **local one-line wrapper** `adaptor.create`, so what really needs changing is 1 wrapper + 14 direct call sites.

   **Still unverified**: actually compiling once. Symbols present and styles compatible only mean no known blockers, not that it compiles —
   that is a day-one porting task, not a pre-kickoff gate.

3. **The VF subgraph survives candidate narrowing — holds, measured.**

   First, reading the code: the subgraph hangs off the impl graph's **root ComputeGraph**
   (`AscGraphImpl::AddSubGraph` → `FindRootGraph` → `root_graph->AddSubGraph`,
   `graph_metadef/graph/ascendc_ir/core/ascendc_ir.cc:882`), and `af::AscGraph` holds only a
   `std::shared_ptr<AscGraphImpl>` — copies are handle copies. So after the narrowing's
   `graphs.push_back(stage.impl_graphs[template_id])` (`PlanSelection.cpp:426`),
   the subgraph is still on the same root graph.

   Then measured (temporary instrumentation inserted in `ToTemplateInfo`, i.e. **after narrowing**, removed after use):

   | Case | Result |
   |---|---|
   | `add_abs_test` | `found=yes nodes=8` (Data×2 + Load×2 + Add + Abs + Store + Output) |
   | `abs_uint8_test` | `found=yes nodes=6` |
   | `load_brc_test` | `found=yes nodes=10` |
   | `select_bool_test` | `found=yes nodes=12` |

   **So Functional Requirement 1 does not need the preliminary step of "explicitly moving the subgraph at the narrowing point".** Note that each case prints one line:
   after narrowing only the selected template remains, exactly the one the bridge must handle.

4. **The ATT side can already accept VF — holds; the backfill difference is real but inert for the cases within this design's range.**

   The ordering difference is confirmed, and its direction matches the concern:

   | Route | Order |
   |---|---|
   | legacy `Codegen::Generate` | `GenerateKernel` (`codegen.cpp:453`; VF emission backfills along the way) → `GenerateTilingData` → `GenerateTiling` (ATT, `:456`) |
   | MLIR | `PrepareMlirCandidates` (plan selection + ATT) → lowering → emission |

   That is, **legacy's ATT sees the backfilled values, MLIR's ATT does not**.

   But the failure mode is not an error: `RegisterVectorFuncAscirNodeParams`
   (`common/ascir_node_param/ascir_param_builder.cpp:110`) registers the VF parameters as
   `kBuilt` + defaults from the start (`is_double_loop=false`, empty strides/dims); ATT accepts them as-is and costs via
   `vf_perf_utils.cpp:205`'s `!is_double_loop` branch. This matches the measurement that those 17 cases all passed
   `candidate-preparation`.

   **The range was measured**: backfill happens only in the double-loop branch (`vec_func_call.cpp:600`, condition
   `stride_depth == MAX_VF_AXIS_MERGE_SIZE - 1 && only_loop_max_depth == MAX_VF_AXIS_MERGE_SIZE - 1`),
   and that branch leaves a `strides_equal` check in the artifacts. Counting legacy's generated artifacts:
   **of 141 kernels containing VF functions, only 2 carry `strides_equal`**, and both are
   `indirect_load_*` (`indirect_load_store_test` / `indirect_load_embedding_test`).

   So: within this design's range (the M1–M4 17 cases), **legacy itself also leaves `is_double_loop` false**;
   both sides' ATT receive the same input, and no difference exists. The difference only becomes a real problem when `IndirectLoad` enters VF, and that form is
   **explicitly out of this design's scope** (it would also need F-4 and IndirectLoad modeling).
   **One acceptance item is kept**: after VF is actually wired, compare MLIR's and legacy's tiling once on `indirect_load_store_test` to confirm this difference has not silently spread.

# Requirement Analysis and Design

## Overall Introduction

Today's lowering pipeline has four phases (the comment at the top of `conversion/AFIRToAscendC/AFIRToAscendCPipeline.cpp` is the source of truth):

```
A prepare     kernel ABI completes the parameter list; size symbols become SSA
B AFIR materialize  axes -> scf.for, buffers -> resources, order -> sync edges, cache guards
C lowering    pick implementations (capability), AFIR -> AscendC
D host artifacts  tiling schema, entry dispatch
```

This design inserts things at only two places; the other phases are untouched:

```
Bridge        VectorFunc node + nested subgraph  ->  afir.vector_func { the subgraph's AFIR ops }
Phase B       the four passes' boundaries around the region (no tile loops generated inside the region, no UB allocated for tensors inside the region)
Phase C       the region body picks implementations as usual and lowers into tile-level ascendc.* ops as usual
Phase C.5 (new)  afir.vector_func -> ascvf.vf_group, then run the ported LowerToReg
              artifact: emitasc.vec_scope { emitasc.vf_for { ascendc.*_reg / ascvf.load / ascvf.store } }
Phase D       unchanged
Emission      already supported (vec_scope prints __VEC_SCOPE__, vf_for prints for, reg ops print AscendC::Reg::*)
```

**Why the region op must be built at the AFIR layer rather than directly producing `ascvf.vf_group`**: the four phase-B passes
all need to know "this segment is one unit", and they are AFIR-layer passes; making the AFIR layer recognize an op from an AscendC-side dialect
would cross the layer gate. So the AFIR side has its own `afir.vector_func`, swapped to
`ascvf.vf_group` only at the end of phase C — at swap time both sides' boundary-list semantics are identical, a mechanical replacement.

### Route Selection

The closeout design offered two routes (A flatten / B model) and "initially leaning B, undecided until measurement". The measurement is out; together with this round's code reading and measurements, the conclusions for the three candidates are as follows.

| Route | Approach | Conclusion | Basis |
|---|---|---|---|
| **A flatten** | The bridge flattens the VF subgraph into ordinary tile-level afir nodes and emits reg APIs per node | **Rejected — not a performance problem but a functional one** | VF's intermediate results live in registers with **no UB allocation at all** (inside the subgraph, tensors are `MicroApiTensor`, i.e. vregs, in legacy; `vec_func_call.cpp:ParseSubGraph` states explicitly that the subgraph `Data` outputs do not enter the tensor manager). After flattening, every intermediate result needs a UB block, while the UB queue capacity is set by legacy's buffer allocation + ATT and MLIR only reads `tiling.q*_size`. So flattening either overflows UB or must redo allocation and tiling — the latter crosses the "Schedule untouched" constraint |
| **C text reuse** | MLIR emits the call, and the function body text is generated by legacy's `VfCall` and spliced into the artifact | Rejected | `VfCall`'s input is legacy's `TPipe` (`tpipe.tiler`, `GetTensor(tensor_id)`); rebuilding a legacy TPipe on the MLIR side amounts to dragging the whole legacy codegen back; and the artifact would contain a segment passing neither the verifier nor lit, conflicting with the artifact layer's positioning of "only assembling decisions already made further downstream" |
| **B model** | Build a new region-carrying op and lower it into a register-level sequence | **Adopted** | The cost is an order of magnitude below the closeout design's estimate, because **the register-level layer already exists** (table below) |

B's cost dropped because four things already exist:

| Existing | Location | Work saved |
|---|---|---|
| Register-level ops and types | vendored `api/ascendc`'s `IR/Basic/OpReg.td` (`add/sub/mul/div/max/min/and/or/xor/abs/exp/ln/log/neg/relu/sqrt/not`, `adds/muls/maxs/mins/leaky_relu/shift_*`, `select_reg`, `duplicate_reg`, `reduce_{sum,max,min}_reg`, `data_copy_vld_reg` / `data_copy_vst_reg`, `update_mask`, `create_mask`, `reg_tensor`, `mask_reg`, `local_mem_bar`), types in `IR/Core/Types.td`, with `OpReg.td` already in `Ops.td`'s include graph | A whole set of reg-level ODS |
| Register-level emission | `lib/Target/AscendC/Basic/Reg.cpp`, printing `AscendC::Reg::*` (the same namespace as legacy's `MicroAPI::*`; `MicroAPI = Reg`) | An emitter |
| VF loops and scopes | the `EmitAsc` dialect's `vf_for` / `vec_scope`, emitted at `lib/Target/AscendC/EmitAsc.cpp:248` (`for (...)`) and `:274` (`__VEC_SCOPE__ { ... }`) | Modeling and emission of the lane loop |
| tile-level → reg-level lowering | upstream `experimental/asctile/lib/Dialect/AscVF/Transforms/LowerToReg.cpp` (659 lines) plus `MaterializeLoadStore` / `FuseVFFor` / `ReorderOpsInVecScope` / `EliminateCommonMask` / `EraseBarrier` in the same directory; **what it consumes is exactly tile-level `ascendc.*` ops** (the `ConvertOp<ascendc::...>` family), i.e. what our phase C already produces | The main body of the lowering algorithm |

So B's additions are only: one AFIR region op, the phase-B boundaries of the four passes, one mechanical replacement,
and one porting + capability decision. **This is "wiring", not "building a layer from zero"** — smaller than the closeout design's estimate of
"comparable to or larger than the vectorized-axis segmentation unification".

B also has two emission forms, differing only in the last step:

- **B1 in-place `__VEC_SCOPE__`** (the upstream form): the VF block grows directly inside the kernel body, **needing no outlined function and
  no parameter list** — sizes and strides use the kernel's own SSA values directly, and **no architecture `#if` is needed**
  (target capability is decided by the target profile, not the preprocessor; this also avoids the layer gate).
- **B2 outlined `inline __simd_vf__`** (the legacy form): matches legacy's artifact shape, but needs one extra outlining
  pass, a parameter list (dims/strides), and an emission point for an architecture gate (whose literals cannot live in
  the artifact layer; conversion/target must provide them).

**This design picks B1, and B2 is not a fallback but another way of writing the same result**. The basis is assumption 1's two-mode measurement:
on the CPU simulator both forms are numerically correct, and on ccec (dav-c310) both compile **with item-by-item identical instruction histograms**
— `__VEC_SCOPE__` has the compiler do the outlining we hand-wrote in B2. So the three extra costs of the outlining pass, the parameter list, and the
architecture gate buy nothing back.
(CANN's own implementations use both forms: `impl/basic_api/dav_m300/...` is `__VEC_SCOPE__`,
`impl/adv_api/detail/*/*_3510_impl.h` is `__simd_vf__` — which also explains why both are accepted.)

## Functional Requirements

### Functional Requirement 1: Bridge — Translate the `VectorFunc` Node and Nested Subgraph into AFIR

1. Introduction

   When `ScheduleToAfir` sees a node of type `VectorFunc`, it no longer reports a capability shortfall; it builds a
   `afir.vector_func`: the operands are its input/output boundary tensors on the parent graph (tile-level
   `!ascendc.local_tensor`), and the region holds the subgraph's nodes translated in topological order into AFIR ops.

2. Input

   - The `VectorFunc` node on the parent graph: `inputs` (dynamic inputs `x[]`), `outputs` (`y[]`),
     `attr.sched` (axes and loop_axis, inherited from the first fused node by the partitioner,
     around `vector_func_partitioner.cpp:1395`), and the string attribute `sub_graph_name`;
   - The nested `AscGraph` found on the impl graph via `FindSubGraph` by `sub_graph_name`: internally it holds
     `Data` + `Load` (boundary in), compute nodes, `Store` + `Output` (boundary out), and constant/runtime
     scalar `Scalar` / `ScalarData` copies;
   - Boundary indices: the subgraph `Data` node's ir attributes `index` (the subgraph namespace) and `vf_root_input_index`
     (the parent-graph namespace). The latter is written by the partitioner after building edges; **its absence is a legal input** (hand-built fixtures),
     and legacy's approach is to fall back to `index` with a warning.

   **Illegal inputs and boundary conditions** (every one needs a criterion; none may be treated as "cannot happen"):

   | Input | Criterion | Handling |
   |---|---|---|
   | `sub_graph_name` missing or the subgraph cannot be found | Null pointer / `FindSubGraph` failure | **Hard failure** (the graph claims a VF but has no body; that is the producer's bug, not a capability shortfall) |
   | `vf_root_input_index` out of range (`< 0` or `>= the node's input count`) | The same check as legacy | Hard failure (red line 2: external data used as an index must be validated first) |
   | Duplicate boundary indices | Map insertion failure | Hard failure |
   | Node types / dtypes unsupported in this stage appearing inside the subgraph | The existing `isAFIRBufferFormOperationSupported` and the dtype supply table | **Capability shortfall**, whole-graph fallback (the same stance as today) |
   | Subgraph nested in subgraph (VF inside VF) | A `VectorFunc` appearing again inside the subgraph | Capability shortfall (the partitioner does not produce this today, but the criterion must exist; it cannot rely on "cannot happen") |

3. Processing

   - Read the subgraph and traverse in **topological order** (`ModifySubgraphAttrs` has already run
     `TopologicalSortingForVfGraph` for the subgraph; the bridge must not depend on container order — red line 5: graph-rewrite results must be deterministic);
   - Boundary in: the subgraph's `Data` + `Load` pair is not translated into AFIR's `load` (that is GM→UB movement); it is **mapped
     to a region block argument**, corresponding to that input edge on the parent graph. This is the core semantic
     conversion of this requirement: the subgraph's `Load` expresses "fetch from UB into registers", which is not the same thing as the parent graph's `afir.load`;
   - Boundary out: the `Store` + `Output` pair maps to the operands of the region's terminator op `afir.vector_func_yield`,
     corresponding to the output boundary tensors on the parent graph;
   - The `Scalar` / `ScalarData` copies inside the subgraph: this stage accepts only constant `Scalar` (materialized into AFIR's scalar
     constants); the runtime `ScalarData` value-parameter chain belongs to M4 (Functional Requirement 5);
   - Parent-graph side: `afir.vector_func` takes the original `VectorFunc` node's position and joins the parent graph's descriptor /
     queue resource derivation, **shaped like** an ordinary multi-input multi-output op — the premise for the phase-B resource and synchronization logic needing no special-casing.

4. Output

   - AFIR: one `afir.vector_func`, whose region holds tile-level AFIR ops (**not lane-level** —
     lane conversion happens in phase C.5);
   - On failure: two kinds per the table above — capability shortfall goes through `emitCapabilityShortfall` (whole-graph clean fallback),
     hard failure goes through `emitError`;
   - Logging: no new per-node logs enabled by default (red line 6). The subgraph size and boundary count go through the existing `GELOGI` level.

### Functional Requirement 2: Phase-B Boundaries Around the Region in AFIR

1. Introduction

   The four phase-B passes were all written against "a flat op sequence". Once a region arrives, each needs an explicit
   boundary written into code comments; otherwise the symptom is **silently generating wrong things** rather than an error.

2. Input

   An AFIR module carrying `afir.vector_func` (after phase A).

3. Processing

   | Pass | Boundary | What happens if unhandled |
   |---|---|---|
   | `AscendCLoopGeneratePass` (axes → `scf.for`) | **Does not enter the region**: tile loops are generated as usual outside the region; the region's lane loop is generated by phase C.5 (`emitasc.vf_for`, upper bound `loop_times`) | It would generate a tile-level `scf.for` inside the region, stacking two levels with C.5's lane loop, and the artifact computes every element twice |
   | `AFIRMemoryAllocatePass` (buffers → resources) | **Materializes only boundary tensors**; intermediate results inside the region get no UB (they will become vregs) | UB usage grows while the UB budget is set by legacy (design constraint 2) — overflow without an error |
   | `AFIRPipelineSyncPass` (pipeline sync) | The region is treated as **one** V→V unit when inserting synchronization; nothing inserted inside the region | Sync inside the region = tile-level sync ops emitted inside `__VEC_SCOPE__`, which either cannot be emitted or is semantically wrong |
   | `AFIRExecConditionPass` (cache guard) | The guard wraps outside the region | Same as above |

   **M1 measurement (2026-10-19): only three places need boundaries, and they are not the three the table above guessed.**
   `IsolatedFromAbove` does not block traversal (MLIR's `walk` still descends), so boundaries must be judged explicitly; the criteria are centralized
   in `afir::isInsideVectorFunc` (`dialect/AFIR/IR/AFIR.h`) and called by each pass:

   | Location | Boundary needed | Measured reason |
   |---|---|---|
   | `AscendCLoopGeneratePass` | **No** | It traverses only the function's **top-level block** (`LoopGenerate.cpp`'s `buildLoopTree(Block &)`), which cannot reach into the region. The VF op itself falls into the tile loops per its inherited `afir.sched`, at the same position as legacy's call site |
   | `AFIRMemoryAllocate`'s resource binding (`Analysis/CanonicalBindings.cpp`) | **Yes** | Ops inside the region also carry descriptors; without the boundary they would be required to have "a buffer_desc at the definition point" — but those values are registers with no storage |
   | `AFIRMemoryAllocate`'s resource rewrite (`MemoryAllocate/CanonicalRewrite.cpp`) | **Yes**, plus one more | Same as above; **additionally** it rebuilds ops by operand/result type, and `OperationState` carries no region — without moving the region the VF gets rebuilt as an empty shell |
   | `AFIRPipelineSyncPass` | **No** | It accepts only destination-style ops with `destination_descs`. Inside the region everything is in tensor form and naturally excluded; the VF op itself **must** be included, so it must declare `AFIRDestinationStyleInterface` and carry descriptors (otherwise this segment gets no enque/deque; the artifact still computes correctly on the CPU simulator, and only on the real device does it produce sporadically wrong data) |
   | `AFIRExecConditionPass` | **Yes** | It traverses by `isAfirOperation` and would insert cache guards on ops inside the region |

   **One more place outside phase B**: phase C's implementation selection (`SelectImplementation`) walks into the region and
   reports "no supported Ascend implementation" for tensor-form ops. That diagnostic looks like "this op
   is not wired", but the fact is "it should not be asked". The fix is not another boundary but **scheduling phase C.5 before selection**
   (see Functional Requirement 3) — the region never goes through selection in the first place.

4. Output

   AFIR: outside the region, resources and synchronization are complete; inside the region it remains a pure compute sequence with no tile loops and no UB resources.

### Functional Requirement 3: Phase C.5 — Lowering to Register Level

1. Introduction

   **After the M1 measurement this section changed its approach (2026-10-19).** The original plan was "swap to `ascvf.vf_group`, then run the ported
   `LowerToReg`". Code reading found mismatches, both hard:

   - Upstream `LowerToReg`'s patterns match the **stock** ops of the `ascendc::*L2Op` family, while this route
     lowers into Autofuse's wrapper ops (`ascendc.sub_extend_reg_base` and friends) — **not one pattern matches**;
   - The `Reg::DataCopy` it emits **does not exist** in this tier's CANN reg movement header
     (`asc/include/basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h` provides the
     `Load` / `LoadAlign` / `Store` / `StoreAlign` family). Code emitted that way does not compile, and the error only
     surfaces at the device compiler.

   So M1 changed to **lowering directly on our own op set**: the region of `afir.vector_func` (tensor-form
   AFIR ops) swaps in one step to `emitasc.vec_scope { emitasc.vf_for { register ops } }`. The upstream copy stays as
   the structural reference (the lane loop, mask usage, and movement materialization order are all copied from it).

   **Scheduled before implementation selection**, not after: ops inside the region never go through selection (see the end of Functional Requirement 2).

2. Input

   - `afir.vector_func`: the boundary dst / src lists + the region body (tile-level `ascendc.*`);
   - The upstream `ascvf.vf_group` argument shape: two `Variadic<AscendC_LocalTensor>` lists `dst(...)` / `src(...)` plus a `groupType` (the element type is set by it; `LowerToReg` uses it
     to compute `ELEMENT_PER_VECTOR_LENGTH`).

3. Processing

   - **Step one (completed, 2026-10-18)**: assumptions 1 and 2 are verified — the form is set to B1 (two-mode measurement in assumption 1),
     and the vendored drift list is out (195/216 verbatim identical, the `AscVF` dependency surface all one-way additions, all 85 referenced symbols
     present; see assumption 2). Porting can start directly; the day-one task is **actually compiling once**, not checking interfaces again.
   - **M1 did not port `AscVF`** (reason above). The existing pieces actually used are: `EmitAsc`'s `vec_scope` /
     `vf_for`; `Asc`'s register ops and types (`reg_tensor` / `mask_reg` / `create_mask` /
     `update_mask` / `add_reg` / `abs_reg` / `div_reg` ...); `local_tensor.get_phy_addr_v2`
     and `emitasc.ptr_offset`. **Only two ops were added**: `ascendc.load_align_reg` /
     `ascendc.store_align_reg` (`Autofuse/OpRegDataCopy.td` + one emitter), because the two upstream
     `data_copy_*_reg` ops print functions this tier's CANN does not have.
   - **Register ops must declare side effects**. Their destinations are operands and they have no results; without the declaration they are dead code:
     the whole `__VEC_SCOPE__` gets collected away while the artifact still compiles — two Loads, one Store, nothing in between. Likewise `afir.vector_func` **must not use `RecursiveMemoryEffects`**
     (the region body is pure ops, and recursive inference concludes "no side effects"); it must explicitly declare `srcs` reads and `dsts` writes. Both were learned the hard way in measurement.
   - The extra bit: upstream `LowerToReg` takes a single element type from `vf_group`'s `groupType`,
     while our subgraphs may **switch dtype midway** (`Cast`; 7 of the 17 cases are of this kind). This bit belongs to M2,
     and M1's capability criteria explicitly exclude it (see Functional Requirement 4).
   - Architecture gate: under B1 **no `#if` is emitted**. This is not a shortcut: artifact / bridge layers may not contain NpuArch literals
     (design constraint 1), and target capability is decided by the target profile in phase C anyway — whether execution reaches this step
     is itself the result of the platform decision.

4. Output

   - IR: `emitasc.vec_scope { emitasc.vf_for { ascvf.load / ascendc.*_reg / ascvf.store } }`;
   - C++: `__VEC_SCOPE__ { for (uint16_t i = 0; i < n; i += 1) { AscendC::Reg::...(...); } }`;
   - **Not verbatim identical** to legacy's artifact (legacy is an outlined function). Equivalence is accepted numerically, not by text diff
     — this must be written into the acceptance criteria, so nobody next round takes `diff` as the criterion.

### Functional Requirement 4: Expressing Capability Shortfall

1. Introduction

   Route B introduces a **second supply table**: whether a tile-level `ascendc.*` op has a reg-form lowering
   (a corresponding `ConvertOp` in `LowerToReg`). This table and the existing "can AFIR express it" and
   "does the platform supply this API" are three different questions that must be answerable separately.

2. Input

   The tile-level op inventory inside the region body + the target profile.

3. Processing

   - The judgment point sits at the **capability layer**, not inside `LowerToReg`: a `LowerToReg` failure is a pattern failure,
     manifesting as a hard failure (reported on the root op, with no way to tell which criterion failed) — exactly what the existing invariant forbids
     (the `DRIFT: capability said yes, pattern said no` bucket of `af-capability-probe` stays 0).
   - Concretely: phase C's implementation selection adds one question for ops inside the region body — "does this op / dtype combination have
     a reg form?" If not, `emitCapabilityShortfall` fires and the whole graph falls back cleanly.
   - This table can have only one source of truth and must be mechanically checkable (the same rule as Functional Requirement 3's
     "dtype facts written once"): which `ascendc` ops `LowerToReg` supports is a **code fact**, so the table must either be generated from it or
     be guarded by a check. **Hand-writing the list a third time is explicitly forbidden by this design.**

4. Output

   - Capability shortfall: `UnsupportedOperation: ... has no register-form lowering` (wording finalized per the existing diagnostic
     style), `shortfall=yes`, landing in the `fallback` bucket of the takeover table;
   - Probe-visible: one new bucket in `af-capability-probe`'s bucket table, with the `DRIFT` bucket still at 0.

### Functional Requirement 5: Phasing Scope

1. Introduction

   Phase by the **micro APIs actually used** by those 17 "only VF missing" cases (the inventory was counted from
   legacy's generated artifacts on 2026-10-18, not guessed from names).

2. Input

   The API inventory of the 17 cases (a byproduct of the `vf_node_census` round).

3. Processing

   | Phase | New capability | Cases covered | Required reg APIs |
   |---|---|---|---|
   | **M1** | Single output, same dtype throughout, no scalars, a single merged axis (the `strides_equal` branch not involved) | `add_abs_test`, `div_abs_test` | `Add` `Div` `Abs` + `RegTensor` `MaskReg` `CreateMask` `UpdateMask` `LoadAlign` `StoreAlign` |
   | **M2** | Mid-graph dtype switching (`Cast`, covering both bf16 / uint8 sides) | `abs_bf16` `abs_uint8` `abs_fma_bf16` `add_exp_bf16` `cast_abs` `cast_abs_float16_float` `relu_uint8` `truediv_bf16` | `Cast` (including the `CastTrait` / `SatMode` template bits) `Exp` `Relu` |
   | **M3** | Predicate registers as values (comparison results into `Select`) | ~~`bool_mask_flow` `select_bool`~~ -> **`load_compare_where_store`** (rescreened 2026-10-27, see below) | `Compare` `Select` |
   | **M4** | ~~The runtime scalar value-parameter chain, brc-inline (`Duplicate`), multi-template / double loop~~ -> **one `afir.mul` row** | ~~`add_abs_{float,half,int8}_scalar` `abs_brc_add` `load_brc`~~ -> **`load_brc`** | `Mul` |
   | M5 (new) | The **constant `Scalar`** inside the VF subgraph: scalar operands in AFIR tensor form + scalar-source broadcast | `load_compare_scalar_where_store` `abs_brc_add` | `Compares` `Duplicate` (scalar form) |
   | M5 (alternative) | The upstream four optimization passes (common-mask elimination, movement elimination, reordering, barrier removal) | —— | —— |

   **M1 landed (2026-10-19).** Measurement added two phasing criteria, both seen only while writing:

   - **Cache guards cannot enter the region**: ops inside the subgraph may carry a non-`kNoCache` `exec_condition`, while their
     `loop_axis` inside the subgraph is -1; AFIR's `#afir.sched` checks at attribute construction that "a cache period requires a
     loop_axis", which is a **hard failure**. So this one is rejected at the bridge's capability layer (10 T5 cases on the probe).
   - **M1's op table has only three rows** (`add` / `div` / `abs`), set by the "one new row comes with one case" rule. On the probe,
     the 10 `afir.neg` cases (T5c) therefore report capability shortfall — an honest status, not an omission.

   **M2 landed (2026-10-19).** Measurement required revising three statements of this phase, all seen only while writing:

   - **M2 is not "adding a `Cast` row to the op table".** Cross-dtype VFs need two more things, both hard, because
     **vector registers are fixed-width**: one `RegTensor<float>` segment holds `VL/4` elements and one `RegTensor<half>` holds
     `VL/2`; to convert half into float, those halves must first land in **4-byte-spaced lane slots**.
     Therefore:
     1. **The lane width is set by the widest element type in the VF** (`UpdateMask<max>`, `VL/sizeof(max)`,
        with the round count and UB indices following it) — the same pick as legacy's `max_dtype_size_`
        (`vec_func_call.cpp:342`, `vf_loop.cpp:397`).
     2. **Narrow-boundary movement must carry dist**: fetch with `LoadDist::DIST_UNPACK_*` and store back
        with `StoreDist::DIST_PACK_*` (criteria copied from legacy's `micro_load_api_call.cpp:29` /
        `micro_store_api_call.cpp:28`, **accepting only the one-step forms**; when one dist is not enough, legacy
        appends a chain of `Reg::UnPack` / `Reg::Pack` with temporary registers and `MaskPack` — that belongs to later work).
        Without it the default is `DIST_NORM` — **it compiles, it runs, and it silently computes wrong**.
     Each of the two was mutation-verified, and **both verifications are numerical, not just textual**: after short-circuiting the second (emitting neither dist),
     `element 1` is already wrong on the CPU simulator; after short-circuiting the first (lane width taken from the destination),
     **the first lane pass's 64 elements are still all correct**, with errors only from `element 64` on — so that case's shape must be
     large enough to run multiple passes; a single-pass shape gives a fake green.
     M2's actual change surface is therefore: 3 op-table rows, one new op (`ascendc.cast_reg` + emitter),
     an optional `dist` attribute on each of `load_align_reg` / `store_align_reg`, and 3 capability-layer criteria.

   - **The 4 bf16 cases are out of M2's reach; this phase's case list is corrected from 8 to 4.**
     `abs_bf16` / `add_exp_bf16` / `truediv_bf16` / `abs_fma_bf16` are blocked by **not VF** but
     **AFIR's dtype supply table**: `afir.vector_func`'s boundary element-type domain is
     `[UI8, UI16, I16, I32, F16, F32]` (`dialect/AFIR/IR/Ops/VectorFunc.td:50`),
     and the domains of `afir.abs` / `afir.add` / `afir.exp` also lack BF16
     (`Ops/Elementwise.td:321`, `:628`, `:343`). Adding BF16 is the 2026-10-16 design's
     **Functional Requirement 3**, and this design's "Excluded" section states it is out of range. So what M2 can actually win is
     the 4 cases `cast_abs`, `cast_abs_float16_float`, `abs_uint8`, `relu_uint8`;
     the 4 bf16 cases wait for the dtype supply table item — **M2 did not miss them**.

   - **One more phasing criterion: the compute step happens only on the widest dtype.** Narrow-dtype ops are not accepted — their
     register elements are laid out in wide slots (narrow boundaries were stretched by `DIST_UNPACK_*`), while
     `Reg::Abs(RegTensor<half>&, mask)` reads `VL/2` halves, which cannot match the lane liveness of the mask
     `UpdateMask<float>` produced. This can only be measured on the device; if it cannot be measured, the capability layer must not answer
     "supported". The cross-dtype cases among the 17 are all "cast to the wide type first, compute, then cast back", so this criterion
     does not block them.

   **The `trait` table of `Reg::Cast`** ((input, output) -> the named
   `constexpr CastTrait` in `api_regbase/utils.h`) is copied line by line from legacy's `micro_cast_api_call.cpp:18`, and the constants' **definition**
   still has one copy (`utils_reg_base.h` is inlined into the kernel by `ascendc.cast_reg` as an extension header);
   only "which one to pick" is duplicated. **Out-of-table dtype pairs report capability shortfall and do not fall back to `cast_trait_none`**:
   legacy uses the default trait when the lookup misses, and on that route "never listed" and "listed as none" are indistinguishable.
   One reading note: legacy's **VF-capable** table
   (`CastAscIrCodegenImplV2::IsVectorFunctionSupported`, 16 pairs) is **narrower** than the trait table (18 pairs),
   so the "out-of-table" branch is unreachable from the scheduling side today and is pinned only by a hand-written lit — it is a criterion, not a bucket already hit.

**The `afir.neg` row was added (2026-10-19, after M2)**: with one E2E case
`load_abs_neg_reg_base_store_256x128` (`load → abs → neg → store`, i.e. `-|x|`).

Putting `abs` before and `neg` after in the graph is not arbitrary: that way **both ops and their order are observable** — missing `neg`
yields `|x|`, missing `abs` yields `-x`, and reversing the order yields `|x|`; all three are wrong everywhere x≠0. The reverse
(`neg → abs`) is `|x|` with `neg` swallowed, so missing it would not err on a single element and the case could not verify this row.
**This row's criterion can only be numerical**: filling in a wrong API in the table (say `Reg::Not`) shows nothing wrong in either the IR or the C++ text. The existing
`load_neg_reg_base_store` cannot substitute — that case has a single compute node, below
`kMinVfNodesNum = 2`, and goes through tile-level `NegExtend`.

Measured:
- Probe `--reg-base --topo`: **the 10 T5c cases turn from `vector func: no register-form lowering` to
  `ok`** (T5c's graph is `load → abs(fork) → {abs, neg} → add → store`); of the diamond's 40 cases, 30 are now
  ok, with only T5's 10 still stuck on the cache `exec_condition` criterion. `DRIFT` and `FAILED` remain 0.
- Mutation verification: after deleting this row **only this case's E2E turns red** (the diagnostic is exactly `'afir.neg' has no register-form
  lowering`), and lit stays 210/210. lit is blind to this row, and that is deliberate: the rule asks for "one case",
  and this row's criterion is numerical, not textual.
- The reg-side takeover table is **unchanged** (derived, not re-measured): the primary causes at the VF layer of those 6 cases are cast ×2, `afir.mul`,
  `afir.eq`, and whitelist ×2 — none reports neg; and this row only affects graphs that already reach this layer.

The first case of `afir-vector-func-unsupported.mlir` therefore switches to `afir.mul` — it belongs to M4 (the brc-inline branch),
and is **measurement-hit** (on the takeover table, `load_brc_test` reports exactly it). **After M4 it switched once more**,
see the M4 section below.

### Rescreening Before the M3 / M4 Kickoff (2026-10-27): the old case list and the "17 cases" are both obsolete

The case list in the phasing table above was laid out on 2026-10-18 from the 17 "only VF missing" cases. After re-measuring
the reg full takeover table (200 cases, `docs/development/2026-10-27-c1-vf-hard-failure-rescreen.txt`) on HEAD on 2026-10-27,
**not one case of that list can be used as-is**. On the clean table, only 7 cases today have a primary cause truly at the VF layer:

| Case | Primary-cause diagnostic | Assignment |
|---|---|---|
| `load_compare_where_store_test` | `'afir.eq' has no register-form lowering` | **M3** |
| `load_brc_test` | `'afir.mul' has no register-form lowering` | **M4** |
| `abs_brc_add_test` | `VectorFunc subgraph node 'Scalar_scalar' of type 'Scalar' is not modeled yet` | M5 (new) |
| `load_compare_scalar_where_store_test` | Same (`'Scalar_scalar0'`) | M5 (new) |
| `indirect_load_complex_input_broadcast_simd_test` | Same (`'Scalar_input_scalar0'`) | Out of scope |
| `indirect_load_mixed_rank4_axis2_simd` | `VectorFunc node ... reads 'int32'` | Out of scope |
| `indirect_load_rank4_axis1_full_prefix_bessel_k0_sum_simd` | Same | Out of scope |

The three `indirect_load_*` cases fall outside elementwise / broadcast scope (the op-completion scope is set by the 2026-10-16 design),
not done.

**The old list's six cases are stuck today at earlier gates and would not move even after M3 / M4**, re-verified case by case:

| Case from the old list | Originally assigned | Today's primary cause |
|---|---|---|
| `bool_mask_flow` / `select_bool` | M3 | scheduler dtype value 12 (bool) not modeled — never reaches the VF layer |
| `add_abs_float_scalar` / `add_abs_half_scalar` | M4 | `'afir.load' op has no supported Ascend implementation` |
| `add_abs_int8_scalar` | M4 | `element type 'int8' is not in the AFIR supply table` |
| `abs_fma_bf16` | (the M2 list) | The `Fma` node type is not wired in the bridge (the op-completion recipe of Functional Requirement 5) |

**The re-verification's stance**: that table was measured on the content of `0413d574`, while this round's kickoff point `f5ed44ca` differs from it only by
`967a4027` (documentation only) and `f5ed44ca` (143 files, all under `autofuse/mlir/test/e2e/cpu/cases/` and
one document). The takeover table measures the 200 generator targets of `autofuse/tests/v35/st/backend_e2e_v2`,
which overlap none of those two changes, so that table holds on `f5ed44ca` by construction and was not re-measured.

### M3 Landed (2026-10-27)

**This phase's one thing: predicate registers as values.** In register form, `afir.eq` produces not a run of `ui8`
values but a `MaskReg` — one bit per lane, no element type; `afir.where` feeds it directly as
`Reg::Select`'s mask. The intermediate predicate never touches UB and is never materialized into a 0/1 vector.

Measurement required three additions to the statements, all seen only while writing:

- **The `ui8` "element type" must be excluded wholesale from the dtype criteria.** AFIR has no predicate type, so the comparison's result is
  written as `tensor<?xui8>`. Comparing it against the lane width would make M2's criterion "the compute step happens only on the widest dtype" judge
  **every comparison case** as "computing on a dtype narrower than the lane". Hence the new
  `computeElementType()`: value producers look at the result, predicate producers look at their first value operand.
  `widestElementType()` is untouched — legacy's `max_dtype_size` also counts the comparison output
  (`vec_func_call.cpp:342`), and 1 byte can never be the widest, so both sides count the same answer.

- **The predicate's provenance and consumption each need a capability criterion**, with the criterion copied from legacy's `ShouldInitAsMaskReg`
  (`vec_func_call.cpp:264`): **all** consumers must use it as Select's mask operand (if even one does not, it cannot
  be used as a predicate), and Select's condition must come from the predicate-producing line inside the region. The two correspond to legacy's two patch
  instructions — when a consumer is not Select, patch in `Reg::Duplicate(dst, 1, mask)` to materialize the predicate back into a value
  (`micro_compare_api_call.cpp:48`); when the condition comes from UB, patch in
  `Reg::CompareScalar<..., NE>(tmp, reg, 0, pReg)` (`micro_where_api_call.cpp:30`) —
  neither is modeled, so both report capability shortfall and fall back cleanly.

- **The two rows must be added together; either alone is useless.** The comparison's predicate today can only be consumed by `where`, and
  `where`'s condition today can only be produced by a comparison. So "one new row comes with one case" becomes "two rows with one case" in this phase.

Change surface: one new op (`ascendc.compare_reg` + emitter, `Reg::Compare<T, CMPMODE::EQ>`),
an emitter for `ascendc.mask_reg` (an upstream Basic op absent from the upstream printer table; placed per the existing
"Autofuse subtree seam" in `Target/Asc/Autofuse/VecCmpsel.h`, leaving the two vendored files untouched),
2 op-table rows, 2 capability-layer criteria, and `select_reg` used as-is.

### M4 Landed (2026-10-27): This Phase Is Only One `afir.mul` Row

After rescreening, M4's range is only the `load_brc_test` case, which reports exactly
`'afir.mul' has no register-form lowering`. So this phase is **one op-table row**, with one E2E case
(`load_mul_abs_reg_base_store`, `load → mul → abs → store` = `|x*y|`).

Putting `mul` before and `abs` after follows the same consideration as `load_abs_neg_reg_base_store`: missing `mul` yields
`|x|`, missing `abs` yields `x*y`, and reversing the order yields `|x|*y` — all three are wrong on elements whose product is negative. **This row's criterion
can only be numerical** — filling in a wrong API in the table (say `Reg::Add`) shows nothing wrong in the IR or the C++ text, so
it gets no lit (the same rule as the `afir.neg` row; lit is deliberately blind to it).

The first case of `afir-vector-func-unsupported.mlir` therefore **switches once more**, to `afir.sub`. Unlike the previous two times:
`afir.sub` is **not measurement-hit**. Among HEAD's 200 cases, only `afir.eq` (collected by M3)
and `afir.mul` (collected by M4) have primary causes at this layer; there is no third. So that case is today a **hand-written criterion**, same in nature as the third case (the out-of-table cast trait).

**None of the three things originally assigned to M4 (the runtime scalar value-parameter chain, brc-inline's `Duplicate`, multi-template / double loop)
is in this phase**, for three reasons:

1. **The premise "runtime scalar value-parameter chain" does not hold in the first place.** What the two cases really need is the **compile-time constant** `Scalar`
   (`abs_brc_add`'s `SetValue("1.0")`, `load_compare_scalar_where_store`'s
   `SetValue("0.5")`), not `ScalarData`. And B1's emission form is an inline `__VEC_SCOPE__` with no outlined
   function, so legacy's value-parameter chain is **not needed** either — the constant can be materialized directly in the scope.
2. **The real blocker is in AFIR, not in VF's op table.** AFIR's **tensor form does not model scalar operands at all today**:
   `verifyLogicalForm` / `verifyElementwiseOp`'s first check is
   "all operands are TensorType / ShapedType", otherwise it reports `expected tensor operands and result`
   (`Ops/Elementwise.cpp:109` / `:337`); the bridge side therefore also rejects tensor-form `Scalar` outright in
   `handleMarkerNode`
   (`AfirBuilder.cpp:1054`, with a comment citing exactly that verifier).
   The ODS layer has actually already loosened (ops with `scalarOperand != "none"` take operand type
   `AnyTypeOf<[shaped] # elementTypes>`), so `afir.ge %tile, %f16` can be built — **only that shared verifier is missing**.
3. **`abs_brc_add` has one more layer**: what it needs is a **scalar-source broadcast**, while `afir.broadcast`'s `$input`
   is `AFIR_BufferizableShapedType` (`Ops/Broadcast.td:56`) — a scalar source cannot even be expressed.
   That is changing an op's operand contract, not adding a table row.

Both are AFIR dialect-layer changes (a shared verifier, an op's operand contract), each with its own gate,
not op-table increments of the "one criterion per phase" kind. Stuffing them into M4 would make this phase carry three unrelated criteria at once, and that
is exactly what this design forbids itself ("M2–M4 each add one thing, one criterion per phase, so a mutation violates one criterion in one case at a time"). So **a separate M5 is established**, with the case list in the rescreening table above.

   M1's two cases are not "picking the ones that pass": they are the **smallest cases that walk the whole chain (bridge → region → C.5 →
   emission → CPU numerics) once**. M2–M4 each add one thing, one criterion per phase, so a mutation violates one criterion in one case at a time.

4. Output

   Each phase is an independently acceptable closed loop (acceptance means in "Test Design"). After M1–M4, those 17 cases go from
   `fallback` to `takeover`; the other 93 need Functional 3 (dtype), Functional 5 (ops), and F-4
   (plan selection) each in place, **outside this design's range** — this design is only responsible for "VF is no longer a blocker".

### Functional Requirement 6: Gauges and the Regression Stance

1. Introduction

   Wiring VF is a change that moves three tables at once; the stance must be fixed first, otherwise the next reader will read "VF is wired"
   as "capability grew".

2. Input

   The three existing gauges: `legacy_takeover_table.sh`, `vf_node_census.sh`, `af-capability-probe`.

3. Processing

   - Takeover table: run the reg-side 200 cases once per phase, watching how many cases `takeover` gains and how the `fallback` primary-cause distribution
     changes. **`hard-failure` must not increase** (not even one case: that would mean a capability shortfall leaked to the verifier).
   - VF census: **the stance is unchanged**; it measures whether legacy's scheduling fuses VF, unrelated to whether MLIR wires it —
     so the 110 figure **must not change because of this design**. A change would mean the gauge or the scheduling was touched.
   - Probe: the 40 `--reg-base --topo` cases (four diamond topologies) are all blocked by VF today; after M1 cases should
     start turning `ok`; the correspondence between the `vf=a/b` column and the conclusions is one acceptance basis.

4. Output

   Each phase appends one measured line to this document (table name + numbers + date); no separate document.

## Non-functional Requirements

### Maintainability

- New ops, passes, and ported files each get their own files, named per the existing style (`afir.vector_func`,
  `AFIRVectorFuncToAscVF.cpp`).
- **Ported code must visibly be ported**: the file header states the upstream path and the upstream version used as reference, easing later
  upstream tracking. No "drive-by refactoring" (red line 7).
- The three supply tables (AFIR expressibility / platform APIs / reg-form lowering) each have one source of truth; hand-writing a third copy is forbidden.

### Testability

- Three test layers: lit (hand-written AFIR → inspect the IR and C++ text), UT (the bridge's nested-graph translation and capability decisions),
  E2E CPU (numerics).
- Stubs and fixtures: reg-side E2E uses the existing `tikicpulib_ascend950pr_9599`; the SoC name comes from
  `RuntimeStubV2::aclrtGetSocName` (completed to `Ascend950PR_9599` last round; do not touch
  `rtGetSocVersion` again).
- **Every phase must have something that turns red**; "read the code and it seems right" is not accepted. What lit cannot pin (sizes get folded,
  paths reachable only when the graph has queues) goes to UT.
- Mutation verification: after each phase lands, short-circuit that phase's criteria once and confirm **only that phase's cases turn red**; if not even one turns red,
  handle it under the three kinds "blind spot / redundancy / conservative boundary".

### Portability

- Use only the `AscendC::Reg` APIs from CANN's external headers (red line 8).
- **No SoC / NpuArch literals in code**; whether to emit `__VEC_SCOPE__` is decided by the target profile.
- The CANN version dependency surface: the `Reg` namespace and the `MicroAPI` alias, `GetVecLen()`, and the signatures of `LoadAlign` /
  `StoreAlign` / `UpdateMask` / `CreateMask`. A version change fails as a compile error, not as silent
  wrong results — acceptable.
- Python / wheel / run package: not involved.

### Reliability

- Errors come in two kinds with fixed criteria (the table in Functional Requirement 1 item 2): producer bug → hard failure; capability shortfall → clean
  fallback. **No third kind is allowed** (silent skipping).
- Resources: this design requests no runtime resources, opens no files, and manages no objects whose lifetime crosses SOs; the MLIR-side
  `OwningOpRef` follows the existing pipeline's ownership conventions (red lines 4 and 12 involve no new surface).
- Concurrency: codegen is single-threaded; not involved.
- Memory safety: the region's block arguments correspond one-to-one with the boundary tensors, and the mapping validates explicit indices (no reliance on
  subscript default alignment).

### Cross-Feature Impact

Item by item per `docs/guidelines/cross_feature_check.md`:

| Scenario | Applicable | Analysis |
|------|--------|----------|
| SuperKernel Python API | No | This design only changes Autofuse's MLIR codegen path; `super_kernel/` untouched, and the Python package and option parsing unchanged |
| SuperKernel C++/AOT API | No | No exported symbols, no `libascendsk.so` change, no struct/enum layout changes |
| Autofuse graph optimization | **Yes (read-only)** | Consumes the partitioner's VF nodes and nested subgraph, **does not rewrite the ASCIR graph**, adds/adjusts no pass, changes no pass ordering. The subgraph is traversed in topological order, keeping results deterministic (red line 5) |
| Autofuse Codegen/Backend | **Yes** | Adds the AFIR region op, phase C.5, and the reg-level lowering; legacy's `vec_func_call` untouched and the fallback path unaffected. Adds backend E2E coverage (multi-node reg-base) |
| AscendC API / Runtime interaction | **Yes** | Adds calls to the `AscendC::Reg` family (in generated code, not host code). No new `rt*` / `aclrt*` calls, no async-copy lifetime issues. The `__simd_callee__` calling-context constraint is guaranteed by `vec_scope` |
| Python/C++ mixed binding | No | `compiler/py_module/` untouched |
| Build and packaging | **Yes (small)** | Porting `AscVF` adds a CMake target under `api/ascendc` or a new directory and wires it into the MLIR-side library dependencies; no `build.sh` parameter changes, no third-party dependencies, no installation path changes. `--no-autofuse` and incremental builds must still work (red line 10) |
| Testing and coverage | **Yes** | lit + UT + E2E CPU per phase; add the red-turning case before implementing |
| Performance and logging | **Yes** | See "Performance". No new high-frequency logs enabled by default |
| Compatibility | No | No external API/ABI, configuration, or artifact-layout changes; the generated kernel text changes affect only this MLIR route's own artifacts |

## Performance

### Compilation Time

- The bridge traverses the subgraph once more: `O(subgraph node count)`, same order as the parent traversal — negligible.
- Phase C.5 adds one pass: it does real work only on modules with `afir.vector_func`; an empty module is one traversal.
- The implementation-selection table grows: Functional Requirement 4's reg-form table is op × dtype, the same order as the existing
  `ImplementationRegistry`; the closeout design estimated ~70% table growth for wiring all 83 SIMT ops, and this design does not touch that table.
- Acceptance stance: after M1 lands, compare the full `check-e2e-cpu` duration once; growth > 5% requires an explanation.

### Execution Performance

- **This is route B's benefit**: intermediate results stay in registers, never touching UB, with the same movement count as legacy.
- The difference from legacy is only the final form (B1 in-place block versus B2 outlined function), and **that bit has been measured away**:
  ccec compiles both forms into the same `.vector.thread` code with item-by-item identical instruction histograms (assumption 1). So
  B1 brings no instruction-level performance difference. **What is unmeasured is the on-board timing**, and whether equivalence still holds on more complex subgraphs.
- The difference from today (whole-graph fallback to legacy): after takeover MLIR produces the kernel, and any performance difference comes from the whole artifact rather than
  the VF segment — existing stance.
- No new kernel launches, no new copies, no new default logs.

### Memory and Artifact Size

- Resident memory: one new dialect and several passes; the size growth of `af-opt` / `libaihac_codegen.so` is decided by the ported
  ~800 lines (IR + `LowerToReg` + `MaterializeLoadStore`), the same order as an existing conversion
  directory.
- Generated kernel size: B1 is **smaller** than today's fallback artifact (no outlined function, no architecture gate).
- UB usage: no increase (the flip side of the reason route A was rejected).

## API Design

### New/Modified API Description

All are **internal APIs** (MLIR dialect / pass / emitter); no external C/C++/Python API changes.

| API | Form | Description |
|---|---|---|
| `afir.vector_func` | An AFIR op with one region, `Variadic<!ascendc.local_tensor>` dst / src lists, and one element-type attribute | AFIR's first region op. The verifier checks only structural constraints (boundary counts matching the yield operands, no nested VF inside the region), **not capability** (capability sits in phase C) |
| `afir.vector_func_yield` | The region terminator op | Its operands are the boundary outputs |
| `createAFIRVectorFuncToAscVFPass()` | The phase-C.5 pass | Mechanical replacement + calling the ported lowering |
| the `ascvf` dialect (ported) | `vf_group` / `load` / `store` / `barrier` / `yield` | Upstream APIs; signatures unchanged when ported; any change is recorded in the file header |
| the reg-form supply query | One new capability-layer question | Source of truth in Functional Requirement 4; no hand-written inventory |

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | Yes | `afir.vector_func` is AFIR's first region op; the ODS form and verifier boundary are recommended for review |
| API description | Whether supplementary documentation is required | Yes | The AFIR stable-ODS documentation gate (`AFIR stable ODS doc gate`) requires new ops to carry documentation |
| API compatibility | Whether behavior is compatible | Yes (backward compatible) | Graphs that fall back today will be taken over; the fallback path itself is unchanged |
| API compatibility | Whether ABI/API is compatible | Not involved | No external export changes |
| API constraints | Whether violations are reported clearly | Yes | The table in Functional Requirement 1 item 2 gives criteria and handling line by line |
| API testing | Whether standalone API cases are required | Yes | lit (op syntax and verifier) + UT (bridge translation) |

## Software Design

### Key Data Structures

| Structure | Lifetime / ownership | Description |
|---|---|---|
| The nested `af::AscGraph` (the VF subgraph) | Held by the impl graph (`AddSubGraph`); the bridge is read-only | Fetched via `FindSubGraph(sub_graph_name)`; **measured to survive candidate narrowing** (assumption 3, four cases `found=yes`) |
| The boundary map `{subgraph index → parent input index}` | Bridge-local | Sourced from `vf_root_input_index`, falling back to `index` when absent; out of range means hard failure |
| The region of `afir.vector_func` | MLIR op ownership | Ops inside the region are managed by MLIR, no manual release |
| The reg-form supply table | Process-resident (same lifetime as `ImplementationRegistry`) | Source of truth in Functional Requirement 4 |

### Key Technologies/Algorithms

- **The boundary semantic conversion** (Functional Requirement 1 item 3): the subgraph's `Load`/`Store` are UB↔register, while the parent graph's
  `afir.load`/`afir.store` are GM↔UB. Mixing these two same-named concepts makes the artifact gain or lose one movement,
  and both compile — so this spot's criterion must be pinned by lit (count-style CHECK, not "one exists").
- **The lane loop's upper bound**: `loop_times = ceil(element_count / (GetVecLen() / sizeof(T)))`.
  Legacy stores `loop_times` in a `uint16_t` (see the generated artifacts); **we must either truncate the same way or validate**;
  whether `uint16_t` suffices for large `element_count` is decided by the merged-axis upper bound.
  **Must be checked before kickoff**: this is red line 3 (integer overflow/flip)'s landing point in this design; "legacy wrote it this way"
  is not a justification.
- Complexity: bridge `O(subgraph node count)`; lowering `O(op count inside the region)`.

### Flow Design

Main flow:

```
Scheduling artifacts (with the VectorFunc node + sibling subgraph)
  → candidate preparation (ATT tiling; already passing today, the backfill difference is inert for in-range cases, see assumption 4)
  → Bridge: afir.vector_func { tile-level AFIR ops }        [Functional Requirement 1]
  → Phases A/B: materialize outside the region, untouched inside   [Functional Requirement 2]
  → Phase C: the region body picks implementations → tile-level ascendc.*  [existing]
  → Phase C.5: → ascvf.vf_group → LowerToReg                [Functional Requirement 3]
       → emitasc.vec_scope { vf_for { the reg-level sequence } }
  → Phase D + emission                                      [existing]
```

Exception flow:

- Capability shortfall (Functional Requirement 4 / the capability kind of Functional Requirement 1): `emitCapabilityShortfall` → whole-graph fallback
  to legacy, silent in the default mode, red in the `strict` mode with `gate=lowering shortfall=yes`;
- Hard failure (the producer-bug kind): `emitError` → red in both modes;
- Rollback/cleanup: an MLIR pattern failure rolls back that pass's rewrites as a whole (existing mechanism); this design holds no resources requiring
  manual cleanup.

### Changes to Submodules

| Directory | Changes |
|---|---|
| `autofuse/mlir/dialect/AFIR/IR/Ops/` | Adds `VectorFunc.td` / `.cpp`: op, yield, verifier, documentation |
| `autofuse/mlir/bridge/ScheduleToAfir/` | The `VectorFunc` branch: subgraph reading, boundary mapping, capability/hard-failure routing (today a single `emitCapabilityShortfall` at `:1087`) |
| `autofuse/mlir/bridge/PlanSelector/` | **Unchanged**: assumption 3 measured that the subgraph survives narrowing; no explicit subgraph move needed |
| `autofuse/mlir/conversion/AFIRToAscendC/` | The phase-B region boundaries of the four passes; adds the phase-C.5 pass and hooks it into `AFIRToAscendCPipeline.cpp` (the phase list and dependency comments change together; that comment is the source of truth) |
| `autofuse/mlir/api/ascendc/` (or a new directory) | Ports `AscVF`'s IR + `LowerToReg` + `MaterializeLoadStore`, adds a CMake target |
| The capability layer (around `Implementations/`) | The reg-form supply question + source of truth/gate |
| `autofuse/mlir/test/` | New lit / UT / E2E CPU cases (see Test Design) |
| `autofuse/mlir/test/probe/` | The probe gains a column as needed; `vf_node_census.sh`'s stance unchanged |

### Error Handling

#### System Errors

- Memory allocation: no new manual allocations; MLIR allocation failures are handled the existing way (exception/abort).
- Files and compilation: no new file operations. Generated code that fails to compile surfaces as an E2E stage-2 compile error,
  locatable by case name.
- Runtime calls: none added.

#### API Errors

- External error codes unchanged: this MLIR route offers callers only the three states "takeover / unsupported / failure"
  (`MlirCodegenStatus`); this design adds no fourth state.
- User-visible messages: diagnostic text per the existing style (`UnsupportedOperation: ...`); one diagnostic must say
  which op / which dtype / which gate.

## Security Check

Checked item by item against `docs/guidelines/编码红线.md`:

| Red line | Conclusion |
|---|---|
| 1 Hardcoded sensitive info | Not involved: no new keys, accounts, addresses, or large arrays |
| 2 External input as index/length/offset validated before use | **Involved**: `vf_root_input_index` / the subgraph `index` / boundary counts all come from graph attributes; all are range-validated before use (the table in Functional Requirement 1 item 2), and out of range means hard failure |
| 3 Integer overflow/flip/division by 0 | **Involved**: `loop_times`'s `uint16_t`, `element_count`'s `uint32_t`, and the lane offset `i * ELEMENT_PER_VECTOR_LENGTH`. The upper bounds must be checked before kickoff (see "Key Technologies/Algorithms" item 2); "legacy wrote it this way" is not a justification |
| 4 Resource release covering exception branches | No new surface: no manual resources |
| 5 Size judged before allocation | Not involved: no new allocations |
| 6 Unspecified evaluation order/UB | Reviewed as usual |
| 7 No unjustified scope expansion | **Explicitly constrained by this design**: legacy's `vec_func_call` untouched, the partitioner untouched, and no drive-by refactoring of ported code |
| G1 API/ABI compatibility | No external API changes |
| G2 No hardcoded chip/platform/framework types | **Involved and gated**: the AFIR/bridge/artifact layers must not contain NpuArch literals; B1 emitting no architecture `#if` exists precisely for this (and is cheaper) |
| G3 Graph rewrites preserve data and control edges | **Involved**: this design does not rewrite the ASCIR graph, but the AFIR side gathers a run of ops into a region — the boundary mapping must cover both data edges and (the subgraph's) execution-order constraints, not just the output tensors |
| G4 Passes with ordering dependencies must state them | **Involved**: phase C.5 must run after implementation selection and AFIR→AscendC (it consumes tile-level `ascendc.*`) and before phase D. This must be written into `AFIRToAscendCPipeline.cpp`'s phase comments |
| G5 Graph-rewrite results must be deterministic | **Involved**: the subgraph is traversed in topological order, not depending on `unordered_map` order or pointer addresses |
| G6 No default mass logging on hot paths | Honored: no new per-node default logs |
| G7 `rt*`/`aclrt*`/AscendC lifecycle | No new host-side calls; the reg API calling context in generated code is guaranteed by `vec_scope` |
| G8 No non-open runtime APIs | Honored: only `AscendC::Reg` from CANN's external headers |
| G9 Python/C++ binding reference counting | Not involved |
| G10 Build scripts must not break incremental/offline builds | **Involved**: after porting the new target, verify the `build.sh --pkg -j 8` path, `--no-autofuse`, and incremental builds |
| G11 Test temporary artifacts not committed | Honored: generated kernels and census artifacts live in `build/` and the docs directory (the tables are manually archived gauge outputs, not build artifacts) |
| G12 Global/static destructors not crossing SOs | No new surface |

## Compatibility Check

- **Script parameters, configuration, installation directories, dynamic libraries, the Python package**: no changes.
- **Existing artifacts**: the kernel text generated by this MLIR route changes (graphs with VF go from "not generated" to "generating a
  `__VEC_SCOPE__` segment"); legacy artifacts are not changed by a single byte.
- **Historical cases**: cases that turn green today by VF fallback will, after takeover, run the MLIR artifact — exactly the goal.
  The regression stance is in Functional Requirement 6: `hard-failure` must not increase by even one case.
- **`AF_ENABLE_MLIR_CODEGEN`**: semantics unchanged (the `0/1/strict` three modes).

## Test Design

### Test Boundary

- **Test entries**:
  - lit: hand-written AFIR (including `afir.vector_func`) → `af-opt --afir-to-ascendc-pipeline`
    → inspect the IR; then `ascir-translate -mlir-to-ascendc` → inspect the C++ text;
  - UT: `test/ut/bridge/` (nested-graph translation, boundary mapping, capability/hard-failure routing),
    `test/ut/conversion/` (phase C.5's replacement and lowering);
  - E2E CPU: `test/e2e/cpu/cases/` gains multi-node reg-base cases, run through
    the `check-e2e-cpu-<name>` target, verifying numerics on the CPU simulator.
- **Test exits**: IR text, the generated C++ text, the CPU simulator's output buffer.
- **Stubbing**: the reg-side SoC name comes from `RuntimeStubV2::aclrtGetSocName`; tiling uses the existing
  `TilingStub`.
- **Verification data**: the output buffer is pre-seeded with a sentinel (not 0), ensuring "not computed" and "computed as 0" are distinguishable.

**Today's reg-base E2E produces not a single VF**: the compute-node counts of the 10 `*_reg_base_*` cases are all 0 or 1
(counted on 2026-10-18), below `kMinVfNodesNum = 2`. So M1's first act is adding a two-node
reg-base E2E case — once added, **it is red today** (VF fallback counts as failure in the strict mode); that is M1's
"thing that turns red".

### Test Case Design

| Test category | Key test item | Test method | Case type |
|----------|------------|----------|----------|
| Function | A two-node reg-base graph (`load → add → abs → store`) numerically correct | E2E CPU with sentinel + element-wise comparison | ST/E2E |
| Function | `afir.vector_func` syntax and verifier boundary (boundary counts matching yield) | lit + UT | UT |
| Function | Subgraph boundary semantics: no GM↔UB movement inside the region; count-style CHECK on the movement count | lit (count-style, not "one exists") | UT |
| Function | Phase C.5 artifact shape: exactly one `vf_for` inside `vec_scope`, with the reg op sequence order matching the subgraph's topological order | lit | UT |
| Function | Each phase's one thing (Cast cross-dtype, Compare→Select, the scalar chain/Duplicate/double loop) | One lit + one E2E per phase | UT/ST |
| Exception | `sub_graph_name` missing / the subgraph not found → hard failure with a named diagnostic | UT | UT |
| Exception | `vf_root_input_index` out of range / duplicate boundary indices → hard failure | UT | UT |
| Exception | An op inside the region without a reg form → **capability shortfall** (not a hard failure), `shortfall=yes` | UT + probe buckets | UT |
| Exception | VF nested in VF → capability shortfall | UT | UT |
| Performance | The full `check-e2e-cpu` duration growth and generated kernel line counts | Manual comparison (once before and once after M1) | Manual verification |
| Compatibility | Default-mode behavior unchanged (fallback still silent), legacy artifacts verbatim unchanged | The legacy takeover table + full legacy ST | ST |
| Cross-feature | The reg-side 200-case takeover table: `takeover` increases, `hard-failure` does not | `legacy_takeover_table.sh` | ST/E2E |
| Cross-feature | The VF census's 110 figure unchanged (it measures the legacy side, unrelated to this design) | `vf_node_census.sh` | ST |
| Cross-feature | The probe's `DRIFT` bucket still 0; the 40 diamond cases start showing `ok` | `af-capability-probe --reg-base --topo` | Manual verification |

Mutation verification (mandatory per phase): short-circuit that phase's criteria, rebuild, and confirm **only that phase's cases turn red**. When no case turns red, classify under
"blind spot / redundancy / conservative boundary" and handle accordingly; do not delete it as redundancy by default.

### Test Commands

```bash
bash ./mlir-test.sh
```

```bash
make -C build -j 6 check-e2e-cpu-load_add_abs_reg_base_store_256x128
```

```bash
bash autofuse/mlir/test/probe/legacy_takeover_table.sh -R '_v2$' -j 6 > /tmp/takeover-reg.txt
```

```bash
bash autofuse/mlir/test/probe/vf_node_census.sh -t autofuse/mlir/docs/development/2026-10-17-legacy-takeover-table-reg.txt
```

Expected: all four `mlir-test.sh` targets (`check-ut check-lit check-st check-e2e`) green;
the new E2E cases numerically all correct; the takeover table's `takeover` increasing per phase with `hard-failure` unchanged;
the census still 110 / 90.

**Mode-switch reminder**: the takeover table and census need the legacy ST mode
(`bash scripts/test/run_autofuse_test.sh -s -m backend --enable-mlir -j 6`),
and after running, deleting `build/CMakeCache.txt` returns to the MLIR mode.

## Acceptance Criteria

Before kickoff (**all four completed on 2026-10-18**; conclusions and gauges in "Assumptions and Dependencies"):

1. ~~Emission form settled~~ → **B1**. On ccec (dav-c310) both forms compile with item-by-item identical instruction histograms;
   rerun: `bash autofuse/mlir/test/probe/vf_emission_form/run.sh [--device]`.
2. ~~The vendored drift inventory~~ → No blockers. 195/216 verbatim identical, the `AscVF` dependency surface all one-way additions,
   all 85 referenced symbols present, and the op-building style needs 1 wrapper + 14 call sites changed.
3. ~~The VF subgraph survives candidate narrowing~~ → It survives; four cases measured `found=yes`, and the narrowing point **needs no change**.
4. ~~The ATT backfill difference~~ → The difference is real (legacy kernels run ATT after, MLIR the reverse), but inert within range:
   of 141 VF-containing kernels only 2 take the double-loop branch, both `indirect_load_*`.

**M1 acceptance results (2026-10-19, all met)**:

| Acceptance item | Result |
|---|---|
| The new two-node reg-base E2E case is numerically all correct and was red before implementation | `load_add_abs_reg_base_store_256x128`: before implementation it reported a capability shortfall at the VF gate; now all 32768 elements compare correct one by one on the CPU simulator (output pre-seeded with the sentinel `-12345.0f`) |
| lit pins the boundary semantics and artifact shape (count-style CHECK) | `afir-vector-func-reg-base.mlir` (4 register declarations, exactly 1 lane loop, 2 `LoadAlign` / 1 `StoreAlign`, not a single `afir.load` / `afir.store` left) + `afir-vector-func-unsupported.mlir` (three capability-shortfall cases) |
| The reg-side takeover table: two cases become `takeover`, `hard-failure` not increasing | takeover 3 → 5 (exactly `add_abs_test` / `div_abs_test`); **hard-failure 79 → 66** with zero cases worse, see `2026-10-19-legacy-takeover-table-reg-m1.txt` |
| The probe's `DRIFT` bucket is 0 | 0; `FAILED` also 0. Of the four diamond topologies' 40 cases, 20 (T5d / T5e) turn `ok`, the other 20 (T5 / T5c) fall back cleanly, with one new bucket `vector func: no register-form lowering` |
| Mutation verification: after short-circuiting M1's criteria only M1's cases turn red | Delete the `abs` row of the op table: among lit's 209 cases only `afir-vector-func-reg-base` turns red, M1's E2E turns red, and the two control cases (`load_neg_reg_base_store` / `load_add_store`) stay green; restoring the row restores the green |
| `check-ut` / `check-lit` / `check-st` / `check-e2e` | All green |

**Two capability criteria added along with M1** (neither is VF's business; they are drifts that the VF gate had been shielding until now):

1. **A dtype outside AFIR's supply table** reports a capability shortfall (`InitializeTensorValue`). Previously the bridge could name
   dtypes like bf16, but what blocked them was the op ODS's type domain — a verifier failure, i.e. a hard failure.
2. **When the scheduled movement's runtime indices cannot be resolved**, the capability layer also answers "unsupported" (`scheduledTileIndicesAvailable`,
   sharing one criterion with the pattern). Previously the capability layer answered "supported" while the pattern reported `failed to legalize` — exactly
   the form the probe's DRIFT bucket watches.

Together these two turn 13 previously hard-failing graphs into clean fallbacks. **They are mandatory for M1**: without them, the takeover table's
hard-failure would rise from 79 to 89 (measured) — turning graphs that could have fallen back red.

**M2 acceptance results (2026-10-19, met)**:

| Acceptance item | Result |
|---|---|
| The new cross-dtype reg-base E2E case is numerically all correct and was red before implementation | `load_cast_abs_cast_reg_base_store_256x130` (half → cast f32 → abs → cast half → store): before implementation it reported a capability shortfall at the "boundaries mixing element types" criterion; now all 33280 elements compare **equal** one by one on the CPU simulator (all values exactly representable in half, so no approximate comparison), with the output pre-seeded by the sentinel `half(-12345.0f)` |
| lit pins the three extra cross-dtype things | `afir-vector-func-reg-base-cast.mlir` (lane width `UpdateMask<float>`, the two dists' enum values and emitted names, two different traits for the round trip, and each of the four register declarations' dtype) + `afir-vector-func-unsupported.mlir` extended to five cases |
| The reg-side takeover table: `takeover` increases, `hard-failure` **not increasing** | `cast_abs` / `cast_abs_float16_float` go from `fallback` to `takeover`; extrapolated over the full table, takeover 5 → 7, hard-failure 66 → 66, fallback 127 → 125. See "why only 6 cases were measured" below |
| The probe's `DRIFT` bucket is 0 | Under `--reg-base --topo`, both `DRIFT` and `FAILED` are 0; the bucket table is row-for-row identical to M1's (none of those 140 graphs has a cast entering VF — **it should not change**) |
| Mutation verification: after short-circuiting M2's criteria only M2's cases turn red | Each of the three criteria once, two verified numerically: (1) reverting the criterion to M1's "same element type throughout" → only `afir-vector-func-reg-base-cast` and `afir-vector-func-unsupported` turn red in lit (the other 208 cases green), M2's E2E turns red, and M1's lit and E2E stay green; (2) emitting neither dist → `element 1` is already wrong on the CPU simulator; (3) lane width taken from the destination → **the first lane pass's 64 elements are still all correct**, with errors only from `element 64` on |
| `check-ut` / `check-lit` / `check-st` / `check-e2e` | All green (lit 210/210, 0 FAILED throughout) |

**Why only 6 cases were measured** (the stance; next round's retest follows it): in M1's baseline table **only 6 cases have a primary cause at the VF lowering layer**
(`cast_abs`, `cast_abs_float16_float`, `abs_uint8`, `relu_uint8`, `load_brc`,
`load_compare_where_store`), while the other 194 sit at earlier gates M2 did not touch at all
(candidate-preparation, the dtype supply table, the bridge's node types, cube-fusion). And M2's capability criteria are
a **strict relaxation** of M1's — graphs M1 accepts pass every criterion under M2 with artifacts verbatim unchanged (M1's lit staying green as-is is the evidence of this
). So new hard failures could only appear among those 6 cases; the 194 others hold M1's values by construction, needing no rebuild or rerun.
Measured, those 6 cases' `hard-failure` is 0. **Running the full set is only needed to refresh the `fallback` primary-cause distribution**; that is not an acceptance item.

The remaining two cases' assignment: `load_brc` reports `afir.mul` (M4) and `load_compare_where_store` reports `afir.eq` (M3),
both honest statuses; `abs_uint8` / `relu_uint8` are stuck on **the bridge's VF boundary dtype whitelist**
(`ScheduleToAfir.cpp`'s `isModeledDtype`, hard-coded by M1 to `float32 || float16`) and **never reach the layer this phase changed**
— see the paragraph below.

**The 2 uint8 cases do not belong to M2, and the cause is not VF (measured 2026-10-19; the experiment has been reverted)**:

The primary cause of `abs_uint8` / `relu_uint8` is the bridge's VF boundary dtype whitelist
(`bridge/ScheduleToAfir/ScheduleToAfir.cpp`'s `isModeledDtype`, hard-coded by M1 to
`float32 || float16`), so they **never reach the layer this phase changed**. Opening the whitelist to
`+ uint8 + int16` was measured once; both cases became **hard failures**, with the same diagnostic:

```
error: 'afir.store' op transfer source and destination must have the same element type
```

So the real blocker is **`afir.store` not modeling dtype-switching movement**, unrelated to VF — the same diagnostic in M1's baseline
already hard-failed two other cases (`sign_uint8`, `uint8_logical_not`). Opening the whitelist merely flips an existing gap from
"clean fallback" to "red": the takeover table's hard-failure would go 66 → 68. This is exactly the form the comment M1 wrote on that whitelist
warns about, so **the whitelist stays as-is**.

A reading note: this also undermines the phasing table's M2 row claim "covering both uint8 sides". What M2 actually won is
the two cases `cast_abs` and `cast_abs_float16_float`; `abs_uint8` / `relu_uint8` wait for
the "movement may switch dtype" item, which is neither in VF's range nor in the 2026-10-16 design's Functional Requirement 3
(the dtype supply table) — **it is a third thing**, recommended as a separate item whose criterion is that `afir.store` diagnostic above.

**M3 acceptance results (2026-10-27, all met)**:

| Criterion | Measured |
|---|---|
| The new reg-base E2E case is numerically all correct and was red before implementation | `load_eq_where_reg_base_store_256x128` (four-way fetch, `eq` compares the first two, `where` selects between the last two): all 32768 elements compare **equal** on the CPU simulator (all values exactly representable in float), output pre-seeded with the sentinel `-12345.0F`; before implementation (short-circuiting this phase's criteria) it was red at `'afir.eq' has no register-form lowering` — verbatim the same as that case's first diagnostic on the takeover table |
| lit pins the boundary semantics and artifact shape with count-style CHECK | `afir-vector-func-reg-base-predicate.mlir`: 5 `= ascendc.reg_tensor` + 1 `= ascendc.mask_reg` (two `IR-NOT` sealing the declaration block), 4 `load_align_reg`, 1 `store_align_reg`; `compare_reg`'s destination and `select_reg`'s mask are **bound to the same SSA value** (`%[[PRED]]`); the CPP segment pins `Reg::Compare<float, AscendC::CMPMODE::EQ>` and `CPP-NOT: Reg::Duplicate`. On the rejection side, `afir-vector-func-unsupported.mlir` gains two cases (a predicate consumed as a value, a condition that is not a predicate), each violating exactly one |
| The reg-side takeover table: takeover increases, hard-failure not increasing | See the M4 row below (M3 / M4 measured together over the full 200 cases once) |
| The probe's `DRIFT` and `FAILED` are both 0 | Neither bucket exists on either side (reg 1380 lines, mem 1381 lines). **And verbatim unchanged**: a line-by-line diff against the version with this phase's criteria short-circuited is 0 lines — none of the probe's 2761 lines of graphs contains a comparison / selection, so this phase **should not** move it; that is the expected result, not "no effect" |
| Mutation verification: after short-circuiting this phase's criteria only this phase's cases turn red | Each of the three once, two verified numerically: (1) deleting those two op-table rows → among lit's 215 cases only `afir-vector-func-reg-base-predicate` and `afir-vector-func-unsupported` turn red, this phase's E2E turns red, and M1 / M2's three E2E cases (`load_add_abs` / `load_cast_abs_cast` / `load_abs_neg`) stay green; (2) swapping `Reg::Select`'s two-way candidates → **lit all green** (the text shows nothing wrong), with `element 0` already wrong on the CPU simulator; (3) passing the lane-liveness mask as Select's condition → that lit case turns red (the `%[[PRED]]` binding gives it away), with numerics wrong from `element 1` on |

**M4 acceptance results (2026-10-27, all met)**:

| Criterion | Measured |
|---|---|
| The new reg-base E2E case is numerically all correct and was red before implementation | `load_mul_abs_reg_base_store_256x128` (`abs(x*y)`): 32768 elements equal one by one, output pre-seeded with the sentinel; before implementation it was red at `'afir.mul' has no register-form lowering` — verbatim the same as `load_brc_test`'s first diagnostic on the takeover table |
| lit pins | **This row has no lit, a deliberate blind spot** (the same rule as the `afir.neg` row): filling in a wrong API shows nothing wrong in the IR or the C++ text, so the criterion can only be numerical. On the lit side, what changed is the first case of `afir-vector-func-unsupported.mlir` (`afir.mul` -> `afir.sub`) |
| The reg-side takeover table: takeover increases, hard-failure not increasing | All 200 cases re-measured once (`2026-10-27-legacy-takeover-table-reg-m3-m4.txt`): takeover **67 -> 69**, fallback 120 -> 118, **hard-failure 11 -> 11 unchanged**, out-of-scope 2 -> 2; 0 unlabeled rows. **Case-by-case comparison: only 2 of the 200 rows changed** (`load_compare_where_store_test` to M3, `load_brc_test` to M4); the other 198 rows' four columns are verbatim unchanged, with **0 cases worse** |
| The probe's `DRIFT` and `FAILED` are both 0 | Same as the M3 row (this phase adds one op-table row only, and none of the probe's graphs has a `mul` entering VF) |
| Mutation verification: after short-circuiting this phase's criteria only this phase's cases turn red | Delete the `afir.mul` row → **only this phase's E2E case turns red** (the diagnostic is exactly `'afir.mul' has no register-form lowering`), lit stays 215/215 green, and M1 / M2 / M3's four E2E cases stay green |

**The "measure only 6 cases" stance was not carried over this round; the full 200 cases were measured instead**, for two reasons:

- This phase's criteria **are** a strict relaxation of the earlier phases', which must be re-argued and can be: the two new rejection criteria M3 adds
  (the predicate's provenance / consumption) trigger only on ops **that have a row in the table**, while before M3 `eq` / `where` were not in
  the table at all and were rejected wholesale; for `RegOpResult::kValue` rows, `computeElementType()` returns the result element
  type, verbatim the same value as before the change. So graphs M1 / M2 accepted pass every criterion under M3 / M4 too.
  **Two independent corroborations**: M1 / M2's lit staying green as-is; both probe sides' 2761 lines verbatim unchanged.
- But the premise of the "measure only 6 cases" stance was **a full-scale baseline of the same stance from the previous round**, which the
  2026-10-27 C1 rescreen happened to provide (same gauge, same environment, HEAD content). With the baseline in hand, a full run is cheaper than extrapolation
  (about 35 minutes at remote concurrency 24), and it answers "0 cases worse" in one stroke. **So the stance did not get stricter; the baseline just happened to be in hand.**

M1 acceptance:

4. The new two-node reg-base E2E case is numerically all correct on the CPU simulator and was red before implementation;
5. lit pins the region's boundary semantics and artifact shape (count-style CHECK);
6. The reg-side takeover table: `add_abs_test` / `div_abs_test` go from `fallback` to `takeover`,
   with `hard-failure` not increasing;
7. The probe's `DRIFT` bucket is 0;
8. Mutation verification: after short-circuiting M1's criteria only M1's cases turn red.

M2–M4 acceptance: each phase per Functional Requirement 5's case list, with the same four items (case red first, lit pinned, takeover-table change,
mutation verification). **"After completion all 17 cases become takeover" no longer holds**: those 17 were the 2026-10-18 count,
re-measured to 8 on 2026-10-26 and to 7 on 2026-10-27 (3 of them out of scope); after M1–M4 only 2 cases still have their primary cause at
the VF layer, both assigned to the newly established M5.

Invariants throughout:

9. Legacy artifacts verbatim unchanged and default-mode fallback behavior unchanged;
10. The VF census still 110 / 90 (a change would mean something that should not be touched was touched);
11. No SoC / NpuArch literals in the AFIR/bridge/artifact layers (checked automatically by the gate);
12. This document gains one measured record after each phase lands;
13. After VF is wired, compare MLIR's and legacy's tiling once on `indirect_load_store_test` to confirm assumption 4's
    backfill difference has not spread into range (it is inert today because only 2 cases hit that branch).

---

### Design Document Check Results

- [x] **Cross-feature impact**: filled in per `cross_feature_check.md`'s ten items (see "Cross-Feature Impact").
  Four apply: Autofuse graph optimization (read-only consumption, no graph rewriting), Autofuse Codegen/Backend (the main change surface),
  AscendC API/Runtime interaction (generated code adds `AscendC::Reg` calls, no host-side runtime calls), and
  build and packaging (the ported target's CMake). The two SuperKernel items, Python binding, and compatibility are not applicable, with reasons given.
- [x] **Coding red lines**: checked one by one per `编码红线.md`'s 7 general items + Graph-autofusion's 12 (see "Security Check").
  Four are involved with solutions: red line 2 (graph attributes validated before use as indices), red line 3 (`loop_times`'s `uint16_t`
  upper bound must be checked; legacy's style is not a justification), G2 (the layer gate; B1 emits no architecture `#if`), and G3/G4/G5
  (gathering into a region must cover execution order too, phase C.5's ordering dependency written into the phase comments, and the subgraph traversed in topological order).
- [x] **Test design**: UT (bridge translation / capability routing / phase C.5), lit (op syntax, boundary semantics,
  artifact shape with count-style CHECK), E2E CPU (numerics with pre-seeded sentinels), gauge regression (takeover table / census / probe),
  with one red-turning case + one mutation verification per phase. It is recorded that today's reg-base E2E produces not a single VF, and M1 must
  first add a multi-node case.
- [x] **Performance evaluation**: compile time (bridge `O(subgraph node count)`, one new pass, the implementation registry untouched),
  execution (intermediate results staying in registers is this route's benefit; the B1/B2 register-allocation difference cannot be verified in this environment and is listed as to-be-confirmed),
  and artifacts and memory (no UB usage increase; the generated kernel is smaller than the fallback artifact).
