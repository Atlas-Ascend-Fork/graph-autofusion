# AFIR Op Completion: elementwise Slice Development Plan

> 2026-09-17 · pending review · upstream: [AFIR DSL Architecture Refactoring Design](2026-09-09-afir-public-dsl-architecture-design_en.md) 5.7 remaining item 2
>
> This document is organized as a development plan and does not follow the repository's design document template (confirmed). If the review template is needed, produce a separate one.

## Goals

Open up the complete chain of the elementwise family from AscGraph to the AscendC kernel, and consolidate three foundations
(tmp buffer, extension API supply, and platform difference convergence) for reuse by the five follow-up families
reduce / concat / split / gather / cube / layout transform.

Today, the only compute-transfer ops that the MLIR path can run end to end are **Add / Load / Store**,
plus BlockId / TilingParam / the three sync primitives.

---

## Decided Items

1. **Slice by family**, elementwise first. The family division adds the 7th kind "layout and transfer transforms" (Transpose /
   Pad / RemovePad / Ub2ub); `MaskedFill` belongs to elementwise; `Scalar` / `ScalarData` /
   `IndexExpr` are elementwise's scalar-source subfamily, without which only tensor⊕tensor can run.
2. **Platform differences sink into lowering; upper layers are unaware**. The AFIR op set takes the v1 ∪ v2 union (176 ops),
   not a generation baseline.
3. **ATT does not migrate**. PlanSelector and host tiling continue on legacy.
4. **Keep using TQue**; do not change the queue model in the short term.
5. **VectorFunc / Micro / SIMT scalar paths are shelved** (reg-based only).
6. **The tmp buffer's size does not enter AFIR**; it only references the `b{id}_size` field produced by ATT.

---

## Verified Facts

These took effort to verify; do not verify them a second time.

### Coverage on Both Sides

| Stage | Full set | Passes today | Criterion location |
|---|---|---|---|
| AscGraph → AFIR (producing buffer forms) | v1 86 / v2 172 `REG_ASC_IR` with codegen impls | **4**: Load / Store / Broadcast / Add | `AfirBuilder.cpp:67` `isBufferFormOperationSupportedImpl` |
| AFIR dialect | — | 57 ODS ops, only 4 in buffer form | `dialect/AFIR/IR/Ops/*.td` |
| AFIR → AscendC | AFIR 57 | **3** compute-transfer + 5 auxiliary | `RegisterAscendCImplementations.cpp:31` |
| AscendC → C++ | about 415 ops in the `ascendc` dialect | about 252 with emitters | `api/ascendc/lib/Target/AscendC/` |

- The 13 entries of `AFIR_BRIDGE_OPERATION_REGISTRY` are a **tensor-form legacy path**; the production path
  `ScheduleToAfir.cpp:721` unconditionally sets `buffer_form = true`, so the real whitelist is 4.
- **`Broadcast` is a dead end**: it is in the bridge whitelist, and `conversion/` has no pattern for it at all.
- Of the 35 ops in `Elementwise.td`, **only `afir.add`** is in buffer form; together with `Cast` /
  `Select` / `Where`, **37** forms must be migrated.

### elementwise Family Size

| | Count | Description |
|---|---|---|
| Shared by both platforms | **47** | 18 unary + 21 binary + 4 ternary + 1 Broadcast + 3 scalar sources |
| reg-based only | **81** | Sin/Cos/hyperbolic, Bessel/Chebyshev/Hermite/Legendre polynomials, the rounding family, Log2/Exp2, and so on |
| Missing in AFIR ODS | 5 | Axpy / ClipByValue / IsInf / MaskedFill / Remainder (shared part) |

### Platform Differences Have Only Four Grades (measured in E0-1)

The criteria are whether the three items "API name / extension header key / tmp required" agree across the two implementations.
Per-op details are in [ascir_op_lowering_matrix.md](../guides/ascir_op_lowering_matrix_en.md).

| Grade | Meaning | elementwise count | Landing |
|---|---|---|---|
| **D0** | All three agree and no extension header is needed | **9** | One implementation, zero platform code |
| **D1** | All three agree, both sides reference **the same** extension header key | **5** (Add / Axpy / Mul / Maximum / Minimum, all `scalar_*.h`) | One implementation + one include |
| **D2** | At least one of the three differs | **33** | Two implementations + two stable ids |
| **D3** | Registered on only one side | 0 (shared part); all 81 reg-only ops are here | ODS takes the union; implementations are registered by supply |

**D2 accounts for 70% of the 47 shared ops, and every D2 difference involves extension headers** — this is the measured basis for putting E0-2
before all op waves, not an estimate. Distribution of difference sources: all three of API name + extension header + tmp differ for 17 ops,
only the extension header differs for 10, API name + extension header for 4, and extension header + tmp for 2.

**The extension headers' key space is global and disjoint**: mem-side `xxx.h`, reg-base-side `xxx_reg_base.h`,
and another batch for cube; all three register into the same `AscendCApiRegistry` singleton
(`ascendc_api_registry.cpp:218` / `ascendc_reg_base_api_register.cpp:402` /
`ascendc_cube_api_register.cpp:105`). **So the "header name → header text" lookup does not need to know the platform**;
the header name itself is the discriminator — this simplifies E0-2's layer 3.
A few reg-side ops deliberately reuse mem's headers (`Add` → `scalar_add.h`, `Axpy` → `axpy.h`),
which is exactly where D1 comes from.

Three disciplines: no platform name in stable ids; `ImplementationKind` does not add `RegBase`
(it is the **target language** axis; both mem/reg are AscendC); `TargetFeature` is named by API supply family.

**One emitter trap**: the convention of `GetApiName()` is a bare name, but `Maximum` / `Minimum`
return `"AscendC::Max"` / `"AscendC::Min"` — with a namespace prefix. The emitter cannot unconditionally concatenate
`AscendC::`. This is a direct input to E0-5's namespace decision.

The three layers `dialect/AFIR/`, `bridge/`, and `artifact/` today already have **zero hits** for soc literals and `NpuArch::`
— the gate prevents regression; it is not a cleanup to be done first.

### Current State of Extension APIs

- Two header sets: mem-based `autofuse/ascendc/api/` has **46**; reg-based
  `autofuse/v35/ascendc/api_regbase/` has **95**. The functions are in the **global namespace**:
  `XxxExtend` (`AbsExtend` / `BitwiseAndExtend` / `IsnanExtend`).
- Legacy **inlines** the whole header text into the kernel source (`codegen_kernel.cpp:3729` +
  `AscendCApiRegistry`; at build time `sed` converts the header into a raw string).
- This section records the state at design time. Currently `DataCopyPadExtendOp` has declared `datacopy.h` through
  `ApiExtensionOpInterface`, collected by `AddKernelIncludes`;
  `TargetFeature::DataCopyPadExtend` is available on both V2201/V3510.
- The `*Ext` ops in the `ascendc` dialect (`is_nan` / `bitwise_and` / `where_extend` /
  `cast_extend` / `axpy_extend` ...) **are empty shells with declarations but no emitters**: none is in
  `Translation.cpp`'s dispatch table; the apiName parts do not match (`is_nan`→"IsNan" vs the actual
  `IsnanExtend`); no emitter consumes the `AscFunc` trait, and nobody has solved the global / `AscendC::` namespace
  question. **There is no `abs_extend` op.**

### The tmp buffer Data Chain

**Scale**: of the 47 shared elementwise ops, **34** need tmp on the mem side and only 15 on the reg side
(measured in E0-1). That is, the tmp buffer is not an exception of a few ops but the norm of the mem-based path,
and the form decided in E0-5 will be reused by 70% of the ops.

| Stage | Location | Output |
|---|---|---|
| Compute | `v1_ascir_codegen_impl.h::CalcTmpBufSize` → `ascir/reg_func/*.cpp` | `TmpBufDesc{Expression size; int64_t life_time_axis_id;}` |
| Persist | `buf_que_allocator.cpp:402` `GetAndSetNodeTempBuffer` | `node->attr.tmp_buffers[i].buf_desc` |
| Allocate id | `mem_reuse_manager.cpp:342` `AllocTmpBuffGroup` | `tmp_buffers[i].id`, **reusable across nodes**, sharing the id space with ordinary buffers |
| Aggregate pass 1 | `buf_occupy_expr.cpp:124` | `container_exprs["b{id}_size"] = max(Σ within each node)`, no lower bound |
| Aggregate pass 2 (overwrites) | `asc_graph_ub_expr_builder.cpp:277` ← `gen_model_info.cpp:204` | The same-named key is rewritten to `max(Σ, 8192)`; **the 8 KB lower bound enters the final value in this pass** |
| Host landing | `tiling_data_generator.cpp:535` | Generates `SetB{id}Size(tiling_data)` item by item |

- Both sides name it `"b" + id + "_size"`, character-for-character identical to MLIR's `MakeBufferSizeName`;
  the overridable `attr.buf.name` has **zero write points repo-wide**, so no naming fork exists.
- **The bridge can get it**: `CollectTmpBufferLifetimes` (`ScheduleToAfir.cpp:755`) is already reading
  `id` and `life_time_axis_id`; `size` is an `af::Expression`, and the ready-made `ExprStr()` can convert it.
- **But do not move the size**: the single-node expression is neither the actual allocated value (missing one max and the 8 KB lower bound),
  and the aggregation convention lives in the non-migrating ATT. Reference `b{id}_size` with
  `#afir.buffer_desc<size_from_resource = true>` — the comment at `CanonicalResources.cpp:288` has already hard-coded this rationale.
- Edge case: `AddTmpBuffer` skips tmp entries with `!HasPrintableExpr(size)`
  (`asc_graph_ub_expr_builder.cpp:270`), and such ids cannot get the lower bound. Existing legacy behavior,
  not fixed in this slice.

### The Form of the tmp buffer in AFIR

```mlir
%s = afir.tiling_param "b7_size"
%tmp = memref.alloc(%s) {
  afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 7,
                                       size_from_resource = true,
                                       alignment_bytes = 32,
                                       life_time_axis_id = 1>
} : memref<?xui8, #ub>

%y = afir.isnan %x outs(%dst) tmp(%tmp) { ... }
```

- **tmp is an optional operand, not an attribute**: who uses it and how long it lives are use-def facts.
- **The element type is fixed to `ui8`**: on the AscendC side it is just `LocalTensor<uint8_t>`, and the called API does the
  `ReinterpretCast` itself (`ascendc/api/isnan.h:52`).
- **The dynamic dimension is `b{id}_size` itself** — honest, and it shares the same
  `afir.tiling_param` with `InitBuffer`. It incidentally resolves what the comment at `AfirBuilder.cpp:392` complained about:
  "writing the lie `arith.constant 1`".
- **`memref.alloc` is built in the bridge**, at the same place as ordinary buffer intermediates
  (`AfirBuilder.cpp:425` `makeBufferDestination`). Rationale: only `FusedScheduledResult` has the id and lifetime;
  building it in lowering would amount to falling back to a flat attribute like `afir.tmp_buffer_ids`;
  and a kernel in AFIR form must be able to show how much on-chip memory it occupies (C1/C3).
- **MemoryAllocate needs not one line of change**: no `slot_count` / `queue_depth` →
  `isCanonicalQueueResource` judges it a buffer → collected into `bufferIds` → append `b{id}_size` →
  bound back by `materializeResourceSize` → `TBuf` + `InitBuffer`. `life_time_axis_id` is also
  already in `CanonicalGroupKey`.
- **By-product**: the func-level flat attribute `afir.tmp_buffer_ids` can be deleted entirely,
  together with the special case at `GenTilingData.cpp:86`. **Done** (rectified before merge), but **not** in the way envisioned here,
  "letting GenTilingData read the allocs along use-def" — `AFIRMemoryAllocate` had already deleted those allocs before it.
  Instead, the bridge merges the tmp buffer ids into `afir.buffer_ids` when collecting: the same id space and
  the same `b{id}_size` set; after merging the tables, that special case disappears naturally.

---

## E0: Five Steps

E0-1 blocks the other four; E0-2 / 3 / 4 are mutually independent, and doing them in the order below is the least effort; E0-5 is the integration point.

### E0-1  Per-op Comparison Table  **Completed**

`tools/af-mlir-tools/scan_ascir_op_lowering_matrix.py` extracts, for every op in
`v1_ascir_codegen_impl.h` / `v2_ascir_codegen_impl.h`, its
**API name / extension header / tmp computation function / scalar input constraints** (parsing `REG_ASC_IR` → impl class,
including single-inheritance backtracking and the union of multi-branch returns), and outputs
[ascir_op_lowering_matrix.md](../guides/ascir_op_lowering_matrix_en.md) and the same-named `.csv`.
176 ops in total, of which 47 are elementwise.

Three conclusions that changed the follow-up plan:

1. **The extension headers' keys are globally unique; the provider needs no platform binding** (see above), simplifying E0-2's layer 3.
2. **D2 accounts for 70% and all involve extension headers** → E0-2 sits on the critical path of 33 ops and must be done first.
3. **E1's originally planned composition was wrong**: Sub is D2 and needs tmp on the mem side, while Mul / Maximum / Minimum are
   D1. The cheapest first wave is actually the 8 D0 ops that need no tmp on either side (see E1).

The script also does two QA items: ops referencing unregistered header names (result: none; all header references resolve in the three registers),
and abnormal API name spellings (result: `Maximum` / `Minimum` carry the `AscendC::` prefix,
and `VectorFunc` has no API name, only `VfCall` — the latter is the shelved VF fusion, as expected).

Exit (achieved): the table is in the repository; the script can be re-run. Consistency with the later implementation registry is cross-checked by UT.

### E0-2  Extension API Supply Channel  **Completed**

Three layers separated:

- **Layer 1 (IR expresses only the dependency)**: the `ascendc` dialect adds
  `AscendCApiExtensionInterface::getExtensionHeader()`; ops needing extension headers declare it.
  Delete the hardcoding at `Translation.cpp:76`.
- **Layer 2 (collect and deduplicate)**: on top of the existing 5 fixed includes, `AddKernelIncludes.cpp`
  walks the module, collects per the declared op interface, and appends `emitc.include` in **lexicographic order**. After this layer, LIT sees a clean
  `#include "isnan.h"`.
- **Layer 3 (content assembly)**: `AscendCApiExtensionProvider`
  (a `function_ref<StringRef(StringRef)>`), injected by `CodegenOrchestration`.
  **It is one flat "header name → header text" table, with no platform branching** — E0-1 found that the three registers
  (mem / reg-base / cube) register into the same `AscendCApiRegistry` singleton with disjoint key spaces,
  so the header name itself is the discriminator; platform selection is already completed at layer 1 (which implementation is chosen → which header name is declared),
  and branching again at layer 3 would be duplication. Both tables are already compiled into the legacy binary;
  **no new build artifacts and no packaging changes**. standalone / LIT do not inject, and includes are kept as is.

**Why it comes before the ops**: `datacopy.h` / `DataCopyPadExtendOp` is already a ready verification case;
the channel can be proven without any new op; conversely, any D2 op must wait for this channel.

**ADR-E1**: choose "inline text" over "ship headers with the package + `-I`", because the latter would require `CodegenResult`
to carry multiple files (`kernel` is a single string today) and a change to `ascendc_compile.py`. **Overturn condition**:
once `CodegenResult` is extended to multiple files for other requirements, switch to writing the headers into `{temp_dir}/device/`
(device compilation already carries `-I {temp_dir}/device`); at that point only layer 3 changes.

Incidentally add the three-layer zero-hit gate (soc literals + `NpuArch::`) to
`scripts/check_platform_agnostic_layers.sh` (currently zero hits; verified with a planted marker that it turns red).

Landing: the added API is `ApiExtensionOpInterface`; the header name is generated by ODS's `ApiExtensionHeader<"x.h">` into a static method; layer 3 is `artifact/KernelSource/Emit/ApiExtensionInliner`, which replaces the whole `#include "x.h"` line (including the newline) with the header text, keeping it as is when not found.

Exit (achieved): the `ApiExtensionInlinerTest` UT; `afir-api-extension-include.mlir` cross-verifies with two `--target`s that `datacopy.h` appears only on the reg-base side.

### E0-3  ODS Foundation  **Completed**

- The three `AFIR_Bufferizable*OpBase` gain `Optional<MemRefOf<[UI8]>>:$tmpBuffer`;
- Adds `AFIR_BufferizableTernaryOpBase`;
- The three elementwise wrapper classes (unary / binary already exists / ternary) centrally carry
  "broadcast-compatible result shapes" and "inputs and results may differ in dtype";
- `inferElementwiseShape` is the single inference function, shared by the verifier and `inferReturnType*`
  (the exemplar is `Reduce.cpp`'s `inferReduceShape`).

The tmp buffer's form: an optional **trailing** operand, typed `memref<?xui8, #afir.space<ub>>`,
with the extent taken from the canonical resource name `b{id}_size`. AFIR computes no sizes itself, and MemoryAllocate need not change.
Operands therefore split into three sections `inputs | destinations | tmpBuffers`, with section lengths derived at the single point
`afir::getOperandPartition` — the verifier, descriptor counting, canonical
binding, tie queries, and PipelineSync all cut these three sections; deriving each separately would be five off-by-ones.

**Deviation 1**: `AFIR_BufferizableUnaryOptionalResultOpBase` (Load / Store) does not add
`tmpBuffer`. The transfers of both API families need no tmp buffer; adding it would only leave a door open for an impossible form;
a comment in the code explains this.

**Deviation 2**: `AFIRDestinationStyleInterface::getNumTmpBuffers` is a **required** method, with no
default implementation. When a default implementation is given, `DeclareOpInterfaceMethods` does not route to the op's own definition,
and the return value silently becomes 0; after making it required, a missing definition is a link error.

Exit (achieved): `afir_tmp_buffer_roundtrip.mlir`; zero behavior change for `afir.add` / `load` / `store` /
`broadcast`.

### E0-4  bridge registry Gains the Form Column + Scalar Sources  **Completed**

- `AFIR_BRIDGE_OPERATION_REGISTRY` gains a "form" column; one table simultaneously drives tensor construction,
  buffer construction, and bridgeable mapping export; delete the `StringSwitch` hardcoding in `isBufferFormOperationSupportedImpl`.
- The `UnsupportedOperation:` text no longer enumerates the four op names (it would go stale).
- Incidentally fix the hardwired four-way op name chain in `buildBufferNodeOp` (defaulting to `afir.add`,
  so `Abs` was built as `afir.add`); change it to the registry-driven `afirOperationNameFor`,
  which errors directly on unknown node types.

**Deviation 3**: `Scalar` / `ScalarData` / `IndexExpr` are not in the whitelist — they do not yet have buffer
forms; this item goes to E1.

Exit (achieved): `BridgeOperationRegistryTest` pins "adding one op changes only three places" and the actual coverage set of buffer forms.

### E0-5  Vertical Probe `afir.abs`  **Completed**

**One op hits all three foundations at once**; that is the entire reason for choosing it:

- It needs a tmp buffer (`CalcAbsTmpSize` returns tmp for all dtypes);
- It needs the extension API (mem-based uses the global `AbsExtend` + `abs.h`);
- It is the standard case of D2 (reg-based uses the standard `AscendC::Abs`, no header, no tmp).

To do: add the `ascendc.abs_extend` op + emitter (**this is the first of the `*Ext` empty-shell family to be truly
connected**; the global namespace vs `AscendC::` style must be decided here, as the template for all later extension ops);
two implementations and stable ids (`abs.tensor` / `abs.tensor.extend`);
the new `TargetFeature::StockVectorMathApi` (falling back per `NpuArch` when the profile does not declare it; `Unknown` stays `Unknown` with a diagnostic, and must not be treated as supported by default); and the bridge-side `memref.alloc` for the tmp buffer.
(This feature is renamed to `RegBasedApiFamily` in E2; see E2 for the reason.)

**Deviation 4**: the originally planned exit, "the same AFIR IR lowering separately under the two profiles", does not hold.
The tmp buffer is not an optional decoration: IR to which the scheduler allocated a tmp buffer cannot fall to the stock call (that UB
would be wasted), and conversely the extension call cannot get the tmp buffer either. So the capability provider requires that
**the presence of the tmp buffer matches the selected API**, and the same IR has only one legal target. Changed to two LIT cases, one per family,
each carrying a reverse check against the other `--target` — only a pair is a "difference"; a single case is just "one lowering".

`AbsExtend` is a global function, not an `AscendC::` member; that is the `*Ext` family's namespace style:
the emitter is handwritten in `Basic/VecUnary.cpp`, and ODS does not give `AscFunc` (which would auto-generate an emitter with the
`AscendC::` prefix).

Exit (achieved): `afir-abs-extension-api.mlir` / `afir-abs-stock-api.mlir`;
the CPU E2E `load_abs_store` with correct numbers, the generated kernel containing `AbsExtend<float>(...)` and
one `TBuf<VECCALC>`.

### Leftovers After the E0 Review

The review (auxiliary session) dug out four places where the three-section split had not been applied; all are fixed, each with its own criterion added:
`RaceCheck.cpp` (tmp buffer treated as a write and destination as a read; the direction is **under-reporting**),
the lowering precondition gate of `AFIRToAscendC.cpp` (incidentally replacing the Add/Load/Store three-way hardcoding with interface queries),
`AFIRPipelineSync.cpp::isBufferizedOperation`, and `LoweringStage.cpp`. Two incidental convergences:
the method bodies of `getNumDestinations` / `getNumTmpBuffers` sink into the ODS base (originally 5 ops each hand-copied
two copies — a hidden fourth change point); and `isBufferizedForm` keeps only the interface default implementation.

Two risks brought out by this, not resolved this round, recorded here:

- **The same tmp id reused across nodes**. Legacy's `mem_reuse_manager` allows two nodes to share
  `tmp_buffers[i].id`, while the bridge builds one independent `memref.alloc` per node,
  with `life_time_axis_id` taken from each one's `buf_desc`. When the two lifetimes differ,
  `CanonicalResources` reports a descriptor conflict and the whole kernel generation fails. The only current E2E has
  a single abs node and cannot probe it. Verify together when E2 adds multi-node cases.
- **`Broadcast` is the only whitelist buffer-form op with no conversion implementation** (true even before the rework).
  `BufferFormSetIsCoveredByAscendCImplementations` builds this cross assertion; Broadcast is listed in the case as an **explicit**
  exemption, and the exemption itself is pinned by a reverse assertion — when adding the implementation, that line must be deleted,
  otherwise the test goes red.

The `load_abs_store` E2E uses int32 rather than float: the stock `AscendC::Abs` has no integer overload at all;
int32 is the very reason this wrapper exists; on float the wrapper merely forwards to the stock call.

---

## E1-E8

Each wave first adds LIT positive and negative cases and then writes the implementation; one wave is one group of commits.

| Wave | Content |
|---|---|
| E1 | D0 and no tmp on either side: Exp / Ln / Relu / Sqrt. Zero platform branching, zero extension headers, zero tmp; **validates only the two foundations, ODS and bridge**. **Completed**; see below |
| E1.5 | The D1 tensor-tensor form: Mul / Maximum / Minimum (Add is already in E0-3). **Completed**; see below |
| E2 | The remaining unary D2: the tmp + extension header combinations besides Abs (Neg / Reciprocal / Sigmoid). **Completed**; see below; Rsqrt / Tanh / Erf / LogicalNot have their own destinations, reasons below |
| E3 | Scalar variants: `tensor_scalar` / `scalar_tensor`, including the extended `ScalarSub` / `ScalarDiv`. The first tier (`Scalar` source + tensor-scalar of the four commutative ops) is **completed**; the remaining tiers are below |
| E4 | Comparison and logic (input and result dtypes differ + tmp). The predicate family Isnan / IsFinite / IsInf is **completed**; see below; the 6 comparisons and 3 logic ops have their own destinations, reasons below |
| E5 | Ternary and selection: Select / Where / ClipByValue / MaskedFill |
| E6 | **Connect Broadcast's dead end** + Cast + the rest (Sub / Div / TrueDiv / Pow / FloorDiv / Remainder / BitwiseAnd / Sign / Axpy / Gelu / LeakyRelu). **Sub / BitwiseAnd / Sign were originally missing from the list**; see the progress document's "Remaining Tasks" |
| ~~E8~~ | **Cancelled**: upstream PyAsc has completed the RegBased micro APIs; after this slice's PR merges, first sync the pyasc code, then re-evaluate per the actual supply after the sync. It was already decoupled from E1-E7's acceptance (R-1) |
| E7 | Wrap-up: ~~delete `afir.tmp_buffer_ids` and the `GenTilingData` special case~~ (done, rectified before merge); ~~change the C4 negative case to `afir.sum`~~ (done); ~~update the coverage matrix document~~ (re-run shows no drift); ~~re-measure compilation time~~ (measured, see the progress document). **This wave is effectively empty now** |

**Broadcast goes in E6, not first**: it looks cheapest (the only op that "can enter AFIR but cannot go down"), but it is actually
a D2 differing in all four items — mem side `Broadcast` + `broadcast.h;duplicate.h` + `CalcBroadCastTmpSize`,
reg side `BroadcastExtend` + `broadcast_reg_base.h;duplicate.h` + no tmp,
plus references to two extension headers. It depends on all outputs of E0-2 and E0-5,
and is not worth building a temporary channel for.

### E1  The Four D0 Unary Ops  **Completed**

Exp / Ln / Relu / Sqrt connect the buffer form. One implementation, one stable id
(`<op>.tensor`), **querying no feature at all** — `UnaryElementwiseMapping`'s family field stays empty
(after E2 it is `ApiFamily::Any`). Only D2 ops need to ask features; if D0 asked,
an API existing on both sides would be judged unavailable on one of them.
The rule "the presence of the tmp buffer must match the selected API" still holds for D0 and must be kept: if the scheduler gave a tmp buffer,
report unsupported rather than quietly dropping that UB.

**The first thing to do: sink the six method bodies into ODS.** A bufferizable elementwise op needs the six methods
verify / getRole / getTiedResultIndex / getEffects / getSpeculatability /
inferReturnTypes, which are character-for-character identical under the same arity. Now `AFIR_BufferizableElementwiseMethods`
generates them by arity (implemented in `AFIRElementwiseSupport.h` + `Ops/Elementwise.cpp`),
so that the acceptance item "adding one op changes only three places" truly holds — otherwise each op would also need six hand-copied functions,
and a copying mistake manifests as silently letting things pass.

**Two real bugs squeezed out by two-node cases** (neither introduced by this wave; no chained graphs had reached these paths before):

1. `ScheduleToAfir` infers queue/buffer backwards from `position` — "VecIn / VecOut are queues, VecCalc
   is a buffer". When two compute nodes are chained, the middle tensor's position is VecCalc while the scheduler assigned it into a queue,
   so `buffer domain cannot use AllocType::Queue` is reported. Legacy looks only at `alloc_type`
   (`codegen_kernel.cpp`'s `TPipe::AddTensor` / `TensorAlloc`); change to the same criterion.
   Incidentally delete the three write-only fields `position` / `positionId` / `alloc_type` in `ScheduleBindingDTO` —
   the information has been converted into `space` and `domain`; keeping another copy would be a second source of truth.
2. `slot_count` of different tensors on the same queue was required to be equal. Legacy takes the maximum
   (`codegen_kernel.cpp` takes the max of `que_buf_num_value`, iterating the whole queue rather than some reuse group).
   Both the bridge's `CheckResourceCompatibility` and conversion's `registerResource` change.
   On the aggregated descriptor, `reuse_id` is meaningless and is cleared to -1.

**Deviation**: LeakyRelu and Scalar / ScalarData / IndexExpr are deferred to E3. LeakyRelu is
`VecScalarL012Op` and needs a scalar-operand path; the latter three have no conversion implementations, and adding them to the bridge whitelist now would immediately violate the bridge↔conversion coverage cross assertion established in E0 — exactly Broadcast's dead-end problem.

**Incidentally recording an existing deviation** (not in this wave's scope): legacy's `TQue` depth is hardwired to 1
(`codegen_kernel.cpp`'s `TQue` construction); `que_depth_value` is only defined as a constant and never enters the template
argument, while MLIR uses the descriptor's `queue_depth` for the `QueueType` depth. When the scheduler-provided depth is not 1, the two sides disagree.

### E1.5  The D1 tensor-tensor Form  **Completed**

Mul / Maximum / Minimum connect the buffer form, one implementation each
(`<op>.tensor_tensor`), querying no feature. LIT is likewise "the same IR, two `--target`s,
the same set of CHECKs".

**E1.5's original premise needs correction.** The plan said "same implementation on both sides, only one more include; the second case of the E0-2 channel".
After checking legacy this does not hold: these ops' extension headers are `scalar_mul.h` /
`scalar_maximum.h` / `scalar_minimum.h`, containing only the **all-scalar** path's implementations (for example
`scalar_add.h` provides only `Adds(dst, x, y)`). The tensor-tensor form never touches them — legacy inlines unconditionally by node type, which is a waste of legacy, not a criterion. So these three ops are no different from D0 in this wave, and the extension header path really lands on E3's scalar variants.

`Maximum` / `Minimum` indeed hit the `AscendC::` prefix for the first time here: in the comparison table their API names are written with the prefix included
(found by E0-1's QA). On the MLIR side the op's APIName is the bare `Max` / `Min`, the prefix is added by the emitter, and LIT pins "exactly one prefix" with `{{^ *}}AscendC::Max(`.

**Deviation**: `Axpy` is deferred to E6. It is the only op in this grade that truly needs the extension channel (both sides are
`AxpyExtend` + `axpy.h` + tmp), but it is **binary + an extra scalar attribute + tmp buffer** and needs the binary
extension API mechanism — which E6's Sub / Div also need. Building it once for one op is not worth it.

### E2  The Remaining D2 of the Unary Family  **Completed**

Neg / Reciprocal / Sigmoid connect the buffer form. What this wave really does is not "copy E0-5 three more times" but
**splitting the three things bound together in E0-5**. E0-5 had only `afir.abs` as a sample;
"stock / extension", "which supply table", and "tmp buffer or not" happened to point the same way and were compressed into one bool.
These three ops each break one of them:

| op | mem-based (`xxx.h`) | reg-base (`xxx_reg_base.h`) | What it breaks |
|---|---|---|---|
| Neg | `NegExtend`, no tmp | `NegExtend`, no tmp | Both sides have only wrappers; the difference is only in the header file; and it **takes a wrapper yet needs no tmp buffer** |
| Reciprocal | `ReciprocalExtend` + tmp | `AscendC::Reciprocal`, no tmp | None (same shape as Abs; the second sample) |
| Sigmoid | `SigmoidExtend` + tmp | `AscendC::Sigmoid` + tmp | **Both sides need tmp buffers**; tmp is unrelated to "whether a wrapper is used" |

**`TargetFeature::StockVectorMathApi` is renamed to `RegBasedApiFamily`**, its semantics changing from "are the standard vector
math APIs available" to "which supply table provides this platform's extension APIs". The original question cannot be answered on Neg
(neither side has a stock call) and would be answered backwards on Tanh / Erf (their stock calls are on the mem-based
side, opposite to Abs). After the rename, each implementation declares which family it belongs to
(`ApiFamily::MemBased` / `RegBased` / `Any`), and the feature only answers which family the platform is.

`UnaryElementwiseMapping` correspondingly makes `needsTmpBuffer` an independent field, and it and "how many arguments are
passed when building the op" are decided by **the same template argument** `TakesTmpBuffer` — if the two disagree, the consequence is one fewer
UB block passed with nobody reporting an error, so they cannot be two independently written fields.

**Deviation 5: Rsqrt is not in this wave.** `RsqrtExtend(dst, src, blk_tensor_with_value_1, tmp_buf,
size)` has one more operand than the other wrappers — a block tensor pre-filled with 1. The current model of "at most one
tmp buffer per op" cannot express it; forcing it in would disguise that extra tensor as an ordinary tmp buffer. It goes to E6 with
the batch that also needs extra operands.

**Deviation 6: Tanh / Erf are not in this wave.** Their extension wrappers are on the reg-base side (`tanh_reg_base.h` /
`erf_reg_base.h`), while **the stock calls are on the mem-based side** — a direction already covered by
`RegBasedApiFamily`. What is stuck is the stock side: the ascendc dialect has only the `UnaryMathOp`-form `ascendc.tanh` /
`ascendc.erf`, which carry an `isReuseSource` operand that the emitter prints as a **C++ template argument**
(`AscendC::Tanh<T, isReuseSource>(...)`). Nothing in the dialect can produce a value that would be emitted
as a compile-time constant, and the AFIR side has no such information either. Either add a set of ops without that template argument for these two APIs,
or make CodeEmitter recognize constants — both are the ascendc dialect's own work and should not be squeezed into this wave.

**Deviation 7: LogicalNot goes to E4.** Its result dtype is uint8 while the input's is not, belonging to the
"input and result dtypes differ" family, sharing the same ODS and capability criteria with the comparison operators.

**Incidentally plugging a hole in E0-2's extension channel: the kernel prelude.** Extension headers are not self-contained translation units — they are written following
legacy's prelude; names may go without the `AscendC::` qualifier, and they may directly use `KernelUtils` / `MAX_REPEAT_TIME`, which live only in `utils.h`. Legacy unconditionally writes the using-directive and `utils.h` into every
kernel (`codegen_kernel.cpp`'s `IncludeAndDefines`); the MLIR side has none of that. The first-connected
`abs.h` / `neg.h` happened to spell out all the names, so nobody noticed; as soon as `reciprocal.h` / `sigmoid.h` connected, it surfaced — and the
**failure is not at the MLIR layer**: the include is emitted and the text inlined as usual, and it finally explodes in the device
compiler, reported at the line numbers of the inlined header text.

The fix: `AddKernelIncludes` emits a `using namespace AscendC;` when extension headers exist; the prelude header is declared by the op
itself (`ApiExtensionHeader<header, prelude>` → `getExtensionPreludeHeader()`), and this layer, as before, only collects names and recognizes no family — a reg-base op declaring `utils_reg_base.h` later is fine. The prelude headers get their own table rather than being mixed into the extension headers' table, because that one is emitted in lexicographic order and `utils.h` sorts after `reciprocal.h`.
`utils.h` also needs to be added into `AscendCApiRegistry`: legacy goes through another unconditional inlining path and never consults this table.

**An implementation's family and the extension header name hard-written on the op it builds must match at registration.** The two are
two encodings of the same thing; when written backwards, no layer reports an error: the capability still answers Supported, the include is still emitted,
and that key still resolves, so a reg-base header text gets inlined into a mem-based kernel. Today the two copies of
`neg.h` are character-for-character identical except for the include guard, so it cannot be seen; the `broadcast.h` pair of E6 is not. On mismatch, the whole registry fails to build.

The dtype table of `afir.neg` drops I16: `NegExtend`'s `@tparam` claims only int32_t / float / half.
ODS accepts it while lowering cannot catch it, manifesting as "no available implementation" reported only at SelectImplementation.

Incidentally delete a dead file: `Basic/OpVecActivationExt.td` was never included by `Ops.td`, and it name-collides with the
actually effective `SwiGLUOp` in `Adv/Activation.td` — trying to include it makes tablegen report
`def already exists` directly, meaning it can never come in. It also leaves two records in the op inventory pointing to a wrong
operand order. This wave's two Sigmoid op definitions live in `Adv/Activation.td`, and the inventory is regenerated with
`scan_pyasc_coverage.py`.

Exit (achieved): `afir-neg-api-family.mlir` (the same IR, two `--target`s, the generated call
text completely identical, with only the ascendc op and stable id different), `afir-neg-api-extension-include.mlir`
(the only real difference of this grade — whether `neg.h` or `neg_reg_base.h` is inlined),
`afir-sigmoid-api-family.mlir`, `afir-reciprocal-{extension,stock}-api.mlir`,
`afir-unary-tmp-buffer-mismatch.mlir` (the negative case singling the tmp buffer criterion out of the family criterion);
the CPU E2E `load_neg_store` (taking a wrapper, no tmp buffer, not a single `TBuf`) and
`load_reciprocal_store` (**the inlined header text compiles** — neither LIT nor UT can verify that layer).

### E2.5  Bringing the Binary Path Up to E2 Standard  **Completed**

The common prerequisite of E3 and E6, containing no scalar content itself. `BinaryElementwise.cpp` had stayed at E0's form:
operands cut by positional indices, no tmp buffer path, no `ApiFamily`.

Four things move into `ElementwiseApiFamily.h`, shared by unary and binary: the family, tmp buffer, and canonical descriptor
criteria, plus the registration-time "family ↔ extension header name" cross-check (`checkFamilyMatchesHeader`).
The reason for merging is not fewer lines but that **written separately, they would err separately**: if the family criterion answers wrong, the capability still answers
Supported and the include still resolves, only the header text inlined into the kernel comes from the other table; if the tmp buffer criteria
have different strictness on the two paths, the same schedule is rejected on unary while the binary quietly drops that UB.

**The element type's allowed sets are not merged**, because the sets the two families accept already differ (`afir.neg` does not take i16,
`afir.mul` does); merging them would cost silently relaxing one side. Each stays in its own file.

Operands switch to cutting by `afir::getOperandPartition()`. The old `getNumOperands() != 3` was simultaneously doing
"the count is right" and "there is no tmp buffer"; when switching to the three-section split it is easy to keep only the former —
the split of `afir.add %a, %b outs(%d) tmp(%t)` is `2 | 1 | 1`, with the input and destination counts all correct.
`afir-binary-operand-partition.mlir` pins exactly this: with `checkTmpBuffer` turned off as a reverse control,
`add.tensor_tensor` is selected on the spot, and that tmp buffer silently disappears.

Exit (achieved): `afir-binary-operand-partition.mlir` (the extra tmp buffer; two input shapes
that differ — previously governed incidentally by "the whole types are character-for-character equal", now needing a separate pin after splitting into element type and shape).

### E3  Scalar Variants  **First Tier Completed**

E4 was done first, because E3 is not "connecting a few more ops". What was verified:

**Scalars in AscGraph are three kinds of producer nodes, not operands.** `Scalar` (compile-time constant, the value in
`ir_attr` is a string), `ScalarData` (runtime, from tiling), and `IndexExpr` (an expression over axes and tiling
parameters). Each produces an output with **no sched.axis, no repeats, and no strides**,
consumed by ordinary binary ops as `x2` — legacy's `e2e_load_scalar_div_store` is exactly this shape:
`Scalar constant; constant.ir_attr.SetValue("2.0"); div.x2 = constant.y`.
Deviation 3 of E0-4 said these three "have no buffer form yet and belong to E1"; E1 did four unary ops and did not touch them.

**Legacy turns them back into scalars with one whole-graph analysis pass.** `is_ub_scalar` is inferred from "all repeats are 1"
(`codegen_kernel.cpp:462`), then downstream decides `need_gen_get_value_of_ub_scalar` /
`need_duplicate_value_of_ub_scalar` (`:1291-1316`), and there is also a `force_non_ub_scalar`
blacklist (`:1348`). **None of this should be copied.** On the MLIR side this information is structural and needs no analysis:
`Scalar` is `arith.constant`, `ScalarData` is `afir.tiling_param "<field name>"` (an op that already exists since
E0, built exactly for "runtime sizes"), and `IndexExpr` is arithmetic over loop induction variables —
`LoopGenerate` has already turned axes into real `scf.for`, and the IV is a ready SSA value. All three channels already exist.

**What should be built is the operand form at the AFIR layer, which is precisely the first thing to decide:**
"the same `afir.div` with the second operand replaced by a scalar SSA value", or "open a new op family (`tensor_scalar` / `scalar_tensor`
in both directions, both needed for the non-commutative Sub / Div)". The ODS, `getOperandPartition`'s
three-section split, the bridge's folding, conversion's registration, and the tests are all two separate styles; choosing wrong means rewriting wholesale.

**Downstream quantities**: on the AscendC side, `ascendc.adds_l2` / `muls_l2` / `maxs_l2` / `mins_l2` and their emitters
already exist; the mem side has six wrapper headers (`scalar_{add,sub,mul,div,maximum,minimum}.h`),
and the reg-base side has none — so this family's family division differs from the unary one, and the `ApiFamily` set must be walked again.
And `BinaryElementwise.cpp` still sits at E0's form (operands cut by positional indices, no tmp buffer path,
no `ApiFamily`); deviation 9 has already recorded that giving it the rework E2 gave the unary path is an independent task,
and both E3 and E6 press on it.

So E3 = "bringing the binary path up to E2 standard" + "finalizing the scalar operand form" + "folding the three producers" —
a wave of the same magnitude as E0, not the one-evening wiring of E1/E2/E4. The first item was done separately (see E2.5);
the first tier of the second and third items is below.

**The form is fixed as "the same op with the second operand replaced by a scalar SSA value"**, not a new op family.
`afir.add %tile, %tile` and `afir.add %tile, %scalar` are two operand forms of the same op,
caught by two implementations (`add.tensor_tensor` / `add.tensor_scalar`); which one is chosen is fixed by the operand
form, with mutually exclusive criteria (`getTensorTypes` blocks both directions), not by priority.
That bit in ODS is `allowScalarRhs`, relaxing only the right operand's position; `AllElementTypesMatch` still holds for scalars
(it compares `getElementTypeOrSelf`), so relaxing that bit does not incidentally let `f16 + f32` through.

**The statement "a scalar is an input but not a tile" must be said in six places**; missing one errs one, and the six
manifestations differ. The first four were thought of while writing the code; the last two were forced out by errors while adding the scheduled-form cases —
showing that such implicit assumptions of "every operand is a buffer" are not easy to find by reading through:

- `inferElementwiseShape` **skips** scalars rather than falling back to unranked. An unranked shaped operand says
  "the result shape is unknown"; a scalar says nothing; conflating them manifests as legal IR being condemned by the verifier.
- `getBufferizedElementwiseEffects` does not attach `Read` to scalars — that would make `arith.constant` participate in
  memory-access ordering, describing something that does not exist.
- `verifyCanonicalBufferDescriptors`'s "no mixing memref with legacy shaped types" holds only for shaped
  types. Under both forms the scalar is the same value; counting it in, the buffer form could not be built at all.
- In `verifyDescriptorList`, a scalar **occupies a slot but is not checked**. It occupies because not occupying would misalign it from the operand
  indices — after misalignment, every check still runs, just on other operands.
- `CanonicalBindingCollector::recordArray` does not demand `afir.buffer_desc` from scalars: it is not a
  piece of storage and has no bindable resource.
- `CanonicalFunctionMemoryAllocator::rewriteCanonicalOperation` carries scalars through unchanged, not
  checking whether they have a materialized `!ascendc.local_tensor`.

The exemptions of the last two places open only for `afir.operand_descs` — destinations and results cannot be scalars, and that fallback
should not be withdrawn along with them.

Scalar operands **exist only in the buffer form**: the tensor form's `verifyLogicalForm` requires all operands to be
`TensorType`; letting them through would report a message unrelated to scalars, so the bridge rejects on that side directly.

The bridge half: `Scalar` is of the same kind as `Data` / `Output`, producing no AFIR op, only a value. The literal
on AscGraph is a piece of text (legacy splices it directly into the generated C++); here it is parsed per dtype into a
typed constant — unparsable spellings are reported at the bridge, not left to the device compiler.

**No CPU E2E, and the reason is not the MLIR half**: legacy's ATT tiling returns failure directly for graphs containing `Scalar` nodes
(the `codegen_func_` of `codegen_tiling.cpp:872`, with no log left on the ATT side), happening in
`GenerateForInductor`'s tiling stage, earlier than the MLIR bridge — for the same graph, legacy's own kernel
codegen is fine (generating `const float scalar_2 = 2.5;`). Switching to 1D / 3D, or adding `sched.axis` and `y.axis` to the `Scalar` node, changes nothing. So the bridge's folding is pinned directly by UT, without detouring through E2E:
`FoldsScalarNodeIntoATypedConstant` pins the `AfirBuilder` half (hand-filled `NodeInfo`),
and `BridgesAGraphContainingAScalarNode` starts from a real `AscGraph` and walks the whole ScheduleToAfir —
that one's unique failure mode is that `Scalar`'s output still has to pass `InitializeTensorValue`'s position /
alloc_type checks, while the `Scalar` node has default values for both.

Exit (achieved): `afir-scalar-binary-api.mlir` (two `--target`s on the same IR, pinning each of the four ops once —
"which AFIR op maps to which AscendC op" is a handwritten comparison table; validating only add would catch nothing if Maxs and Mins
were swapped), `afir-scalar-binary-invalid.mlir` (three cases, split by who blocks: one at
ODS, two at capability), `afir-scalar-binary-scheduled.mlir` (through the whole pipeline of loop generation / memory allocation /
queue binding), plus the two bridge UTs above and `ParsesScalarLiteralsAtTheirDeclaredType`
/ `RejectsScalarLiteralsItCannotRepresent` (literal parsing; this family's failure mode is always silently yielding
another value).

**Known not covered**: the handling of scalars by the `ScheduledContiguous` branch in `materializeOperandTiles`
(two tiles plus intra-block offsets, but no offset for scalars). No lit case reaches that branch at all —
the tensor-tensor form covers it through CPU E2E, while the scalar form has no E2E for the reasons above.

**Next tiers, in dependency order:**

1. The `scalar_tensor` direction (`afir.add %scalar, %tile`). For these four commutative ops it is just the operands
   reversed, but AFIR currently **declares commutativity nowhere**, and silently swapping operands in the bridge requires
   swapping `afir.operand_descs` along — a thing that should be decided separately, not a line added in passing.
2. `ScalarData` (runtime scalars). The channel, `afir.tiling_param "<field name>"`, is ready; what is missing is the mapping from AscGraph's index to tiling field names.
3. `IndexExpr`. Induction variables exist only after `LoopGenerate`, so the folding cannot happen at the bridge; a different integration point is needed.
4. Sub / Div's scalar forms. They are the only ones in this family that go through wrappers (`scalar_sub.h` / `scalar_div.h`,
   and only the mem-based side has them), pressing behind connecting Sub / Div's tensor-tensor form (E6).

### E4  The Floating-Point Predicate Family  **Completed**

Isnan / IsFinite / IsInf connect the buffer form. The form is the same grade as `afir.abs` (the stock call is on the reg-base
side with no tmp buffer; the mem-based side takes a wrapper and needs one), and the new thing is that **the result dtype differs from the input's**:
input f16/f32, result ui8. This must be said in three places; missing one errs one:

- ODS's `sameElementType` is zeroed out (`AllElementTypesMatch` would condemn `f32 -> ui8`),
  and the tensor form's result element type must be passed explicitly to `inferLogicalReturnType` — the default "take the first
  input's" is wrong for them, and the error manifests as silently producing an `f32` result.
- In capability, "input and destination have the same element type" becomes "input floating-point, result one byte wide". The two are written
  together because they constrain each other: checking only that the result is ui8 would let `isnan(int32)` in.
- The emitter's explicit template argument must take the **source**'s element type. In `IsnanExtend<T>(LocalTensor<uint8_t> dst,
  LocalTensor<T> src, ...)` the destination is always uint8; taking it per the destination would instantiate an overload with mismatched parameters.
  Only truly compiling the kernel can catch this — so the `load_isnan_store` E2E is not icing on the cake.

One more two-side asymmetry: the stock `AscendC::IsNan` takes `LocalTensor<bool>`, while the wrapper accepts
`LocalTensor<uint8_t>`. Lowering does a `ReinterpretCast<bool>()` on the spot at the stock side (legacy
declares a `y_cast` variable first and then subscripts; here it subscripts first and then casts — both are one byte, equivalent).

**Deviation 8: the 6 comparisons (Eq / Ne / Lt / Le / Gt / Ge) are not in this wave.** They are not "one more op"
but one more call form: the call name is `CompareExtend` on both sides, but the template arguments differ (mem is
`<T, CMPMODE>`, reg is `<T, dim, CMPMODE>`, with `dim` inferred from the tile's axis structure), and the runtime parameters
also carry the second-to-last stride — all current AFIR conversions use the "contiguous tile + element count"
form, which cannot express it. Moreover, the mem side must reference **two** extension headers
(`compare.h` + `compare_v2.h`), and currently `ApiExtensionHeader` can state only one per op.
(Correction: this is not "the first"; of the 31 unconnected ops, 12 reference two headers, and the first to hit it are E5's
Select / Where / MaskedFill — see the progress document's "Prerequisite A" for the list.)

**Deviation 9: LogicalAnd / LogicalOr go with the binary path's rework.** They themselves are clean
(both sides are wrappers, differing in name and tmp need), but `BinaryElementwise.cpp` still sits at E0's form:
operands cut by positional indices, no tmp buffer path, no `ApiFamily`. Giving it the rework E2 gave the unary path is
an independent task, and E6's Sub / Div / Axpy need the same set — not worth doing half of it for these two ops.

**Deviation 10: LogicalNot is deferred for the same reason as Rsqrt.** `LogicalNot(dst, src, blk_tensor_with_value_1,
tmp_buf, size)` has one more block tensor pre-filled with 1 than the other wrappers, which the current model of "at most one
tmp buffer per op" cannot express. Its reg side is clean, but registering only half is easier to fool people than deferring the whole.

`Basic/OpVecUnaryExt.td` is deleted in passing: the alternative modeling of these three ops inside was never included by `Ops.td`;
keeping it would only make `scan_pyasc_coverage.py`'s inventory show ghosts. The inventory has been regenerated.

Exit (achieved): the two positive cases `afir-predicate-{extension,stock}-api.mlir` and the negative case
`afir-predicate-type-invalid.mlir` with three items — destination f32, input i32, and source/destination shapes differing —
each pinning one of the three criteria above; with the `AllElementTypesMatch` gate, neither the parser nor the verifier speaks anymore for these
IRs, and only capability can block them. Three CPU E2E cases `load_is{nan,finite,inf}_store`
compare element by element against `std::is*` (inputs fed in groups of four: finite values / ±inf / NaN), and pin that the template argument takes
the source's `float` — the three extension headers are three mutually different texts, and compiling only one does not block the other two.

---

## Acceptance

1. All 47 shared elementwise node types generate kernels end to end, with correct CPU E2E numbers,
   and NPU E2E consistent with legacy.
2. The bridge whitelist and the conversion implementation coverage are **equal** within the family, asserted by gtest comparing the two sets,
   not by manual checking.
3. `afir-verify-kernel-complete --criteria=c4 --target=<soc>` passes on pure elementwise
   kernels; the C4 negative case is changed to `afir.sum`.
4. Adding one elementwise op changes ≤ 3 places, pinned by UT.
5. The three layers keep zero hits for soc literals and `NpuArch::`.
6. With `AF_ENABLE_MLIR_CODEGEN` off, legacy output stays byte-for-byte unchanged;
   `build.sh --pkg -j 8` and `--no-autofuse` succeed.
7. `load_add_store`'s end-to-end compilation time regresses by ≤ 5%.

---

## Risks

| # | Risk | Handling |
|---|---|---|
| R-1 | Under the union convention, elementwise is 128 ops rather than 47 | All 81 reg-only items fall into D3, the simplest grade (stock API, no tmp); listed separately as E8, can be postponed, without affecting E1-E7's acceptance |
| R-2 | The extension API channel is a new mechanism; `Translation.cpp:76` shows nobody had ever tackled it head-on | E0-2 precedes all op waves; verified with the ready `datacopy.h` |
| R-3 | The `*Ext` ops are all empty shells (no emitter, wrong apiName, undecided namespace) | E0-5 sets the template on `abs_extend`; the existing shell ops' apiNames are checked one by one against the comparison table, not blindly trusted |
| R-4 | D2 judgment requires comparing four items per op | Already generated as a comparison table by the E0-1 script; consistency with the implementation registry is cross-checked by UT |
| R-5 | `Cast` has many dtype combinations, and `cast.h` is a D1 same-named header | If overdue, split into E6-b |
| R-6 | The 8 KB lower bound cannot be obtained on the `!HasPrintableExpr` branch | Existing legacy behavior; MLIR only references the field without re-applying it. E0-5 adds an ST observation of whether it appears in real graphs; if it does, raise a separate issue |

---

## Coding Red Line Highlights

- **General-2/3**: the tmp buffer's `life_time_axis_id` / `buffer_id` / `alignment_bytes`
  come from the scheduler; validate before use (reusing the `CollectTmpBufferLifetimes` convention). The size does not enter AFIR;
  alignment and overflow go through `alignResourceSize`'s existing `ceildivsi` + `mulsi_extended` + the two
  `cf.assert`s.
- **Graph-2**: variant selection always goes through `TargetFeature`; stable ids must not contain platform names;
  `ImplementationKind` does not add `RegBase`. This time, one existing violation at `Translation.cpp:76` is eliminated in passing.
- **Graph-4**: the order dependency between `SelectImplementation` and `MemoryAllocate` must be written into
  the `AFIRToAscendCPipeline.cpp` comment — "whether tmp is needed and how large" is a property of **the selected implementation**
  (`CalcAbsTmpSize` branches by dtype; `Abs` needs tmp on mem but not on reg). This phase, both are given per target by upstream, so it does not show; after Schedule migrates, Select must move ahead of MemoryAllocate.
- **Graph-5**: extension headers in lexicographic order and candidates in registration order, not depending on hash order.
- **Graph-6**: per-op selection and pattern matching logs go through `LLVM_DEBUG`, off by default.
