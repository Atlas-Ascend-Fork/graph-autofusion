# AFIR Op Completion (elementwise slice): Progress and Remaining Tasks

English | [简体中文](./2026-09-17-afir-op-completion-elementwise-progress.md)

The plan is at [AFIR op completion: the elementwise slice development plan](../design/2026-09-17-afir-op-completion-elementwise-slice-design_en.md).
This document does not repeat the plan; it records only three things: **how far we have gotten**, **what to do next**, and **where the plan cannot be followed as-is**.
New sessions start here; consult the plan for the rationale behind criteria and trade-offs.

---

## Where to Start

**The ops are all wired.** The comparison family's six (eq / ne / lt / le / gt / ge) were the last batch, wired on both sides in one round;
of the 47 shared elementwise node types only 3 non-ops remain. **What's next is in "What to pick next (re-sorted after the comparison family)" — none of the remaining three is "wire one more op"**: ~~preliminary D (one queue cannot mix dtypes)~~ **resolved**, ~~L-4 (swap-direction scalars)~~ **resolved**, ~~E3's remaining tiers (`ScalarData` / `IndexExpr`)~~
**resolved**. ~~The dead end `Broadcast`~~ **the constant-source tier is wired** (the three-axis / four-axis tiers are still unwired). The to-do list is governed by the
[remaining-issues list](2026-09-22-afir-elementwise-remaining-issues_en.md).

**The comparison family's blockers named three new mechanisms; after checking, only one remains.** The document always said "`<T, dim, CMPMODE>` +
brace-init arrays + second-to-last stride": second-to-last stride is only readable when `dim == 2`
and this route emits only the contiguous form; brace-init arrays were already done in the `Cast` round; **the only genuinely new thing is "the same
`CMPMODE` is a runtime argument on the mem side and a template argument on the reg side"**. The record is in the "comparison family: wired"
section; Rsqrt / LogicalNot, Cast, Pow, Tanh / Erf, TrueDiv, and Axpy each have a section above it.

**This is the third time this document's "a blocker in the document is an assertion to verify" has paid off** (the first two were deviation 6 and preliminary B).
All three had the same shape: the conclusion was written in the document, the source was in another directory, and nobody went back to check.

This document is over 1500 lines, assembled from three blocks; **jump-read it by purpose, do not read it end to end**:

| What you want to do | Which sections to read |
|---|---|
| **Wire one more op** | "Recount" (current numbers and what remains) → the target op's own section → "What to know before continuing" (change points, verification, and commit stance) |
| **Hit a mechanism blocker** | "Three cross-wave prerequisites" (prerequisites A / B / C / D, **A and B are done, and B's original claim was wrong**), "suspended ops and reasons" |
| **Check why a completed op was written that way** | The eleven sections "BitwiseAnd", "FloorDiv", "Remainder", "the last three waves of E6", "Axpy", "TrueDiv", "Tanh / Erf", "Pow", "Cast", "Rsqrt / LogicalNot", and "the comparison family", each recording one overturned assumption, directly useful for later ops |
| **Review what changed before the merge** | "The five pre-merge closures", "E5 wrap-up and three overturned judgments", "the post-pyasc-sync reassessment" — **archived; no need to read daily** |
| **Unrelated to this slice** | "VF fusion's on-site record", the E8 cancellation and ATT tiling suspension in "this PR's boundary" |

Two things to remember every time, running through the whole document:

- **Always recount the numbers with the commands in the "counting stance" at the end**; do not copy them from the body — every wave changes them, and the body is a snapshot.
- **The plan document's old judgments do not count**; they have been overturned many times (deviation 6, preliminary C, several missing ODS entries — all wrong).
  When this document conflicts with the plan, this document wins; when this document conflicts with the code, the code wins.
  **Even this document's own "XX cannot express / cannot produce" does not count** — deviation 6 hung for half a year,
  and verifying it took only the effort of writing one `.mlir` and running it through `ascir-translate`. Verify before believing.

---

## What Has Landed

`./mlir-test.sh` all green. Grouped by content, one commit per complete unit of work;
the pre-merge closures were folded into their respective commits by ownership rather than filed separately.

| Commit | Wave | Content |
|---|---|---|
| Foundation | E0 | The extension-API channel, tmp buffer operands and the three-way split, the `afir.abs` vertical probe |
| Pass-through tier | E1 / E1.5 | Exp / Ln / Relu / Sqrt / Mul / Maximum / Minimum (same implementation on both sides) |
| E2 wave | E2 | Neg / Reciprocal / Sigmoid (extension headers + leading channel + `ApiFamily`) |
| Predicate family | E4 | Isnan / IsFinite / IsInf (result dtype differs from input) |
| Binary path | E2.5 | `ElementwiseApiFamily.h`, the three-way split, with E3's findings attached |
| E3 first tier | E3-1 | `Scalar` source + tensor-scalar forms for four ops |
| Queue reuse chain | — | `e0f8e849`: multiple reuse groups on one queue each emitting an alloc, while `init_queue` takes only slot_count's max — three nodes on one queue gives 3 > 2, a runtime exceed-limits error, and all-zero output. Changed to legacy's `reuse_from` chain (`AllocOutputs`), one alloc for the whole chain |
| pyasc sync | — | `fe96b79d`: `api/ascendc` synced upstream to `b44c97b`. Conclusions in "the post-pyasc-sync reassessment" below |
| E5 / E6 per-op | E5 / E6 | Select / Where / ClipByValue / LeakyRelu / BitwiseAnd / FloorDiv / Remainder / Sub / Div / Gelu / Sign / LogicalAnd / LogicalOr / Axpy / TrueDiv, one to two ops per wave, each with its record in the corresponding section below |
| Math family | — | Tanh / Erf. **This wave's real output was overturning deviation 6** (it was not a blocker); the ascendc dialect and CodeEmitter were not changed by a single line, see "Tanh / Erf: wired" below |
| Pow | — | Pow. One def per side, same shape as `Remainder`; no new mechanism, see "Pow: wired" below |
| Cast | — | Cast. **This wave had a new mechanism**: the ODS base class split out a tier that does not declare `InferTypeOpInterface`, and the emitter gained the brace-init array form, see "Cast: wired" below |
| Preliminary B + Rsqrt / LogicalNot | — | A constant block pre-filled with 1 (`Implementations/ConstBlockTensor.{h,cpp}`), with both ops wired on both sides. **This wave also corrected preliminary B's claim**, see "Rsqrt / LogicalNot: wired" below |
| E2E shapes + movement alignment | — | All 44 `[128]` registrations replaced with 2~4 axes (random per-axis [1, 512]), **26 turned red on the spot, root-caused to bare `AscendC::DataCopy`'s 32B alignment**. Load / Store changed to always emit `DataCopyPadExtend` (matching legacy), with `TargetFeature::DataCopyPadExtend` deleted entirely. See "E2E shapes switched to 2~4 axes" below |
| Comparison family | — | Eq / Ne / Lt / Le / Gt / Ge, six ops wired on both sides in one batch. **This wave's real output was verifying the "new call form" blocker clean**: of the three named, two do not exist, and the remaining one is "the same `CMPMODE` lands in different positions on the two sides", see "the comparison family: wired" below |

**Current coverage**: 46 rows in the bridge registry, **all 46 `Both`** — after `Cast` was wired the table has no
tensor-only row left, and the `KeepsBufferFormAllowlistExplicit` assertion changed its wording accordingly
(see "Cast: wired" below); set equality is still asserted by `BridgeOperationRegistryTest`.
The two elementwise routes register **104 implementations total (32 unary, 60 binary, 12 ternary)**; CPU E2E has
**46 case directories / 49 registered cases**.

**The "counting stance" python at the end cannot count the ternary 12**: `registerSelection` assembles the id
(`(op + ".tensor.extend").str()`), which is not a literal, so the regex cannot scan it. The old "86" counted only
the unary plus binary routes. Count ternary by `registerTernary`'s call sites: `select` / `where` / `clip_by_value`
have 4 each (tensor / scalar × mem / reg).

**The binary count jumped from 30 to 54 this round**, one batch adding 24: the comparison family's six ops at four each
(both sides × {tensor-tensor, tensor-scalar}). **Op count and implementation count are not in sync**;
do not estimate the next batch's workload from the latter.

**These two numbers were previously conflated.** "28 CPU E2E cases" counted
directories under `test/e2e/cpu/cases/`, while `add_mlir_e2e_cpu_case` has 2 more lines than that —
`load_add_store` is one directory registering three shapes. The latter is what actually runs, so both are written out.

All three numbers above change every wave; do not copy them — the recount commands are in the end-of-file "counting stance".
**The old "19 unary" number was wrong, not stale**: it was missed when Gelu and Sign were wired, and has been short by 3 ever since.

**Of the 47 shared elementwise node types, 44 are wired**: Add / Mul / Maximum / Minimum /
Abs / Exp / Ln / Relu / Sqrt / Neg / Reciprocal / Sigmoid / Isnan / IsFinite / IsInf /
Select / Where / MaskedFill / ClipByValue / LeakyRelu / BitwiseAnd / FloorDiv /
Remainder / Sub / Div / Gelu / Sign / LogicalAnd / LogicalOr / Axpy / TrueDiv /
Tanh / Erf / Pow / Cast / Rsqrt / LogicalNot / Eq / Ne / Lt / Le / Gt / Ge / `Scalar`.
`Broadcast`'s constant-source tier (legacy's `Duplicate` branch) was wired on 2026-09-23,
and `BufferFormSetIsCoveredByAscendCImplementations`'s exemption list is now empty; the three-axis / four-axis
`Broadcast(...)` tiers remain unwired, with the prerequisite being a per-axis `TransferPlan` (list item L-7).

**This section's stance differs from the "recount" table below**: here `Scalar` counts and `Broadcast` does not; that table is the reverse.
Each counts by its own stance; do not cross-copy.

---

## The Five Pre-Merge Closures (completed)

One round of cleanup before splitting the PR; items 1 / 2 / 3 / 5 were folded into their respective commits in the table above. The first item was meant to be just adding a
case, but it blew open a silent out-of-bounds write.

### 1. Two tmp buffers placed side by side in a resource sized for one　**Real bug, fixed**

E0 review's left-over risk "the same tmp id reused across nodes" had never been verified: all E2Es with tmp buffers are single
compute nodes, and the only multi-node case `load_exp_sqrt_store` has neither node wanting a tmp buffer. After adding
`load_abs_reciprocal_store` (two mem-based nodes both going through the wrapper and both needing tmp), it turned red on the spot with
**all-zero results**.

The mechanism differed from expectation and was harder to find:

- The expectation was different `life_time_axis_id`s → `registerResource` reporting conflicting descriptors →
  generation failure. In fact both were identical, and that gate let it through.
- What really broke was **layout**. `materializeLocalGroup` places the same canonical resource's members **sequentially accumulating
  offsets** side by side, while ATT's size aggregation is **max across nodes** (`buf_occupy_expr.cpp`: Σ within each node, max between nodes) —
  `b0_size` was computed once for only one node. So after
  `InitBuffer(tbuf, b0_size)`, taking `tbuf.Get()[b0_size]` puts the second tmp buffer entirely outside the resource.
- **No assertion could catch it**: `resource member offset must not overflow` checks only arithmetic overflow,
  not offset < size.

Fix: `CanonicalGroupKey` gains `exclusiveMemberOrdinal`, with tmp buffers each forming their own group starting from 0
(`CanonicalMaterialization.cpp` decides which operand is the tmp buffer by the three-way split, without adding a separate criterion). This matches
legacy's "reuse the same block sequentially" verbatim. Also added a hard check: a tmp buffer's non-zero `view.offset` reports
`InvalidBinding` directly, turning the silent overflow into a diagnostic.

The case pins "two calls receiving the same tmp buffer tensor, only one TBuf" — reverting the fix makes the two arguments
differ immediately and the case turns red.

### 2. The family criterion missed the leading header　**Added**

`checkFamilyMatchesHeader` compared only `getExtensionHeader()`; the
`getExtensionPreludeHeader()` added after E2 (mem `utils.h` / reg `utils_reg_base.h`) had no oversight. The criterion was lifted to
`headerMatchesFamily`, checking both header names. Unreachable today (the four ops declaring preludes are all mem-side),
but E5/E6 starts with paired reg-base wrappers right away.

**The criterion's own case was added along the way** (`ElementwiseApiFamilyTest`). It had no case at all —
for a criterion like "writing it backwards dismantles the whole registry", as long as nobody has written it backwards, deleting it to `return success()` turns nothing red. That is exactly the review-checklist item "every new criterion must have a case that turns red when the criterion is deleted".

### 3. Deleting `afir.tmp_buffer_ids`　**Deleted**

One of E7's wrap-up items, done early. **The approach differs from the plan's conception**: the original idea was to let GenTilingData follow use-def to read the tmp buffer's
`memref.alloc` — that fails, because `AFIRMemoryAllocate` deleted those allocs before it
(`CanonicalRewrite.cpp`), and `collectCanonicalResourceIds` cannot reach them after materialization either.
Changed to merging the tmp buffer's id into `afir.buffer_ids` at bridge collection time: the two were always the same id
space and the same `b{id}_size` naming; after merging the tables, GenTilingData's special case disappears naturally, with the attribute, constant, and
DTO field all deleted cleanly together.

### 4. Acceptance criteria 6 / 7　**Tested**

**Criterion 7 (`load_add_store` end-to-end compile-time regression ≤ 5%): +0.88%, passed.**
A worktree was built at `upstream/af-mlir` as the baseline, with both sides running the same generator 7 times:

| | Median | min | max |
|---|---|---|---|
| Baseline `upstream/af-mlir` (`0af07117`) | 1.140s | 1.130 | 1.240 |
| HEAD | 1.150s | 1.140 | 1.160 |

Noise σ≈0.007s, so the 5% threshold is 0.057s — this measurement can resolve a real regression, not "everything is within error anyway".

**Criterion 6:**

- With `AF_ENABLE_MLIR_CODEGEN` off, legacy's output is unchanged — **true by construction, but no byte-for-byte
  comparison was obtained**. This round's only change to legacy is one line: `ascendc_api_registry.cpp` adds one entry `{"utils.h", ...}` to
  `AscendCApiRegistry`. It is unreachable from legacy:
  legacy looks up the table only by names returned from `impl->LoadApiHeaderFiles()` and never iterates this map
  (`codegen_kernel.cpp:3729`), and v1's 58 header names **do not include `utils.h`** (the reg side uses
  `utils_reg_base.h`); legacy's `utils.h` goes through `IncludeAndDefines`' unconditional inlining route.
  `utils.h` was already the first line of `autofuse/ascendc/api/CMakeLists.txt`'s generation list, with no new
  build artifacts.
  The wanted byte-for-byte comparison cannot be done: with `AF_ENABLE_MLIR_CODEGEN=0`, the CPU E2E generator's
  `GenerateForInductor` fails directly — **the baseline fails identically**; this harness simply does not support
  the legacy route, unrelated to this round. A real byte-for-byte comparison would need legacy's own test suite.
- `build.sh --pkg -j 8` and `build.sh --pkg --no-autofuse -j 8`: **both fail, but unrelated to this round —
  reproduced verbatim on the baseline**. The failure is at `super_kernel/CMakeFiles/superkernel_whl`, reporting
  `/usr/bin/python3: No module named build` — the interpreter in the CMake custom command cannot import the
  `build` module (importable in an interactive shell, so it is that command's environment). `super_kernel/` was
  untouched this round, and the same command on the `upstream/af-mlir` worktree reports the same line. It is a missing environment dependency,
  not a regression; making this truly green requires filling in that Python dependency first.

### 5. Deleting the ternary ODS base with no instances

`AFIR_BufferizableTernaryOpBase` and `AFIR_BufferizableTernaryElementwiseOp` have had no def use them since E0-3. **A tablegen class with no instances is never expanded, hence never checked** —
leaving it in the PR means carrying in unverified code, first exercised at E5, where it would still need rework for the ternary tmp buffer
and family criteria. Move the whole thing to E5 to add.

---

## This PR's Boundary

Two things are settled, **not done this round**, and this round's scope must not be widened for them:

### E8 cancelled (the 81 reg-based-only ones)

The E8 row in the plan's E1~E8 table is void, **but for a different reason than originally written**. The original said
"upstream PyAsc has completed the RegBased micro APIs, so these 81 no longer need batch hand-written registration in this repo".
After `fe96b79d` synced to `b44c97b`, reassessing against the actual supply, that claim does not hold; see the next section.

No acceptance impact: acceptance criterion 1 covers the **shared 47**, which never included these 81. But risk item
**R-1's description of these 81 is wrong** — it says "all fall in D3, the simplest tier (standard API, no tmp)";
actually counting the matrix: **64 need tmp, 55 pull extension headers, 49 have `Extend` in the API name**, with
12 call forms (existing implementations cover only `UnaryApiCall` / `UnaryApiTmpCall` / `BinaryApiTmpCall`;
`UnaryTemplateAttrApiTmpCall` 8, `UnaryDoubleOutputApiTmpCall` (Frexp), and the three
`*ToInt` all need new forms). Only 7 are truly "no tmp and no extension header": BitwiseNot / BitwiseOr /
BitwiseXor / FloorToInt / LShift / Log10 / RShift. **If this batch is really opened, re-estimate the workload against this ledger,
not against R-1's row.**

### ~~ATT tiling rejecting graphs containing `Scalar` nodes~~　**This entire section is wrong**

**Measured: `load_add_scalar_store` built and passed on the first try with correct numerics.** The scalar family now has a CPU E2E.
Details, instrumentation, and "why it was misjudged" are in
the [remaining-issues list](2026-09-22-afir-elementwise-remaining-issues_en.md)'s L-1.

The original text is preserved below as a complete cautionary tale — **a diagnostic tool's failure recorded as the thing under test's failure**:

> - Symptom: `codegen.GenerateForInductor` fails at the tiling stage.
>   `codegen_tiling.cpp:872`'s `codegen_func_` (ATT's `CodegenTiling`) returns false,
>   ATT leaves no log, only three GE-side lines `ErrorNo: 4294967295`.
> - Timing: the failure happens **before the MLIR bridge**; `CheckGeneratedKernel` never runs.
> - Reproduction: `ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_SLOG_PRINT_TO_STDOUT=1 ./build/.../MlirE2eCpu_<case>_generator`

Three errors:

1. This harness's `codegen_func_` **is not ATT**; it is `test/e2e/cpu/support/TilingStub.cpp`
   's stub, unconditionally `return false`. Any graph falling back to legacy tiling reports that line.
2. The order was reversed. `GenerateForInductor`'s first act is `RunMlirCodegen`; only when it returns
   `kNotSupported` does tiling run.
3. That reproduction command lacks `AF_ENABLE_MLIR_CODEGEN=1` and the cmake-baked `LD_LIBRARY_PATH`;
   missing either makes the MLIR path decline — **an otherwise-green case would report the same line**.
   **E2E always runs through the `check-e2e-cpu-<case-name>` target.**

---

## The Post-Pyasc-Sync Reassessment

`fe96b79d` synced `api/ascendc` to upstream `b44c97b`. The three items below were recounted against the synced code,
overturning several prior judgments.

### The reg-based APIs are micro APIs, not a second route

The wrappers in `v35/ascendc/api_regbase/*.h` **are themselves written with micro APIs**: `log1p.h`'s function body is entirely
`Reg::RegTensor` / `Reg::MaskReg` / `Reg::CreateMask` / `Reg::UpdateMask` / `Reg::LoadAlign`
written inside `__simd_vf__`, wrapped in a `Log1p(dst, src, calCount)` LocalTensor entry.
The synced `OpReg.td` emits `AscendC::Reg::*`, the same namespace.

So **AFIR never needed to express micro APIs** to use these wrappers: build an `ascendc.xxx_extend_reg_base`,
emit a tensor-level call, and the micro-API function body enters the kernel as header text inlined by `AscendCApiRegistry` —
`neg_extend_reg_base` walks exactly this route today. What `OpReg.td` unlocks is a different thing: **generating micro APIs directly
in MLIR**. The two are separate entry points, not substitutes.

### E8's 81 ops' supply was barely moved by the sync

| | Count | |
|---|---|---|
| A: no extension header + pyasc has the same-named op | 24 | Acos / Asin / Cosh / Digamma / Erfc / Lgamma / Tan / Xor / BitwiseOr ... |
| B: no extension header + pyasc has no op | 2 | FloorToInt / Fma |
| C: pulls extension headers; wrapper ops must be added in the fork | 55 | All 182 header texts are in `ascendc_reg_base_api_register.cpp`; missing are only the `ascendc.*` td defs — today the whole fork has only `neg_extend_reg_base` |

The sync's contribution to this table is **Log2 / Log10 / Mod, three ops**; the other 27 were there before the sync.

~~**Those 24 in group A look ready but are all blocked by deviation 6**~~ — **that sentence is wrong, see the next item**. Deviation 6 is not a gate,
group A's 24 are not in the acceptance 47 either; whether they are ready needs a separate check this document has not done.

### ~~Deviation 6 (`isReuseSource`) is the master gate for the whole MathLibraryOp family~~　**Entirely overturned; it was never a gate**

**What follows is a correction. The original said "nothing in the dialect can produce a value that would be emitted as a compile-time constant",
and therefore judged the whole `UnaryMathOp` / `BinaryMathOp` family (Tanh / Erf plus E8 group A's 24, "26 unlocked together") blocked by it. That sentence is wrong, verified on the spot.**

The fact is that `arith.constant false : i1` goes through `printConstantOp` (`Target/AscendC/Common.cpp:19`)
and prints as `constexpr bool`: there everything except f16 prints `constexpr ` first, then `emitIntegerType`
prints i1 as `bool`. And `constexpr bool` is a legal non-type template argument. Hand-writing
`"ascendc.tanh"(%dst, %src, %n, %reuse)` through `ascir-translate` gives:

```c++
constexpr bool c0_i1 = false;
AscendC::Tanh<float, c0_i1>(v1, v2, c128_i32);
```

**So neither adding a set of ops without that template argument for the Math family nor changing CodeEmitter is needed.**
Materializing one `arith.constant false` in the lowering suffices — `afir.tanh` / `afir.erf` were
wired exactly this way, see "Tanh / Erf: wired" below.

Two numbers hung on this are also corrected along the way:

- "26 unlocked together" does not hold. **E8 group A's 24 were never blocked by this**; they are not in the acceptance
  47 (see "E8 cancelled" and "this PR's boundary" above), and this round does not wire them along the way. What this really affects
  is Tanh / Erf, two ops.
- The original's "the sync did not touch those two lines" is correct but unimportant — those two lines were never wrong to begin with.

---

## VF Fusion's On-Site Record (**a separate PR, outside the elementwise slice's scope**)

Written here so it is not reinvented. **VF fusion is not a pass for MLIR to do; legacy already did it at the schedule
stage**:

```
optimize::Optimizer::Optimize
  └─ BufQueAllocator::ProcessSingleImplGraph        (optimize/buffer_allocate/buf_que_allocator.cpp:907)
       └─ platform.PartitionSubFunctions(impl_graph)
            └─ VectorFuncPartitioner::Partition()   (v35/optimize/partition/vector_func_partitioner.cpp:465)
                 InitClusters → MergeClusters → SortClusters → BuildSubgraphs
       └─ only then AllocBufQueForSingleImplGraph
```

It happens **before** buffer / queue allocation, so "the fusion decision cannot see it, UB is already allocated" is not a problem.

- **Output shape**: one cluster becomes an `af::ascir_op::VectorFunc` node
  (`<graph>_VfNode_<n>`), with attribute `sub_graph_name` pointing at a real AscGraph subgraph
  (`<graph>_VfSubgraph_<n>`, hung in via `impl_graph_.AddSubGraph`, inheriting the parent graph's axis list).
- **Trigger**: `PartitionSubFunctions` is a platform hook; `PlatformV1::PartitionSubFunctions`
  is an empty implementation (`optimize/platform/v1/platformv1.cpp:30`); only PlatformV2 (SoC `3510` /
  `5102` / `9202`) really runs it.
- **Coverage**: `AscIrCodegen::IsVectorFunctionSupported`'s base returns false, with 23 ops in v2
  overriding to true — Add / Sub / Mul / Div / TrueDiv / Maximum / Minimum / Abs / Exp / Ln /
  Sqrt / Rsqrt / Neg / Relu / Cast / Broadcast / Compare / Where / LeakyRelu / LogicalOr /
  BitwiseNot / Arange / IndirectLoad. The partitioner tightens further: tail-axis stride≠1 does not fuse, Cast opts out when the graph has reduce,
  and `kMinVfNodesNum = 2` (single nodes do not fuse, with the Arange singleton and brc-inline exceptions).
- **Downstream all wired**: ATT-side `VectorFunctionGraphParser` parses child nodes and `vf_perf_utils` costs by micro
  API count; the codegen side's `v35/codegen/micro_api_call/` has 12 emitters producing `AscendC::Reg::*`.
- **The MLIR side is zero**: apart from scanning scripts and documents, `mlir/` has not one line mentioning `VectorFunc`, and the bridge registry
  lacks it too. The plan's line 27 "VectorFunc / Micro / SIMT scalar paths deferred (reg-based only)" is exactly this,
  deliberately excluded.

**Why it does not affect E5 / E6**: nodes outside VF regions stay in the parent graph and walk ordinary v2 codegen emitting tensor-level
reg-base calls (the `cluster->Nodes().size() < kMinVfNodesNum` branch in `BuildSubgraphs` just
`continue`s). So **the two implementations do not become dead code because of VF**, and E5 / E6 are written as planned.
Conversely, the ops E5 / E6 wire are exactly the VF PR's inputs.

**The starting point when picking this up**: `tests/v35/st/backend_e2e_v2/vf_scalar_fusion_comprehensive_test/` is a ready-made
template (`RuntimeStubV2` switching to 3510 → `optimizer.Optimize` → `codegen.Generate` → comparing the expected
kernel), plus `tests/v35/ut/optimize/test_vf_partition.cpp` and
`tests/v35/st/optimize/vector_func_st.cpp`. Note **MLIR's E2E harness pins the SoC to
`Ascend910B1`** (`mlir/test/e2e/cpu/CMakeLists.txt:9`), walking V1 where VF never triggers;
the first probe should skip MLIR E2E and run a pure-optimize spike dumping the partitioned impl graphs.

The first structural question to answer: **`VectorFunc` is a node carrying a subgraph, while the bridge today assumes
"one AscGraph node → one AFIR op"**. AFIR must either get a region-carrying op, or the bridge
flattens the subgraph and finds another way to preserve "these nodes are one region".

---

## E5 Wrap-Up and Three Overturned Judgments

After E5's Select / Where, three items remained, all done or investigated. **Two of the originally written blockers,
checked against the code, do not hold** — recorded here because they had been written into later waves' plans as "prerequisites".

### ClipByValue　**Wired on both sides**

Both sides have the same-named `ClipByValue`, both contiguous-tile forms with no loop form: mem
`ClipByValue(dst, x, min, max, calCount, tmp_buf)` (needs tmp), reg same-named but without tmp (forwarding to
`Clamp`). One extension header per side, with both header texts already in their respective registries — **preliminary A is not needed**.

The ternary ODS therefore splits into two families differing in one thing: whether the first operand enters `AllElementTypesMatch`.
The select family's is a ui8 mask and does not; the clip family's is x, same dtype as min / max and the result, and does. The trunk is lifted into
`AFIR_BufferizableTernaryElementwiseBase` taking a trait list, leaving each family one class header. Along the way
`AFIR_TernaryOpBase` / `AFIR_TernaryOp` / `AFIR_TernaryMathOp` are deleted — clip was their only
instance, and after the base swap not one instance remains (the same rule as closure item 5).

`clipbyvalue.h`'s original overload is `(tmp_buf, calCount)`, opposite to the rest of this family's wrappers. A
reverse forwarding overload was added so the MLIR route has only one argument order, sharing one emitter with the select family; the original overload is untouched,
and legacy's generated kernel text is unchanged by a single word.

### MaskedFill reg side　**The originally written blocker was wrong, and this op cannot reach the formal flow anyway**

E5's commit message says "that UB block is reserved for the scalar form spreading block tensors". **It is not.** Three points:

- Block tensors have their own 32-byte TBuf (`TPipe::BlkTensorAllocAndInit`, emitting `InitBuffer(<name>_tbuf, 32)` per `Scalar`
  node), a separate UB block from the node's tmp buffer.
- `WhereRegApiCall`'s .cpp and .h contain `tmp` **0 times** (none of the five branches),
  and `where_reg_base.h`'s five `WhereExtend` overloads have no tmp parameter either. That UB was allocated with nobody using it.
- It is a v1 copy-paste leftover: v1's `SelectAscIrCodegenImpl` base already had `CalcSelectTmpSize`,
  and `CalcMaskedFillTmpSize`'s body is just `return CalcSelectTmpSize(node);` — that override
  was an identity in v1. The v2 parent stopped needing tmp, and the override was carried over verbatim.

More importantly: `MaskedFillInputReorderPass` unconditionally rewrites **every** MaskedFill node into
`Select` (the only skip condition is input count < 3, with no capability criterion), registered in both the V1 and V2 pass runners,
running at the very front of `Optimizer::Optimize` — before scheduling, before buffer allocation, before the bridge. So
`MaskedFillAscIrCodegenImpl{,V2}` is unreachable on both sides, and legacy's sole case
(`tests/st/backend_e2e/isinf_maskedfill_test`) reaches codegen with the node already a Select.

**Inference**: the reg side blocks nothing and cannot be proven by E2E either; E5's registered mem side is likewise reachable only by
hand-written MLIR. Closing it out means legacy deleting that override (and v1's identity one along the way), with AFIR registered as
`TakesTmpBuffer=false` — the benefit is removing an unused UB block, not "wiring an op".
**MaskedFill's item in acceptance criterion 1 must be redefined**: it cannot be "end to end".

### "The scalar-form call set" is not those three's prerequisite

The original said "`Where<true,true>` + second-to-last stride is the shared prerequisite of MaskedFill reg side, the comparison family, and
TrueDiv". None of the three holds, and it conflates **two things**:

- **The loop (2D) form**: taken only when `outer_repeats` is non-empty; `Where<false,false>`'s ordinary tensor form also walks
  this branch, unrelated to scalars. That is the set "contiguous tile + element count" cannot express.
- **Scalar spreading block tensors**: `<true,*>` plus `local_blk_tensor_of_X[0]`, appearing only in the loop form.
  In the contiguous form scalars print directly as C++ scalars (`GenerateNoLoopCase`, 5 arguments), which is the tensor-scalar form
  E3 already did.

The comparison family does not need it: `CompareV2ApiCall` in the contiguous form emits
`CompareExtend<T, 1, CMPMODE::X>(y[off], x1[off], x2[off], {size}, {1}, {1})` — dim=1 with
all-literal-1 stride arrays, expressible by today's model. What it really needs is the one new emitter shape: "a template argument carrying CMPMODE + brace-init array arguments". TrueDiv likewise: tensor-tensor is the contiguous form,
expressible today.

**The claim in this section that "TrueDiv's new thing is the explicit dtype template argument" was later falsified.** Legacy prints
`TrueDivExtend<T, Ty>(y, x1, x2, tmp, size)`, but `printApiExtensionBinary` prints not a single template argument and still compiles — both template parameters are deducible from the arguments (`dst` is `LocalTensor<U>` and the two srcs
are `LocalTensor<T>`). **Wiring it changed not one line of emitter.** Do not reserve the "explicit template argument" shape for `Pow` / `Cast`
based on this section; first check whether the wrapper signature can deduce it.

**So the loop form should be pulled out of "E5 / the comparison family's prerequisite" and scheduled separately**; it blocks nobody.

### Three bugs fixed along the way

All stumbled into while writing cases, not found by reading code.

1. **`where.h` lacks the `utils.h` leading header** (introduced in E5, a real bug). `where.h` and `duplicate.h` both use
   `KernelUtils::` and `MAX_REPEAT_TIME`, declared only in `utils.h`, and `WhereContiguousOp` does not
   declare the leading header — the generated kernel fails to compile. The select family had only lit then (comparing call text, not compiling the inlined
   headers), so it stayed green all the way; it was the new clip E2E that hit the same thing on `clipbyvalue.h`, both fixed together.
2. **`AscGraphBuilder::Select`'s `follow_index`** (test framework). It inherits the output tensor's attributes from the **mask** by default value 0,
   making the select node's output dtype ui8. Changed to follow the second input.
3. **`AddConfiguredOp`** (test framework, new). Ops with their own `ir_attr`s (LeakyRelu's
   `negative_slope`) could not pass the generic `Op<>` channel; added a callback applied to the op before building the node.

---

## E2E Shapes Switched to 2~4 Axes, and the Movement Alignment Defect It Exposed (2026-09-23)

**This wave wired no op; its output was a defect that silently computes wrong on the NPU.**

### 1. What Was Done

All 44 `[128]` registrations (the `x128`-suffixed ones in `ctest -N`) replaced with **2~4 axes, each axis drawing a
random value from [1, 512]**. Two constraints:

- **Fixed seed, drawn once, written as literals in CMake.** Not random per run — a case whose shape changes every run
  cannot reproduce a red, which is the same as having no case.
- **Total element count constrained to [2048, 262144].** The lower bound guarantees one pass's count exceeds one repeat
  (64 for f32 / 256 for ui8), and the upper bound keeps the slowest case in seconds (comparison: the existing `128x128x128`
  is 2M elements, 2.5 seconds). Each axis is drawn log-uniformly, so 4-axis shapes also land in this range.

Registration names changed to "directory name + shape suffix" (`load_add_store_1x67x209`), the same form as the existing
`load_add_store_128x23x5`. **Shapes live only in CMakeLists**, with case sources reading the generated
`CaseConfig.h`, so the vast majority of the 44 needed no C++ change. Seven case directories touched C++, each with a reason:
`load_exp_sqrt_store` (the sweep-style negative assertion, item 4 below), `load_add_index_expr_dynamic_store`
(graph building and expected values, item 5 below), `load_abs_reciprocal_store` (its local `CountOccurrences` moved into
the shared `E2eCase.h`, because the second case needs it), and 4 others (`load_add_index_expr_store` /
`load_add_scalar_store` / `load_bitwise_and_store` / `load_leaky_relu_store`) whose comments mention
`[128]` or "this shape cannot probe it", which stopped holding once shapes changed.

### 1.5 Axes Are Merged into One Then Split — That Is **Normal and Correct**

The scheduler merges all axes into one then splits; the generated kernel has only **one** loop level, with TilingData field names saying so on
their face: `load_isnan_store_14x4x161x4` is `z0z1z2z3t_size`, and so is `load_add3_store_3x5x2x382`.

**Axis merging happens in legacy's optimizer; MLIR never sees the unmerged form**: `optimize.cpp:898` calls
`impl_graph.MergeAxis`, and `optimize.cpp:965` even dumps a dedicated `AfterMergeAxis` stage.
This is also pointwise's standard practice (Inductor collapses pointwise into one `xnumel`; TVM / Halide's canonical
schedule is `fuse` → `split` → `vectorize`; XLA's elementwise fusion emits linear indices directly).
The reason: elementwise has no data reuse, all operands share one layout, iteration order is free, and one flat axis gives the widest
vectors and the cheapest index arithmetic. **Do not try to make elementwise keep multi-level loops.**

From this, the axis this wave covers is "**the post-merge total does not split evenly**" — exactly the thing that exposed the alignment defect below. And the list's L-7 item "the `TransferPlan`
models only one vectorized axis" restriction **never belonged to elementwise**:
it appears only when merging is illegal (a broadcast operand's stride 0, transpose / non-contiguous slice, reduce along an inner axis,
and matmul / conv split for reuse). Do not use this wave to cover it, and do not feel this wave under-delivered because it did not.

A free bonus: `load_neg_reg_base_store_506x1x14x4` merges into `z0z2z3t_size` — **the size-1
axis disappears entirely**. Several cases with 1s in their shapes now pin this behavior, which nothing did before.

### 2. 26 Turned Red on the Spot, All with the Same Root Cause

`AscendC::DataCopy` requires `count * sizeof(T)` to be 32B aligned:

```
[ERROR][Block_2][AIV_0][kernel.cpp:830][DataCopyCheck] ... count * sizeof(T) must be 32B
align, current count value is 4659. In NPU mode, no error is reported. The value is
rounded down by 32B.
```

The tile's element count is a runtime TilingData field, and **tail blocks and full blocks take the same statement**
(`v68 = v67 ? v37 : v11`), so any graph whose total does not split evenly has a misaligned tail block.
**The NPU reports no error and rounds down to 32B — the tail is silently dropped.**

`[128]` hides it thoroughly: f32's 128 elements are 512B, always aligned. **This is the same blindness as L-2**, but with
heavier consequences: L-2 is one attribute's default polarity; this one is every mem-side graph's movement.

**The criterion is per-dtype and decided only after block splitting; looking at the total cannot tell.** Of the 44, exactly 26 have totals that are not multiples of 8
(f32's 32B = 8 elements), and exactly 26 turned red — but **not the same batch**:
`load_isnan_store_14x4x161x4`'s total 36064 is a multiple of 8 yet still turned red, because its output is ui8,
where 32B = 32 elements; `load_bitwise_and_store_56x73` is i16, needing 16. So when picking shapes, do not compute
"does the total divide evenly" — **each tensor computes by its own dtype, and what must be computed is the tail block's count after splitting**.

### 3. The Fix: Always Emit `DataCopyPadExtend`

`DataMovement.cpp` originally registered four implementations (`load.gm_ub` / `load.gm_ub.data_copy_pad_extend`
and store's two), selected by `DataMovementSelectionPolicy` per `TargetFeature::DataCopyPadExtend`,
with that feature derived from NpuArch, 2201 = Unavailable. Changed to one implementation per op, always emitting the wrapper, matching legacy's `load_api_call.cpp` / `store_api_call.cpp`
— those two spots have no second route either.

**No branching on "whether count is aligned"**: at lowering time the runtime count's alignment is invisible,
and branching by shape would leave another path walked only on some shapes — exactly this defect's original shape.

**Performance**: on par with legacy, not a regression. `DataCopyPadExtend` expands to `AscendC::DataCopyPad`,
with `blockCount = 1` and `blockLen = count * sizeof(T)` — still one contiguous movement; legacy's v1 / v2 Load and
Store already always take it, so the MLIR route goes from "one fewer pad handling than legacy" to "verbatim
identical to legacy". What the bare `DataCopy` bought in speed was correct results on aligned shapes plus wrong results on unaligned ones.

Deleted with it: `TargetFeature::DataCopyPadExtend` entirely (the enum, the per-arch fallback, the loader's name
table). Its only consumer was this gate, and its judgment was itself wrong — `DataCopyPadExtend` is defined in the **mem side**'s
`autofuse/ascendc/api/datacopy.h`, a mere template wrapper of `AscendC::DataCopyPad`, with no
arch check in the header. The two UTs covering only this feature were changed to exercise `RegBasedApiFamily` (that item previously had **zero direct
coverage**; deleting it would have been a net loss).

### 4. Three Things Worth Remembering

- **Correctness is not argued.** The reg side's half has always walked `DataCopyPadExtend`: after the shape change, the 4
  reg-base cases (`load_cast_reg_base_store_255x3x335` etc., with shapes nastier than the mem side's)
  **did not turn one red**. Half of the fix was already running in production before the change.
- **"It will drag in a lot" estimates must be grepped before being written.** Both the list's L-7 and the broadcast design document say "opening this gate
  will change 40-plus mem-side E2Es' and a batch of lit tests' Load / Store text", hence judged "a separate item".
  What actually needed changing was **2 lit files**, with not one E2E's `CheckGeneratedKernel` checking movement text.
  Off by an order of magnitude, and that wrong estimate delayed a silently-wrong defect by a round.
- **When counting "how many files are affected", search both spellings.** That "2" was first counted as 1: only
  `DataCopy` was grepped (**the emitted C++ text**), missing `data_copy_l2` (**the dialect op name**).
  The missed one was `demo/afir_pipeline_sync_canonical.mlir`, whose `FINAL` pins the lowering's
  artifact, turning red only on a full run. **The same thing has three spellings in this repo**: `DataCopyPadExtend` (C++),
  `data_copy_pad_extend` (dialect op), and `.data_copy_pad_extend` (implementation id).
  Also, `demo/ascendc_vector_target.mlir` hand-writes `ascendc.data_copy_l2` for dialect round-tripping;
  that op remains in the dialect and that case stays green — **not producing it does not mean deleting it**.
- **Sweep-style negative assertions get broken by unrelated changes, while they meant to say something else.**
  `load_exp_sqrt_store` asserts the kernel has "not one `Extend<` and not one `__ASCENDC_API_`",
  intending "exp / sqrt do not go through the wrapper", but it was written as a whole-kernel sweep, so any movement change turned it red.
  Changed to counting (`Extend<` twice = load and store, `#define __ASCENDC_API_` once = `datacopy.h`),
  with no loss of strength. **When writing negative assertions, make the subject clear: this op does not have it, or the whole kernel does not.**

### 5. Verification

`bash ./mlir-test.sh` all four targets green: `check-ut` / `check-lit` (162 cases at 100%) / `check-st` /
`check-e2e`, exit code 0. CPU E2E **47 / 47**, including 4 reg-base and 3 existing-shape cases.

**Both layers verified, not just looking at green**:

- Before the fix, 26 red reporting `DataCopyCheck`; after, the same shapes all green. **The red round was the instrumentation**
  — proving these shapes really reach that criterion, not "shapes changed but nothing new was covered".
- The reg side's 4 were green **before** the product code changed (they already walked the wrapper), and stayed green after: the change did not
  touch the half that was already right.

### 6. `load_add_index_expr_dynamic_store` Also Made Truly Multi-Axis

This case originally registered one size var with the value set to the total element count, so multi-axis shapes still gave one axis. Changed to **registering one symbol per
axis** (`s0` / `s1` / ...), with `g_e2eRuntimeShapeArgs` giving values per axis. The expression is still
`2 * s0`, so it now pins "multiple runtime size fields + axes not participating in substitution" — with one axis the latter is
indistinguishable from "no axes". KernelTest's hard-coded `kRuntimeExtent = 128` changed to read from the shape table.

The working evidence is the generated tiling entry signature, not the case being green:

```cpp
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, ...)
  return AutofuseTiling(24, 16, 2, 3, tiling, workspaceSize, blockDim, nullptr);
```

Four `uint32_t` parameters, valued per axis. **Degenerating to one axis would leave one parameter here, while the case stays green.**

---

## The Three Emission Rules for Scalar Forms (2026-09-24)

Seven ops' scalar forms wired together: **Sub / TrueDiv (mem only), Div / Pow / ClipByValue / Select /
Where (both sides)**. This wave's output was not seven ops but splitting "how scalar forms are emitted" into three rules —
before this there was only the first, and following it for the other two families would **silently compute wrong**.

| Rule | Ops | The call legacy emits | Why this rule |
|---|---|---|---|
| One: the tile moves to the first position, direction discarded | add / mul / maximum / minimum / eq / ne / logical_and / logical_or | `Adds(dst, tile, s, cnt)` | Commutative; verbatim identical after swapping |
| Two: the tile moves to the first position, **the direction lands in a bool template argument** | sub / div / truediv | `Subs<T, IS_SCALAR_LATTER>(dst, tile, s, tmp, cnt)` | Non-commutative; `a - s` versus `s - a` distinguished by that bit |
| Three: **positions preserved as-is** | pow / select / where / clip_by_value | `Pow(dst, a, b, tmp, cnt)`, `Where(dst, mask, a, b, cnt, tmp)` | The supply is **same-named overloads**; C++ overload resolution picks where the scalar sits, with no template argument carrying direction |

**Rule three is this wave's easiest place to go wrong.** The existing `emissionOrder` always moves the shaped operand to the first
argument position — right for rules one and two, but for rule three it would emit `s ^ x` as `x ^ s`: **both are legal C++ and both compile**,
they just compute different things. So rule three gets its own pattern (`BinaryScalarInPlaceConversionPattern`),
with `emissionOrder` used there only to validate the form and find which is the tile, emitting in AFIR's original order.

### The Change Surface

- **AFIR ODS**: `sub` / `div` / `truediv` / `pow` gain `scalarOperand = "any"`; the two ternary families gain a
  `scalarInputs` field (loosening only the latter two inputs; the first is always a tile). The `"any"` comment is corrected along the way — it originally said
  "only for commutative ops"; now it says "either side may be the scalar, and how direction is emitted is the lowering's business".
- **fork td**: rule two needs 4 new defs (`Subs` / `Divs` / `TrueDivExtends` / `DivExtends`, all with
  `isScalarLatter` attributes); **rule three needs not one new def**, only loosening the possibly-scalar operand from
  `AscendC_LocalTensor` to `AnyType`.
- **emitter**: rule two gets one new trunk `printApiExtensionScalarBinary` (the template argument must be written out; the direction
  bit cannot skip past the preceding dtype); rule three reuses the existing trunk.
- **conversion**: two new patterns (direction / original order), with the ternary `getTensorTypes` and
  `materializeOperandTiles` changed to judge "is it a tile" one by one.

### Four Things Verified Out

1. **`Sub` / `TrueDiv`'s reg side not being wired was checked**: `SubExtends` supply exists in `sub_reg_base.h`,
   but legacy v2's `IsScalarInputSupported` returns false (the matrix's `reg_scalar` column is its summary);
   scheduling cannot produce such graphs. Wiring it would be an implementation nobody reaches.
2. **`Select` / `Where`'s scalar cells were recorded in neither prior document.** The matrix says
   `is_scalar_list[0] == false`, not `no` — the latter two inputs can each be scalars; only the mask cannot.
   L-4's "out of scope" item listed five ops, missing these two.
3. **That blocker in `queryScalarInput` is fake.** The original says the scalar form "takes another call form
   (`Where<true, true>` plus second-to-last stride)". `where.h`'s three scalar overloads (self-labeled in the header as
   "scenarios 1/2/3") are `template <typename T> Where(dst, mask, src0, src1, size, tmp)`, same name and position as the
   tensor form, with no bool template argument and no stride. **Yet another "the document says it is stuck" that does not hold**
   — this time the carrier is not a design document but a comment in product code, even easier to mistake for fact.
4. **clip's three scalar overloads lack one argument order, catchable only by E2E.** The header's scenarios 2/3/4 are
   `(…, tmp_buf, calCount)`, while this route's family's argument order is `(…, calCount, tmp_buf)`
   (scenario 1 had a forwarding overload added earlier to unify it). Six lit tests **all green** — they compare the emitted text, which is
   correct; what turned red was the device compiler: `no matching function for call to ClipByValue(...)`.
   Yet another "lit green does not prove the kernel compiles"; three forwarding overloads were added per scenario 1's same approach.
5. **`ClipByValue`'s `x` cannot be a scalar, though the matrix cell says `any`.** The header has only the
   "all three scalars" overload accepting a scalar `src_x`, and it has no count / tmp parameters. The matrix's `any` is
   `IsScalarInputSupported`'s summary, **wider than the overloads that really exist in the header** — legacy itself
   fails to compile on that combination too. Write by the header, not the matrix.

### Verification

- Six lit tests: `afir-scalar-binary-direction-api.mlir` (three ops × two directions, template arguments and id),
  `...-reg-base-api.mlir`, `afir-pow-scalar-api.mlir` (argument positions in both directions),
  `afir-ternary-scalar-api.mlir` (three scalar combinations), `...-reg-base-api.mlir`,
  and `afir-ternary-scalar-invalid.mlir` (a scalar first operand must be rejected by ODS).
- Two CPU E2Es, each pinning one rule's numerics: `load_scalar_sub_store` (`2.5 - x`; writing the direction bit backwards gives
  `x - 2.5`, red element-wise) and `load_clip_by_value_scalar_store` (`clip(x, -1, 1)`, with asymmetric bounds —
  wrong positions turn it red).
- Instrumentation verified: pinning the direction bit to `true` turns the lit red on the spot.

---

## The Remaining Five Ops' E2E Numerical Coverage, and the Loop Generation Defect It Exposed (2026-09-24)

The previous section wired seven ops with only two E2Es (`sub` and `clip_by_value`). **The remaining five are now filled in**:
`div` / `truediv` (rule two), `pow` / `select` / `where` (rule three), one case per op, all
mem side, `Ascend910B1`. All seven ops now have one numerical case each.

### 1. What Each of the Five Cases Pins

| Case | Graph | What it pins |
|---|---|---|
| `load_scalar_div_store` | `4.0 / x` | The direction bit `false`. `Divs<T, false>` and `Subs<T, false>` **share no code**: in `scalar_div.h` the direction lands in `BinaryRepeatParams`' four strides and two argument orders, a section only `false` reaches |
| `load_truediv_scalar_store` | `x / 4`, i32 → f32 | The direction bit `true`, **the first numerical case on the default side**; plus the i32 branch: the tile first `Cast`s to f32 and the scalar strong-converts by `U`, with the cast result and `Divs`'s `Duplicate` sharing one tmp in two segments |
| `load_scalar_pow_store` | `2.0 ^ x` | The argument **position**. `x ^ 2` and `2 ^ x` are both legal C++ and both compile, with normal text even at the lit level |
| `load_select_scalar_store` | `isnan(p) ? 3.0 : v` | The scalar in the then position (`where.h` scenario 2) |
| `load_where_scalar_store` | `isnan(p) ? v : 7.0` | The scalar in the else position (`where.h` scenario 3), **also `afir.where`'s first E2E** |

`select` and `where` emit the same call on this route, differing only in implementation id, invisible in the kernel text —
**so each op keeps one case**, the same reason `load_div_store` / `load_sub_store` are two files.

Value choices: `div` takes integer powers of ±2, `truediv` integers from [-9, 9], the select family odd multiples of 0.25,
with quotients and results exact in f32, compared element-wise for equality; only `pow` compares relatively (the device computes `exp(x·ln2)`,
the stance copied from `load_pow_store`). Each case's values make the "emitted backwards" function differ from the expectation **everywhere**;
for `pow`, only `x = 2` matches among the seven points.

### 2. The Exposed Defect: Loop Generation Hoists Only `memref.alloc`, Not Scalar Constants

**`select` / `where` turned red at codegen**, reporting `operand #1/#2 does not dominate this
use`, without even generating a kernel.

- **Root cause**: `LoopGeneratePass` builds the loop at **the first AFIR op's position**, then moves the scheduled-out ops
  into the `scf.for`. `hoistLoopInvariantAllocations` lifts only the `memref.alloc` chain above the loop,
  while the bridge builds `Scalar` / `IndexExpr`'s `arith.constant` **in place** following the AscGraph's node order.
  When the node comes after the first movement, the constant stays **after** the loop, with the op using it already inside the loop body.
- **Why nobody hit it before**: `load_add_scalar_store` / `load_scalar_sub_store` /
  `load_clip_by_value_scalar_store`'s graphs each have a single `Load`, with the scalar node before it, so the constant lands exactly
  before the first AFIR op. **This batch's mask is computed in-graph by `Isnan`**, with the scalar sandwiched between two computes,
  reaching that later position for the first time.
- **Fix** (`LoopGenerate.cpp`): the hoisting seed changes from "the operand is a `memref.alloc`" to
  "the operand's definer is **not** a scheduled-out op". `memref.alloc` is just the most common kind;
  this change covers "every loop-invariant value read by a scheduled-out op", not one more special case.
  The recursive-collection branch is untouched — it still errors on hitting scheduling results, with only the message's "buffer sizes" wording
  loosened.
- **Criteria**: lit `afir-loop-generate-scalar-hoist.mlir` (the constant deliberately written after the first `afir.load`,
  checking it prints before the `scf.for` while `afir.add` uses it inside the loop body) + the two E2Es.
  **All three verified to turn red**: before the fix the lit reports the dominance error directly, and both E2Es fail at the codegen stage.

### 3. Instrumentation

Three spots, each turning the corresponding case red **numerically** (to confirm the red is numerical, not `CheckGeneratedKernel`
text assertions, the five cases' text assertions were temporarily removed during verification):

- Pinning the direction bit to `true` turns `load_scalar_div_store` red (`0.0625` versus `16`); pinning `false` turns
  `load_truediv_scalar_store` red (`-0.44444445` versus `-2.25`). **Each direction needs its own instrumentation**:
  pinning to one side leaves the case already on that side green.
- Changing rule three's emission order to `{1, 0}` turns `load_scalar_pow_store` red.
- Swapping the ternary's `source0` / `source1` turns `load_select_scalar_store` and
  `load_where_scalar_store` red.

After this batch, CPU E2E is **51 directories / 54 registered cases**, with 4 running per `PLATFORM reg_base`
(the post-reg-side numbers are in the next section).

---

## The Reg Side's Scalar-Form Completion (2026-09-24)

**Not one of the 12 `*.tensor_scalar.*_reg_base` implementations had ever been seen by any compiler.**
The four reg-base cases (cast / sign / eq / neg, added by L-13) are all tensor forms; the scalar half has only lit.
This is exactly L-13's own lesson — **lit compares emitted text, and the wrapper header is wholly inlined into the kernel**;
one missing leading header or one missing overload only explodes at the device compiler. Neither document recorded this hole.

### 1. Fill by def, Not by Op

The reg side's scalar implementations land on **6 different AscendC defs**, one case per def:

| Case | Def | Difference from the mem side |
|---|---|---|
| `load_scalar_div_reg_base_store` | `DivExtendsRegBaseOp` | Also carries the direction bit but **takes no tmp** (the mem side's `Divs` needs a block for the `Duplicate`d block), and no `utils.h` |
| `load_scalar_pow_reg_base_store` | `PowRegBaseOp` | Same def as the tensor form; the two `pow.h`s' include guards **collide**, so pin the reg-only `pow_config` / `PowerAlgo` |
| `load_select_scalar_reg_base_store` | `WhereContiguousRegBaseOp` | Different wrapper name (`Where` → `WhereExtend`), no tmp, does not inline `duplicate.h`; the mask route on the reg side emits the standard `AscendC::IsNan` |
| `load_clip_by_value_scalar_reg_base_store` | `ClipByValueContiguousRegBaseOp` | The guards collide again, pinning the reg-only `Clamp` / mem-only `AscendC::ClampMax`; the argument order lacks one tmp |
| `load_eq_scalar_reg_base_store` | `CompareScalarExtendContiguousRegBaseOp` | Paired with `load_eq_reg_base_store`: that one walks the tensor `CompareExtend`, this one walks the **other function** `CompareScalarExtend`. All six comparison ops share this def |
| `load_logical_and_scalar_reg_base_store` | `LogicalAndExtendsRegBaseOp` | This family's reg side **has the scalar form only for `logical_and`** (`logical_or` is unregistered); no tmp, no `utils.h`, both opposite to the mem side |

The first four share **the same graph and the same numerical assertions as their mem-side counterparts, differing only in SoC**, following
`load_neg_reg_base_store`'s approach. The last two are new graphs: the mem side never had scalar cases for these two either.

### 2. Three Things Verified Out

1. **The two sides' tmp contracts are reversed in three spots**: `div` / `logical_and` / `clip`'s mem side wants tmp, the reg side
   does not. The scheduling side computes UB branching by NpuArch, and when the two sides disagree, `checkTmpBuffer` judges unsupported on the spot
   — so these are also the criteria that "all three SoC-switching spots were changed correctly".
2. **`select`'s reg side is `TmpBufferUse::Unused`**: the scheduler still allocates a block, `WhereExtend`'s signature
   lacks that parameter, so the kernel has a `TBuf` that is taken out, `ReinterpretCast`ed, and **read by no call**.
   The same shape as `load_eq_reg_base_store`; it must not be optimized away.
3. **Guard collisions in two spots** (`pow` / `clipbyvalue`), where the pin-the-header criterion fails outright on these two ops
   — the only option is pinning each header's own unique function names. Dump the actual output before writing such criteria.

### 3. Instrumentation

Removing `load_clip_by_value_scalar_reg_base_store`'s `PLATFORM reg_base` (sending it back to the
mem side) turns all three of `Case.cpp`'s assertions red simultaneously: the argument-order one, the `Clamp` one, and the no-`TBuf` one.
**This one instrumentation covers the whole batch** — proving these cases really distinguish the sides, not "green either way the SoC goes".

The numerical side needs no separate instrumentation: the first four's numerical assertions are verbatim identical to their mem-side counterparts, and the previous section's three
instrumentation points strike **conversion code shared by both sides**.

CPU E2E is now **57 directories / 60 registered cases**, with **10** running per `PLATFORM reg_base`.

---

## Remaining Tasks

**It is not just E5 / E6 / E7 left.** The table below is the pre-E5 stance; **the current actual numbers are in this section's end-of-section
"recount"**: after E5 finished and LeakyRelu / BitwiseAnd / FloorDiv / Remainder were wired, 24 of 47 were wired
(with Broadcast hanging on the whitelist but still a dead end then), leaving 20 ops plus 3 non-ops.

Counting by op, of the 47 shared elementwise **31** remain unwired,
and E5's and E6's lists cover only 14 of them:

| Destination | Ops | Count |
|---|---|---|
| E5 (listed in the plan) | Select / Where / ClipByValue / MaskedFill | 4 |
| E6 (listed in the plan) | Broadcast / Cast / Div / TrueDiv / Pow / FloorDiv / Remainder / Axpy / Gelu / LeakyRelu | 10 |
| **E6 (missed by the plan, added this time)** | **Sub / BitwiseAnd / Sign** | **3** |
| E3 remaining tiers | `ScalarData` / `IndexExpr` | 2 |
| **Suspended, still with no assigned wave** | Rsqrt / LogicalNot / Tanh / Erf / Eq / Ne / Lt / Le / Gt / Ge / LogicalAnd / LogicalOr | **12** |

Where the three missed ones came from:

- **Sub**: the plan's E3-4 and deviations both say "after Sub / Div's tensor-tensor form (E6)",
  but E6's row lists only Div, not Sub. An omission, not a separate arrangement.
- **BitwiseAnd**: D2, mem `BitwiseAndExtend` + `bitwise_and.h` + tmp; reg `BitwiseAnd`
  headerless and tmpless — the same shape as the already-done Reciprocal, the cheapest of the remainder.
- **Sign**: D2, both sides through wrappers and both needing tmp (`cast.h;sign.h` vs `cast.h;sign_reg_base.h`),
  blocked by the "one op, two extension headers" item below.

So the order is: **E3's remaining tiers → E5 → E6 → E7**, with the 12 suspended ops each needing a landing point before E7,
or acceptance criterion 1 (all 47 end to end) cannot be met.

### The Recount (after the comparison family)

A difference set recomputed against `ascir_op_lowering_matrix.csv` (`family == elementwise`) and
`AFIR_BRIDGE_OPERATION_REGISTRY`'s `Both` column, not hand-counted.
**This table is a partition of elementwise; the three rows must sum to 47** — not the bridge registry's row count,
which is in "what has landed" above with a different stance.

| | Count |
|---|---|
| Buffer form wired | 44 (including Broadcast, no longer a dead end since 2026-09-23) |
| Ops not yet wired | **0** |
| Non-ops (`Scalar` / `ScalarData` / `IndexExpr`) | 3 |

**The op column is now zero.** The comparison family's six were the last batch; after wiring, of the 47 elementwise node types only
3 non-ops remain (`Scalar` wired; `ScalarData` / `IndexExpr` are E3's remaining tiers).

**This does not mean elementwise is wrapped up**; three things remain, each with a landing point:

- ~~**Preliminary D** (one queue cannot mix dtypes)~~ **resolved** (list item L-6). The criterion drops dtype,
  with the field inventory merged from two copies into one. Along the way this document's original claim was overturned: what blocks it is not
  `compare → select` (that graph was always green) but **the mask itself moved in from GM**;
- ~~**L-4** (swap-direction scalars)~~ **resolved**: `RhsForm` replaced by `ScalarOperand{None,Rhs,Any}`,
  wiring the 8 commutative ops' half of the matrix. The original three-change estimate lost one — `is_scalar_latter` is emitted only for
  Div / Sub / TrueDiv, unrelated to these 8;
- ~~**`Broadcast` still a dead end**~~ **the constant-source tier is wired** (2026-09-23, exemption list emptied,
  design in `2026-09-23-afir-broadcast-design.md`). Remaining are the three-axis / four-axis `Broadcast(...)`
  tiers, prerequisite a per-axis `TransferPlan`; the `ui8` slot is narrower than legacy, pinned dead by
  `ElementTypeMatrixTest`'s `kKnownNarrower` snapshot table. List item L-7.

**Not one op remains that can be wired by "walking the template one more time"** — true since the `Cast` round,
with the comparison family the last confirmation: that blocker named three new mechanisms, and after checking only one remained (see "the comparison family:
wired" below), **but that one had to be checked first to be known** — the ledger was not estimated from the document.

**Of the remainder, 0 have supply truly available on both sides.** Each needs at least one fork-side td def first
(TrueDiv was the last needing only one — its reg side did not even need a new def, directly reusing
`AscendC_DivExtendRegBaseOp`).
BitwiseAnd / FloorDiv / Remainder were the first three done by this ledger (see below), each side adding one def,
exactly the "four-spots start" template.

This number is stricter than the first count: the first grep of td apiName strings used only the matrix's `mem_api_name` / `reg_api_name`,
misjudging Axpy / LogicalAnd / Pow / Gelu as "has supply". Two errors:

- **apiName name collision**. `defm Axpy : VecScalarL012Op<"axpy", "Axpy">` gives the standard
  `AscendC::Axpy`, while both matrix sides want `AxpyExtend` (with tmp, pulling `axpy.h`). Similar names,
  different functions.
- **Having a def does not mean the def is expanded**. See the next section.

The recount must **simultaneously** exclude both, by: transitively expanding the include graph from `Ops.td` and searching apiName only in genuinely reachable text. ~~And marking the `MathLibraryOp` family separately (blocked by deviation 6)~~ — **that sentence is void**:
deviation 6 is not a blocker, and `MathLibraryOp`'s def is used as-is (`tanh` / `erf` use it);
no need to list it as a separate family.

**E6 re-estimated by this ledger: every remaining op needs a fork-side td def** (the original three structural prerequisites: deviation 6
was a fake blocker, preliminary B was done in that round, preliminary D is resolved — and it blocks less than written here, see list item L-6).
**This wave is not "another round of three changes" but "a four-spots start".**

### ~~Seven td files never included by `Ops.td`~~　**The seven dead files were deleted on 2026-09-24 with L-17**

> This section records the analysis as of then, with paths as they were. Those seven `*Ext.td` files are no longer in the repo,
> and the gate `check_ascendc_td_reachable.py`'s exemption table now holds only `Doc.td`.

The seven `*Ext.td` under `Basic/` — `OpVecBinaryExt` / `OpVecCastExt` / `OpVecCompareExt` /
`OpVecDataMoveExt` / `OpVecReduceExt` / `OpVecScalarExt` / `OpVecTernaryExt` — were never in
`Ops.td`'s include graph since initial integration (the other two being `Ops.td` itself and `Doc.td`). **Not one of the 41 defs
inside was ever expanded**, hence never checked by tablegen.

E5 already grazed this once: `where_extend` lives in `OpVecTernaryExt.td`, looking like ready supply
but actually neither expanded nor modeling the right overload.

**Do not treat those seven files as ready supply**. The two spot-checked do not match:

| The def in the file | What it declares | What is actually needed |
|---|---|---|
| `AscendC_CompareExtendOp` | apiName `"Compare"`, with `AscFunc` → prints `AscendC::Compare` | The global `CompareExtend<T, dim, CMPMODE::EQ>(...)` |
| `where_extend` | The 12-operand loop form | The contiguous form's 5/6 operands |

So the comparison family's "missing reg-side supply" is a real gap, not as cheap as "the file was not included". Wiring those seven files in
would neither save the day nor avoid introducing 41 uncompiled defs at once. **To add, add in files already included
(E5 added `where_contiguous` exactly so); do not touch those seven files.**

This already has a gate: `check_ascendc_td_reachable.py` (pre-commit's `ascendc-td-reachable`)
asserting every td under `Dialect/Asc/IR/` is transitively reachable from `Ops.td`, with those seven plus `Doc.td` in the script's
exemption table — **listed there to make them countable and accountable, not to permit them**. The script also validates the exemption table itself:
a file gets included or deleted but is forgotten in the table — blocked all the same.

The hook is configured `always_run: true`, not `files:`. **Writing `files:` silently fails**: the directory it watches is entirely in the repo-level
`exclude` (`mlir/api/ascendc/` forks from upstream, which no hook may touch),
and `exclude` applies unconditionally; after `files:` is filtered to empty, pre-commit prints one line "no files to
check" and skips. The gate was originally added exactly that way, wasted for two commits before being noticed — **gates for this directory must always use `always_run`**.

### BitwiseAnd: The First "Four-Spots Start" Template

The first op done by the ledger above. It is isomorphic to unary Reciprocal (one side a standard call, the other through a wrapper needing
tmp), with the difference entirely in "both sides' defs must be written fresh" — exactly measuring this wave's change surface:

| Change spot | Content |
|---|---|
| AFIR td | `AFIR_BinaryMathOp` → `AFIR_BufferizableBinaryElementwiseOp`; the handwritten `verify` / `AFIR_INFER_BROADCAST` deleted with it |
| **fork td (mem)** | `AscendC_BitwiseAndExtendOp`, extension header `bitwise_and.h`, takes tmp |
| **fork td (reg)** | `AscendC_BitwiseAndL2Op`, standard `AscendC::BitwiseAnd`, no tmp |
| Emission | `printApiExtensionBinary` (new, the binary family's first extension-wrapper trunk) + two `Translation.cpp` registrations |
| conversion | Two implementations, `ElementDomain` added |
| bridge | One registry row |

Two things worth separate mention:

- **The element-type value range became each implementation's own business.** Before this, the binary path had only
  one global `isSupportedElementType` (f16 / f32 / i16 / i32). The bit-manipulation family's set neither equals nor contains it:
  floats only on the arithmetic side, `ui8` / `ui16` only on the bit side. So `ElementDomain` was added, the same pattern as the unary path's `ResultElementType`.
- **`BitwiseAndExtend`'s tmp buffer is an unused parameter.** The wrapper body never references it
  (`bitwise_and.h`), yet legacy still reserves a block per `CalcDefaultTmpSize`. Kept here too —
  dropping one argument means the call does not land. The second such parameter after MaskedFill, with different causes:
  MaskedFill's was a copy-paste leftover; this one is in the wrapper's own signature.

`load_bitwise_and_store` is also **the first non-float CPU E2E**: up to LeakyRelu, both ends' GM tensors on this harness
were all f32 (the predicate family's ui8 appearing only mid-graph). Whether "the element type is not f32" holds across tiling,
movement, and kernel signature was first walked end to end by this case.

### FloorDiv: Same Name on Both Sides, Differing in Header, tmp, and Element Types

The second, immediately after. It is **the binary's `neg`** — both supply tables give the same function name `FloorDivExtend`,
differing only in extension header, so it is written as one base plus two defs per `AscendC_NegExtendOpBase`. Unlike neg, this pair lacks two more things, both on the implementations:

| | mem (`floor_div.tensor.extend`) | reg (`floor_div.tensor.extend_reg_base`) |
|---|---|---|
| Extension header | `floor_div.h` + `utils.h` leading | `floor_div_reg_base.h` |
| tmp buffer | Wanted (housing `Div`'s intermediate before handing to `Floor`) | Not wanted (done in registers) |
| Element types | f16 / f32 | f16 / f32 / i16 / i32 |

**The element-type row is a new situation: one AFIR op's two implementations landing in different families.**
So `ElementDomain` gained `Float` (useful again for Div / TrueDiv / Pow / Gelu), with the ODS layer writing the two sides' union.

An ODS error corrected along the way: `AFIR_FloorDivOp` originally said `[I16, I32]` — **completely
disjoint** from the mem side and a proper subset of the reg side, matching neither. It went unnoticed because the op had no
implementation then, and nobody had compared the ODS type table against supply before. **More of the remaining ops may have the same
error; when wiring, check each against legacy's `REG_ASC_IR` — do not trust the ODS's existing line.**

`load_floor_div_store` is the first binary case compiling the extension header's **leading** header too: `floor_div.h`
uses `MAX_REPEAT_TIME`, declared only in `utils.h`. lit compares call text without compiling inlined headers,
so only E2E can catch this — exactly how `where.h` slipped through originally.

### Remainder: The First ODS-Built-from-Scratch Op, and the Retirement of the "Element-Type Family" Abstraction

The tidiest of the three: both sides same-named `RemainderExtend`, **both wanting a tmp buffer**, differing only in
extension header and accepted element types — so even `arguments` went into the base, with each def reduced to one line.

Two things worth separate mention.

**One: it is this slice's first op with no pre-existing ODS, built now** (on the plan's "ODS still missing 3" list).
Every previously wired op already had its `afir.*` definition; what changed was "swap the base class". So from pyasc's
`Remainder` node to that call line in the kernel, every segment was walked for the first time, and
`load_remainder_store` consequently catches one more layer than the earlier cases.

**Two: `ElementDomain`'s enum was retired at its third op, replaced by a bitmask.**

It was added for BitwiseAnd, intending to name the recurring sets. By Remainder there were five sets:

| | Accepted element types |
|---|---|
| add / mul / maximum / minimum | {f16, f32, i16, i32} |
| bitwise_and (both sides) | {ui8, i16, ui16, i32} |
| floor_div mem | {f16, f32} |
| floor_div reg | {f16, f32, i16, i32} |
| remainder mem | {f32, i32} |
| remainder reg | {f16, f32, i32} |

**No two are in a containment relation, and there is no shared concept.** Naming more could only produce `FloatOrI32` — that is not a name,
it is spelling the set out again. So it became a bitmask, with the registration site writing out the types directly:

```cpp
registry, "remainder.tensor.extend", ApiFamily::MemBased, kF32 | kI32
```

One more benefit: **every site's values are visibly copied from legacy's `REG_ASC_IR`**, not derived.
Whoever continues just cross-checks that table, without first deciphering why some family name was drawn that way.

Along the way, one reg-side oddity: `remainder_reg_base.h`'s `RemainderExtend` has 4-arg and 5-arg
overloads, with legacy emitting the 5-arg one whose given tmp buffer size is **0** (`CalcVoidTmpSizeV2`).
That buffer is not for computing but for overload selection. So AFIR's side must be
`TakesTmpBuffer=true` on both sides — writing "the reg side needs no tmp" by intuition would pick the other overload.

### E6's Last Three Waves: Sub / Div, Gelu / Sign, LogicalAnd / LogicalOr

Each wave overturned a previously sufficient assumption, with the mechanisms landing in shared code — listed separately because
**whoever continues will directly use these three**.

**Sub / Div: the `TakesTmpBuffer` bit stopped being enough.** It originally said two things at once — whether capability accepts the tmp
operand and whether the target op is built with that argument — always consistent. `CalcBinaryApiTmpSize` also allocates a block (32 bytes) for
sub / div's tensor-tensor form, while this route emits the standard
`AscendC::Sub` / `AscendC::Div`, four arguments with no place for it; the real users are the scalar-form
`Subs` / `Divs`. Changed to the three-state `TmpBufferUse { None, Passed, Unused }`. Accepting it is mandatory:
the bridge has already attached it to the AFIR op, and capability answering "no" would judge unsupported outright.

**Gelu / Sign: the family criterion changed to checking one direction only.** The original criterion had two premises, both overturned by `sign` —
`cast.h` is the same file on both sides (both registries feeding the same `AscendCApiRegistry` singleton),
so "every item must match" does not hold; `utils_reg_base.h` is not `utils.h`'s reg version but another file,
and the reg side's `sign_reg_base.h` wants the mem-side `utils.h`, so "each list judged separately" does not hold either.
Now only the one still-checkable direction remains: the mem side may not name any `_reg_base.h`, the reg side must name at least one,
with neutral headers usable by both. In the same wave, the unary element types also changed from one hard-coded global criterion to per-implementation.

**LogicalAnd / LogicalOr: the binary `sameElementType` semantics settled here.** This is the binary family's first pair whose
result dtype is independent of input (both sides' `T2` only `uint8`). Clearing that bit **loosens only the `result` term**,
with the two inputs still bound together — dropping the whole group would let `logical_and %a: f16, %b: i32` pass ODS,
erroring only at the device compiler on template-argument deduction conflict. Two more field notes:

- It is the first pair whose apiName and mnemonic disagree (mem emits the bare `LogicalAnd`, reg emits
  `LogicalAndExtend`), and the first `VecScalarOp` with `ApiExtensionOpInterface`;
- **The mem side's wrapper does not normalize**: `logical.h` `Cast`s both inputs to half then takes the product (and)
  / maximum (or), so feeding 4 and 4 yields 16. The premise is that inputs are already 0/1 truth values, and legacy's own UT
  feeds `std::rand() % 2` too. The E2E is written per the same contract; do not assert 1 from arbitrary non-zero values.

### Axpy: Wired (Tier D1's First)

**What it hit was not supply but the family criterion.** `headersMatchFamily` requires the reg side to "name at least one
`_reg_base.h`" (otherwise the implementation cannot reach its own supply table), while the `Any` tier hard-codes
"extension wrappers always come from one table, never both" and returns false directly. Axpy's both sides are **the same** wrapper
`AxpyExtend` with **the same** header `axpy.h`, and `api_regbase/` has no axpy — all three registration routes are blocked:
`Any` hits that line, `RegBased` cannot name a reg header, `MemBased` covers only half.

**The approach: express D1 at the MLIR layer.** `ApiFamily` gained a fourth tier `Shared`: extension headers may be declared,
but **not one `_reg_base.h` may be named** (the same rule as the mem side — the shared wrapper lives under `api/`);
in `checkApiFamily`, like `Any`, the feature is not queried. **`Any` keeps "standard call, no extension header" as-is and
is still fully checked**; it was not loosened: loosening would let mem-only wrappers like `logical.h`'s register as both-side universal.
The reverse direction (a mem-only wrapper slipping into the reg side) is uncheckable, but that is a limitation this criterion already admits,
see "Gelu / Sign" above.

**This is matrix tier D1's first arrival at MLIR.** D1 = "both sides share the extension header"; elementwise has 5:

| D1 op | Shared header | Why it has not collided until now |
|---|---|---|
| Add / Mul / Maximum / Minimum | `scalar_add.h` / `scalar_mul.h` / `scalar_maximum.h` / `scalar_minimum.h` | These four's D1 lands in the **scalar⊕scalar** form (`Adds(dst, x, y)` with both arguments scalars, computed once then `Duplicate`), not yet wired in MLIR. The wired `add.tensor_scalar` walks the standard `AscendC::Adds` with no extension header, so the criterion never triggers |
| Axpy | `axpy.h` | The first wired, **also the only one without the "fall back to a standard call" escape hatch** — `AscendC::Axpy` is `dst += scalar*src`, not the same function as `AxpyExtend`'s `dst = src0 + alpha*src1`, no substitute |

**None of these five exists** under `autofuse/v35/ascendc/api_regbase/`. Not that legacy forgot to write the files —
those files have nothing to write: the reg side has no different implementation at all. So the other four will hit the same thing when their scalar⊕scalar
forms are wired (near E3 tier 1 / L-4); **the `Shared` tier was not added for Axpy alone**.

**Two rejected routes, recorded with reasons so they are not walked again:**

- **Adding `api_regbase/axpy.h` for legacy.** `_reg_base.h` files are generated by renaming from
  `api_regbase/<name>.h` by `api_regbase/CMakeLists.txt:103`'s `foreach`; adding a file is mechanically cheap. Rejected because
  what the `ApiFamily` axis models **is platform difference**, and Axpy's two sides are the same code in legacy —
  apiName, apiCall, the tmp function `CalcAxpyTmpSize`, and the header all identical (`v1_ascir_codegen_impl.h:1982`
  and `v2_ascir_codegen_impl.h:4884` call the same function), differing only in which SoC version table they register to.
  Adding that file **fakes a platform difference that does not exist** to satisfy a criterion built specifically to check platform differences, and per the table above
  it would need doing five times, each copying the body (axpy's half branch is 15 lines of cast/split/`CAST_RINT`,
  with nothing to forward to, unlike `api_regbase/sub.h`'s three-line forward to `AscendC::Sub`).
- **Using `neg.h` as precedent.** Does not hold; the direction is reversed: both `neg.h` copies came in with
  `54d11b57` (the initial migration), with legacy v1 returning `neg.h` and v2 returning `neg_reg_base.h` — **legacy already modeled Neg
  as two implementations**, and this repo's E2 td defs merely mirrored an existing distinction. Axpy is legacy having
  only one implementation, needing a second added into legacy.

**`OpVecBinaryExt.td:39`'s `AscendC_AxpyExtendOp` is unusable, for two reasons** (originally three,
with "it is a `MathLibraryOp`, hitting deviation 6" retracted — deviation 6 is a fake blocker): it is not in
`Ops.td`'s include graph, **and its operand order is simply wrong**
— written as `$alpha, $count, $tmpBuf`, while the wrapper's real signature is
`AxpyExtend(dst, src_0, src_1, alpha, tmp_buf, count)`, tmp before count.

**So the new def's mnemonic is `axpy_extend_contiguous`, not `axpy_extend`**: the unusable
def has already taken the latter name. No conflict today (that file is never expanded), but the day it is included there will be a collision,
and of the two colliding only the new one works. This is the second time after E5's `where_contiguous` —
**before writing defs in those seven `*Ext.td` files, grep the name first**; on collision rename, do not count on
"that file is not included anyway".

The change list (landed):

| Change spot | Content |
|---|---|
| Criterion | `ElementwiseApiFamily.h/.cpp`: `ApiFamily` gains `Shared`; `headersMatchFamily` and `checkApiFamily` each wired in one spot |
| fork td | `OpVecBinary.td`'s newly written `AscendC_AxpyExtendContiguousOp`, 6 operands `dst, src0, src1, alpha, sharedTmpBuffer, calCount`, `ApiExtensionHeader<["axpy.h"]>`, not `MathLibraryOp`, no leading header |
| Emission | `printApiExtensionBinary` gains a `Value extraScalar`, printed after src1 and before tmp; the existing 4 overloads' call sites get `/*extraScalar=*/Value()`. `Translation.cpp`'s `PrintableOpTypes` gains a line |
| AFIR ODS | `AFIR_BufferizableBinaryOpBase` and `AFIR_BufferizableBinaryElementwiseOp` gain `extraAttrs` (the unary side already had it from the LeakyRelu round); `AFIR_AxpyOp`: `[F16, F32]`, `sameElementType=1`, `allowScalarRhs=0`, `extraAttrs=(ins F32Attr:$alpha)` |
| conversion | Adds `BinaryScalarAttrConversionPattern` (binary + attribute argument + tmp) and `registerBinaryScalarAttr`; one implementation `axpy.tensor_tensor`, `ApiFamily::Shared`, `kF16\|kF32`, tmp always taken |
| bridge | Registry adds `M("Axpy", afir::AxpyOp, BridgeOpForm::Both)`; `negative_slope` and `alpha` collected into one named attribute table `getFloatIrAttrMappings()` (AscGraph name → AFIR name), read at the same row by both `ScheduleToAfir` and `AfirBuilder`, with `NodeInfo::negative_slope` renamed `float_ir_attr` |
| Coverage set | `BridgeOperationRegistryTest` 32→33 with the name added, plus `FloatIrAttrRowsNameABridgeableOperation` pinning the attribute table to the op table; `ScheduleToAfirTest.KeepsBufferFormAllowlistExplicit` gains an `Axpy` row |
| Cases | lit `afir-axpy-extension-api.mlir` (both targets sharing one CHECK set, pinning alpha's argument position and "always f32"); E2E `load_axpy_store` (f32, alpha=0.5, asserting `y = x1 + 0.5*x2`); builder gains `Axpy(name, in1, in2, alpha)` |

Several stances checked:

- **The alpha constant is always built f32**, not following the tile's element type. The wrapper parameter is `const float alpha`.
  **This is exactly opposite to LeakyRelu** — that wrapper is `const T&`, and pairing an f32 constant with
  `LocalTensor<half>` would deduce `T` as two types. Copying `UnaryScalarAttrConversionPattern`'s
  section would be wrong, and wrong **with no layer reporting it**: `AxpyExtend`'s `T` is pinned by the two tiles,
  alpha is an independent implicit conversion, an f16 constant still compiles with just one extra rounding. The f16 lit pins exactly this.
- **`axpy.h` needs no `utils.h` leading header**: it uses no `MAX_REPEAT_TIME` / `Rational`. Its bare
  `LocalTensor<float>` / `RoundMode` are covered by the `using namespace AscendC;` that `AddKernelIncludes` emits when there is an extension header. The E2E has a reverse assertion (the kernel should **not** contain
  `__ASCENDC_API_UTILS_H__`) — declaring one more leading header does not error, just wastefully inlines another copy of text.
- **dtype taken as `{f16, f32}`**: v1's `T` is exactly these two; v2 adds bf16 / u64 / i64, but AFIR's layer's
  `ElementTypes` has only f16/f32/i16/i32/ui8/ui16 and cannot spell the rest. So one implementation covering both sides loses nothing.
- **tmp always taken**: `CalcAxpyTmpSize` allocates in both branches (f16 by input, the rest fixed 8192).
  f32's `else` branch **actually never uses it** — the same situation as `BitwiseAndExtend`, the parameter in the signature,
  and dropping one argument means the call does not land. So this form has no `TmpBufferUse` axis, only one value.
- **No scalar form**: the matrix's `mem_scalar` / `reg_scalar` cells are both `no`.

**One hole left**: `load_axpy_store` covers f32 only, while **what really uses that tmp is the f16 branch** (splitting it in two
for `Cast` / `CAST_RINT`). So this case proves "the tmp buffer is passed in correctly", not
"that tmp is used correctly". A `load_axpy_half_store` would cover it — not done, recorded in "known coverage holes".

**One finding along the way, valid for all constant-pinning cases**: the generated C++ prints float literals in **fixed-width scientific
notation** (`(float)5.000000000e-01`), not `(float)0.5`. Writing `(float)0.5` fails to match —
the Axpy round's first lit attempt tripped exactly here.

Conversely, `afir-leaky-relu-scalar-attr.mlir`'s
`CPP: constexpr float {{.*}} = (float)1.25` stayed green because the emitter prints
`(float)1.250000000e-01` (i.e. **0.125**) **whose prefix it is** — FileCheck matches substrings.
**That CPP check does not pin the value**: changing the slope to 1.25 or 12.5 keeps it green. The same file's IR check
(`arith.constant 1.250000e-01 : f32`) is complete, with the value itself pinned; only "whether the C++ side prints
the same number" slipped. Axpy's lit and E2E both wrote full literals, while `leaky_relu`'s was left alone
(outside this round's scope).

### TrueDiv: Wired, and "One AscendC def Serving Two AFIR Ops"

**This op's entire reason to exist is the i32 row.** In `true_div.h`'s `TrueDivExtend`, the
`else` branch is literally `AscendC::Div(dst, src1, src2, size)`, and the reg side's `reg_api_name`
is written simply as `DivExtend` — that is, the call `afir.div`'s reg implementation already emits today. Only the `if constexpr (IsSameType<T, int32_t>)` branch differs: it first `Cast`s both srcs
to f32 (`CAST_RINT`) before dividing. So **without accepting i32, `afir.truediv` is a verbatim alias of `afir.div` on both sides**,
with all cases green and coverage gaining nothing.

The change points are as few as expected (one mem-side td def), but three things were learned only this round.

**One: the reg side got not a single new def — `AscendC_DivExtendRegBaseOp` was used directly.** v2's
`TrueDivAscIrCodegenImplV2` and `DivAscIrCodegenImplV2` are line-for-line identical (apiName `DivExtend`,
header `div_reg_base.h`, `BinaryApiCall`, no tmp), with no second implementation to build. **This is the first time
one AscendC op def serves two AFIR ops' implementations**, which is not tier D1:
D1 is one wrapper shared by both sides (`ApiFamily::Shared`); here they are two different wrappers, except the reg one
happens to already have a def. The id still begins `truediv.`, named by AFIR op rather than AscendC op.

**Two: switching base classes means deleting two handwritten spots, not just changing that line.** After `AFIR_BinaryMathOp` →
`AFIR_BufferizableBinaryElementwiseOp`, `Ops/Elementwise.cpp`'s handwritten
`TrueDivOp::verify()` and `AFIR_INFER_BROADCAST(TrueDivOp)` must both go: the former duplicates the generated
`verify()` (reported at link time only, silent at compile time), while the latter declares
`inferReturnTypeComponents` and the new base walks `inferReturnTypes`, with a compile-time "no
declaration matches" error. The `gelu` / `sign` round (`4b2f2588`) deleted exactly the same two spots, just never written down.

**Three: the result-dtype rule has two read points, collapsed into one function.** `ResultElementType` gains a third tier
`SameOrF32ForI32` (not changed to an (input, result) table — that would touch all 47 registration sites), and the ODS side's
`logicalResultElementType` must say the same thing. Writing both separately fails silently: one side infers f32 while
the other only accepts "destination same dtype as input", so the op builds but an implementation is never selected. So the rule
lands in the one function `afir::elementwise::trueDivResultElementType`, called by both — the same reason as shape
derivation's "verifier and inferReturnType share one derivation function".

**The element types genuinely differ by side this time**: mem `{f16, f32, i32}`, reg `{f16, f32}`
(v2's `kTrueDivTypePairs` third row is bf16, which AFIR does not model). `floor_div` / `remainder`
also differ by side, but they differ in "who accepts a few more"; this pair's difference is **this op's reason to exist**
being on one side only.

**One extra pitfall on the case side**: `load_truediv_store`'s `CheckGeneratedKernel` wants to assert
"the reg side's copy did not come in" — **you cannot write `kernel.find("DivExtend(") == npos`** — `TrueDivExtend(`
contains it, so that assertion is always red. Write by include guard (`__ASCENDC_REGBASE_API_DIV_H__`),
the same approach as `load_div_store` / `load_sub_store`.

Both lit tests (mem / reg one each, the mem one carrying the i32→f32 function) cannot detect the leading header `utils.h` —
`scalar_div.h` uses `MAX_REPEAT_TIME` and `KernelUtils::`, and without it the IR still builds and
`ascir-translate` still prints that call; only `load_truediv_store` actually compiling the kernel explodes.
This is the fifth time (after `where.h` / `sign.h` / `logical.h` / `floor_div.h`).

### Tanh / Erf: Wired, and "Deviation 6 Is a Fake Blocker"

**This round's real output was overturning deviation 6's section.** It said for half a year that "nothing in the dialect can produce a value that would be
emitted as a compile-time constant", thereby judging the whole `MathLibraryOp` family immovable; in fact `arith.constant
false` through `printConstantOp` prints as `constexpr bool`, exactly usable in the template-argument slot.
Verification takes only hand-writing one `"ascendc.tanh"(...)` through `ascir-translate` — **every
"XX cannot express / cannot produce" assertion in the plan and this document should be verified this way before being believed**. This is this document's fourth overturned assumption.

So this round **touched neither the ascendc dialect's op modeling nor CodeEmitter**, only materializing one more constant in the
lowering. Four field notes:

**One: this pair's direction is opposite to every prior both-side op.** `sigmoid` / `abs` / `reciprocal` /
the predicate family's standard calls are on the **reg** side with wrappers on the mem side; `tanh` / `erf` reverse — the standard
`AscendC::Tanh` / `AscendC::Erf` are on the **mem** side pulling no extension headers, with the wrappers
(`TanhExtend` / `ErfExtend`, `tanh_reg_base.h` / `erf_reg_base.h`) on the reg side.
Guessing the direction from `sigmoid` would write both `ApiFamily`s backwards, and writing them backwards **no layer reports an error** —
exactly what `checkFamilyMatchesHeader` was built to catch, yet it cannot catch this pair: see the next item.

**Two: `ApiFamily::MemBased` with not a single extension header is a first.** `headersMatchFamily` handles
"headerless" by **admitting directly** (`hasAnyHeader` returns true when both are empty, never looking at family),
so the mem side's implementation passes. `abs.tensor` / `sigmoid.tensor`'s few
`RegBased` headerless ones walk the same path, just on the other side — **this criterion is mute on "headerless",
identically on both sides; do not assume it is still guarding you.** And do not write `Any` just because there is no header: `Any`'s semantics are "both tables
give the same call", while here the reg side is another function.

**Three: `isReuseSource`'s printed text differs from legacy's, with identical semantics.** Legacy's
`UnaryApiTmpCall` (`codegen/api_call/elewise/unary_api_tmp_call.cpp`) **prints not a single template argument**,
emitting `Tanh(y[off], x[off], tmpbuf_N, size);` and relying on AscendC's own default
`isReuseSource = false`; we emit `AscendC::Tanh<float, c0_i1>(...)`.
~~**The same kind of deviation as "known coverage holes" item 0's `isSetMask`, an accepted precedent.~~**
**That analogy does not hold; stop citing it**: `isSetMask` later turned out to be semantically different (see remaining-issues list L-2),
not "different text, same semantics". This item itself still holds, but the reason must be replaced with its own:
`isReuseSource` on ODS is an **operand** not an attribute, with conversion building a `false` constant to fill it
— the same side as AscendC's declared default `false`, with no "unwritten falls to the other side" problem.

**Four: `MaterializesReuseSource` is the unary route's fourth axis, but it is not independent.** Today this family's
instances all want tmp buffers; "no tmp but wants isReuseSource" has not one instance, so that branch is simply
not written, blocked by a `static_assert` — **do not park an unwalked branch there in advance**.

Two more stepping on others' toes:

- **Switching base classes means deleting the handwritten `verify()` too.** After `AFIR_UnaryMathOp` (tensor-only) becomes
  `AFIR_BufferizableUnaryElementwiseOp`, `Ops/Elementwise.cpp`'s two
  `ErfOp::verify()` / `TanhOp::verify()` duplicate the ODS-generated ones — **not deleting is a link-time duplicate
  definition, silent at compile time**. Unary has **no** `AFIR_INFER_BROADCAST` line to delete; that belongs to the binary
  `AFIR_BinaryMathOp` (tripped in the TrueDiv round).
- **A newly built ascendc op must be registered for printing in two places, not one**: `Target/Asc/Basic/VecUnary.h`'s
  overload set **and** `Target/AscendC/Translation.cpp`'s dispatch list. Adding only the former manifests as
  `ascir-translate` reporting `op unable to find printer for op`, with the lit red on the spot — this will not slip past
  the merge, but it wastes a build round.

**The mem side's last argument carries no `static_cast<uint32_t>`.** That cast comes from
`printApiExtensionUnary` (the wrapper route); the Math family's printer omits it, passing
`local_tensor.get_size`'s `int32_t` directly to the `const uint32_t calCount` parameter. Implicit conversion,
compiles (what `load_tanh_store` proves is exactly this plus `constexpr bool` as a template argument).
**When writing lit CPP checks, do not copy sign / remainder's shapes.**

### Pow: Wired, and "the Two Sides' Accepted Types Differ the Most"

**No new mechanism this round.** The shape is verbatim identical to `Remainder`: both supply tables same-named, both wanting a tmp
buffer, differing only in extension header (`pow.h` vs `pow_reg_base.h`), so `arguments` goes into the base and
each def keeps only a header line. The change surface is exactly the "four-spots start" template table, not one spot more.
**It is the last of the remaining ops that can go this way** — `Cast` needs a coverage assertion rewritten, and the other 8 are each
blocked behind a new mechanism.

Four things worth recording:

**One: the apiName is the bare `Pow`, and `AscendC::Pow` does not exist.** The standard call is `Power`
(`Adv/Math.td`'s `def PowerOp : BinaryMathOp<"power", "Power">`), which both wrappers forward to; the wrappers exist for
dtype routing and the scalar form's expansion. So the mnemonic skips the `_extend` suffix, directly `pow` / `pow_reg_base` — **do not name it like `remainder_extend`**;
that op's apiName really carries `Extend`. The same situation as the mem side's `LogicalAnd` and the select family's `ClipByValue`:
an extension header but a bare name, with the id still distinguishing sides by `_reg_base`.

**Two: the two sides' element types are this batch's most divergent pair.** The mem side's legacy `REG_ASC_IR(Pow)`
is {i32, f16, f32}, the reg side's version {i8, ui8, ui16, ui32, i16, i32, f16, f32, bf16}.
AFIR can model six of them, so the ODS union is `[F16, F32, I16, I32, UI8, UI16]`
— **one tier wider than the `bitwise_and` family**, while the mem side accepts only half. The reg side is written directly as
`kArithmeticElementTypes | kUI8 | kUI16`.

**Three: the two `pow.h`s' include guards collide, so e2e's "which side came in" cannot compare guards.**
Both files write `__ASCENDC_API_POW_H__` (the `remainder` pair is not so; the reg one is
`__ASCENDC_API_REGBASE_REMAINDER_H`). `load_pow_store` instead pins the reg-side-only
`PowerAlgo::DOUBLE_FLOAT_TECH` not appearing — the same approach as `load_sign_store`.

**Four: the leading header `utils.h`, needed by both sides — the sixth time.** Both `pow.h`s use
`KernelUtils::BlkSize`, and the reg one also uses `KernelUtils::BlkAlign` and
`IsIntegerWithinUint32Magnitude`, all three symbols declared only in the **mem** `utils.h`
(`utils_reg_base.h` is the micro-API's `CastTrait` constant table, with none of them, the same as the `sign` pair). Without it, both lit tests stay green while the kernel fails to compile. After `where.h` / `sign.h` / `logical.h` /
`floor_div.h` / `scalar_div.h`, **this has now held for six consecutive ops — when wiring a new wrapper-walking
op, first check the header for `KernelUtils::` / `MAX_REPEAT_TIME` / `Rational`; do not wait for e2e to report.**

Deleted along the way: the `AFIR_INFER_BROADCAST` macro has no instances left. `pow` was the last op using it;
after the base swap the result type comes from the generated `inferReturnTypes`, and the macro and `#undef` are deleted together. The logic family's
(`AFIR_INFER_BROADCAST_LOGICAL`) remains, inferring the result as always `ui8`.

**The scalar form is not wired**: legacy **both sides** accept scalars (the matrix's mem cell is
`!std::all_of(is_scalar_list...)`, i.e. "reject only all-scalar", the reg cell `any`), with both sides needing
L-4's swap direction. Counting the matrix's `mem_scalar` / `reg_scalar` columns, **at least one side says `any` for four:
Sub / Div / TrueDiv / Pow** (plus ClipByValue with both sides `any`). **These are not L-4's half of the matrix**:
`any` means legacy accepts scalars on both sides, and they are non-commutative, needing
`is_scalar_latter`'s second call shape. After L-4, not one of them is wired; worth a separate item.

### Cast: Wired, and Why the Suspended Table's Row Underestimated It

**This round was not "two defs + a base swap".** The suspended table's row got only "both sides' supply missing" right;
the real cost lies in the three things below — one the row got wrong, two it never mentioned.
All three come from the same mistake: **inferring from the matrix's columns without reading the code**.

**One: the mem side emits not the bare `Cast` but `CastExtend`.** The matrix's `mem_api_name` says
`Cast`, and the suspended row copied it, hence "mem needs the fork's own bare-name `Cast`".
**That is the registration name, not the emitted name**: `CastApiCall::Generate`'s first line is
`(void)this->api_name_;`, with the function name hard-coded as `CastExtend(`.
**`GetApiName()` and the emitter's actually printed name can disagree**; in this family both `CastApiCall` /
`CastV2ApiCall` do — when checking supply, do not rely on the matrix column; read the corresponding `*_api_call.cpp`.

**Two: the reg side needs a new emitter shape: brace-init arrays.** The signature is

```
template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode round_mode>
void CastExtend(const LocalTensor<OutT>& dst, const LocalTensor<InT>& src,
                const uint32_t (&output_dims)[dim], const uint32_t (&output_stride)[dim],
                const uint32_t (&input_stride)[dim]);
```

`dim` is deduced from the brace-init's length, always 1 in the contiguous form with both strides 1, so those three
arguments do not enter `arguments` and the emitter prints literals — "contiguous" written into the mnemonic
(`cast_extend_contiguous_reg_base`), the same approach as `where_contiguous`.
**This is exactly the shape the document kept hanging under the comparison family's name** ("a template argument carrying CMPMODE + brace-init
array arguments"), with Cast cashing in half of it first.

Hence **no explicit template arguments printed**: `InT` / `OutT` are deducible from the two LocalTensors, but `dim` can only
come from the brace-init — writing `CastExtend<InT, OutT>` would require writing `dim` too, or the template-argument
positions mismatch. The mem half still walks `printApiExtensionUnary` (printing one `<InT>`).

**Three: `InferTypeOpInterface` cannot hold cast; the ODS base must split.** This round's most laborious spot.
`AFIR_BufferizableUnaryElementwiseOp` bundles `DeclareOpInterfaceMethods<InferTypeOpInterface>`,
and `inferReturnTypes` sees only operands: the predicate family infers `ui8` (constant), `truediv` infers "i32 gets
f32" (a function of the input), while **cast's result dtype is neither** — it is the one the caller writes on the op.

**Declaring but not inferring accurately is worse than not declaring, and silent**: `verifyInferredResultTypes` compares with
`isCompatibleReturnTypes`, and this family's only compares shapes
(`AFIR_ElementwiseShapeMethods`, `verifyCompatibleShape`), so a wrong element type never reports. So `AFIR_BufferizableElementwiseMethods` splits into three pieces
(verify / common / infer), cast taking only common and assembling its own `verify()`;
`AFIR_BufferizableElementwiseTraits` also splits out the `InferTypeOpInterface`-free
`AFIR_BufferizableDestinationStyleTraits`. **The buffer form is actually inferable** (the result always equals the
destination), but both forms share the method, and declaring the whole interface for the inferable half buys the other half's silent errors.

Four more field notes:

- **The (input, output) tables are two, not one.** The mem side has 36 pairs, the reg side 43 (of legacy's 44,
  `{f32, bool}` is unmodeled), each side having rows the other lacks — mem-only i4's family 3 pairs,
  reg-only i8 / i64's families 10 pairs. **Three read points** (the ODS `verify()` checking the 46-pair union, and the two
  implementations each checking their own half) share one lookup in `Ops/Cast.cpp`, the same approach as
  `trueDivResultElementType`.
- **The ODS's two element-type lists each missed one**: the input list lacks `UI16` (while the mem table has
  `ui16 -> i16`), and the result list lacks `UI64` (while the reg table has `i64 -> ui64`). Unnoticed because
  the op had no implementation then — the same as the `floor_div` round. Now both sides are written as the same full set, and
  **the lists are no longer the criterion**; the criteria are those two tables.
- **The `{f32, f32}` row must be blocked separately.** It is in the mem table (reserved for VF fusion), while legacy's
  `CastApiCall` opens with `GE_ASSERT_TRUE(x.dtype != y.dtype)`. The capability criteria therefore add
  "source and destination must differ in dtype"; checking only the table would emit a call legacy never emits.
- **`KeepsBufferFormAllowlistExplicit` changed its wording, not one line.** That assertion stood on a
  counterexample — one table row was the `Tensor` form (ultimately `Cast`). After Cast, all 38 rows are
  `Both`, and picking any row for `EXPECT_FALSE` would be fake. Changed to pinning "the whitelist recognizes only names written in the table":
  misspelled (`"cast"`), really in legacy but unregistered at this layer (`"Rsqrt"`), and entirely absent —
  all three must answer false. Guarding the same thing, no longer depending on the table happening to have a counterexample row.

**In e2e, "did not take the standard call" is fundamentally un-pinnable; both writings were tried and both turned red on the spot.**
`AscendC::Cast(` fails — the wrapper finally forwards to it; `AscendC::Cast<` fails too — in `cast.h`,
`CastExtendWithMaskMode` prints `AscendC::Cast<OutT, InT, false>(...)`. **The whole header text is
inlined into the kernel, so no literal appearing in the header can be used for a negative case.**
The same pit class as `load_truediv_store`'s `DivExtend(` (there `TrueDivExtend(` contained it),
except here the container is the inlined header text. **Before writing "so-and-so does not appear", grep the header to be inlined**;
if unpinnable, hand it to lit (which op the IR builds, which id is selected), with e2e pinning only positive evidence.

**No scalar form**: the comparison table's `*_scalar` cells are `no` on both sides; this one is not L-4's debt.

### Rsqrt / LogicalNot: Wired, and "Preliminary B Originally Had the Direction Backwards"

This wave's output is two things: one mechanism (preliminary B) and two ops. **What really took time on the mechanism was not writing code
but first proving the document was not describing it.**

#### 1. "One Op, Two tmp Buffers" Does Not Hold — Ask the Scheduler and You Know

Both the suspended table and preliminary B say "`RsqrtExtend` / `LogicalNot` have one more tmp buffer than other wrappers,
which the current model cannot express". Checking takes two files: `ascir/reg_func/rsqrt.cpp` and
`ascir/reg_func/logical_not.cpp` — both `CalcXxxTmpSize`s return **one** block, with no second block on the AscGraph. That pre-filled-with-1 tensor is fabricated by legacy in codegen from a static table, unrelated to scheduling;
the stance, dedup method, and UB budget are written in "preliminary B" above.

**The cost of acting on the original claim**: `AFIR_Bufferizable{Unary,Binary,Ternary}OpBase`'s three base classes'
`Optional<AFIR_TmpBufferType>` would become `Variadic`, `getNumTmpBuffers()` a real count,
`makeOperandSegmentSizes` another section, `AfirBuilder` fabricating a second block's `b{id}_size` (which
ATT will not provide), and `CanonicalGroupKey`'s `exclusiveMemberOrdinal` another tier.
**The actual change was 0 spots** — the AFIR layer untouched by a single word.

This is the second payoff of this document's opening "even this document's own 'XX cannot express' does not count" (the first was deviation 6).
Both had the same shape: **the conclusion was written in the document, the source in another directory, and nobody went back to check**.

#### 2. The Mechanism: `ConstBlockTensor.{h,cpp}`, About 100 Lines

`getOrCreateConstBlockTensor(rewriter, op, elementType, value)`: inside `func.func`, finds the existing block by the
`ascendc.const_block` claim marker, or builds four ops in the preamble if absent —
`ascendc.tbuf` + `pipe.init_buffer(32)` + `tbuf.get_tensor` + `duplicate_l2`, capped by one
`PipeBarrier<PIPE_V>`.

Three decisions worth recording:

- **The claim marker's value is the constant itself** (`FloatAttr`, typed as this block's element type), so one attribute says both
  "the value is what" and "what dtype", and dedup checks exactly it. A separate (value, dtype) table would be a second source of truth.
- **The position is after the entry block's `ascendc.pipe`; if the function has no pipe, build one first.** The latter branch is not defensive
  code but lit cases' norm: functions fed only `!ascendc.local_tensor` parameters have
  `MemoryAllocate` building no resource at all, hence no pipe. This constant's byte count is compile-time 32 and
  references no TilingData symbol, so it need not come after `afir.tiling_param`.
- **That `PipeBarrier<PIPE_V>` cannot be omitted**: `Duplicate` and the wrapper reading it afterwards are both on V — a
  RAW race. Legacy's `BlkTensorAllocAndInit` also has one right after; `GenDuplicateBufAlloc`'s route does not, but that is its own ledger.

**The sole source of truth is the pattern's template argument** `ConstBlockOnes` (`None` / `F32` / `F16`),
the same approach as `TakesTmpBuffer`: the same argument both decides the operand count when building the op and whether to fabricate
the block. No second table looking up by op name.

#### 3. That Block's dtype Is Independent of the Computing dtype

`RsqrtExtend` takes `LocalTensor<float>`, `LogicalNot` takes `LocalTensor<half>` — **hard-coded on the wrapper's
parameters**. f16's `rsqrt` still uses the float block (the wrapper always converts intermediate results to float before
`Div`), and f32's `logical_not` still uses the half block. Building by dst / src dtype makes the device compiler report an overload mismatch on the spot, which lit cannot detect (it does not compile inlined text) — `load_logical_not_store`
is the case guarding this.

#### 4. LogicalNot Is the Unary Family's First Op with Different Result-dtype Relations per Side

| | mem side (v1) | reg side (v2) |
|---|---|---|
| Wrapper | `LogicalNot(dst, src, blk, tmp, size)`, **bare name** | `LogicalNotExtend(dst, src, count)` |
| Header | `logical_not.h` | `logical_not_reg_base.h` |
| Result dtype | Same as input (`kLogicalNotTypePairs` row-by-row `T -> T`) | Always `ui8` (row-by-row `T -> ui8`) |
| tmp buffer | One block wanted | Not wanted |
| Constant block | Wanted (`half`) | Not wanted |

**The plan's deviation 7 says "its result dtype is uint8 while the input is not" — that holds only for the reg side.**
With the two sides' relations different, `InferTypeOpInterface` cannot infer it (it sees only operands and cannot say "look at which side is
selected"), so the ODS takes the `afir.cast` route: a new `AFIR_BufferizableLogicalNotOp` taking only
`bufferizableElementwiseCommonMethodDef`, with `verify()` assembling the form check +
`verifyLogicalNotPair` (union two rows: result equals input, or result is `ui8`). Each side's half is said by
the lowering's `ResultElementType` — mem `Same`, and the newly added reg-side `Uint8Logical`.

**`Uint8Logical` and the predicate family's `Uint8Predicate` cannot merge**: the predicate family pins inputs to floats and ignores
`elementTypes` (`isnan` is meaningless for int32), while this tier accepts exactly the mixed integer-and-float run.
Merging would either widen the predicate family to integers or narrow this tier to floats.

The bare name is also worth recording: the mem side emits `LogicalNot<T>(...)`, same-named as but not the same function as
`AscendC::LogicalNot` — the wrapper is global and unqualified, the two separated by argument count (5 vs 3).
Legacy's `LogicalNotAscIrCodegenImpl::GetApiName` writes this bare name too. **The same class as `Pow`
(a bare name with something same- or near-named in `AscendC::`), not the `CastExtend` class (where the matrix column is
the registration name, not the emitted name).**

#### 5. Rsqrt's Two Sides Differ More Than Any Other Unary Pair

The reg side is the standard call `AscendC::Rsqrt(dst, src, count)` — no extension header, no tmp buffer, no
constant block; the mem side walks `RsqrtExtend` wanting all three. **`RsqrtL2Op` was already in `OpVecUnary.td`**
(`defm Rsqrt : UnaryL012Op<"rsqrt", "Rsqrt">`), so this side needs not one td line, and preliminary C's table's
"mem side only" row was right.

The ODS row follows `4b2f2588`'s precedent, switching from `AFIR_UnaryMathOp` to
`AFIR_BufferizableUnaryElementwiseOp` with the handwritten `verify()` deleted.

#### 6. The Change Surface: Six Spots, Two More Than the "Four-Spots Start"

1. `api/.../Basic/OpVecUnary.td`: three defs (`RsqrtExtendOp` / `LogicalNotExtendOp` /
   `LogicalNotExtendRegBaseOp`) plus one shared base;
2. `Target/Asc/Basic/VecUnary.h`'s overload set + `Target/AscendC/Translation.cpp`'s
   dispatch list (`printApiExtensionUnary` gains a `constBlock`, ordered **before** the tmp buffer,
   matching the wrapper's parameter order);
3. `dialect/AFIR/IR/Ops/Elementwise.td`: `rsqrt` base swap + `logical_not` a new base;
4. `dialect/AFIR/IR/Ops/Elementwise.cpp`: two handwritten `verify()`s deleted, `verifyLogicalNotPair` added;
5. `Implementations/ConstBlockTensor.{h,cpp}` (new file) + `UnaryElementwise.cpp`'s
   `ConstBlockOnes` and four registrations;
6. `bridge/AfirBuilder/AfirBuilder.cpp`, two lines.

Exits: four lit tests (`afir-rsqrt-{extension,stock}-api.mlir`,
`afir-logical-not-{extension,reg-base-extension}-api.mlir`, with the rsqrt one's second function pinning
**two ops in one kernel sharing one constant block**), and two CPU E2Es (`load_rsqrt_store` /
`load_logical_not_store`).

**The e2e input cannot be constant**: feeding `load_rsqrt_store` all one value makes "compute `1/sqrt(x)`" and
"copy that constant block" indistinguishable, and "the constant not `Duplicate`d" is exactly one of the errors to catch.
`load_logical_not_store` likewise needs zero and non-zero — all non-zero would let "the result is always 0" pass too.

### The Comparison Family: Wired, and "the New Call Form" Verified Down to One

Six ops (eq / ne / lt / le / gt / ge) wired on both sides in one batch. **This wave's real output was verifying that document-spanning
blocker clean**: it says "a new call form: `<T, dim, CMPMODE>` + brace-init arrays +
second-to-last stride"; checked against the two `*_api_call.cpp`s and both headers, only one thing remains.

#### 1. Of the Three, Two Do Not Exist; the Third Is Real

- **Second-to-last stride cannot reach this route**. `compare_reg_base.h`'s
  `CompareExtend<InT, dim, mode, OutT>` has `static_assert(dim == 1 || dim == 2)`,
  with the two strides readable only when `dim == 2`; the mem side's counterpart is `compare_v2.h`'s branch
  (`outer_repeats_size != 0`). This route emits only the contiguous form, unreachable on both sides — the same reason as `cast` /
  `where` / `clipbyvalue`.
- **Brace-init arrays were already done in the `Cast` round** (`CastExtendContiguousRegBaseOp`'s
  emitter). One spot cannot be copied: **this family's arrays are `const uint16_t (&)[dim]`,
  while `cast_reg_base.h` is `uint32_t`**. Writing `{1U}` is narrowing initialization, an immediate device-compiler error with
  all lit tests green.
- **The one genuinely new thing: the same `CMPMODE` lands in different positions on the two sides.** On the mem side it is the fourth runtime
  argument; on the reg side the third template argument. Written on one op they cannot be separated, hence two defs and two emitters.

#### 2. The First "One AscendC def Serving Six AFIR Ops"

The six ops' ODS are **word-for-word identical** — the only difference is `CMPMODE`, which is not an AFIR-layer thing:
it is pinned by "which op it is". Hence:

| | Count |
|---|---|
| AFIR ODS | One `AFIR_CompareOp` class plus six rows |
| AscendC def | 4 (both sides × {tensor-tensor, tensor-scalar}) |
| Implementation | 24 (6 ops × 2 sides × 2 forms) |

`CMPMODE` goes through a **template argument** rather than a mapping field: a mis-written registration site fails to compile on the spot, while a field would only emit a wrong-mode call at runtime. Legacy likewise has one emitter serving six node types
(`CompareApiCall` / `CompareV2ApiCall` splicing `GetApiName()` directly into `CMPMODE::`).

#### 3. The mem Side's tmp Buffer Comes **After** count

`CompareExtend(dst, src0, src1, mode, cal_cnt, tmp_buf)` — every other wrapper on this route has
tmp before count, and `printApiExtensionBinary` is hard-coded to that order, so this family cannot reuse it.
**A reversed order is reported by no layer**: both positions are `LocalTensor`, valid in both IR and C++,
with only the computed numbers wrong. What catches it is `load_eq_store`'s element-wise assertion and the lit CPP check.

The reg side is the reverse, taking no tmp at all, while `GetCompareSizeV2` still allocates this node 32 bytes —
the `TmpBufferUse::Unused` tier, the second use of the third tier after `sub` / `div`.

#### 4. Four of the Original Six ODS Rows Were Wrong

Found only when switching base classes: three rows wrote `F64`, four wrote `I64`, and `lt` lacks `I32`. Neither side's legacy registration
ever had `float64`; `int64` exists on both sides, but AFIR's layer's `ElementTypes` bitmask cannot spell it.
Six rows each written independently, four wrong and long unnoticed — **because the op had no implementation then**,
the same as the `floor_div` / `cast` rounds. Without an implementation, nobody cross-checks the ODS row.

Today the six ops accept the same set: mem {f16, f32, i32}, reg {f16, f32, i16, i32, ui8, ui16}.
`lt` on legacy's mem side lacks one i64 versus the other five, and that was outside the modeling scope anyway, so no per-row split is needed.

#### 5. What the Base Swap Deleted Along the Way

`AFIR_BinaryHomoMathOp`'s last instances are these six rows; after switching to
`AFIR_BufferizableBinaryElementwiseOp`, **the three tensor-only bases
(`AFIR_BinaryOpBase` / `AFIR_BinaryOp` / `AFIR_BinaryHomoOp`), the three math-family bases
(`AFIR_UnaryMathOp` / `AFIR_BinaryMathOp` / `AFIR_BinaryHomoMathOp`), and the thin wrapper
`AFIR_UnaryOp`** have not one instance left, deleted together (`AFIR_UnaryOpBase` stays; `Reduce.td` still
uses it). `Ops/Elementwise.cpp` deletes six handwritten `verify()`s and the
`AFIR_INFER_BROADCAST_LOGICAL` macro with them — **this is the one place where "switching base classes means deleting two handwritten spots"
actually reports**: changing only the td makes the generated declaration and the handwritten definition mismatch, failing to compile on the spot.

The comparison family's result is always `ui8`, a constant, so it **is inferable** and stays on
`AFIR_BufferizableBinaryElementwiseOp` as usual, without needing a separate base like `cast` / `logical_not`.

#### 6. The Change Surface: Six Spots

1. `api/.../Basic/OpVecBinary.td`: four defs;
2. `Target/Asc/Basic/VecBinary.h`'s overload set (four) + `VecBinary.cpp`'s two bodies
   (`printApiExtensionCompare` / `...CompareRegBase`) + `Target/AscendC/Translation.cpp`'s
   dispatch list;
3. `dialect/AFIR/IR/Ops/Elementwise.td`: one class plus six rows, deleting three math-family bases;
4. `dialect/AFIR/IR/AFIROpBase.td`: deleting four instance-less bases;
5. `dialect/AFIR/IR/Ops/Elementwise.cpp`: deleting six `verify()`s and one macro;
6. `bridge/AfirBuilder/AfirBuilder.cpp` six lines + `Implementations/BinaryElementwise.cpp`
   one pattern, one registration template, 24 registration lines.

Exits: two lit tests (`afir-compare-{extension,reg-base-extension}-api.mlir`, each pinning three modes by
`cmpMode = N`, with one scalar form per side), and one CPU E2E (`load_eq_store`).
The test side has three more accompanying changes: `BridgeOperationRegistryTest`'s coverage set 40 → 46 with six names added,
`ScheduleToAfirTest.KeepsBufferFormAllowlistExplicit`'s counterexample switched to `LogicalXor`
(`Eq` is wired, so the placeholder name should be one not yet wired and **as similar to the wired ones as possible**),
and `easy_asc_graph` gains six builder methods.

**e2e doing only `eq` is not sampling for convenience**: the six ops share verbatim the same route on the MLIR side,
with the only difference `CMPMODE` pinned by lit per attribute value. `load_eq_store` wants two other things only a real kernel compile
catches — the `utils.h` leading header (`compare.h` uses `MAX_REPEAT_TIME(S)` and seven
`KernelUtils::` members) and item 3's argument order above. The input takes f32 not i32:
i32's `EQ` in the wrapper walks the generic branch anyway (`CompareExtendInt32` accepts only GT/GE/LE/LT/NE,
with `EQ` excluded by that `if`), and f32 shares its route without dodging that `ASSERT`.

#### 7. Two Things Not Done Along the Way

- ~~**Swap-direction scalars** (`eq` / `ne` have `swap(2nd)` on both sides) still unwired — that is L-4.~~
  **Wired**: `eq` / `ne`'s `scalarOperand` is `"any"`, while `lt` / `le` / `gt` / `ge` keep
  `"rhs"` (non-commutative).
- ~~**Preliminary D (one queue cannot mix dtypes) still unsolved.**~~ **Solved, and the scope written here was wrong.**
  "In graphs where the comparison family's ui8 output feeds a downstream select, the intermediate tensor and the surrounding f32s land on the same queue"
  — measured, not so: `Eq`'s result is a compute intermediate on `TBuf<VECCALC>`, and `compare → select`
  was always green (now with E2E `load_eq_select_store`). What really hits that limit is the mask itself moved in from GM
  (`load_mask_select_store`). Details in list item L-6.

### Three Cross-Wave Prerequisites, More Important Than Any Single Op

(Preliminary A was already done, see `00cda3a0`: extension headers became a list, with the family criterion checked item by item. **Preliminary B was done this round,
but its original claim was wrong**; the rewrite is below. Preliminary C remains, plus a new D.)

#### Preliminary A: An Op Must Be Able to State **Multiple** Extension Headers

`ApiExtensionHeader<header, prelude>` (`Base.td:92`) today generates only
`getExtensionHeader()` singular. **Of the remaining 31 ops, 12 reference two headers**:

| Op | mem side | reg side |
|---|---|---|
| Broadcast (the three-axis / four-axis tiers; the wired `Duplicate` tier emits a standard call with no extension header) | `broadcast.h` + `duplicate.h` | `broadcast_reg_base.h` + `duplicate.h` |
| Select / Where / MaskedFill | `duplicate.h` + `where.h` | `where_reg_base.h` |
| ~~Eq / Ne / Lt / Le / Gt / Ge~~ (wired) | `compare.h` + `compare_v2.h` (plus the `utils.h` leading) | `compare_reg_base.h` |
| ~~Sign~~ (wired) | `cast.h` + `sign.h` | `cast.h` + `sign_reg_base.h` |
| ~~TrueDiv~~ (wired) | `scalar_div.h` + `true_div.h` | `div_reg_base.h` |

**Both claims in the plan are inaccurate**: E6 says Broadcast "is the only op referencing two extension headers", and deviation 8 says the comparison family
"is the first" — actually 12, and **the first to hit it was E5** (Select / Where / MaskedFill all three
want `duplicate.h` + `where.h`). This is not the comparison family's exclusive blocker but **E5's prerequisite**.

**Do not use `prelude` as a substitute.** `prelude` was built for "the wrapper header is not a self-contained translation unit" (`utils.h`),
semantics "must be inlined before the header", and singular — using it for a second business header means the op can never again state it needs
`utils.h`, and failure explodes only at the device compiler reporting the inlined text's line numbers
(E2 already paid for this once). The fix is making both lists, with the registration-time
"family ↔ extension header name" cross-check (`checkFamilyMatchesHeader`) changed to per-item matching.

#### Preliminary B: The Lowering Can Build a **Pre-Filled-with-1** Constant Block　**Done**

**This item's original title was "an op can have more than one tmp buffer", and it was wrong.** Recorded here not as
archive — what was wrong was the judgment's direction, and that direction would have led changes into AFIR's operand three-way split, the ODS's three
bufferizable base classes, `AttrSizedOperandSegments`, and the bridge's `makeOperandSegmentSizes`,
none of which should have been touched.

**What overturned it was the scheduling side**: `CalcRsqrtTmpSize` and `CalcLogicalNotTmpSize`
(`ascir/reg_func/`) each return only **one** tmp buffer, with no second on the AscGraph and only one item in `node->attr.
tmp_buffers`. That pre-filled-with-1 tensor does not exist on the graph at all — legacy fabricates it in
**codegen** from a node-type-keyed static table:

- `common_utils.cpp`'s `GetApiExtractDupSet` / `api_extract_dup_map`:
  `{Rsqrt -> {1, float}}`, `{LogicalNot -> {1, half}}`, **deduped by (value, dtype)**;
- `codegen_kernel.cpp`'s `GenDuplicateBufAlloc`: one 32-byte
  `TBuf` + one `Duplicate` per deduped pair, named `local_blk_tensor_of_<dtype>_<value>`,
  **shared whole-kernel**;
- The UB budget is recorded by the same stance: `CalcExtraTmpBufForAscGraph` counts them into ATT's
  `tuning_space_->builtin_tmp_buffer`. MLIR walks the same ATT, so the budget is **already counted**;
  building them at this layer by the same stance matches. One block per op would exceed the budget, whose symptom is a runtime
  UB overflow, not a compile error.

So the mechanism really needed is "the lowering can build a (value, dtype)-shared constant in the kernel preamble",
landing in `conversion/AFIRToAscendC/Implementations/ConstBlockTensor.{h,cpp}`
(**about 100 lines, no new pass, no new AFIR op, no ODS change**). Its difference from a tmp buffer in one sentence: a tmp buffer is scheduler-allocated, uninitialized scratch whose size comes from ATT's aggregation; this is
a 32-byte constant whose element type is pinned by **the wrapper's parameter** (`RsqrtExtend` takes
`LocalTensor<float>`, `LogicalNot` takes `LocalTensor<half>`), independent of dst / src dtype.

The field notes and three wrong approaches are in "Rsqrt / LogicalNot: wired" above.

#### ~~Preliminary C~~: The Fork Side's `ascendc.*` Supply (**Now Empty**)

**The plan never had this item, but it directly decides each op's actual workload.** The table below covers the not-yet-wired
ops (stance and commands at this section's end):

| Status | Ops | Count |
|---|---|---|
| Both sides' supply complete | (none) | 0 |
| mem side only missing | (none) | 0 |
| Both sides missing | (none) | 0 |

**That last `Broadcast` row was struck on 2026-09-23, and not by building new defs — it never belonged in the table**: the `Duplicate` tier's `DuplicateL2Op` / `LocalTensorGetValueOp` / `SetFlagOp` /
`WaitFlagOp` are all ready-made, and even the three-axis / four-axis tier's `BroadcastL2Op`
(`Autofuse/OpVecBroadcast.td`, then at `Basic/OpVecBroadcastExt.td:29`) already existed. The original "two new defs per side" was estimated from the extension-header list without ever checking the supply table.

**This table missed a whole row in the Tanh / Erf round** (`mem side only | Erf / Tanh | 2`): both ops
were long wired and the reg-side defs built, yet the row still hung; `Pow` and `Cast` likewise, filled in the next two rounds;
`Rsqrt` (the original "mem side only" row) and `LogicalNot` were struck this round — **that `Rsqrt` row
was right**: the reg side's `RsqrtL2Op` was already in `OpVecUnary.td`, and this round built only the mem-side
`RsqrtExtendOp`; `LogicalNot` got one new def per side.
**Wiring an op means coming back to strike its row** — the table says "remaining workload", and leaving completed rows
misaligns the next batch's picking entirely (`Axpy` was mistaken for the cheapest exactly so, see below).

**Also, this table answers only "is there a td def", not "is a new emitter needed".** `Cast` and `LogicalNot`
were both missing supply on both sides and sat on the same row here, yet their actual costs differ by a brace-init array form. Before picking the next batch, also read the corresponding `*_api_call.cpp` — **`GetApiName()` and what the emitter actually prints can
disagree**, as `CastApiCall` does (see "Cast: wired" item 1 above).

**This table's previous version was wrong, and systematically so: it took "the fork has this C++ header" for "there is `ascendc.*`
supply".** The two are not the same thing — under `autofuse/ascendc/api/`, `axpy.h` / `compare.h` /
`broadcast.h` / `pow.h` / `true_div.h` / `logical_not.h` / `rsqrt.h` all exist, but **not one has a
corresponding td def**. Today the td's reachable business headers are only `cast.h` / `duplicate.h` /
`logical.h` / `sign.h` and a few more, and **all were added by this repo itself**.

The four it misled (Axpy / LogicalAnd / Pow / Gelu) are named in the "recount" section above.
**Axpy's row was once left un-updated, hanging on "both sides' supply complete"** — anyone picking the next batch by it would take Axpy as the
cheapest; wiring Axpy confirmed it missing on both sides (`axpy.h` is in the fork; the td def was written this round),
and it is no longer on this table.

Two counter-intuitive points worth recording:

- **Axpy is D1 on the matrix** (both sides same apiName `AxpyExtend`, same header `axpy.h`, same tmp function
  `CalcAxpyTmpSize`), meaning **only one implementation**, half the cost of the D2 batch. But "cheap" ends there:
  **its real blocker is the family criterion, not supply** — the original three `ApiFamily` tiers cannot say "both sides share the same extension wrapper", with all three registration routes blocked. **Resolved: a fourth tier `Shared` was added**; the record is in
  "Axpy: wired (tier D1's first)" below.
- **TrueDiv's reg side was already filled in along the way by the Sub / Div round.** It wants `DivExtend` +
  `div_reg_base.h`, exactly that round's `DivExtendRegBaseOp`. So it dropped from "both sides missing" to
  "mem side only", the only one made cheaper by others' work. **Wired** (wiring confirmed the reg side needed not one line changed, using that def directly), and no longer on this table.

The whole fork initially had only one reg-base extension wrapper, `neg_extend_reg_base` (added by this repo's E2);
since then E5 added `where_contiguous{,_reg_base}` and `clipbyvalue_contiguous{,_reg_base}`,
and E6 progressively added bitwise_and / floor_div / remainder / sub / div / sign / logical's respective copies.

**The recount method (stop grepping td text — that is exactly why the last version was wrong)**: defs in td text may live in files not
included by `Ops.td`, greppable but never expanded. Take the **generated artifacts** as the source of truth —
`build/.../Asc/IR/AscendCOps.h.inc` contains only genuinely expanded ops, each with
`getAPIName()` and `getExtensionHeaders()`. The criterion: if the matrix side's `*_headers` is empty, it wants
a same-apiName op **without** extension headers (a standard call); if non-empty, a same-apiName op declaring those headers.

#### ~~Preliminary D: One Queue Cannot Mix dtypes~~　**Resolved** (see list item L-6)

`CheckResourceCompatibility` (`ScheduleToAfir.cpp`) **once** required all tensors under the same
`(domain, buffer_id, reuse_id)` to have verbatim identical dtypes. Legacy's scheduler puts
different-dtype tensors on the same queue — a queue is one block of bytes, with `oneBufSize` taking members' max
(`codegen_kernel.cpp` maxes `que_buf_num_value` over the whole queue). AFIR's side never modeled
"different member sizes, take the max", only "all identical".

**The scenario that hits it**: select's ui8 mask and f32 values Loaded together, three Loads on the same
queue, `BindingConflict` on the spot. The workaround is computing the mask in-graph (`load_select_store` is
written exactly so).

**Resolved**: dropping dtype from the criterion suffices — the on-chip resource's byte count is filled by ATT into `q<id>_size`
(`size_from_resource` on the descriptor), with nothing on the descriptor depending on dtype. The field inventory was also
merged from two copies into one (`afir::canonicalResourceFactsAgree`). The mask-from-GM graph now has an
E2E: `load_mask_select_store`. Details, negative cases, and instrumentation in list item L-6.

**Along the way, one sentence of this section's original was overturned**: "it blocks the comparison family's downstream usage" — `compare → select`
**was green before the change**. `Eq`'s ui8 result is a compute intermediate on `TBuf<VECCALC>`, with moved-in blocks split across
two `TQue<VECIN>`s, so mask and float never shared a queue. That graph now also has an E2E
(`load_eq_select_store`), kept as evidence of that wrong assertion.

**What was originally written here was "solve this before wiring the comparison family" — void; the reverse order works too.** The comparison family
was wired first this round: the route emits the correct calls, and `load_eq_store` (store directly downstream) is green from AscGraph
through the element-wise assertions.

Two inferences:

- **"One op's change points ≤ 3" holds only for the 16 already done** — they happen to all have supply.
  Most of the remainder need **four spots**, the extra one being a td def under
  `api/ascendc/include/ascir/Dialect/Asc/IR/`. The acceptance wording should become "3 AFIR-side spots + one fork spot when upstream supply is missing".
- **The plan's "LogicalAnd / LogicalOr / BitwiseAnd are the cheapest of the remainder" does not hold**; all three
  lack one side's supply. The truly cheapest is **LeakyRelu**: D0, same name and call on both sides, no extension header, no tmp,
  ODS already present, `leaky_relu_l2` supply complete. The only new shape is "an ODS attribute (`negative_slop`) becoming an API
  argument" — the current unary pattern passes only dst / src / [tmp] / count.

### E3's Remaining Three Tiers (in Dependency Order)

1. ~~**The `scalar_tensor` direction** (`afir.add %scalar, %tile`)~~ **wired** (list item L-4).
   **The original had the wrong landing point**: no commutativity needs declaring on AFIR, and no `Commutative` trait was added.
   What changed is one axis — ODS's `allowScalarRhs` (one bit) becomes `scalarOperand` (`"none"` /
   `"rhs"` / `"any"`), with conversion's `ScalarOperand{None,Rhs,Any}` and the emission order computed in one place by `emissionOrder`, shared by capability and pattern. These 8 ops are commutative, with the swapped direction
   emitting **verbatim identical** calls, so **no registration sites were added**; the selected id remains `<op>.tensor_scalar`.
   The E2E is `load_scalar_add_store`.
2. ~~**`ScalarData` (runtime scalar)**~~ **wired (2026-09-23)**.
   **The original had this wrong too**: the channel is not `afir.tiling_param` but the **kernel formal-parameter ABI** —
   `REG_ASC_IR(ScalarData)` has only `index`, sharing `Data`'s index space, and legacy's
   `codegen_kernel.cpp` sorts both in the same formal-parameter loop, with `ScalarData` becoming a by-value scalar parameter.
   Taking the tiling route would mismatch the launch signature from legacy's. The change map and three design judgments are in list item L-9.
3. ~~**`IndexExpr`**~~ **wired (2026-09-23)**.
   **This one was also wrong originally**: it needs no induction variables. Legacy puts `IndexExpr` and `Scalar` into the same
   `kernel.constant_tensors`, materialized by `AppendConstTensorInit` at the kernel top, which runs
   **before** `root_loop.Generate`; rendering substitutes only size vars into TilingData fields, with axes not participating.
   It lands where `Scalar` lands, with no special shape. Both constant and symbolic forms are wired, the latter via
   `materializeRuntimeSize`, adding along the way the suite's first dynamic-shape E2E. Details in list item L-9.
4. ~~**Sub / Div's scalar form**~~ **wired (2026-09-24)**, and this tier is bigger than originally written:
   seven ops total including `TrueDiv` / `Pow` / `ClipByValue` / `Select` / `Where`.
   See "the three emission rules for scalar forms" below.

(Tier 1 is an operand form only, adding no op; tiers 2 and 3 each correspond to one op in the table above.)

### The ODS Is No Longer Missing Anything

**`AFIR_AxpyOp` was built this round (in `Elementwise.td`), zeroing this item out.** Before it: `Remainder`
was built in the E6 round, `MaskedFill` was always there, just in `Condition.td` rather than `Elementwise.td`
(as `AFIR_TernaryConditionOp`) — some version grepping per file counted it as missing. The plan said 5 missing:
`IsInf` was filled in E4, and `ClipByValue` was always there (tensor form, just no buffer form at the time).

**All ops are wired; this section remains as a criterion.** The three scalar sources are not ops and do not count.

**"ODS exists" does not mean "ODS is right"**: `afir.cast`'s two element-type lists each missed one
(the input missing `UI16`, the result missing `UI64`), and `afir.floor_div`'s original set was completely disjoint from the mem side.
**The comparison family is this criterion's last and harshest payoff**: of six rows, four were wrong — three wrote `F64`
(neither legacy side ever had `float64`), four wrote `I64`, and `lt` lacks `I32`. The six ops' ODS
should have been word-for-word identical, yet six independently written rows went unnoticed.

**An op without implementations has an ODS nobody checked.** Before wiring one, cross-check its `REG_ASC_IR`;
do not assume those lines are verified.

### E5 / E6 / E7

| Wave | Content | Note |
|---|---|---|
| E5 | ~~Select / Where / ClipByValue / MaskedFill~~ **completed** | See "E5 wrap-up" below. MaskedFill wired mem-side only, with the reg side's conclusion changed — see that section |
| E6 | ~~**Broadcast dead end**~~ (constant-source tier wired 2026-09-23, see list item L-7) + ~~Cast~~ + Sub / Div / ~~TrueDiv~~ / ~~Pow~~ / FloorDiv / Remainder / BitwiseAnd / Sign / ~~Axpy~~ / Gelu / LeakyRelu / LogicalAnd / LogicalOr | Broadcast's original "all four missing" was wrong — supply was all there and `asc_graph_builder.h`'s method existed; the real blocker was elsewhere (see list item L-7); the wired `Duplicate` tier emits a standard call needing no preliminary A, which only the three-axis / four-axis tiers want; Sign / TrueDiv needed preliminary A (both done); ODS lacked Axpy / Remainder; most of this batch needs fork-side supply first (see "preliminary C"), **suggest adding that batch of td defs all at once then wiring one by one**, not per-op — the shapes match, and scattering repeats the same judgment a dozen times |
| E7 | ~~wrap-up~~ **this wave is empty** | All four items done in the pre-merge rectification, see below |

**E7 has no content left; this row is stale.** All four checked: `afir.tmp_buffer_ids` and
`GenTilingData`'s special case were deleted clean in closure item 3 (a whole-repo grep today finds only mentions in documents and comments,
with one line above that `GenTilingData.cpp` function still saying "there are therefore only two tables, no third branch");
the C4 counterexample's switch to `afir.sum` is done; the coverage matrix re-run with no drift; compile time measured (+0.88%). The plan document's
line 344 was already struck; this file's row was missed.

**The relation to VF fusion**: none. VF is a separate PR with no file overlap, reasons in "VF fusion's on-site record" above.
Ops first, fusion later is the right order — the ops E5 / E6 wire are exactly the VF version's inputs.

---

## Suspended Ops and Reasons

These are **not omissions** but delays with concrete verified reasons. Read the plan's corresponding deviation entries before touching them.
**This table is now empty**: the last row (the comparison family's 6) was wired this round. The table is kept intact because it records not
"what is still owed" but **how each blocker was ultimately resolved** — four of seven rows were resolved by "the blocker's claim itself was wrong"
(preliminary B, deviation 6, Cast's "bare name", and two of the comparison family's three new mechanisms).

**This table originally covered only 10, with `Cast` / `Pow` / `TrueDiv` absent entirely** — the plan hung them on E6,
whose other items were all done, so they were in neither "what has landed" nor this table, missed by any count. Added later.

| Op | Blocker | Resolution |
|---|---|---|
| ~~Rsqrt, LogicalNot~~ | ~~The wrapper has an extra pre-filled-with-1 block tensor, unexpressible by "one op at most one tmp buffer" (deviations 5 / 10)~~ — **the blocker's claim was wrong**: the scheduler's tmp allocation for these two ops was always one block, and that constant does not exist on the AscGraph | **Wired** (`ConstBlockTensor.{h,cpp}`, AFIR untouched by a word), see "Rsqrt / LogicalNot: wired" above and the rewritten "preliminary B" |
| ~~Tanh / Erf~~ | ~~Deviation 6's `isReuseSource`~~ — **this blocker is fake**: `arith.constant false` already emits as `constexpr bool`, usable as a template argument | **Wired** (the lowering materializes one `arith.constant false`; the ascendc dialect and CodeEmitter untouched by a line), see "deviation 6 ... entirely overturned" above and "Tanh / Erf: wired" below |
| ~~Eq / Ne / Lt / Le / Gt / Ge~~ | ~~Two: (1) a new call form, `<T, CMPMODE>` vs `<T, dim, CMPMODE>`, with `dim` deduced from the tile-axis structure, runtime arguments carrying second-to-last stride, inexpressible by today's "contiguous tile + element count"; (2) two extension headers (deviation 8)~~ — **both of (1)'s items do not hold**: second-to-last stride is readable only when `dim == 2`, and this route emits only the contiguous form; brace-init arrays were done in the `Cast` round | **Wired** (four defs, 24 implementations, with only "the same `CMPMODE` landing in different positions on the two sides" genuinely new), see "the comparison family: wired" above. (2) was solved with preliminary A |
| LogicalAnd / LogicalOr | Themselves clean (wrappers on both sides, different names and tmp needs), originally just waiting on the binary path's rework — **E2.5 already solved it** (deviation 9) | **Can be scheduled into E6 directly**, no other blockers |
| ~~Axpy~~ | The family criterion cannot say "both sides share the same extension wrapper" (matrix tier D1, 5 in elementwise); plus the binary + attribute argument + tmp emission shape | **Wired** (`ApiFamily::Shared`), see "Axpy: wired (tier D1's first)" above |
| ~~TrueDiv~~ | The result dtype is a **(input, output) table**, not a function of the input: mem `{f16→f16, f32→f32, **i32→f32**}`, reg `{f16→f16, f32→f32, bf16→bf16}`. `ResultElementType`'s two original values (`Same` / `Uint8Logical`) cannot express the i32→f32 row | **Wired** (`ResultElementType::SameOrF32ForI32`, a new mem-side def, the reg side reusing `DivExtendRegBaseOp`), see "TrueDiv: wired" above |
| ~~Pow~~ | ~~Both sides' supply missing, both sides wanting tmp, `reg_scalar = any` hitting L-4~~ | **Wired** (two defs + base swap, verbatim the same shape as `Remainder`, no new mechanism), see "Pow: wired" above. The scalar form wired 2026-09-24 using the **same def** (same-named overloads), see "the three emission rules for scalar forms" below |
| ~~Cast~~ | ~~Both sides' supply missing, a different ODS base, the bridge table's only `Tensor` row~~. **The "bare name `Cast`" sentence was wrong**: the mem side emits `CastExtend`; the matrix column is the registration name, not the emitted name | **Wired**, but not "two defs + a base swap" — also the brace-init array emitter and the ODS base split, see "Cast: wired" above |

**The "cheapest" remarks for `LogicalAnd` / `LogicalOr` / `LeakyRelu` have expired** (all three wired)
and were deleted. What follows is re-sorted per the post-TrueDiv state.

### What to Pick Next (Re-sorted After the Comparison Family)

**There are no ops left to pick.** Of the 47 shared elementwise node types, the op column is zeroed, and the remaining three
are all not "wire one more op":

| | Scope | The thing needed first |
|---|---|---|
| ~~Preliminary D~~ **resolved** | Graphs with the mask moved in from GM (not compare → select, which was always green) | One queue cannot mix dtypes. Drop dtype from the criterion, merging the field inventory from two copies into one; see list item L-6 |
| ~~L-4~~ **resolved** | The 8 ops' scalar cells | `RhsForm` becomes `ScalarOperand{None,Rhs,Any}`; **no registration sites added** — all 8 are commutative, the swapped direction emits the same call and selects the same `<op>.tensor_scalar`. Details in list item L-4 |
| E3's remaining tiers | `ScalarData` / `IndexExpr` | Two non-ops, dependency order in "E3's remaining three tiers" |

**None of these three advances by "walking the template one more time" like the earlier ops**: the first two each touch a cross-op
axis (the queue's dtype modeling, `RhsForm`), so as before **mechanism first, then wire a batch at once**, not
mixed into some op's commit. Preliminary B's round put the mechanism, two ops, and document corrections in one commit because
the mechanism was only ~100 lines with no second consumer — none of these three is that size.

**Verify the blocker before picking — paid off once more this round**: the comparison family's blocker named three new mechanisms, and after checking only
one remained. Checking means reading the two `*_api_call.cpp`s and both headers, half a day's work, versus a workload estimated from the document
three times larger.

**Two things to do before picking** (both paid off this round; worth following):

1. **Verify the blocker itself**. Preliminary B's claim was wrong, with the evidence in two 30-line files in `ascir/reg_func/`.
   Deviation 6 likewise. **"The document says it cannot be expressed" is not a fact but an assertion to verify.**
2. **Before switching base classes, ask whether the result type is inferable**. `AFIR_Bufferizable{Unary,Binary}ElementwiseOp`
   bundles `InferTypeOpInterface`, which sees only operands. `cast` cannot infer (the result is written on the
   op), and `logical_not` cannot either (the sides' relations differ) — both need their own base taking only
   `bufferizableElementwiseCommonMethodDef` with `verify()` self-assembled. **Declaring but not inferring accurately is silent**,
   since this family's `isCompatibleReturnTypes` compares only shapes. The comparison family's result is always ui8, a constant,
   and inferable.

**"Switching base classes means deleting handwritten code" still holds**: after `pow`'s swap, the `AFIR_INFER_BROADCAST` macro had
no instances and was deleted entirely; `Rsqrt` / `LogicalNot` are unary, with only the handwritten
`verify()` spot (`Ops/Elementwise.cpp`), deleted this round.

---

## Known Coverage Holes

Written down so they are not mistaken for "already verified".

0. ~~**`isSetMask` inconsistent with legacy**~~ **Fixed, see remaining-issues list L-2. The original characterization was wrong in
   two places, both worth remembering.**

   - It said "both values compile, differing in whether the API internally sets the mask" — **understated**: with `false`
     the API emits one instruction directly with `repeatTimes = 1`, and `count` is never read. Computing more than one repeat per pass starts going wrong.
   - It said "the CPU simulator and the NPU are not necessarily isomorphic on masks; check on the NPU" — **does not hold**: the CPU simulator compiles the same `dav_c220` header, erring identically. The real reason it went unprobed is that
     **all cases' shapes were `[128]`**, with the post-split per-pass count within one repeat (64 for f32)
     — both values agree in that range. Switching to `[128, 23, 5]` turns red on the spot.

   **Lesson**: before writing "cannot be verified on CPU", confirm the CPU side compiles the same implementation; if so,
   the problem is not "unverifiable" but the case's shape.

**E0 review's left-over risk (the same tmp id reused across nodes) is no longer on this table** —
`load_abs_reciprocal_store` verified it and fixed the bug it blew open, see "the five pre-merge
closures" item 1 above.

1. ~~**`materializeOperandTiles`'s `ScheduledContiguous` branch's scalar handling**~~ **Filled**
   (L-1): `load_add_scalar_store`. Originally said "no E2E because of the deferred ATT tiling issue above"
   — that deferral was a misjudgment, see above. Instrumentation verified (corrupting the parsed scalar value turns the element-wise assertion red on the spot).
2. ~~**`getBufferizedElementwiseEffects`'s scalars carry no `Read` effect**~~ **Filled** (L-3,
   `0fc93e1f`): `AFIRElementwiseContractTest.ScalarOperandCarriesNoReadEffect` asserts the
   buffer form's effect list directly — one `Read` for the tile, one `Write` for the destination, none for the scalar,
   with counts pinned together. Instrumentation verified: deleting the `contributesShape` criterion turns the case red.
   The original difficulty is kept as a record: its observable consequence is memory-access ordering, and the scalar is a `Pure` `arith.constant`,
   so one more Read changes no scheduling result on today's graphs — hence asserting the effect list directly in UT
   rather than hunting for a graph where "the scalar's position affects reordering".

3. ~~**`AxpyExtend`'s f16 branch has no case reaching it.**~~ **Filled** (L-10): `load_axpy_half_store`.
   `load_axpy_store` covers f32 only, and f32 walks the wrapper's **never-uses-tmp** `else` branch;
   what really uses the tmp is the f16 branch (splitting it in two, `Cast`ing both inputs to float,
   computing, then `CAST_RINT` back). The new case's values are all exactly representable in half, so elements compare for equality
   rather than tolerance — with any looser tolerance, an off-by-a-bit error like "the tmp split into the wrong segment" slips right through.
   **It is also the whole CPU E2E suite's first f16 case** (previously only f32 / i32 / i16 / ui8).
   It also pins "alpha is always f32 and does not follow the tile" — in the f32 case the two happen to coincide, invisible written backwards.

   **Verifying this assertion is not empty, without "shrinking `CalcAxpyTmpSize`'s f16 size"**: that route
   fails — `b{id}_size` has an 8 KB floor (`asc_graph_ub_expr_builder.cpp`'s
   `max(Σ, 8192)`), and 128 f16 elements' 1024 bytes never reach it, so shrinking changes nothing.
   The working instrumentation is changing `api/axpy.h`'s f16 branch's tmp split offset (`offset` set to 0, the two segments
   overlapping), turning the case red on the spot.

4. ~~**One kind of C++-side float-literal check is fake.**~~ **Fixed** (L-11). The emitter prints fixed-width
   scientific notation (`(float)1.250000000e-01`), and FileCheck matches substrings, so
   `afir-leaky-relu-scalar-attr.mlir`'s `CPP: ... = (float)1.25` matched only the prefix —
   **changing the slope to 1.25 keeps it green**. Now both lines carry the full literal with the variable name bound into the call; f32 and f16
   print different digit counts (`e-01` preceded by nine digits for one, five for the other), so each writes its own. Changing the slope to
   1.25 turns it red on the spot, verified. A whole-repo scan found this one instance of the pattern.
   **When writing new constant-pinning checks, look at the actual output first.**

5. ~~**The ODS's `logicalResultElementType` axis has no case reaching it.**~~ **Filled** (L-12,
   `0fc93e1f`): four `AFIRElementwiseContractTest` cases calling the static
   `inferReturnTypes` with the op's own operands / attributes, **skipping the result type written in assembly** —
   the only way to reach the "no destination" branch. Two of the four are controls (`truediv`'s f32 input must infer f32,
   `add` must infer the input's element type), without which the criteria are hollow. Instrumentation verified.
   The original analysis kept as a record: this axis is read only in `inferReturnTypes`' "no destination" branch,
   which tensor-form ops avoid on both construction routes — the result type is written in assembly,
   and `AfirBuilder`'s `createLogicalNodeOp` passes `TypeRange{resultTy}`.
   **This was not brought in by TrueDiv**; the axis has been so since the logic family; after the comparison family's base swap
   this axis's code went from "six hand-written copies" to "one ODS line", with users growing from two to eight.
   `truediv`'s lowering side is not among them — `SameOrF32ForI32` is pinned by
   `afir-truediv-extension-api.mlir`'s i32 function, turning red on reverting to `Same`.

6. **The comparison family's reg-side element count is silently truncated to 16 bits.** What is emitted is
   `CompareExtend<T, 1, MODE>(dst, s0, s1, {static_cast<uint16_t>(n)}, {1}, {1})`,
   and `api_regbase/compare.h`'s parameter is `const uint16_t (&)[dim]`, so `n > 65535`
   drops the high bits, computing with a wrong element count, with no error at all.
   **Unreachable today, so not fixed**: one dst (ui8) plus two srcs plus double buffering — the 910B / 950 UB budget
   keeps a single tile's element count below 65535; legacy's `compare_v2_api_call.cpp` writes the same branch the same way (`static_cast<uint16_t>(actual_size)`), and we are no looser.
   Recorded because **this is an assumption that revives as UB grows**, failing as wrong numbers not errors.
   When the UB budget changes, or this route starts emitting `dim == 2` forms, come back to this.

---

## Remaining Issues (To Resolve Together After the Merge)

> **This table is no longer the to-do list.** The 2026-09-22 full review re-sorted it, together with the body's "known coverage holes"
> and "what to pick next", into the
> [elementwise slice: remaining-issues list](2026-09-22-afir-elementwise-remaining-issues_en.md) —
> that is the **sole work list** (L-1~L-20, six phases, each with evidence and completion criteria).
> The table below is preserved as-is as the detail source for L-1~L-5; **start work from the new list**.

Each item's details are above or below; this is just a list. **L-1 ~ L-4 are user-decided: untouched this round,
resolved together at the end**; **L-5 was newly recorded in preliminary B's round, destination undecided**.

| # | Issue | Details in | After resolving |
|---|---|---|---|
| ~~L-1~~ **does not exist** | ~~ATT tiling rejecting graphs with `Scalar` nodes~~ **fake**: `load_add_scalar_store` passed first try. The original failure was the manually run generator's MLIR path declining onto the always-false tiling stub | The same-named section above (original kept as cautionary tale) + list L-1 | `load_add_scalar_store` added; the scalar family has a CPU E2E |
| ~~L-2~~ **fixed** | ~~`isSetMask` always printed as `0`~~ The root cause is **two defaults with opposite polarity**: unwritten `UnitAttr` = `false`, AscendC declaring `= true`. `VecScalarL2Op`'s default changed to `DefaultValuedAttr<BoolAttr, "true">` | "Known coverage holes" item 0 above (including the two original characterization errors) + list L-2 | ~~**Must check on the NPU**~~ **No machine needed**: the CPU simulator compiles the same `dav_c220` header; enlarging the shape to compute more than one repeat per pass turns red. `load_add_scalar_store_128x23x5` added |
| L-3 **half-solved** | The first branch (`materializeOperandTiles`'s `ScheduledContiguous` scalar branch) is reached by `load_add_scalar_store`; **the second branch (scalars carrying no `Read` effect in `getBufferizedElementwiseEffects`) still has nobody pinning it**, measured green with it deleted | "Known coverage holes" items 1, 2 above | The second branch needs the effect list asserted directly in UT |
| L-4 | **Scalars expressible only "in the second operand"**. The matrix's 8 ops' scalar cells are `2nd+swap(2nd)`, with that half missing in MLIR after swapping | "L-4: swap-direction scalars" below | The 8 ops' scalar coverage filled; after the `RhsForm` axis is replaced, `registerScalarBinary`'s lines need rewriting too |
| L-5 | The constant block's 32 bytes are **reserved by ATT, allocated by MLIR**, both sides implementing the same "(value, dtype) dedup" rule independently, **with no shared assertion**. Today's counts match only because both sides recognize only `{1, float}` / `{1, half}` | "L-5: the constant block's reservation and allocation in two directories" below | Adding a constant no longer requires touching two directories, and failures like "MLIR allocated one more block than ATT knew" surface only at runtime no more |

~~L-1 and L-2 are unrelated~~ **L-1 confirmed nonexistent**, so L-3 no longer waits on anything, and L-2 has no
"which first" question. L-4, L-5, and the rest are all unrelated.

### L-4: Swap-Direction Scalars

**This is not a hole introduced by any wave; it was always there.** `add` / `mul` / `maximum` / `minimum` have accepted only
"scalar in the second position" since E3-1 wired the scalar form, noticed only at `logical_and` / `logical_or`.

Scope (counted against `ascir_op_lowering_matrix.csv`'s `mem_scalar` / `reg_scalar` columns, 8 ops,
14 cells):

| Op | Sides with swap |
|---|---|
| Add / Maximum / Minimum / Eq / Ne / LogicalAnd | Both |
| Mul / LogicalOr | mem only |

**Today's behavior is a clean fallback, not a miscompile** — this matters: the bridge's `buildComputeNode` takes
operands in graph order, so scalar-first builds `afir.add %scalar, %tile`; and the ODS's `allowScalarRhs` loosens only
rhs, with lhs still pinned to shaped type, so the verifier rejects on the spot, the whole MLIR codegen bails, and the
graph falls back to legacy. `afir-scalar-binary-invalid.mlir`'s last two counterexamples pin this state (one `add`,
one `logical_and`, pinned together because this is not the logic family's own business).

Doing it touches three spots, **none solved by adding one registration line**:

- ODS: the `allowScalarRhs` bit becomes "which operand may be scalar", with lhs's type constraint loosened too,
  while still blocking "both scalars";
- conversion: the `RhsForm` axis becomes `ScalarOperand { None, Lhs, Rhs }`,
  with `getTensorTypes` and `materializeOperandTiles`' branches following;
- Emission: legacy's `binary_api_call.cpp`'s `is_scalar_latter` template argument flips with the swap
  (the `Sub` / `Div` branch), to be aligned when the axis changes.

**It changes 4 wired ops' behavior** (Add / Mul / Maximum / Minimum), so it needs its own commit
with a full verification round, not squeezed into some op's wiring.

**That table's Eq / Ne were wired this round, but only the "scalar in second position" half** (ODS
`allowScalarRhs = 1`, four implementations registered as `*.tensor_scalar` across both sides). So the ops needing alignment when the axis changes grew by six — the comparison family's six all carry `allowScalarRhs`, though only
Eq / Ne carry swap.

### L-5: The Constant Block's Reservation and Allocation in Two Directories

**This is not "move it into `MemoryAllocate`"**. Moving or not does not affect it — ATT's reservation is computed from
legacy's `api_extract_dup_map`, and relocating it to another pass still leaves two independent computations.

(Recording "why not move" so the next person need not re-derive: `MemoryAllocate` runs **before**
`SelectImplementation`, cannot know "which side was selected", and can only allocate by op type — so
the reg side would gain an unused `Duplicate` block. Legacy does exactly that, its table also keyed by node type;
copying is easy, but it buys a dead-code line in the reg-side IR while saving only moving four op lines out of patterns.)

What matters is this **shape**: the allocation side and the reservation side live in two directories with no shared assertion — the same class as the
NPU 0x507035 overflow recorded in `AGENTS.md` 3.1 (that time ATT allocated per single tile while the lowering consumed multi-tile).
Today's counts match only because both sides **independently** implement the same rule:

- ATT: `CalcExtraTmpBufForAscGraph` dedups by `api_extract_dup_map`, results into
  `tuning_space_->builtin_tmp_buffer`, then counted into UB usage by `buf_occupy_expr.cpp:128` together with `b{id}_size` and
  queues. **This is verified**, not inferred — the `SummaryBufferOccup` line sits right under the
  `tmp_buffer` loop;
- MLIR: `ConstBlockTensor.cpp` dedups by the `ascendc.const_block` claim marker, 32 bytes per block.

**The day it breaks is concrete**: adding an enum value to `ConstBlockOnes` (say a wrapper wanting a zero-filled
half block) makes MLIR allocate 32 more bytes while ATT's table has no such row and reserves no more. The failure is a runtime UB
overflow, not a compile error, and **no case turns red** — today both constants' e2es prove only "this block is
right", not "there is no extra block".

So this round's work is not fixing it but **putting the warning on the line that will change**: `ConstBlockOnes`'s enum carries
"before adding an enum value, check legacy's `api_extract_dup_map`". Really solving it has two routes, both outside this round:
ATT emitting this count as a TilingData field for MLIR to reference (today it deliberately does not, see
`tuning_space.h:261`'s comment "no need to request TilingData"), or both sides sharing one table.

---

## What to Know Before Continuing

### One Elementwise Op's Change Points

One of the plan's acceptance criteria is "a new op's change points ≤ 3". The AFIR side is indeed three:

1. One line in `dialect/AFIR/IR/Ops/Elementwise.td`;
2. One to two implementations registered in
   `conversion/AFIRToAscendC/Implementations/{Unary,Binary}Elementwise.cpp`;
3. One line in `bridge/AfirBuilder/AfirBuilder.cpp`'s `AFIR_BRIDGE_OPERATION_REGISTRY`
   (after changing, sync `BridgeOperationRegistryTest`'s coverage-set count, which asserts set equality).

**But most of the remaining ops have a fourth spot**: a td def for `ascendc.*` must first be added under
`api/ascendc/include/ascir/Dialect/Asc/IR/`, because upstream lacks that wrapper (26 of 31 missing at least one side, see "preliminary C").
The done 16 are three spots precisely because they all have supply — do not take that as the norm.

**And that fourth spot is itself two spots**: building a new `ascendc.*` op requires registering the printer in **both** `Target/Asc/Basic/*.h`'s
overload set **and** `Target/AscendC/Translation.cpp`'s dispatch list.
Adding only the former manifests as `ascir-translate` reporting `op unable to find printer for op`,
with the lit red on the spot (tripped in the Tanh / Erf round).

**The first spot (the ODS line) may not be one line either**. Before switching base classes, ask: **is this op's result type
inferable?** `AFIR_BufferizableUnaryElementwiseOp` / `...BinaryElementwiseOp` bundle
`InferTypeOpInterface`, which sees only operands. If not inferable, build a separate base like `afir.cast` did
(taking only `AFIR_BufferizableDestinationStyleTraits` and
`bufferizableElementwiseCommonMethodDef`) — **declaring but not inferring accurately is silent**, since this family's
`isCompatibleReturnTypes` compares only shapes. Likewise, if the op also needs a lookup table, `verify()` must be
self-assembled rather than using the shared section.

### Each Implementation Is Pinned by Three **Mutually Independent** Things

Binding them into one decision answers wrongly on some op; details in `UnaryElementwise.cpp`'s file header:

- Which AscendC op to build (the template argument);
- Which extension-API supply table it belongs to (`ApiFamily`, cross-checked at registration by `checkFamilyMatchesHeader` against the extension header names; a mismatch means the whole registry cannot be built);
- Whether a tmp buffer is wanted (`TakesTmpBuffer`, the same template argument deciding both the capability criterion and the built op's
  argument count, so the two cannot disagree).

### "The Scalar Is an Input but Not a Tile" Must Be Stated in Six Places

See the plan's E3 section. The first four came up while writing code; the last two (`CanonicalBindings::recordArray`,
`CanonicalFunctionMemoryAllocator`) were forced out by errors while adding scheduling-form cases —
such implicit "every operand is a buffer" assumptions are hard to find by reading; **when adding a new operand form, prioritize
a case through the whole pipeline, letting them report themselves**.

### Verification and Commits

- Verification always `./mlir-test.sh` (repo root, no arguments, self-contained LLVM/CANN environment).
- Commits always `SKIP=oat-check`, and **twice**: the first fails after clang-format modifies files;
  `git add -A` and commit again.
- Do not run `pre-commit run --all-files`; it rewrites about 390 unrelated files.

### Working Method

This round's method (user-specified): after each wave, **open a separate session for code review**,
with the main session confirming/fixing before committing. Review priorities per this round's experience: whether criteria were quietly loosened, whether sharing code between two routes changed behavior, and **whether every new criterion has a case that turns red when the criterion is deleted**.
This round's most valuable review finding was not a bug but forcing out two implicit assumptions nobody had thought of.

### The Counting Stance

The "recount" table's numbers above were computed by diffing
[ascir_op_lowering_matrix.csv](../guides/ascir_op_lowering_matrix.csv) (`family ==
elementwise`) against `AFIR_BRIDGE_OPERATION_REGISTRY`, not hand-counted.
Recounting after each wave beats re-reading the plan — **Sub / BitwiseAnd / Sign were found exactly this way:
they appear in no wave list or deviation entry of the plan.**

This matrix scans **legacy** (`ascir/generator`'s v1/v2 impls), unrelated to pyasc, so pyasc
syncs do not stale it. **"Whether the fork side has `ascendc.*` supply" is another table**, cross-checking the matrix's
`mem_api_name` / `reg_api_name` against td defs' apiName in `api/ascendc` (`def X : Y<"mnemonic",
"ApiName">`'s second string); a mismatch means missing supply.

**"How many implementations registered" should not be hand-counted either.** The unary route has `registerPredicate`,
registering two per line — eyeballing always errs; "unary 19" was exactly that, missed when Gelu and Sign were wired, short by 3 ever since. The following counts by "literal id count + `registerPredicate` line count" (two per line):

```bash
python3 -c '
import re
for path in ("Unary", "Binary"):
    f = "autofuse/mlir/conversion/AFIRToAscendC/Implementations/%sElementwise.cpp" % path
    s = open(f).read()
    ids = re.findall(r"registry,\s*\"([a-z0-9_.]+)\"", s)
    pred = re.findall(r"registerPredicate<[^>]*>\(registry,\s*\"[a-z0-9_]+\"\)", s)
    print(path, len(ids) + len(pred))
'
```

**"How many CPU E2E cases" also has two stances**; do not mix them: `test/e2e/cpu/cases/`'s directory count and
`add_mlir_e2e_cpu_case`'s line count are unequal (`load_add_store` is one directory with three shapes).

```bash
ls autofuse/mlir/test/e2e/cpu/cases | wc -l                                  # directory count
grep -rh add_mlir_e2e_cpu_case autofuse/mlir/test/e2e/cpu/cases/*/CMakeLists.txt | wc -l  # registered case count
```

```bash
# The matrix (legacy side)
python3 autofuse/mlir/tools/af-mlir-tools/scan_ascir_op_lowering_matrix.py
# The pyasc inventory (fork side), re-run after syncs; docs/guides' snapshot is from E0
python3 autofuse/mlir/tools/af-mlir-tools/scan_pyasc_coverage.py --format csv \
  --output autofuse/mlir/docs/guides/pyasc_ascendc_op_inventory.csv
```

~~**`docs/guides/pyasc_ascendc_op_inventory.csv`'s snapshot is stuck at E0, not re-run after `fe96b79d`**
(the sync added 75 ops, deleted 2). Regenerate before any wave needs it.~~ **This item is stale**: a pre-commit
`pyasc-op-inventory` gate (`always_run`, `--check`) was later added, blocking td changes with forgotten re-runs,
so the snapshot is now always current. **The gate only checks, never writes** — after it reports a diff, run it yourself
(without `--check`) before committing.
