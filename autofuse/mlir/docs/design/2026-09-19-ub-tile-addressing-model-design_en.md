# UB Tile Addressing Model: Current Defects and Generalization Direction

> **API migration note (2026-10-22)**: the `AF_MLIR_PINNED_*` / `AF_MLIR_ENABLE_PLAN_PINNING` mentioned in the body are historical APIs, now removed; the current ATT `AUTOFUSE_DFX_FLAGS` uses `--force_schedule_result` / `--force_tiling_case`. Candidate numbers must be checked against the schedule dump for the current shape.

**Branch**: `feat/mlir-reduce-common-fusion` (baseline `upstream/af-mlir` = `0af07117`)

**Status**: **Implemented** (re-verified on 2026-10-03). §1-§8 are the investigation conclusions, and §9 is the implementation plan landed down to files and functions.
All four actions of §9 have landed: the unified offset primitive of Step 1 and elementwise's two-dimensional span of Step 2 were
completed by [2026-09-22-elementwise-multidim-calcount-design.md](2026-09-22-elementwise-multidim-calcount-design_en.md);
reduce's non-queue precondition of Step 3 has been removed (the gate of `Reduce.cpp` today is "both ends in UB",
no longer asking about the container), and §4's **post-Reduce fusion** was thereby unblocked — the corpus is `load_sum_relu_store` (unary, no graph splitting),
`load_sum_mul_store` (with `Scalar`, graph splitting), `load_sum0_mul_store` (first axis + graph splitting), and
`load_sum_add_store` (binary, graph splitting). The `load_add_sum_store` /
`load_sum_add_store` rows in the §7.2 probe table were also registered and turned green on 2026-10-03.
Neither of the two parts has code landed yet.

**Readers**: those taking over the forward unblocking of the reduce common template, or who will later integrate transfer-type operators such as transpose / concat / gather.

---

# 1 Conclusions First

Three things, with one and the same root cause:

1. **The mainline has a correctness defect**, unrelated to reduce, with a reproduction case: when a VecCalc intermediate value falls into a TBuf, the tile is one-dimensional,
   and the tile loop runs more than one round, the generated kernel reads and writes out of bounds and outputs wrong values. See §3.
2. **Two fusion scenarios are blocked**: pre-Reduce fusion (elementwise receives a two-dimensional tile) and post-Reduce fusion (reduce's
   destination is no longer a queue). What blocks both is not "the address cannot be computed", but that addressing was implemented in forks by container and operator, and the forked
   cells were never filled. See §4.
3. **The API shape is not extensible**: `ScheduledTileIndices` is a six-tuple designed after the parameter list of `DataCopyPadExtend`.
   elementwise forces itself into it, reduce bypasses it, and the transpose / concat / gather three operator kinds **cannot fit into it at all**. See §5.

It is recommended to stop adding fields to the six-tuple and instead split it into three orthogonal primitives. See §6 for the direction and §9 for the implementation plan.

Supplementary conclusions (§3.5 / §8.1, verified): what `iv × tileSize` gets wrong is not the coefficient but the **independent variable**. The TileOuter axis is kept out of legacy's UB offset by three mutually
independent structural barriers, so it is not a degenerate version of the correct formula but another quantity. Meanwhile,
that the unified formula is constantly 0 for **scheduler-generated loops** is provable (barrier three), and the genuinely non-zero instances come from **loops emitted by operators themselves**
(gather), which decides that the offset must be a **function** rather than a pre-computed field.

---

# 2 Current State: the Three Layers of Addressing

Locating "the piece of data to process this round" of a tensor on UB is actually decided by three layers:

| Layer | What it is | Who decides | Where implemented today |
|---|---|---|---|
| ① Container base address | Which piece of memory is fetched this time | The container (`TQue` / `TBuf`) | `que_bind.alloc_tensor` / `deque_tensor` / `tbuf.get_tensor` |
| ② In-resource member offset | The starting points when multiple tensors sit side by side in one resource | The resource layout | The `slab.offset` cursor of `CanonicalMaterialization.cpp` |
| ③ This round's tile offset | Which piece this round's loop processes | **Forked by container today** | The `localOffset` of `TransferPlan.cpp` |

①② treat both containers alike. **Only layer ③ forks by container, and it is exactly the layer with the problem.**

## 2.1 Layer ③ Has Three Sets of Rules Today

`materializeScheduledTileIndices` (`dialect/AFIR/Analysis/TransferPlan.cpp`):

```cpp
Value localOffset;
if (plan.tiles.size() == 1) {
  localOffset = iv * runtimes.front().size;   // one-dimensional
} else {
  localOffset = 0;                            // two-dimensional; the comment says "no verified landing rule, do not guess"
}
```

The two users (`Implementations/DataMovement.cpp`, `Implementations/BinaryElementwise.cpp`) each override it once more:

```cpp
Value localOffset = *localIsQueue ? zero : indices->localOffset;
```

Taken together:

| Container | Tile dimensionality | localOffset | Ever executed |
|---|---|---|---|
| Queue | Any | `0` | ✅ All registered E2E go through this one |
| Non-queue | One-dimensional | `iv × tileSize` | ❌ Never executed until the probe constructed for this document |
| Non-queue | Two-dimensional | `0` | ❌ Never executed |

## 2.2 Why Neither Container Needs the Layer ③ Offset

The reasons **differ**, but the conclusion is the same:

- **TQue**: what `AllocTensor` / `DeQue` return is exactly the slot to use this time; rotation is managed inside the queue by `buf_num`.
  Note that the rotation granularity is "per tensor fetch", **not "per loop round"** — in `load_sum_store`, VecOut's `alloc_tensor`
  sits in the outer loop, and the whole inner loop shares the same slot, because that slot is reduce's accumulator and its address must stay constant.
- **TBuf**: `get_tensor` returns the start of the whole block, which never changes; and `b<id>_size` is **only as large as one tile** — on the ATT side,
  `asc_graph_ub_expr_builder.cpp` sizes buffers with `AddContainer(name, ContainerSlotBytes(...))`,
  **not multiplied by `buf_num`** (only queues are multiplied). The whole block is exactly this round's one tile, overwritten in place and reused every round.

So `iv × tileSize` assumes a third layout — "all tiles laid side by side on UB by round" — and **the allocator has never allocated memory that way**;
neither queues nor buffers do.

## 2.3 Evidence: In the Dump It Is a Dead Value

The Store site of `build/sum_probe/.../06_convert-afir-to-ascendc.mlir`:

```mlir
%95 = arith.muli %89, %11 : index          // GM offset, used by %98
%96 = arith.muli %arg4, %11 : index        // ← iv × tileSize, the only occurrence in the file, with no user
%c0_17 = arith.constant 0 : index
%97 = ascendc.local_tensor.subindex %87[%c0_17]    // uses 0, not %96
```

In this dump, the offsets of the 8 UB-side address-taking points are **all the literal 0**; the only computed offset is on the GM side.

---

# 3 Defect: `iv × tileSize` Goes Out of Bounds (Reproduced)

## 3.1 Trigger Conditions

Three conditions satisfied simultaneously:

1. The graph has a VecCalc intermediate value falling into a **TBuf** — this needs ≥2 consecutive vector operators, and that intermediate value cannot get a queue slot
   (`MemReuseManager::FindCandidateQueBlockWithSizeCheck` requires for VecIn/VecOut members that
   `info->merged_life_end < tensor_group.merged_life_start`, **strictly less than**; the first intermediate value right after a Load has a life start equal to the Load's end, cannot get one, and can only fall into `kCalc`);
2. The tile is **one-dimensional** (pure elementwise scheduling);
3. The data volume is large enough that **the tile loop runs more than one round**.

## 3.2 Reproduction

The case is already on the branch: `test/e2e/cpu/cases/load_add_add_store/` (`Load → Add → Add → Store`, `[8192, 128]`),
registered into `test/e2e/cpu/CMakeLists.txt`. The build is green (the generator succeeds), and the runtime numbers fail:

```
第一个错误下标：index=9713      （0 ~ 9712 全对）
错误总数：      599094 / 1048576
错误的值：      output = 0，期望 -4
```

The generated kernel:

```cpp
v15.InitBuffer(v16, v8);                                   // the TBuf has only v8 = one tile
AscendC::LocalTensor<uint8_t> v39 = v16.Get<uint8_t>();    // taken once outside the loop
AscendC::LocalTensor<float>   v41 = v40.ReinterpretCast<float>();

for (uint32_t v57 = 0; v57 < v56; v57++) {
  uint32_t v74 = v57 * v12;                    // iv × tileSize
  AscendC::LocalTensor<float> v76 = v41[v74];
  AscendC::Add(v76, v75, v75, v67);            // add0 writes v41[iv×tile], out of bounds for iv≥1
  AscendC::Add(v80, v76, v76, v67);            // add1 reads back from the same out-of-bounds address
}
```

In round 0, `v74 = 0`, which happens to be correct; from round 1 on, it writes outside the TBuf, and reading back yields never-written memory.

## 3.3 Why It Never Surfaced

- Existing cases contain **no VecCalc tensors at all**: `load_add_store` has 0 TBufs, and `load_sum_store`'s 2 TBufs are
  reduce scratches, going through `Implementations/Reduce.cpp`'s own path.
- Small shapes of the same graph (`[1024, 128]`) pass — each core has only one tile, the loop runs only one round, `iv` is constantly 0,
  **landing exactly on the only correct point**.
- Three or more vector operators first hit the bridge's `InvalidBinding: buffer domain cannot use AllocType::Queue`
  (the scheduler put VecCalc into a queue slot; another problem, already handed to others), never reaching here.

## 3.4 Relation to Legacy

Legacy has no such quantity. Its `Tiler::TensorVectorizedOffset` computes a position **inside the tile**
(`Σ axis variables × vectorized strides`), which always falls within the allocated block; MLIR's computes a **multiple of the whole tile**,
which necessarily goes out of bounds for `iv ≥ 1`. **This is not "different implementations"; the quantity itself is wrongly modeled.**

More precisely: what is wrong is not the coefficient but the **independent variable**. `iv` is the induction variable of the TileOuter axis, while legacy's addressing model
keeps TileOuter out of the UB offset with three mutually independent structural barriers (see §3.5). This MLIR version effectively bypasses the whole
model and starts another quantity.

## 3.5 The Three Barriers: TileOuter Structurally Cannot Enter the UB Offset

The hit criterion of `Tiler::Offset` (`codegen_kernel.cpp:639-677`) is `IsFrom(ca, iter)` — asking whether the current loop axis
`ca` **derives from** the vectorized axis `iter`. So to prove that TileOuter's contribution is constantly 0, saying only "it is not in `vectorized_axis`"
is not enough; both the ancestor chain and the loop axis roads must be blocked. The three barriers each block one:

**Barrier one: TileOuter does not enter the set.** `FindInnerAxes` (`optimize/autoschedule/schedule.cpp:202-216`) is the
only construction entry of `vectorized_axis`:

```cpp
for (const auto &axis : axis_group) {
  if (axis == ub_tiling_id) {
    find_tile_in = true;
    vectorize_axis.push_back(ub_tiling.second->id);   // pushes only .second
    continue;                                        // the original axis itself is skipped
  }
  if (find_tile_in) { vectorize_axis.push_back(axis); }
}
```

The meanings of `.first`/`.second` are fixed at `graph_metadef/.../ascendc_ir.cc:419-426`:
`inner_type = kAxisTypeTileInner`, `outer_type = kAxisTypeTileOuter`, `return {outer, inner}`.
Only inner is pushed into the set.

**Barrier two: the split original axis also does not enter the set.** The `continue` above skips `ub_tiling_id` itself. TileOuter's
ancestor chain is `{itself, ub_tiling_id}` (`CreateAxis(name, outer_type, outer_size, {axis_id}, inner_id)`),
and neither ancestor is in the set ⇒ `IsFrom` is always false. This one is closed, not a sampling observation.

**Barrier three: loop axis selection actively excludes all vectorized axes.** `SelectLoopAxis`
(`optimize/autoschedule/autoschedule.cpp:35-41, 217-230`):

```cpp
void FindNotLoopAxis(...) {
  for (auto output : node->outputs()) {
    not_loop_axis_set.insert(output->attr.vectorized_axis.begin(), output->attr.vectorized_axis.end());
  }
  ...
}
// ... afterwards the axes hit by not_loop_axis_set are set to kIdNone, and loop_axis takes the innermost of the rest
```

That is, **`sched.loop_axis ∉ vectorized_axis` is a property constructed per node**. Mapped to MLIR it is
`plan.loopAxis ∉ {plan.tiles[i].axis}` — `plan.tiles` is built exactly from `getVectorizedAxis()`
(`TransferPlan.cpp:149-183`). So the intersection of the scheduler-emitted loop axes and the vectorized axes is empty, and the unified formula evaluating to 0 on them is
**not by chance but the direct corollary of the third barrier**.

The remaining `vectorized_axis` assignment points were checked one by one; none constitutes a counterexample:

| Location | Nature |
|---|---|
| `schedule.cpp:714-720` appending `n_group` | `n_group` is by definition "a non-splittable axis, or one that can only serve as a vectorized axis" (`inc/autoschedule/axis_group.h:23`), never split by tiles |
| `indirect_load_schedule_case_generator.cpp:875-891` | `CreateFixedTileSplit` produces outer/inner together; only inner enters the set, and outer is stored separately in `axes.tile_outer_axis` |
| `schedule.cpp:566-587` `SetInputInnerVectorizedView` | Accepts only `input_inner_axis` or its `from` members |
| `v35/.../vector_func_partitioner.cpp:276` | Deletes zero-stride items, taking a subset |
| `v35/.../vector_func_partitioner.cpp:353` | Merges several vectorized axes into `kAxisTypeMerged`; the sources are all vectorized axes |
| `nddma_template.cpp`, several places | Copied wholesale from other tensors, inherited |

One boundary: `GetDefaultVectorizedAxis(axis, -1)` returns the whole `tensor_axis`
(`graph_metadef/.../axis_utils.cc:229-236`), while the `TileSplit()` main loop `continue`s for buffer nodes,
`skip_main_tiling` nodes, and indirect-load nodes with `preserves_vectorized_axis`; these nodes keep the
default. But when the default was written in, no tile split yet existed in the graph, so it is not a counterexample.

---

# 4 The Two Blocked Fusion Scenarios

| Scenario | Probe case | Behavior today | Where it is stuck |
|---|---|---|---|
| Pre-Reduce fusion | `load_add_sum_store` | `failed to legalize operation 'afir.add'` | Under reduce scheduling every tensor has two vectorized axes, and `BinaryElementwise.cpp` requires `tiles.size() == 1` |
| Post-Reduce fusion | `load_sum_add_store` | `failed to legalize operation 'afir.sum'` | Sum's destination becomes an ordinary buffer, and `Reduce.cpp` requires a queue-backed destination |

Both probes are on the branch, **unregistered** (after registration, a generator failure would turn the whole build red, because the generator is a build-time custom command).

Two points worth noting:

- In post-fusion, **the Add side actually works**: the reduction axis has stride 0 on both sides of the destination,
  so `buildScheduledPlan` skips it, leaving one tile axis. What is stuck is Sum.
- **Legacy supports post-fusion**: `ReducePartitionPostFusion` splits the graph only when the node count after reduce exceeds
  `NODE_COUNT_AFTER_REDUCE = 4`, or the successor chain has external inputs; `Load→Sum→Add→Store` has only 2 nodes and
  stays in the same graph. And legacy's reduce destination addressing (`reduce_api_call.cpp`) **does not look at the container**, with no
  "must be a queue" precondition at all. So this is a **capability regression** of MLIR relative to legacy, not a new scenario missing on both sides.

---

# 5 The API Shape: the Six-Tuple Cannot Fit Future Operators

`ScheduledTileIndices` (`TransferPlan.h`) returns exactly six quantities:

```cpp
struct ScheduledTileIndices {
  Value globalOffset, localOffset;
  Value blockCount, blockLen;
  Value globalStride, localStride;
};
```

The header comment itself states its origin: "the four parameters of `DataCopyPadExtend` plus the offsets at both ends". **It was designed after the parameter list of one concrete API.** Therefore:

- **elementwise forces itself in**: only `blockLen` (the length of the innermost axis) is usable; two-dimensional cannot be expressed, so it is rejected directly.
- **reduce bypasses it**: it computes `srcShape = {first_actual, last}` itself, and additionally requires the destination to be a queue.

Checking what the three transfer operator kinds in legacy actually need, **the six-tuple cannot hold a single one**:

| Operator | Which axis table the offset uses | What else is needed | Can the six-tuple express it |
|---|---|---|---|
| `transpose_api_call.cpp` | `TensorVectorizedOffset` (same as elementwise) | tmp_buf + the `apiTilingData` taken from TilingData + `AutoFuseTransposeType` | ❌ Missing API-level tiling parameters |
| `concat_api_call.cpp` | Does not use a single offset | One `ConcatParams{ .shape[N], .stride[N], .tensor }` set per input and output, N = the vectorized axis count | ❌ Missing N-dimensional shape/stride, and it is multi-input |
| `gather_api_call.cpp` | `Offset(current_axis, x1.axis, x1.axis_strides)` — a **tensor-level** axis table, not the vectorized one; plus a set of axes and strides synthesized by `CalGatherOuterAxisOffset` itself | Emits its own `for` loop; `param_offset` is computed from the **runtime values** of indices | ❌ Missing tensor-level offsets, custom axis tables, and runtime offsets |

## 5.1 Legacy's Approach: One Primitive, Each Operator Picks Its Own Axis Table

Legacy has only one addressing primitive:

```cpp
Tiler::Offset(current_axis, axis, strides)   // = Σ over hit axes: axis variable × stride
```

The operator decides which axis table and which stride table to pass:

- elementwise / transpose → `(vectorized_axis, vectorized_strides)`, that is, `TensorVectorizedOffset`
- gather → the tensor-level `(axis, axis_strides)`, plus its own synthesized `(gather_outer_axis, derived strides)`
- concat → does not call it, handing `(shape[], stride[])` wholesale to the API

Length likewise is the operator's own business: elementwise takes the linear span
(`TensorActualSize` = `Σ(size−1)×stride + 1`), transfers take the DMA four parameters, reduce takes `srcShape`,
concat takes one shape/stride set per input, and gather emits its own loop.

**The container (TQue/TBuf) affects only the base address in this model — neither the offset nor the length.**

---

# 6 Recommended Direction: Three Orthogonal Primitives

Split the three things mixed in the single function `materializeScheduledTileIndices` today:

| Primitive | What it answers | Who decides | Independent of |
|---|---|---|---|
| **Base address** | Which piece of memory is fetched this time | The container | The operator, tile dimensionality, loop rounds |
| **Offset** | Where in this memory to start | The operator picks the axis table + stride table, going through the unified `Offset` primitive | **The container** |
| **Shape / length** | How large this round processes and in what layout | The operator's own plan (precedent exists: `ReducePlan`) | The container |

Concrete actions:

1. **Remove layer ③'s container fork** (delete the users' `? :` entirely), replacing it with legacy's unified formula.
   Under all current scheduling forms it evaluates to 0, so **not one byte of today's generated code changes**; what changes is that it goes from
   "happening not to reach the wrong branch" to "the wrong branch does not exist". The §3 defect disappears with it.
   Note this does not mean "keep the `localOffset` field and change the algorithm" — that **field itself** in `ScheduledTileIndices`
   must be deleted, replaced by a constructor callable by operators. See §8.1 Corollary 1 for the rationale and §9.1 for the concrete shape.
2. **elementwise's length switches to the linear span**, aligning with legacy. Two-dimensional tiles become usable, unblocking §4's pre-fusion.
   Note that the comment in `BinaryElementwise.cpp` ("a single count cannot cover the whole block") states it backwards: with the span formula it exactly
   **can cover** the block, at the cost of also computing the row-end padding, and computing extra padding is harmless to elementwise — which is exactly why legacy dared to flatten two dimensions with one API call.
3. **Remove the queue-backed destination precondition of `Reduce.cpp`**, unblocking §4's post-fusion.
4. **Align the capability query with rewriting**: the `queryLowering` of `BinaryElementwise` today does not check `tiles.size()`,
   so SelectImplementation judges "supported" and only rewriting fails, reported as `failed to legalize operation` rather than
   `UnsupportedShape`. Reduce checks its own plan; this side was not aligned.
5. **When integrating new operators, do not extend the six-tuple**; instead add their own plans (`TransposePlan` / `ConcatPlan` / `GatherPlan`),
   reusing the base address and offset primitives. `ReducePlan` already has this shape and can serve as a template.

---

# 7 Branch State and Recommended Order

## 7.1 Commits Already on the Branch

```
feat/mlir-reduce-common-fusion   基线 upstream/af-mlir (0af07117)
  43f7582e  feat: AF_MLIR_PINNED_PLAN_ID 钉选 plan 候选
  2d295899  feat: 搬运支持二维 tile
  4cf42fdb  feat: afir.sum 的 buffer 形态与跨作用域累加
  47c11116  feat: afir.sum 下降为 ReduceInit + 高阶 ReduceSum + 累加
  af0d0ee5  docs: reduce 跨作用域累加设计按实施结果回写（已在工作区删除，见 7.3）
  42ce7963  fix: 按评审收紧 reduce 的契约与适用范围
  716720a2  test: 补四个融合缺口的复现用例，暂不注册
```

The four not carried over (on `origin/af-mlir`): `73260d52` (symbolic lowering blocker), `496a2a14` (deleting a useless bridge API),
`07828528` (docs), `c2bed123` (two-dimensional Store stride direction + review debt). When something is missing, it is most likely the first and the last.

## 7.2 Probe Cases

| Case | Graph | Registered | Behavior today |
|---|---|---|---|
| `load_add_add_store` | `Load→Add→Add→Store`, `[8192, 128]` | ✅ Registered | **Wrong numbers**, the §3 defect |
| `load_add_sum_store` | `Load→Add→Sum→Store` | ❌ | `failed to legalize 'afir.add'` |
| `load_sum_add_store` | `Load→Sum→Add→Store` | ❌ | `failed to legalize 'afir.sum'` |
| `load_add_add_sum_store` | `Load→Add→Add→Sum→Store` | ❌ | bridge `InvalidBinding` (being handled by others) |
| `load_add_chain_store` | Four Adds | ❌ | Same as above, minimal form |

## 7.3 Recommended Order

1. First fix the §3 defect (action 1). It is independent of reduce, `load_add_add_store` is a ready acceptance case,
   and after the fix the generated results of the existing cases should be **byte-for-byte unchanged** — a very strong regression criterion.
2. Then do actions 2 + 3 and register the two probes, turning them green. The acceptance criteria should align directly with legacy behavior rather than set custom boundaries.
3. Action 4 can be done along the way.
4. Action 5 is a constraint for integrating new operators and needs no implementation this phase.

The implementation plan landed to file and function level is in §9.

---

# 8 Unverified / Risks

Explicitly listing the parts **not** verified this time; do not treat them as conclusions when taking over:

- **~~No instance was found of the unified formula being non-zero under any form.~~** Fully investigated; the conclusion moved into §8.1 and is no longer an unverified item.
- The **landing point of the two-dimensional non-queue form** was only derived, with no working numbers. Needs real measurement after pre-fusion is fixed.
- **The RA form and multiple reduction axes** are out of this document's scope. RA is explicitly rejected on both sides (change points: `ReduceInit`'s emission condition and
  how the accumulation count is taken); multiple axes `failure()` already in `buildReducePlan` (requiring exactly two vectorized axes and exactly one reduced).
  ARAR additionally needs intra-UB axis reordering and needs its own scheme.
- **Plan selection**: without `AF_MLIR_PINNED_PLAN_ID`, reduce graphs fail directly
  (`ATT did not provide a complete, constant-cost plan for subgraph 0`); RCommon can currently be entered only through a development switch.
  To be discussed separately together with the RCore / AllLoad templates.
- **`ctest --test-dir <build> -N` cannot list these e2e cases**; this time they were verified by running the test binaries directly.
  The cause was not investigated and may affect the "register a case and watch it go red" workflow.
- The conclusions of the transpose / concat / gather three sections come from **reading legacy code**, with no actual integration verification.

## 8.1 Settled: When the Unified Formula Is Non-Zero

Two questions, with different answers; **this distinction decides how the API is designed**.

**Question 1: can the function `Tiler::Offset` return non-zero? Yes.** The UT gives the shape directly
(`tests/ut/codegen/test_codegen_kernel.cpp:311-350`, test name `WhenLocalTensor_VectorizedOnCurrentAxis`):

```cpp
vectorized_axis = {z1, z2};          // the tile spans z1, z2; z0 is kAxisTypeTileOuter
TensorVectorizedOffset({z0})          == "0"
TensorVectorizedOffset({z0, z1})      == "z1 * s2"              // ← non-zero
TensorVectorizedOffset({z0, z1, z2})  == "z1 * s2 + z2"
```

Note that `z0` contributes constantly 0 in all three lines — exactly the direct manifestation of §3.5's three barriers. The non-zero comes from `z1`, the case of a
**vectorized axis that is also the current loop axis**.

**Question 2: can the scheduler produce this form? Not found so far, and barrier three shows it cannot.**
`SelectLoopAxis` excludes the node's own vectorized axes from the loop_axis candidates entirely, so "the scheduler-emitted loop axis happens to be a vectorized axis"
cannot happen by construction. **The conclusion: for scheduler-generated loops, the unified formula is constantly 0, and this is provable, not observed.**

**But a genuine non-zero instance does exist, going down another road: loops emitted by the operator itself.**
`gather_api_call.cpp:48-56`:

```cpp
ss << "for (" << axis0.AsArg() << " = 0; " << axis0 << " < " << axis0.actual_size << "; " << axis0 << "++) {";
...
ss << "DataCopyPadExtend(" << y << "[" << axis0 << " * " << tpipe.tiler.Size(y.vectorized_strides[0]) << "], "
   << x1 << "[param_offset], 1, " << axis1.actual_size << ", 0, 0);";
```

`y` is the UB destination, whose offset `axis0 × vectorized_strides[0]` is non-zero; and the loop variable `axis0` is **made by gather itself**,
absent from the plan entirely. Note it **does not call `Offset`**; it is a handwritten expression of the same form.

**Two corollaries for the design:**

1. `localOffset` as a **pre-computed `Value` field** is the wrong shape. The premise of pre-computation is that "the offset depends only on loops already in the
   plan"; gather falsifies that premise — its independent variable is born after the plan is built. Legacy's
   `Offset(current_axis, axis, strides)` is a **function**, not a field; this is not a style difference.
2. The original §8 suggestion "implement by formula rather than hardcoding 0" **still holds, but the rationale must change**. It is not "non-zero forms may pop up in the future"
   (barrier three blocks that), but: once written as a formula, this invariant becomes **checkable** — it is 0 because the intersection is empty, rather than asserted by a comment;
   and if two-dimensional tile pre-fusion chooses the implementation route of "emitting one loop over the outer vectorized axis", what it needs is exactly the same primitive (see §9.2).

---

# 9 Implementation Plan

This section lands the five actions of §6 down to files and functions. The four steps are mutually independent and can be committed separately, each carrying its own acceptance criteria.

## 9.1 Step 1: Replace the UB Offset with a Primitive (Action 1, fixing the §3 defect)

### 9.1.1 API Changes

`dialect/AFIR/Analysis/TransferPlan.h`:

```diff
 // `DataCopyPadExtend` 的四个参数加两端的偏移。一维搬运时 `blockCount` 为 1、两个
 // stride 为 0，与二维走同一条发射路径。
 struct ScheduledTileIndices {
   Value globalOffset;
-  Value localOffset;
   Value blockCount;
   Value blockLen;
   Value srcStride;
   Value dstStride;
 };
 +
 +// Locates, within the UB block, the small segment to process this round.
 +//
 +// = Σ (axis variable × that axis's UB stride), accumulating only the vectorized axes that are **also the current loop axes**. It is the same
 +// expression as legacy `Tiler::Offset(current_axis, vectorized_axis, vectorized_strides)`.
 +//
 +// Three differences from the old `localOffset` field, each with its source:
 +//  - **Container-independent**. TQue's rotation is consumed by AllocTensor/DeQue, and a TBuf is only one tile large;
 +//    neither base address carries round information, so this layer must not fork by container (§2.2). Callers should no longer write
 +//    `isQueue ? zero : offset`.
 +//  - **The independent variable is the vectorized axis, not the TileOuter axis**. TileOuter is kept out of the UB offset
 +//    by three structural barriers (§3.5), and `iv × tileSize` references exactly that, so it is another quantity rather than a special case of this expression.
 +//  - **A function, not a field**. Operators such as gather emit their own loops, whose independent variables are born after the plan is built
 +//    (§8.1); pre-computing into a field cannot hold them, so `extraLoopAxes` lets operators supply their own loop variables.
 +//
 +// Under all current scheduling forms it returns the constant 0 — because `plan.loopAxis ∉ {plan.tiles[i].axis}` (barrier three).
 +// This is not hardcoding; it is the result of an empty intersection, and the expression follows by itself once the form changes.
 +Value materializeLocalTileOffset(Operation *op, OpBuilder &builder, const TransferPlan &plan,
 +                                 ArrayRef<std::pair<int64_t, Value>> extraLoopAxes = {});
```

The declaration of `isQueueBuffer` is deleted together with that comment — its **only** use today is driving layer ③'s container fork
(all three users are under `Implementations/`; see 9.1.3). Keeping it would give the already-refuted model "the container affects the offset"
a continued carrier.

### 9.1.2 Implementation

`dialect/AFIR/Analysis/TransferPlan.cpp`, replacing the `if (plan.tiles.size() == 1)` segment at the tail of `materializeScheduledTileIndices`:

```cpp
Value materializeLocalTileOffset(Operation *op, OpBuilder &builder, const TransferPlan &plan,
                                 ArrayRef<std::pair<int64_t, Value>> extraLoopAxes) {
  const Location location = op->getLoc();
  auto func = op->getParentOfType<func::FuncOp>();
  if (!func) {
    return builder.create<arith::ConstantIndexOp>(location, 0);
  }
  // The current loop axes = the axes of all **outer** scf.for loops, not just the plan.loopAxis layer. Legacy's
  // `current_axis` is likewise the whole stack (`Loop::GenerateLoop` pushes layer by layer); collecting fewer would miss terms when the loop
  // descends into tiles.
  llvm::SmallDenseMap<int64_t, Value, 4> axisToInductionVar;
  for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
    auto loop = dyn_cast<scf::ForOp>(parent);
    if (!loop) {
      continue;
    }
    auto binding = loop->getAttrOfType<afir::AxisBindingAttr>(afir::kAxisBindingAttrName);
    if (binding && binding.getRole() == afir::AxisValueRole::Loop) {
      axisToInductionVar.try_emplace(binding.getAxis(), loop.getInductionVar());
    }
  }
  // Inserted after operator-emitted loops, allowing overriding same-named axes.
  for (auto [axisId, inductionVar] : extraLoopAxes) {
    axisToInductionVar[axisId] = inductionVar;
  }

  const SymbolBindingMap symbols = collectTilingParamBindings(func);
  Value offset;
  for (const TransferTileAxis &tile : plan.tiles) {
    auto iter = axisToInductionVar.find(tile.axis);
    if (iter == axisToInductionVar.end() || isZeroStride(tile.ubStride)) {
      continue;
    }
    FailureOr<Value> stride = materializeStride(builder, location, tile.ubStride, symbols);
    if (failed(stride)) {
      continue;
    }
    Value term = isOneStride(tile.ubStride)
                     ? iter->second
                     : builder.create<arith::MulIOp>(location, iter->second, *stride).getResult();
    offset = offset ? builder.create<arith::AddIOp>(location, offset, term).getResult() : term;
  }
  return offset ? offset : builder.create<arith::ConstantIndexOp>(location, 0);
}
```

**One known difference from legacy, deliberately not aligned.** Legacy's hit criterion is `IsFrom(ca, iter)`, meaning "the loop axis
**derives from** the vectorized axis" also counts as a hit; here only exact equality is done. The difference shows only when "some vectorized axis is split further and the loop runs over its outer half", and barrier two (§3.5) shows current scheduling cannot produce such an axis. If it truly appears when integrating new operators, the symptom is an under-computed offset rather than an out-of-bounds access, and it can be caught by the assertion of §9.1.4 — so it is not implemented in advance, but this fact must be written into a comment.

### 9.1.3 The Three Users

| File | Today | Changed to |
|---|---|---|
| `Implementations/DataMovement.cpp:193-211` | `isQueueBuffer` + two occurrences of `*localIsQueue ? zero : indices->localOffset` | One `materializeLocalTileOffset(op, rewriter, plan)`, shared by both branches |
| `Implementations/BinaryElementwise.cpp:204-218` | Three `isQueueBuffer` + three `? :` | Same as above; the three operands share the same offset value |
| `Implementations/Reduce.cpp:252-259` | Two `isQueueBuffer` + the queue-backed precondition | See Step 3 |

The change surface is just that: `isQueueBuffer` has 6 call sites repo-wide, all in the three files above; `ScheduledTileIndices`
and `localOffset` have **zero references** under `test/`. So this step touches no existing UT, and acceptance falls entirely on the artifact comparison of §9.1.4.

The `isQueueBuffer` calls at the three places, together with the consequent `notifyMatchFailure` ("has no 'afir.buffer_desc' at its
definition"), are deleted as well. Note this **removes** one diagnostic: a missing `buffer_desc` used to error here, and after the change it does not.
That is correct — the reason that check existed was "a missed judgment would silently take the wrong branch"; with the branch gone, the reason is gone too; a missing descriptor
is still blocked at `hasCanonicalDescriptors` in `buildTransferPlan`.

### 9.1.4 Acceptance

1. **Byte-for-byte unchanged**: the `06_convert-afir-to-ascendc.mlir` and final kernels of the two registered cases `load_add_store` and `load_sum_store` have an empty `diff` against before the change. This is the strongest criterion —
   the offset already evaluated to 0 in these forms; only its origin changed from `? :` to an empty intersection.
2. **`load_add_add_store` turns green**: `[8192, 128]` all numbers correct (before the fix, 599094/1048576 wrong).
3. The user-less `iv × tileSize` no longer appears in the generated kernel (that `%96` in §2.3).
4. It is recommended to add a lit assertion along the way: the UB address-taking expressions generated for the small shape `[1024, 128]` (one round only) and `[8192, 128]` (multiple rounds) are
   **identical**. This guards against the regression of "the offset being brought back per round again", failing earlier than the numeric criterion.

## 9.2 Step 2: Replace elementwise's Length with the Linear Span (Action 2, unblocking pre-fusion)

### 9.2.1 Formula

legacy `Tiler::TensorActualSize` (`codegen_kernel.cpp:869-904`):

```
span = Σ_{ubStride_i ≠ 0} (actualSize_i − 1) × ubStride_i + 1
```

`actualSize` uses this round's actual length (TileInner axes take `actual_size`), so the tail tile narrows automatically.

### 9.2.2 Changes

`Implementations/BinaryElementwise.cpp`:

1. Delete `if (plan->tiles.size() != 1) return notifyMatchFailure(...)` (lines 197-199).
2. `count` switches from `indices->blockLen` to the linear span. The span needs each axis's `actualSize` and `ubStride`,
   while `ScheduledTileIndices` today exposes only the innermost axis's `blockLen`, so either add a `Value linearSpan` to `ScheduledTileIndices`
   or expose `SmallVector<TileRuntime>`. **The former is recommended** — the latter would promote `TileRuntime` from an implementation detail into the API, and the lesson of §5 is precisely not to expose internal structures as a public shape.

That comment at lines 195-196 must be changed; it states it backwards:

> ~~The compute operator on a two-dimensional tile must be expanded row by row (when the outer stride differs from the inner length, a single `count` cannot cover the whole block)~~

With the span formula the whole block is exactly **covered**, at the cost of also computing the row-end padding. Computing extra padding is harmless to elementwise
(the computed values are never read), which is exactly why legacy dared to flatten two dimensions with one API call.

### 9.2.3 Acceptance

`test/e2e/cpu/cases/load_add_sum_store/` is registered into `test/e2e/cpu/CMakeLists.txt` and turns green.
This step also settles the §8 item "the landing point of the two-dimensional non-queue form was only derived, with no working numbers".

**Risk point**: if computing at padding positions produces `inf`/`nan`, it may pollute downstream under some dtypes. This phase's elementwise
has only Add, which is harmless; re-check before integrating Div/Log and the like. It is recommended to write this into a code comment rather than leave it only in the document.

## 9.3 Step 3: Remove reduce's queue-backed Precondition (Action 3, unblocking post-fusion)

The whole segment `Implementations/Reduce.cpp:249-259` is deleted. The reason given in that comment was —

> a non-queue input needs a per-round offset, and defaulting to 0 would read the wrong tile rather than reporting an error

— which no longer holds after Step 1: **"adding an offset per round" does not exist**. `source` and `destination` change to go uniformly through
`materializeLocalTileOffset` (evaluating to 0 today), and `apiScratch` keeps taking no offset (it is the whole workspace,
not split by rounds; that reason is container-independent and still holds).

### 9.3.1 Acceptance

`test/e2e/cpu/cases/load_sum_add_store/` is registered and turns green.

Note that §4 already confirmed the Add side of this direction works anyway (the reduction axis has stride 0 on both sides of the destination,
`buildScheduledPlan` skips it, leaving one tile axis), so this step needs to touch only the Sum side.

## 9.4 Step 4: Align the Capability Query with Rewriting (Action 4)

`BinaryElementwiseL2CapabilityProvider::queryLowering` (`BinaryElementwise.cpp:85-125`) already calls
`buildTransferPlan` but never checks `plan->tiles.size()`, while the rewriting side requires `== 1`. So
SelectImplementation judges "supported" and only rewriting fails, reported as `failed to legalize operation 'afir.add'`
rather than `UnsupportedShape` — that is exactly how the pre-fusion row in §4's table came about.

After Step 2, two dimensions are usable, and `buildTransferPlan` itself rejects three and above (`failure()` when
`tiles.size() > 2`), so this step does **not** need a new size check; it only needs to confirm that `queryLowering` maps
`buildTransferPlan`'s failure to `UnsupportedShape` rather than the current `MissingInformation`
(lines 94-96). The difference between the two: the former is "this implementation cannot do it", the latter is "information incomplete, another implementation might work",
which affects SelectImplementation's diagnostic quality differently.

Reduce already checks its own plan (`buildReducePlan` failure → unsupported), which can serve as a reference.

## 9.5 Commits and Order

```
1) fix(mlir): change the UB tile offset to a container-independent unified primitive    ← 9.1, standalone, byte-for-byte unchanged
2) feat(mlir): elementwise supports two-dimensional tiles with the linear span          ← 9.2, depends on 1
3) feat(mlir): reduce allows non-queue inputs and destinations                           ← 9.3, depends on 1, no dependency on 2
4) fix(mlir): align elementwise capability query and rewriting in diagnostics            ← 9.4, depends on 2
```

2 and 3 can proceed in parallel. After all four steps are done, the first three rows of the §7.2 table should all turn green; the last two rows (`load_add_add_sum_store`,
`load_add_chain_store`) are stuck on the bridge's `InvalidBinding`, unrelated to this scheme, still being handled by others.

## 9.6 What This Scheme Does Not Do

- **Does not add `TransposePlan` / `ConcatPlan` / `GatherPlan`** (action 5). That is a constraint for integrating new operators;
  there is no integration need this phase, and implementing early would solidify a guess with no users — exactly `ScheduledTileIndices`'s
  situation today.
- **Does not implement legacy `IsFrom`'s derived-axis hit**; see 9.1.2 for the reason.
- **Does not touch the RA form, multiple reduction axes, or plan selection**; see the remaining items of §8.
