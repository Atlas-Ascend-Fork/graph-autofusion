# AFIR ReduceSum RA Lowering Design

English | [简体中文](./2026-09-21-afir-reduce-sum-ra-lowering-design.md)

> Status: implemented; the RA, RCore two-stage, and device numerical chains are verified. The unfinished S4 items below are the 2026-09 historical record.
> 2026-10-22 check: the Workspace and tiling_key naming blockers are lifted; AR/RA RCore has completed its NPU regression.
> Even if the historical probe commands are re-run with ATT DFX, the candidate numbering for the current shapes must be re-confirmed.
>
> Date: 2026-09-21; rewritten on 2026-09-23 against the code's post-S4 state
>
> Document type: operator capability extension and RCore prerequisite design

> **What this rewrite changed**: the first draft was written before S4 of
> `2026-09-20-two-dim-transfer-addressing-design.md`, and two of its premises no longer hold; implementing it as first drafted would do unnecessary work:
>
> | First draft's claim | Today's fact |
> |---|---|
> | "Cross-tile accumulation treats the physical outer dimension `firstActual` as the result element count; under RA that value is R" | After S4, `firstActual` is materialized from `plan->first.axes` (the **semantic A axes**), so the accumulation count already takes A rather than R, and the first draft's Functional Requirement 3 **needs no implementation**. But "taking A" is not "the count is correct": with multiple A axes the destination's slots are strided, which is another defect, see 3.4 (fixed on 2026-10-02) |
> | "The current open boundary is exactly two valid extents" | S4's multi-axis merging has landed; A / R can each be multiple axes, and `materializeScheduledAxisExtents` materializes per axis list |
> | "Non-queue input/destination continue to be rejected" | The 2026-09-22 elementwise design already relaxed that gate to "must be in UB"; RA need not touch it again |
>
> Conclusions kept: `ReduceInit` can only be emitted for AR, the layout must be selected by pattern, and the gates on both sides must share one source.
> New conclusion: what is really misaligned is **the physical order of srcShape and which group the 32B alignment lands on**, see 3.2.

# Introduction

## Purpose

Make the existing AscendC lowering of `afir.sum` support RA reductions with physical layout
`[R, A]` while keeping the AR artifacts byte-for-byte unchanged, and use RCore phase 2's `[Rm, A] -> [1, A]` form to prove this capability can serve as a
prerequisite for opening RCore templates later.

The target readers are developers and reviewers of AFIR Analysis, AFIRToAscendC, Reduce scheduling, and E2E testing. The expected
output is a file-level plan that can be implemented, verified, and reviewed directly, not the deletion of two gate lines.

## Scope

### Included

- RA lowering of single-input single-output `afir.sum` for `f32`.
- RA with **exactly one axis in group R** (reason in 3.3 "why this phase restricts R to one axis"). Group A's axis count is unrestricted,
  the same as AR's convention today.
- RA's capability query, AscendC op emission, cross-tile accumulation, and test closed loop.
- AR's generated IR, kernel text, and numerical behavior stay unchanged.
- ~~First confirm with a probe whether the scheduler naturally produces RA~~ — **confirmed it does** (2026-09-23, see 6.3); the E2E corpus
  registers directly on `load_sum_store` with `reduce_axes = {0}`.

### Excluded

| Item | Reason / follow-up |
|---|---|
| Fully opening RCore template selection | RA is only RCore phase 2's hard prerequisite. RCore still has phase 1, workspace, cross-stage execution, and multi-template selection, to be closed separately |
| RA with multiple axes in group R | Requires first turning the existing implicit premise "non-outermost axes within a group carry no tail block" into a decidable gate, see 3.3; this phase returns `UnsupportedShape` |
| A / R multi-segment interleaved layouts | Already rejected by `buildReducePlan`; this design does not relax it |
| Mean / Prod / Max / Min / ArgMax | This phase extends only the registered `Sum` |
| `f16`, `int32` | The current mapping promises only `f32`; type extension is designed separately |
| Fixing "the accumulation count miscounts slots when an inner A axis carries a tail block" | Within this design, recorded only per red line 7, see 3.4. **Fixed on 2026-10-02 as an independently tracked blocker** (`resultSpan`); the conclusion is in 3.4 |
| Wiring up the workspace offset chain (the AFIR representation of `Workspace` nodes + the kernel side fetching offsets by `workspace<ID>`) | Unrelated to RA lowering; a must-do before RCore opens. Recorded only per red line 7, see 3.8 and [2026-09-23-mlir-workspace-offset-chain-design_en.md](2026-09-23-mlir-workspace-offset-chain-design_en.md) |
| New public configuration or script parameters | Not needed |

Components involved: Autofuse MLIR's `conversion/AFIRToAscendC`, `dialect/AFIR/Analysis` (comments only),
and tests. SuperKernel, Python/C++ bindings, build and packaging are unaffected.

# Overall Description

## Software Overview

### Project Introduction

Of RA's three layers, **two are already done**:

| Layer | Status | Evidence |
|---|---|---|
| `ReducePlan` analysis | **Done** | `ReducePlan.cpp:162` judges AR/RA by whether the destination's first vectorized stride is 0; `ReducePlanTest.ReducedLeadingAxisIsRa` asserts that under RA `first`=A axes and `last`=R axes |
| AscendC emission | **Done** | `ReduceSum2DL2Op` carries a `layout` attribute, and the printer outputs `Pattern::Reduce::{AR,RA}` by `isARLayout()` (`VecReduceND.cpp:44`) |
| AFIR → AscendC lowering | **Gap** | `Reduce.cpp:110`'s capability query rejects, `Reduce.cpp:230`'s rewrite rejects again, and `Reduce.cpp:321` hard-codes layout `AR` |

So this design is a **lowering-layer change touching only the one file `Reduce.cpp`**, plus tests and documentation.

### Product Environment

- Entry: the MLIR codegen path of `bridge/CodegenOrchestration`.
- Target API: `AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, false>`.
- No new runtime / aclrt calls; kernel ABI, host ABI, and the TilingData schema unchanged.
- CPU E2E verifies numerics with 910B's tikicpulib; real-NPU cases are the final acceptance.

## Software Functions

1. A legal RA `afir.sum`'s capability query returns supported; illegal forms keep being rejected with the original reason.
2. RA emits no `ReduceInit` and its dedicated `PIPE_V` barrier.
3. RA emits `layout = RA`, with `srcShape` given in **physical order** as `{R_actual, the aligned A footprint}`.
4. The 32B alignment lands on the **physically innermost** axis — for AR it is R's innermost axis, for RA it is A's innermost axis.
5. The cross-tile accumulation count keeps taking `align(A_actual)`; this one is shared by AR / RA and has been correct since S4.
6. The capability query and the rewrite use the same predicate function; writing the condition twice on both sides is not allowed.

## Design Constraints

- Unfixed RA must not be allowed into the lowering by deleting gates; a gate may only be replaced by a more precise condition.
- The capability provider and the conversion pattern must accept the same set of forms (the same function).
- Whether `ReduceInit` is emitted is decided by the reduce pattern, not by chip model or framework name.
- **Physical order** (outer / inner) and **semantic A/R** must be separated in naming and structure. Today `Reduce.cpp`'s
  `firstActual` / `last` are semantic quantities, `ReducePlan::first/last` are also semantic quantities, while legacy's
  `first` / `last` are **physical quantities** — three same-named things with different meanings, the biggest code-reading trap in this design.
- AR's existing generated IR, kernel text, and numerical behavior must stay byte-for-byte unchanged.
- All build commands use at most `-j 8`.
- The failure direction must be explicit rejection; no falling back to AR or guessing by swapping dimensions.

## Assumptions and Dependencies

| Assumption | Basis | Risk |
|---|---|---|
| The high-order `ReduceSum` RA template is available | The printer already supports it, and legacy's same API has an RA branch | Low |
| RA's `srcShape` uses the same expression as AR, because legacy's `first`/`last` were already physical quantities | `reduce_api_call.cpp:77` writes `{first_actual, last}` for both patterns | Low |
| RA does not need `ReduceInit` | `reduce_api_call_base.cpp:547`'s `if (x.isAr)` | Low |
| RA's result element count is the physical **inner** dimension's actual | `reduce_api_call_base.cpp:562`: Mean's `reduce_dim_a` takes `last_actual` under RA | Low |
| The extra results from A-dimension padding slots are ultimately not Stored to GM | The store's valid view covers only A_actual | Medium, see 3.4 |
| The scheduler produces RA descriptors for "reduced first dimension" | **Proven by the 2026-09-23 S0 probe**, see 6.3 | Eliminated |
| ATT's `CalcReduceTmpSize` already computes scratch separately for AR/RA | The same legacy implementation | Medium, the size chain verified by E2E |

# Requirement Analysis and Design

## Overall Introduction

In one sentence: **the step of translating "semantic A/R" into "physical outer/inner" is hard-coded today as the identity mapping.**

```text
                 buildReducePlan
                        |
            first = the A group, last = the R group   (semantic, already correct, and correct for RA too)
                        |
                        v
          ┌─────────  pattern  ─────────┐
          │                             │
        AR [A…,R…]                   RA [R…,A…]
  outer = first(A)                outer = last(R)
  inner = last(R)                 inner = first(A)
          │                             │
          └─────────────┬───────────────┘
                        v
        outerActual          = Π outer[i].actual
        innerFootprint       = align(inner.back().nominal) × Π inner[<back].nominal
        srcShape             = { outerActual, innerFootprint }
        resultActual         = Π first[i].actual          (always takes group A, independent of pattern)
                        |
          ┌─────────  pattern  ─────────┐
        AR: ReduceInit + PIPE_V       RA: neither emitted
        layout = AR                   layout = RA
          └─────────────┬───────────────┘
                        v
            ReduceSum(srcShape, srcInnerPad=true)
                        |
        isAccumulating() ? Copy/Add(align(resultActual)) : —
```

Today's code is equivalent to making `outer` always `first` and `inner` always `last`; under AR the two coincide,
so the difference is invisible; under RA three places go wrong together (the two srcShape terms swapped, the alignment landing on the wrong group,
and `ReduceInit` writing the wrong address).

## Functional Requirements

### Functional Requirement 1: Translate Semantic A/R into Physical Outer/Inner

1. Introduction

   Build a one-time physical shape view in `Reduce.cpp`, and have every quantity later fed to the high-order API
   taken from it, eliminating the possibility of "judging the pattern once at each of several call sites".

2. Input

   - `ReducePlan`: `pattern`, `first.axes` (group A, outer→inner), `last.axes` (group R, outer→inner);
   - the per-axis `{nominal, actual}` given by
     `materializeScheduledAxisExtents(op, builder, axes)`;
   - the destination element type (deciding `alignNum = 32 / sizeof(T)`).

3. Processing

   `Reduce.cpp`'s anonymous namespace gains:

   ```cpp
   // Physical order and semantic A/R are two different things; they coincide only under AR.
   //   AR's layout is [A…, R…]: physical outer = group A, physical inner = group R;
   //   RA's layout is [R…, A…]: physical outer = group R, physical inner = group A.
   // The high-order API's srcShape and ReduceInit's dim_a / dim_r all take the **physical** order;
   // the cross-tile accumulation count takes **semantic** A. The two sets of quantities must be named separately, otherwise the
   // difference is invisible under AR and the value is silently wrong under RA.
   struct PhysicalReduceShape {
     Value outerActual;            // The physical outer dimension's row count: always actual
     Value innerFootprint;         // The physical inner dimension's row pitch: align(innermost nominal) × the rest nominal
     Value innerActualFootprint;   // Same as above but taking actual, used only by AR's ReduceInit
     Value innermostInnerActual;   // The physical innermost axis's actual, used only by AR's ReduceInit
     Value resultActual;           // The semantic A element count: the source of the accumulation count
                                   // (renamed `resultSpan` on 2026-10-02, meaning changed to slot span, see 3.4)
   };

   FailureOr<PhysicalReduceShape> materializePhysicalReduceShape(
       Operation *op, OpBuilder &builder, const afir::ReducePlan &plan, int64_t alignNum);
   ```

   Implementation points:

   - `outerAxes = isAR ? plan.first.axes : plan.last.axes`, with `innerAxes` taking the other group;
   - `outerActual = multiplyAll(each outer axis's actual)`;
   - `innerFootprint = align(inner.back().nominal)`, then multiplied by the remaining inner axes' `nominal` in turn;
   - `innerActualFootprint`: when inner has one axis it is `align(inner.back().actual)`, otherwise
     `align(inner.back().nominal)` multiplied by the remaining inner axes' `actual` (**keeping today's `lastActual`
     formulation, not changing a line**, only switching which group of axes it takes);
   - `resultActual = multiplyAll(each **first** (A) axis's actual)`, independent of pattern.

   Under AR, `outerAxes == plan.first.axes`, so `outerActual` and `resultActual` are materialized from the same group of axes and
   the same code. **The implementation must have AR reuse the same SSA Value instead of computing twice**; otherwise the IR gains a
   run of duplicate `arith.muli`, violating "AR artifacts byte-for-byte unchanged".

4. Output

   The single trustworthy physical shape and result length within one lowering. Any axis group's materialization failing is `failure()`,
   mapped by the capability query to `UnsupportedShape`.

### Functional Requirement 2: Decide Padding and Layout by Pattern

1. Introduction

   AR's reduced dimension is on the physical inside, so the positions padded for alignment would be added into the sum and must be pre-filled with the unit element; RA's reduced dimension
   is on the physical outside, and the physical inner dimension's padding belongs to the retained dimension A — the corresponding extra result slots are never Stored, so no filling is needed.

2. Input

   `ReducePlan::pattern`, `PhysicalReduceShape`, source, API scratch, destination.

3. Processing

   - AR: keep the existing `ReduceInitOp`'s five parameters and the `PipeBarrierOp(PIPE_V)` after it, with the parameter sources switched from
     `firstActual / last / lastActual / innerActual` to
     `outerActual / innerFootprint / innerActualFootprint / innermostInnerActual` —
     under AR these four values are equal one by one to today's, so the artifact is unchanged;
   - RA: **emit neither** `ReduceInitOp` nor the `PipeBarrierOp` after it;
   - Both take `srcShape` = `{outerActual, innerFootprint}`, the same shape as legacy
     `reduce_api_call.cpp:77`'s `{first_actual, last}` (legacy's first/last are physical quantities);
   - `layout` is decided by `pattern == AR ? ReduceLayout::AR : ReduceLayout::RA`, and the printer is untouched;
   - Both keep passing `srcInnerPad = true`, `isReuseSource = false`. RA's physical inner dimension A likewise
     "is given the aligned length"; this parameter says the inner dimension carries padding, unrelated to which dimension is reduced; CANN's parameter
     check asserts it true unconditionally for non-ArgMax reductions (`reduce_check.h:93`; passing false aborts directly).

   **Not adopted**: "rewriting a ReduceInit for RA too": legacy does not call it, and RA's inner-dimension padding takes no part in
   reducing any valid A element; adding a filling set only adds cost and risk.

4. Output

   AR's generated result is byte-for-byte unchanged; RA generates
   `AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, false>` with no `ReduceInit` before it.

### Functional Requirement 3: Cross-Tile Accumulation Stays Unchanged

1. Introduction

   **This requirement needs no code change**; it is written here to retire the first draft's Functional Requirement 3 and leave the criterion behind.

2. Basis

   Before S4, `firstActual` came from the movement plan's physical outer dimension; S4 changed it to the product of
   `materializeScheduledAxisExtents(op, rewriter, plan->first.axes)`, i.e. the **semantic A axis group**'s
   actual product. `emitAccumulation`'s `count = align(firstActual)` is therefore already A and equally
   correct under RA. Legacy's contrast is `reduce_api_call_base.cpp:562`: Mean's `reduce_dim_a` takes
   `first_actual` under AR and `last_actual` under RA, while legacy's first/last are **physical** quantities — after conversion both sides
   say the same thing: **the result element count is always semantic A's actual**.

3. Processing

   Rename `emitAccumulation`'s parameter `firstActual` to `resultActual`, passing
   `PhysicalReduceShape::resultActual`. A pure rename; the AR artifact is unchanged.

4. Output

   RA does not Copy/Add over R elements. A lit case pins the count's SSA source with an R ≠ A shape.

### Functional Requirement 4: The Gates Switch to a Same-Source Predicate

1. Introduction

   After RA's semantics close the loop, the two `pattern != AR` rejections become one precise condition, and the capability query and the rewrite call **the same
   function** — the pitfall stepped on in the 2026-09-22 elementwise design: with each side writing its own condition, a split appears where
   "capability says supported but the rewrite fails to match the same structure".

2. Input

   `ReducePlan`.

3. Processing

   ```cpp
   // The sole criterion for the capability query and the rewrite. RA's group R is restricted to one axis; the reason is design document 3.3.
   bool isSupportedReduceLayout(const afir::ReducePlan &plan) {
     return plan.pattern == afir::ReducePattern::AR || plan.last.axes.size() == 1;
   }
   ```

   - `ReduceCapabilityProvider::queryLowering`: the whole `pattern != AR` section is replaced by
     `!isSupportedReduceLayout(*plan)` → `UnsupportedShape`;
   - `ReduceSumConversionPattern::matchAndRewrite`: replaced the same way, **keeping this duplicate check** —
     this pattern can be driven alone without SelectImplementation, and a missed judgment emits a wrongly laid-out
     kernel rather than missing one diagnostic (the two-dimension addressing design's 5.3 rule for this situation);
   - The other checks (`f32`, UB residency, scratch, target feature) are all untouched;
   - The implementation id remains `reduce_sum.tensor_ar_ra`, and at this point the name and capability finally agree.

4. Output

   A legal RA returns supported; RA with multiple R axes, non-f32, non-UB, and insufficient scratch keep the original diagnostics.

### Functional Requirement 5: Form the RCore Phase 2 Prerequisite Proof

1. Introduction

   RCore phase 2 constructs `[Rm, A]` fixed, with pre-reduce stride `[A, 1]` and post-reduce `[0, 1]` — necessarily RA with exactly one axis in group R, landing exactly within this phase's opened scope.

2. Processing

   - Add a bridge/scheduling integration test asserting that phase 2's descriptor is judged RA by `buildReducePlan` with
     `last.axes.size() == 1`;
   - Assert its lowering emits `layout = RA` and has no `ReduceInit`;
   - **Do not** enable the full RCore plan, and do not claim phase 1 / workspace launch is done — the workspace
     addressing chain is missing entirely on the kernel side, see 3.8.

3. Output

   Executable evidence that "RA satisfies RCore phase 2's lowering", removing one hard blocker from the RCore effort.

## Non-functional Requirements

### Maintainability

- Physical quantities use `outer*` / `inner*`, semantic quantities use `result*`; a name meaning both at once is forbidden from appearing again.
- AR/RA branches at only three concentrated points: `materializePhysicalReduceShape`'s axis-group selection, ReduceInit's
  emission condition, and the layout mapping.
- In `ReducePlan.h`, the comment on `first` / `last` saying "RA is currently rejected at the capability query (see design document 6.1
  's L3)" will become wrong and must be rewritten in step — it is exactly the thing needed on that day.
- The two large comment blocks at `Reduce.cpp:100-109` and `:228-232` explaining "why RA is rejected" must be replaced by "why
  the physical order is translated this way"; they must not stay to mislead the next person.
- Do not copy legacy's string-generation logic, and do not add Reduce-specific fields to `TransferPlan`.

### Testability

- `ReducePlan` already has an RA gtest (`ReducedLeadingAxisIsRa`); this phase adds a shape assertion for "RA + multiple R axes"
  for the gate cases to reference.
- The lowering is checked by lit: op order, `layout`, the two `srcShape` terms' SSA sources, `ReduceInit`'s presence,
  and the accumulation count's source.
- Numerics must be verified by CPU E2E and at least one real NPU run; FileCheck cannot substitute.
- AR's "byte-for-byte unchanged" is verified with the existing kernel diff baseline mechanism (used by S5: 22 cases ×
  `kernel.cpp` + `autofuse_tiling_data.h` = 44 artifacts).

### Portability

- No hardcoded SoC; capability still queried via `TargetProfile` / execution spec.
- This phase's boundary is the current memory-based `f32` implementation. Other targets keep the original diagnostic if the feature is unavailable.
- No new CANN private APIs.

### Reliability

- All failures are rejected by capability before the rewrite, or terminate with `notifyMatchFailure` in conversion; no
  half-built Reduce sequence is generated.
- The ownership and lifetime of LocalTensor / scratch / queue / workspace are unchanged.
- RA not emitting `ReduceInit` is a necessary fix preventing out-of-bounds writes (`reduce_init.h`'s filling is hard-coded in row-major order;
  under RA the reduced dimension is the first dimension, so the fill address necessarily lands in the wrong place).
- Not one of `alignUp` / `multiplyChecked`'s `mulsi_extended` + `cf.assert` overflow checks is dropped.

### Cross-Feature Impact

| Scenario | Applicable | Analysis |
|---|---|---|
| SuperKernel Python API | No | SuperKernel, Python API, and the wheel unmodified |
| SuperKernel C++/AOT API | No | `libascendsk.so` and AOT APIs unmodified |
| Autofuse graph optimization | Yes | RCore phase 2's descriptor is the acceptance input; this design does not change the scheduling graph structure |
| Autofuse Codegen/Backend | Yes | The core changes are in `Reduce.cpp`'s capability and lowering |
| AscendC API / Runtime interaction | Yes | Uses the existing ReduceSum RA template; no new runtime calls or lifetimes |
| Python/C++ mixed binding | No | pyautofuse APIs and exception propagation unmodified |
| Build and packaging | No | CMake installation, run package, third-party dependencies, and artifact paths unmodified |
| Testing and coverage | Yes | Adds gtest, lit positive/negative cases, CPU E2E, RCore phase 2 integration, and NPU verification |
| Performance and logging | Yes | RA drops one `ReduceInit` and one barrier; no new logging |
| Compatibility | Yes | AR must be byte-for-byte unchanged; RA goes from explicit rejection to constrained support |

## Performance

### Compilation Time

One new pattern branch and a few SSA value selections; complexity O(1). `buildReducePlan`'s and
`materializeScheduledAxisExtents`' call counts do not increase, no whole-graph traversal is added, and the impact is negligible.

### Execution Performance

- AR's instruction sequence is byte-for-byte unchanged.
- RA compared to the wrong "emit as AR" path saves one `ReduceInit` and one `PIPE_V` barrier, consistent with legacy.
- The ReduceSum body and the cross-tile accumulation count are unchanged.
- No new default logging, GM movement, or kernel launches.

### Memory and Artifact Size

- `PhysicalReduceShape` holds only five `Value`s on the compile-time stack, with a lifetime of one pattern rewrite.
- No new device buffers, workspaces, or TilingData fields.
- The RA path's kernel source has one fewer helper call and one fewer barrier than AR; the AR text is unchanged.

## API Design

### New/Modified API Description

| API | Change | Description |
|---|---|---|
| `PhysicalReduceShape` | Added, `Reduce.cpp`'s anonymous namespace | Centrally holds the physical shape and semantic result length; forms no external ABI |
| `materializePhysicalReduceShape` | Added, same as above | Reuses `materializeScheduledAxisExtents` / `alignUp` / `multiplyChecked` |
| `isSupportedReduceLayout` | Added, same as above | The sole shared criterion of capability and conversion |
| `emitAccumulation` | Parameter renamed | `firstActual` → `resultActual`, still a private member function (renamed again to `resultSpan` on 2026-10-02 with 3.4's fix, meaning changed from element count to slot span) |
| `ReduceCapabilityProvider::queryLowering` | Behavior extended | A legal RA goes from unsupported to supported |
| `ReduceSumConversionPattern` | Behavior extended | Emits ReduceInit conditionally, selecting layout and physical shape by pattern |

The ODS, public AFIR ops, kernel ABI, host ABI, TilingData schema, and installation APIs are not modified.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is required | No | All are internal lowering implementations |
| API description | Whether supplementary documentation is required | Yes | This document and the comments of `ReducePlan.h` and `Reduce.cpp` |
| API compatibility | Whether behavior is compatible | Yes | AR byte-for-byte unchanged; RA goes from rejection to constrained support |
| API compatibility | Whether ABI/API is compatible | No | No exported API or struct layout changes |
| API constraints | Whether violations are reported clearly | Yes | Continue mapping to `UnsupportedShape` / `UnsupportedType` / `TargetFeature*` |
| API testing | Whether standalone API cases are required | Yes | capability / lit positive and negative cases and E2E |

## Software Design

### 3.1 Key Data Structures

`PhysicalReduceShape` is a lowering-internal non-owning view: all five members are SSA
`Value`s in the current function, with no lifetime extension and no caching beyond the pass. Its sole reason to exist is to converge the
"pattern → physical order" translation into one place.

### 3.2 Key Technology/Algorithm: Physical Order and the Alignment Landing Point

| Pattern | Physical layout | Physical outer | Physical inner | `srcShape` | Accumulation count | `ReduceInit` |
|---|---|---|---|---|---|---|
| AR | `[A…, R…]` | Group A | Group R | `{Π A_actual, align(R_inner_nom) × Π R_outer_nom}` | `align(Π A_actual)` | Needed |
| RA | `[R…, A…]` | Group R | Group A | `{Π R_actual, align(A_inner_nom) × Π A_outer_nom}` | `align(Π A_actual)` | Not needed |

Where the three criteria come from:

1. **The two srcShape terms swap.** Legacy writes the same line for AR and RA:
   `uint32_t tmp_reduce_shape[] = {first_actual, last};` (`reduce_api_call.cpp:77`), and its
   `first`/`last` are produced by `ReduceMergedSizeCodeGen` grouping by **the axes' physical order** — the leading group goes into
   `first`, the trailing group into `last`. So legacy never needed a swap; it is MLIR's `first`/`last`
   taking semantic meaning that makes an explicit translation necessary.
2. **The alignment lands only on the physical innermost axis.** `ReduceMergedSizeCodeGen` writes
   `SizeAlign(axis_size, 32/sizeof(T))` only in the `i == num_axes - 1` branch, multiplying the other axes directly. This corresponds to the in-UB layout of
   "each row aligned to 32B, with possible gaps between rows": the row pitch is the innermost axis's aligned length. Under AR the innermost is R; under RA it is A.
3. **The outer dimension always takes actual; the inner dimension always takes nominal**. The inner dimension takes nominal because it is the
   **row pitch**, which does not vary with tail blocks (buffers are allocated nominally); the outer dimension takes actual because it is the
   **row count**, which must walk fewer rows under a tail block. AR needs `ReduceInit` precisely because its reduced dimension is the inner dimension —
   the inner dimension is given nominal, so the segment beyond actual must be pre-filled with the unit element; RA's reduced dimension is the outer dimension, which is already given actual, so it naturally has no such problem.

### 3.3 Why This Phase Restricts R to One Axis

`srcShape`'s outer dimension is a **flat row count**, and the API walks it row by row at a fixed row pitch. With multiple outer axes,
the rows truly connect into one piece only when every axis except the outermost has "actual == nominal"; otherwise tail blocks leave empty rows in between,
and the flat row count would count the empty rows as data rows.

- **Under AR this premise already exists today**: the outer dimension is group A, `outerActual = Π A_actual`. The reason ARAR's four
  tiling cases are all green is that the tail block falls only on the **innermost** tile axis (group R's innermost), which is handled specially by
  `ReduceInit` / `innerActualFootprint`.
- **RA extends this premise to group R**, and R's failure mode is worse: AR over-counting one row only over-counts a few A result
  slots (never Stored), while RA over-counting one row **adds a garbage row into the sum of the valid A results**.

Solving it thoroughly requires making "will this axis take a tail block at this op" decidable at compile time (today
`materializeScheduledAxisExtents` gives only SSA `Value`s, which cannot be compared). That is a separate matter.

This phase's handling: **RA requires `plan.last.axes.size() == 1`**. With one R axis the row pitch is always the inner dimension's footprint,
rows are necessarily contiguous, and `outerActual = R_actual` holds unconditionally. RCore phase 2's `[Rm, A]` is exactly one R axis,
covering the driving scenario. RA with multiple R axes returns `UnsupportedShape`, pinned by one lit negative case.

**2026-12-08 follow-up: multi-axis RA is now allowed; the criterion became "can the outer group form one contiguous piece".**

"Will this axis take a tail block at this op" **is now decidable at compile time**: tiling axes carry
`afir.axis_binding<role = actual_size>` on their SSA value, and the capability query checks, axis by axis, whether
every axis of the outer group except the outermost is full (`effectivePhysicalAxes` / `checkFlattenedAxisTails`
in `ReduceGeometry.cpp`). The restriction in "this phase's handling" above therefore no longer holds: the number of
R axes is not the criterion. Multi-axis R is accepted when the rows form one contiguous piece and still returns
`UnsupportedShape` otherwise - the negative case `afir-to-ascendc-reduce-sum-ra-rejected.mlir` now pins an inner
reduced axis that takes a tail block; the positive case and numeric evidence are
`afir-to-ascendc-reduce-min-ra-multi-axis.mlir` and `load_sum_store_ra_multi_axis_{3x8x5,22x8x88,334x8x88}`.

What has **no** direct corpus here is the "multi-axis R x multi-axis A" combination: every new case has a single A
axis, so the relaxation "RA no longer checks the inner group" relies on the strided-slot invariant already verified
numerically by 3.4 (`load_sum_store_ra_agap_*`).

### 3.4 An Inner A Axis with a Tail Block (recorded only within this design; fixed separately on 2026-10-02)

`emitAccumulation`'s `count = align(Π A_actual)` assumes A's result slots are **contiguous** in the destination.
When group A has multiple axes and an inner axis carries a tail block, the valid slots are strided, and a contiguous count miscounts positions.

Per red line 7's "no unjustified scope expansion", this design **records without modifying**, and the test design keeps a probing case
to judge whether it is a real defect or excluded by the scheduler's axis partition.

**2026-10-02 probe conclusion: a real defect, holding only under RA; fixed as an independently tracked blocker.**

The first draft recorded it as an implicit premise "**AR** already has today". The probe proved that record wrong; AR is unaffected:

- **AR's destination is contiguous**. AR's layout is `[A…, R…]`, with alignment padding falling on the physical inner dimension R, unrelated to A;
  the high-order API writes the `Π A_actual` results contiguously at the destination's start. So `align(Π A_actual)` is exactly right.
  The existing `load_sum_store_arar` registration is corpus with two A axes and an inner A of 4 (`align(4) = 8`, unaligned), and it passed before and after the fix — that is the empirical proof of AR's contiguity.
- **RA's destination is strided**. RA's layout is `[R…, A…]`, with A as the physical inner dimension, and the destination mirrors the source's inner
  layout: slot `(a_outer, a_inner)` lands at `a_outer × align(A_inner_nominal) + a_inner`.
  That is where the few rows at each tile's tail would be missed.

Reproduction (the `load_sum_store` 3D ARA registration, pinning plan 0 = RCommon):

| Shape | A_outer per tile | Old count | True span | Where it was wrong before the fix |
| --- | --- | --- | --- | --- |
| `[64, 32, 5]` | 3 | `align8(3×5) = 16` | `5 + 2×8 = 21`, 24 after alignment | Whole rows at A_outer = 2, 5, 8, … (slots 16..20 uncovered) |
| `[64, 8, 5]` | 5 | `align8(5×5) = 32` | `5 + 4×8 = 37`, 40 after alignment | Whole rows at A_outer = 4, 9, 14, … (slots 32..36 uncovered) |

Small shapes cannot press it out: `[4, 32, 5]` / `[8, 256, 3]` / `[16, 16, 12]` all passed before the fix, because the UB budget squeezes each
tile's A_outer to 1 row, where strided and contiguous happen to be equivalent. That is why this defect was never tested before.

The fix follows the first draft's predicted direction: `PhysicalReduceShape::resultActual` (its only two consumers are both the
count) is renamed `resultSpan`, with its meaning changed from "A's element count" to "**the span** of A's slots in the destination",
materialized by the same formula as `materializeScheduledLocalSpan`:

    resultSpan = A_inner_actual + Σ_outer (actual - 1) × stride
    stride(the i-th A axis) = align(A_inner_nominal) × Π_{j>i, j<inner} A_j_nominal

The padding slots sandwiched in the span are accumulated / scaled into garbage values too, but they are ultimately not Stored back to GM — the same property
`load_sum_store_ra_32x17` guards. The span's upper bound is the product of the buffers' nominal row pitches, and does not overflow after alignment.

**Two degenerate cases keep the existing artifacts byte-for-byte unchanged**: under AR `resultSpan` still directly reuses the `outerActual` SSA value;
under RA with a single A axis, the summation loop never runs, and `resultSpan` is simply `inner->back().actual`, while the old code's
`multiplyAll` also returns the original value for a single element. Measured: lit's 190/190 case count and assertions unchanged, and ctest grows from 90 to 92
(the two new regression cases in the table above are exactly the additions).

### 3.5 Flow Design

Normal flow:

1. capability builds the `ReducePlan`, filtered by `isSupportedReduceLayout`;
2. validates `f32`, UB residency, scratch, and target feature;
3. conversion calls `materializePhysicalReduceShape` to materialize the physical shape and `resultActual`;
4. AR emits `ReduceInit` + `PIPE_V`, RA skips;
5. emits `ReduceSum2DL2Op` by pattern;
6. with accumulation axes, the first round Copy and the remaining rounds Add by `align(resultActual)`;
7. `replaceOp`.

Exception flow: any missing plan, axis value, descriptor, scratch, or execution spec is `failure()`; no
half-built Reduce sequence is generated, RA is not emitted as AR, and dimensions are not swapped by guess.

### 3.6 Changes to Submodules

| File | Changes |
|---|---|
| `conversion/AFIRToAscendC/Implementations/Reduce.cpp` | Adds `PhysicalReduceShape` / `materializePhysicalReduceShape` / `isSupportedReduceLayout`; emits `ReduceInit` conditionally; layout by pattern; the two gates switch to the same-source predicate; `emitAccumulation`'s parameter renamed; the two large outdated comment blocks rewritten |
| `dialect/AFIR/Analysis/ReducePlan.h` | **Comments only**: the "RA is currently rejected at the capability query" passage on `first`/`last` rewritten as a guide to the physical/semantic translation rules |
| `test/ut/dialect/ReducePlanTest.cpp` | Adds the plan-shape assertion for "RA + two R axes", for the gate negative case to reference |
| `test/lit/conversion/afir-to-ascendc-reduce-sum-invalid.mlir` | Remade into an RA **positive case** and renamed `afir-to-ascendc-reduce-sum-ra.mlir` |
| `test/lit/conversion/afir-to-ascendc-reduce-sum-ra-rejected.mlir` | Added: RA with two R axes is still rejected |
| `test/e2e/cpu/cases/load_sum_store/` | Adds RA shape cases (**precondition: the S0 probe confirms the scheduler can produce RA**) |
| `docs/design/2026-09-20-two-dim-transfer-addressing-design.md` | The RA blockers in S5 items 7/8 are cleared once this design lands |
| `docs/README.md` | This document's status changes from "to be implemented" to "completed" |

### 3.7 Error Handling

#### System Errors

No new memory allocations, files, runtime resources, or async calls. MLIR builder failures return along the existing `FailureOr` /
`LogicalResult`, with no rollback or extra cleanup paths introduced.

#### API Errors

| Condition | Result |
|---|---|
| descriptor / plan missing | `MissingInformation` |
| `buildReducePlan` fails (wrong axis shapes, insufficient scratch) | `UnsupportedShape` |
| RA with more than one axis in group R | `UnsupportedShape` |
| Not `f32` | `UnsupportedType` |
| input / destination not in UB | `notifyMatchFailure` (unchanged) |
| target feature unavailable / unmodeled | `TargetFeatureUnavailable` / `TargetFeatureNotModeled` |
| conversion driven alone with an illegal plan | `notifyMatchFailure`; a wrong kernel must not be emitted |

### 3.8 Recorded but Not Handled: the Workspace Chain's Status and RCore's Real Gap

On 2026-09-23, following "RA is RCore phase 2's prerequisite", the workspace implementation was examined once, and later that day checked segment by segment against
legacy; **this section was rewritten accordingly**: of the four items the first version recorded, two were misjudgments, marked with corrections below.
The conclusion: **the MLIR side does not block RCore's tiling chain**, but the kernel-side reading is missing entirely. Recorded only per red line 7;
the full plan is in [2026-09-23-mlir-workspace-offset-chain-design_en.md](2026-09-23-mlir-workspace-offset-chain-design_en.md).

#### Status: three chains with different stances

| | Source | Where it hangs | Who consumes it | Actual use |
|---|---|---|---|---|
| `afir.workspace_plan` | `PlanInfo::workspace_plan`, built by `AppendWorkspacePlan` from the **fused-level** `fusedResult.workspace_nodes` (`ScheduleToAfir.cpp:387`) | **Every** template func (`AfirBuilder.cpp:1535` passes the same copy to every tmpl) | `CanonicalBindings::validateWorkspacePlan` only validates; `kWorkspaceTensorIdsAttrName` takes `bufferId` | **Only `bufferId` is used**, generating the `workspace<ID>` field in TilingData |
| `afir.workspace_size` | `TemplateInfo::workspace_size`, computed by `InitializeTemplateInfo` from **this impl graph**'s Workspace nodes (`ScheduleToAfir.cpp:712`), `"0"` when there are no nodes | Every template func | `TilingProgramSpec` → `TilingFuncEmitter::AppendStageWorkspace` | Generates `CalculateWorkspaceSize`, yielding the **total** passed to the host |
| The `workspace<ID>` field value | ATT's `workspace_size_map`, taking `Max` by `tensor_id` via `AscendGraphParser::ParseWorkspaceNode` (`ascend_graph_parser.cpp:612`) | The `AutofuseTilingData` root level | ATT's generated tiling func Reset / Update / Finalize itself | Stores **offsets** (sizes before Finalize) |

#### Item-by-item conclusions

1. **`size_bytes_expr` has never been read by anyone** (the first version's judgment holds). The size expressions in `workspace_plan` are only
   checked by `validateWorkspacePlan` for "exists and non-empty"; no place has ever computed a size from them. But it is not "a missing
   segment" — ATT itself computes sizes from the ASC graph with `CalculateOneWorkspaceSize`, and the MLIR side computes the total with
   `CalculateWorkspaceSize`; neither needs this expression. It is **redundancy**, not a gap.

   Along the way: `workspace_size`'s free symbols are validated (`TilingProgramSpec` requires every symbol to be in
   `stage->fields`), while `workspace_plan`'s `A_org_size` / `Rm_org_size` bypass that check.
   If it is ever changed to consume the plan's size expressions, that validation must be added too.

2. **Correction (the first version's "the two are already inconsistent, and undetectably so" does not hold).** The first version observed that in the reduce corpus
   `workspace_plan` declares `buffer_id = 2` and `size_bytes_expr = "(4 * A_org_size * Rm_org_size)"`
   while `workspace_size = 0`, and recorded it as an inconsistency. In fact **the two have different stances**: `workspace_plan` comes from
   fused-level `workspace_nodes` (this workspace exists across the whole fusion result), and `workspace_size` comes from
   this template's own impl graph (this template does not use it). Both values are each correct.

   The one remaining fact: **a dead `workspace<ID>` field is generated even for plans that never use workspace**.
   It costs no execution overhead, but it makes any "declared in the schema, so someone should write it" style validation misreport —
   workspace consistency gates must be driven by the **consumer side** (who actually binds this GM block), not by the schema.

3. **Correction (the first version's "cross-stage is a sum, not a union" is not an MLIR-introduced defect).**
   `TilingFuncEmitter::EmitWorkspaceHelper` (`TilingFuncEmitter.cpp:278`) is a faithful port of legacy
   `TilingLib::GenGetWorkspaceSizeFunc` (`codegen_tiling.cpp:1017`): likewise accumulating per
   impl graph, likewise guarded by that graph's `tiling_key`, likewise 512-aligned, with even the size expressions coming from the same
   `ascgen_utils::CalculateWorkspaceSize`.

   When "multiple impl graphs share one workspace tensor", both paths double-count the total. The total is too large and the offsets are correct —
   a **shared conservative over-allocation**, not an out-of-bounds risk. This phase pins this stance and does not change it.

4. **Correction (the first version's "the `workspace<ID>` field is never assigned" is a corpus conclusion, not an architecture conclusion).**
   The assignment is done by ATT's generated tiling func, a three-protocol sequence: `ResetWorkspaceSizes` sets all to 0 →
   each subgraph `set_workspace<ID>(max(existing, workspace_map[ID]))` → `FinalizeWorkspaceOffsets`
   prefix-sums in fixed id order, **rewriting sizes into offsets** (`tiling_code_gen_impl.cpp:3524-3573`).

   This segment **already runs in the MLIR path**: MLIR splices ATT's artifacts as-is
   (`TilingFuncEmitter.cpp:378` `AssembleSources`), and what `AutofuseTiling` calls is exactly
   `optiling::GetTiling` (`TilingFuncEmitter.cpp:368`). The field names agree on both sides (both `workspace<ID>`),
   and so do the scopes (the `AutofuseTilingData` root level: MLIR-side `GenAggregateTilingData.cpp:116` /
   `GenTilingData.cpp:50`, schema-side `tiling_field_schema.cpp:211`'s `"fusion"`).

   In the current corpus the field is indeed never written because RCommon has no `Workspace` nodes → `workspace_size_map`
   is empty → ATT's generated `SetWorkspaceSize` is `(void)tiling_data; (void)workspace_map;`
   (`tiling_code_gen_impl.cpp:2264`), and `GenWorkspaceOffsetHelpers` skips the whole segment too.

#### The real gap: the kernel-side reading

Legacy's `AppendWorkspaceTensorInit` (`codegen_kernel.cpp:2087`) binds the workspace tensor to
`workspace + workspace<ID>`, landing as pointer arithmetic (`codegen_kernel.cpp:521`):

```cpp
name.SetGlobalBuffer((__gm__ T*)((__gm__ uint8_t*)(workspace) + (workspace2)));
```

The MLIR side has **no counterpart at all**, and the gap starts earlier than this: the `Workspace` node is not
mapped into an AFIR value in `ScheduleToAfir` at all (see 3.10). So RCore's workspace problem is **one thing** —
the same chain of representation + binding + reading, not four unrelated risks.

#### Impact on RA's acceptance

The acceptance criterion "a real RCore phase 2 `[Rm, A]` artifact can complete RA lowering" covers only **lowering**,
not workspace addressing. RA cases going all green **cannot** imply RCore can open as a whole: the kernel-side offset binding
must be implemented and measured separately in the RCore effort.

### 3.9 Recorded but Not Handled: the RCore plan stuck on tiling_key's naming divergence (resolved)

> **2026-10-02 retest: this gate is gone.** `72eb7d23 fix(mlir): TilingData's schedule group
> naming aligned with the layout per ATT` unified the naming convention. Today the RCore case pinned with `AUTOFUSE_DFX_FLAGS="--force_schedule_result=1"`
> compiles all the way through `ValidateGeneratedFieldReferences`, with CPU E2E artifacts and numerics both produced; see 3.10's
> retest note below. The content below is kept as the on-site record of that time.


What S4's measurement (6.7) found: **the RCore plan cannot reach the lowering at all today**; it fails at an earlier tiling schema
cross-validation, unrelated to RA.

The scheduler really did produce the RCore plan — both the phase 1 / phase 2 graphs completed AutoSchedule and DoTiling,
and the final result contains the two `AutoFuseAfterOptimize` artifacts
`..._r_multicore_phase_1_graph_B1Y1R0_S1G0C0` and
`..._r_multicore_phase_2_graph_B0Y1R0_S1G1C0`. The MLIR side's
`BuildAllCandidateSelections` can also list it as plan 1. What blocks it is this line:

```
ATT generated tiling_func references field(s) not present in TilingFieldSchema:
graph0_tiling_key tiling_key
```

The source is `ValidateGeneratedFieldReferences` at `bridge/AttSchemaAdapter/AttSchemaAdapter.cpp:130`.
The root cause is that the two sides each have a naming scheme for "what a multi-stage plan's tiling_key is called":

- On the MLIR side, `common/tiling_schema/tiling_field_schema.cpp:178`'s `is_flat` requires "one
  subgraph, one plan, one stage" to hold simultaneously. After RCore is narrowed to a unique plan,
  `schedule_groups.size() == 2` still leaves `is_flat` false, so the field name goes
  `graph<sub>_result<plan>_tiling_key` (same file `:147`), with each stage additionally nested under
  `graph0_result0_tiling_data.g<N>_tiling_data`;
- ATT's generated tiling_func references `graph0_tiling_key` and the bare `tiling_key`.

Neither side recognizes the other's spelling, so `PrepareMlirCandidates` fails outright and the AFIR module is never constructed.

The validation itself is right: what it guards against is exactly "ATT and MLIR each writing their own field names for the same TilingData struct"
— a silent misalignment that, once let through, only shows up as reading wrong offsets at runtime. What needs fixing is the naming convention, not this validation.

Recorded only per red line 7.

> **2026-09-24 correction**: this was written at the time as "the next hard blocker after RA", which is inaccurate. It is only the one
> **hit first**, because ATT's step runs before `PlanToAfir`. What really comes first is 3.10's
> `Workspace` node.

### 3.10 The RCore Prerequisite Probe (2026-09-24): the first gate is the `Workspace` node, not tiling_key (resolved)

> **2026-10-02 retest: both gates are removed, and RCore can now lower completely.** The `Workspace` node-level handling was completed by the commit run
> `a43b8511` / `cb5af127` / `c33ece68` / `46051008`: it has entered
> `ScheduleToAfir.cpp`'s exemption list (`:983`) and is resolved onto the existing
> `role = workspace` parameter per this section's ending "same class, different role" (`:877`).
>
> Measured (container CPU E2E, pinning plan 1):
>
> | Registration | Shape | Artifacts | Numerics |
> | --- | --- | --- | --- |
> | `load_sum_store_rcore_ar_8x1024` | `[8, 1024] -> [8, 1]` | `stage0_template0` + `stage1_template0`, with workspace, emitting **both** `Pattern::Reduce::AR` and `::RA` | PASS |
> | `load_sum_store_rcore_ra_1024x8` | `[1024, 8] -> [1, 8]` | The same two stages, both phases `::RA` | PASS |
>
> An AR input emitting both patterns is exactly 3.3's "RA is RCore phase 2's hard prerequisite": phase 1 on
> `[A, Rm_t]` is AR, and phase 2 on the workspace's `[Rm, A]` is RA.
>
> **But these two greens are not evidence of cross-core reduction**: at this CPU E2E scale block_dim = 1 with `Ceiling(nR/a1Tt) = 1`,
> so phase 2 merges only one partial. Cross-core merging triggers only when nA < corenum and can only be measured on 910B — carried by
> `test/e2e/npu/reduce_template_matrix.py`'s `rcore_ar` / `rcore_ra` forms.
>
> The content below is kept as the on-site record of that time.


> Note the distinction from 6.3's "S0 probe": that one probed RA itself, while this one probes RCore's prerequisite list,
> outside this design's implementation scope; recorded only per red line 7.

**Method** (two temporary changes, deleted after probing, neither committed):

1. Temporarily register an e2e case `[8192, 128] -> [1, 128]` to confirm
   `AUTOFUSE_DFX_FLAGS="--force_schedule_result=1"` is the RCore plan (plan 0 is RCommon; plan 2 does not exist);
2. Temporarily short-circuit `ValidateGeneratedFieldReferences` with an environment variable to see what the next step hits after 3.9 is bypassed.

**Result**: `PlanToAfir` still fails and the AFIR module still cannot be produced, but the cause switched to an earlier one:

```
error: UnsupportedOperation: Schedule buffer-form bridge does not support node
'..._r_multicore_phase_2_graph_workspace' of type 'Workspace'
```

**The real phase 2 graph** (scheduler artifact, an `AutoFuseAfterOptimize` dump, the only corpus this phase could pin):

```
func @..._phase_2_graph_B0Y1R0_S1G1C0(
    %workspace: f32[Rm_org_size, A_org_size],
    %output:    f32[1, A_org_size]) {
  for %ATB in ATB_size:
    for %ATb in ATb_size:
      for %RmT in RmT_size:
        %1 = Load(%workspace) -> vector<Rmt_size x At_size x f32>
        %2 = Sum(%1)          -> vector<1 x At_size x f32>
      %3 = Store(%2) -> %output
}
```

Phase 2's `Workspace` node **plays the role of a graph input**, the same class as `Data`: it produces no AFIR op, only a
value. But `ScheduleToAfir.cpp:873`'s exemption list is `{Data, Output, Scalar}`, missing `Workspace`;
`Workspace` is also not in `isAFIRBufferFormOperationSupported`'s table, so it falls into "unsupported node".

Note that `ScheduleToAfir` is not entirely ignorant of `Workspace`: it recognizes it at **plan level** (`ToWorkspaceDescriptor`
turns `fusedResult.workspace_nodes` into `afir.workspace_plan`, and `InitializeTemplateInfo` counts the Workspace nodes in the
template graphs to compute `workspace_size`). What is missing is only the **node level** — a `Workspace` node appearing
in a template graph, used as an input.

**Two things confirmed along the way**:

- Phase 2's reduce input axes measure as `{Rmt, At}` with strides `{8 * Ceiling(At_size / 8), 1}` — **exactly
  one R axis**, matching the UT shape rebuilt per `RMulticorePhase2Graph`'s construction code in 6.7 — the rebuild is correct;
- **The ABI's enum and parameter are ready; the offset binding is not**: `KernelArgRole::Workspace` has long been in the enum
  (`AFIREnums.td:221`), and `afir-kernel-body-signature` already unconditionally appends a workspace parameter to every kernel body
  (`AFIRKernelBodySignature.cpp:234-238`). What is missing is **resolving a GM tensor carrying a `buffer_id` into an offset on this parameter** —
  no mechanism does this today, see "why it cannot be mapped directly as `Data`" below.

#### Why It Cannot Be Mapped Directly as `Data`

`Workspace` and `Data` are indeed the same class in **node classification**: they produce values, not ops, so it should enter
`AppendTemplateNode`'s exemption list rather than being blocked by `isAFIRBufferFormOperationSupported`'s
**op table** — that table takes Load / Store / Add / Sum-style nodes that build AFIR ops. That half is a
three-line matter.

But `Data`'s route ends at `setKernelArgAttr(func, idx, KernelArgRole::Input, input.index)`
(`AfirBuilder.cpp:1242`), i.e. becoming **the frontend graph's Nth input**. Landing that on workspace has four problems:

1. The frontend graph has no such input; host launch passes arguments by the frontend input count, so the argument count mismatches;
   `verifyCanonicalKernelArguments` requires `afir.arg_descs` to correspond one-to-one with the external data parameters, and it would fail on the spot too.
2. The same GM block would appear twice: `afir-kernel-body-signature` would still append the real workspace parameter at the end,
   while `getCanonicalTilingArgument` also validates "workspace must be second to last"
   (`AscendCKernelABI.cpp:232-236`).
3. `KernelArgRole::Input`'s `index` semantics are "its position among the frontend graph's inputs", which workspace does not have.
4. **The cross-stage identity would break**. Measured: phase 1's Store target and phase 2's Load source are **the same**
   `Workspace` node (both named `..._phase_2_graph_workspace`):

   ```
   // phase 1
   func @..._phase_1_graph_B1Y1R0_S1G0C0(%input0: f32[8192,128], %workspace: f32[]) {
     ... %2 = Sum(%1); Store(%2) -> workspace: %workspace
   ```

   That is, the same node is `Output` in phase 1 and `Data` in phase 2. Mapping by Data/Output, the two sides
   would each become an independent kernel parameter, losing the `buffer_id` that maintains "the same GM block".

So the correct shape is **same class, different role**: node classification follows `Data` / `Output` (by its direction in this
stage), but the kernel parameter does not enter `tmpl.inputs` / `tmpl.outputs`; instead it resolves onto that existing
`role = workspace` parameter, fetching the offset by `buffer_id`.

**The second half has no mechanism at all today**: `afir.workspace_tensor_ids`'s only consumer is `GenTilingData` /
`GenAggregateTilingData` (generating the `workspace<ID>` fields in TilingData); it is not a binding mechanism.

Per 3.8's corrected conclusion, the offset chain **is missing the reader segment**: the field exists (MLIR generates it), the value exists too (ATT's
generated tiling func does Reset/Update/Finalize itself, and MLIR splices its artifact as-is), but nothing anywhere binds a
GM tensor to `workspace + workspace<ID>`. In the current corpus the field looks unwritten because RCommon has no
`Workspace` nodes, leaving `workspace_size_map` empty — not a missing mechanism.

#### The RCore Prerequisite List (reordered by what was actually hit)

| # | Blocker | Location | Note |
|---|---|---|---|
| 1 | The `Workspace` node has no AFIR mapping | Node classification: `ScheduleToAfir.cpp`'s `NodeOutputRole`(:792), `AppendNodeIo`(:834), `AppendTemplateNode`(:873); parameter binding: none | Classification is three lines; **the offset chain binding to the workspace parameter is missing in all three segments**, the same chain as item 4 |
| 2 | A multi-stage plan's tiling_key has three naming schemes | 3.9, plus the third scheme `GenKernelEntry.cpp:237` assembles itself | |
| 3 | ~~`ascendc.need_sync_all` has consumers but no producer~~ **Closed (2026-09-24)** | The producer added at `AFIRKernelBodySignature.cpp`'s `markNeedSyncAll`, with the criterion sourced from legacy's `codegen/codegen_kernel.cpp:2748` (`has_workspace_node && non-last stage`); the consumer `GenKernelEntry.cpp` unchanged | Phase 1 writes workspace and phase 2 reads; without this all-core sync it is a data race. The real RCore plan now emits `AscendC::SyncAll();` in stage 0's `tiling_key` branch, same position and shape as legacy |
| 4 | The workspace offset's kernel-side reading is missing | 3.8; plan in [2026-09-23-mlir-workspace-offset-chain-design_en.md](2026-09-23-mlir-workspace-offset-chain-design_en.md) | The same chain as item 1: representation + binding + reading |

**S0's conclusion was "the AFIR-level corpus cannot be pinned today"**: the RCore plan produces no AFIR module, so the lit layer has no input to
pin. Today only the scheduler-side phase 2 graph above can be pinned. Getting AFIR-level corpus requires doing item 1 first.

## Security Check

Item by item per `编码红线.md`:

| Red line | Conclusion |
|---|---|
| 1 Hardcoded sensitive info | None. No new keys, accounts, or public addresses |
| 2 External input as index/length | extent and count continue to come from validated descriptor / tiling SSA values; `plan.last.axes.size()` is a local container length |
| 3 Integer overflow | Not one of `alignUp` / `multiplyChecked`'s `mulsi_extended` + `cf.assert` checks dropped; all new multiplications go through these two helpers, never bare `muli` |
| 4 Resource release | The ownership and lifetime of LocalTensor / scratch / queue / workspace unchanged |
| 5 Memory allocation | No new allocations |
| 6 Undefined behavior | No pointer arithmetic, no evaluation-order dependencies |
| 7 Scope expansion | 3.4's group-A tail-block problem **recorded only, not modified** |
| GA-1 API/ABI | No exported API, struct layout, or enum value changes |
| GA-2 Hardcoded chip types | None. Capability still goes through `TargetProfile` / execution spec |
| GA-3 Graph-rewrite equivalence | No AFIR data/control edges added or removed; only the legal RA's AscendC op sequence changes |
| GA-4 Pass ordering | No new passes, no reordering |
| GA-5 Rewrite determinism | The pattern mapping is a deterministic enum branch; axis groups come from `ReducePlan`'s ordered `SmallVector`, with no reliance on unordered containers or pointer order |
| GA-6 Hot-path logging | No new logging |
| GA-7 Runtime lifetime | No new `rt*` / `aclrt*` calls |
| GA-8 Non-open APIs | None |

Two **necessary safety fixes**: RA not emitting `ReduceInit` prevents out-of-bounds writes; RA's `srcShape` outer dimension taking R's
actual rather than nominal prevents garbage rows being read into the sum.

## Compatibility Check

- AR: the lowering IR, generated kernel text, and E2E numerics **must be byte-for-byte unchanged**, verified with the 44-artifact diff.
- RA: from explicit compile-time rejection to constrained support — the expected change of this requirement.
- RA with multiple R axes, non-f32, non-UB, and unavailable targets: behavior unchanged, still rejected.
- No script parameter, configuration, installation directory, dynamic library symbol, Python package, or run package changes.
- `reduce_sum.tensor_ar_ra`'s name unchanged; after opening, name and reality agree.
- RCore plan selection stays as-is; RA cases passing does not justify claiming the templates are usable as a whole.

## Test Design

### Test Boundary

| Layer | Entry | Verification target |
|---|---|---|
| ReducePlan UT | `AFIRDialectTest --gtest_filter='ReducePlanTest.*'` | RA judgment, group-R axis count, illegal layouts |
| lowering lit | `af-opt --afir-kernel-body-signature --afir-to-ascendc-pipeline` | layout, the two srcShape terms' sources, ReduceInit's presence, the accumulation count's source |
| CPU E2E | `check-e2e-cpu` | RA numerics, R/A tail blocks, cross-tile accumulation, the scratch size chain |
| Artifact diff | Generated kernel snapshot comparison | AR 44/44 byte-for-byte unchanged |
| bridge integration | Real RCore phase 2 artifacts | `[Rm, A]` can enter RA lowering |
| NPU E2E | A real 910B machine | Real device numerics and API behavior |

No mocking of ReduceSum numerics; CPU E2E uses the existing tikicpulib. Plan-layer UTs continue with `parseSourceString`.

### Test Case Design

| Test category | Key test item | Test method | Case type |
|---|---|---|---|
| Prerequisite | **Does the scheduler produce RA for "reduced first dimension"** | Dump AFIR and check whether the first term of `afir.sum` destination's `vectorized_strides` is `"0"` | Probe (S0, see 6.1) |
| Function | RA lowering emits no `ReduceInit` or its barrier | FileCheck `CHECK-NOT` and op order | lit |
| Function | RA emits `layout = RA` | Check `ReduceSum2DL2Op`'s layout attribute | lit |
| Function | RA's `srcShape` outer term from R's actual, inner term from the aligned A nominal | Take an R ≠ A shape, pin both terms' SSA sources | lit |
| Function | RA's accumulation count from `align(A_actual)` not R | Same shape, pin `DataCopyL2` / `AddL2`'s count source | lit |
| Function | R tail block `[37, 16]` reduce axis 0 | Compare against the host reference | CPU E2E |
| Function | A tail block `[32, 17]` reduce axis 0 | Verify the inner-dimension padding does not pollute the valid output | CPU E2E |
| Function | R/A double tail block `[37, 17]` reduce axis 0 | Combined boundary | CPU E2E |
| Function | Multiple R tiles (R large enough to need cross-round accumulation) | Numerics correct after first-round Copy and subsequent Adds | CPU E2E |
| Function | RCore phase 2 `[Rm, A] -> [1, A]` | The scheduler's real artifact enters the lowering | Integration + lit |
| Exception | RA + two axes in group R taking a tail block (rows not contiguous) | Still reports `UnsupportedShape`; contiguous multi-axis R is accepted since 2026-12-08 (see 3.3 follow-up) | UT + lit |
| Exception | Both dimensions reduced / both retained | `buildReducePlan` failure (existing case) | UT |
| Exception | Non-f32, non-UB, insufficient scratch | Keep the existing reason | UT/lit |
| Probe | **Two A axes + an inner axis with a tail block** | Compare against the host reference; failing confirms 3.4 is a pre-existing defect | CPU E2E |
| Regression | `load_sum_store_ra_agap_64x32x5` / `_64x8x5` | The previous row's probe **was confirmed a defect on 2026-10-02 and fixed** (see 3.4); originally recorded as "AR", which was wrong — the defect holds only under RA | CPU E2E |
| Compatibility | AR `16x32` / `16x37` / `17x32` / ARAR case0~3 | Existing lit and E2E all green | lit/E2E |
| Compatibility | AR artifacts byte-for-byte unchanged | 44 `kernel.cpp` + `autofuse_tiling_data.h` diffs | Snapshot comparison |
| Performance | RA kernel has no `ReduceInit` | Compare the generated kernel's instruction sequence | lit |

### Test Commands

```bash
# Enter the container (the local dev environment)
AF_CANN_VOLUME=af-cann-910 ./autofuse/mlir/scripts/enter_dev_container.sh bash -lc '<cmd>'

# 0) Fool-proofing: a container killed midway leaves 0-byte .o/.a files masquerading as fresh
find /workspace/build \( -name "*.o" -o -name "*.a" \) -size 0 -delete

# 1) ReducePlan targeted UT
cmake --build /workspace/build --target AFIRDialectTest -j 8
/workspace/build/autofuse/mlir/test/ut/dialect/AFIRDialectTest --gtest_filter='ReducePlanTest.*'

# 2) Full UT
cmake --build /workspace/build --target check-ut -j 8

# 3) lit (must point at the build tree; pointing at the source tree raises AttributeError)
cmake --build /workspace/build --target af-opt -j 8
llvm-lit -sv /workspace/build/autofuse/mlir/test/lit

# 4) CPU E2E (lit is not in ctest; both must run)
cmake --build /workspace/build --target check-e2e-cpu -j 8
ctest --test-dir /workspace/build/autofuse/mlir

# 5) S0 probe: dump each pass's MLIR, confirming whether afir.sum's destination's first
#    vectorized_stride is "0"
AUTOFUSE_DFX_FLAGS="--codegen_compile_debug=true;--debug_dir=/workspace/ra_probe" \
  <run the load_sum_store generation stage>
```

Expected results: UT / lit / ctest / check-e2e-cpu all green, no warnings, no timeouts; AR's 44 artifacts byte-for-byte
identical to the baseline. The implementation phase must record the **actually executed commands** and the pass/fail counts; writing only "all green" is not allowed.

# 6 Implementation Plan

## 6.1 Phasing

| Phase | Content | Changes AR artifacts | Exit criterion |
|---|---|---|---|
| ~~**S0**~~ | ~~Probe: confirm whether the scheduler produces RA descriptors for "reduced first dimension"~~ | No (no code change) | **Completed (2026-09-23); conclusion in 6.3** |
| ~~**S1**~~ | ~~`materializePhysicalReduceShape` + `isSupportedReduceLayout`, with the gates still rejecting RA~~ | No | **Completed (2026-09-23), see 6.4** |
| ~~**S2**~~ | ~~Conditional `ReduceInit`, layout by pattern, gates switched to the same-source predicate~~ | No | **Completed (2026-09-23), see 6.5** |
| ~~**S3**~~ | ~~RA's CPU E2E numerical cases~~ | No | **Completed (2026-09-23), see 6.6** |
| **S4** | RCore phase 2 integration verification + NPU measurement | No | Phase 2 artifacts complete RA lowering; 910B numerics correct — **partially completed (2026-09-23), see 6.7**: the descriptor level is proven; the real phase 2 artifact was blocked by 3.9's tiling_key divergence; no device in this environment for NPU |

The value of S1 as its own phase: it is a pure refactor whose artifacts must be byte-for-byte unchanged, which separates
"the translation was written wrong" from "RA itself is broken".

## 6.2 S0's Settled Direction

The probe confirmed the scheduler naturally produces RA (6.3), so take the "low cost" branch: **S3's CPU E2E simply registers shapes on
`load_sum_store` with `reduce_axes = {0}`**, with no need to build RCore
phase 2 graphs just to produce RA. Phase 2's integration verification returns to its original place (S4), as RCore's prerequisite proof rather than the
sole source of E2E corpus.

## 6.3 The S0 Probe Conclusions (2026-09-23)

**Method**: temporarily register a `[16, 32] -> [1, 32]`, `reduce_axes = {0}` case on `load_sum_store`,
building only its `*_generator` target (not the numerical test), and dump each pass's MLIR with
`AUTOFUSE_DFX_FLAGS="--codegen_compile_debug=true;--debug_dir=…"`. The probe's three changes (`Case.cpp` axis selection, `CMakeLists.txt` registration, `Reduce.cpp` gate short-circuit) were all
rolled back after the conclusions, verified byte-for-byte identical to HEAD.

### Conclusion 1: The Scheduler Naturally Produces RA

The `afir.sum` descriptor in `00_afir-kernel-body-signature.mlir`:

| Side | `vectorized_axis` | `vectorized_strides` |
|---|---|---|
| `destination_descs` | `[5, 3]` | `[<"0">, <"1">]` |
| `operand_descs` | `[5, 3]` | `[<"(8 * Ceiling((Rational(1 , 8) * z1t_size)))">, <"1">]` |

The destination's first term being `"0"` → `startsReduced` → `ReducePattern::RA`. And **groups A and R each have exactly
one axis** (`first.axes = [3]`, `last.axes = [5]`), landing exactly within 3.3's restriction — this phase's single-R-axis
restriction does not block the real corpus.

### Conclusion 2: RA's Entire Blocker Is Those Two Gates

- Without changing any code: `error: 'afir.sum' op has no supported Ascend implementation`,
  with `afir.sum` in `06_ascend-select-implementation.mlir` unmarked with an implementation.
- **Only** short-circuiting `Reduce.cpp`'s two `pattern != afir::ReducePattern::AR` checks and touching nothing else:
  code generation **passes** (the generator case `[ OK ]`).

That is, RA lacks no infrastructure: `buildReducePlan`, scratch allocation (the dump's `afir.sum` carries
`scratch(%57, %59)`, two blocks), axis value materialization, and the printer are all ready-made.

### Conclusion 3: The (Wrong) Kernel after the Gates Open Confirms 3.2's Three Predictions Item by Item

```cpp
ReduceInit<float, kReduceOpSum, true>(v130, v108, v132, v138, v114);   // (1) should not be emitted
AscendC::PipeBarrier<PIPE_V>();
uint32_t v143_reduce_shape[] = {v144, v145};                            // (3) the two terms swapped
AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(         // (2) wrong layout
    v143, v130, v81, v143_reduce_shape, true);
```

The two `srcShape` terms' sources, traced down the SSA:

| Value | Definition | What it is |
|---|---|---|
| `v144 = (int32)v108` | `v108 = v107 ? v14 : v85` (tail-block selection) | **A_actual** |
| `v145 = (int32)v132` | `v131 = (v18 + 7) / 8`, `v132 = v131 * 8` | **align(R_nominal)** |

Exactly "AR's formula applied to RA's layout": it gives `{A_actual, align(R_nominal)}`, while RA wants
`{R_actual, align(A_nominal)}`. The 32B alignment also landed on R, while RA's physical innermost axis is A.

### Conclusion 4: The Accumulation Count Already Takes Semantic A, Confirming Functional Requirement 3 Needs No Code

> **2026-10-02 note**: this conclusion's title first draft read "the accumulation count is already correct", **which overstated it**. The S0 probe only
> proved the count takes semantic A rather than the physical outer dimension R, which still holds; it did not cover the case of group A having
> more than one axis, where the destination's A slots are strided and `align(Π A_actual)` misses a few rows at each tile's tail.
> The probe's `[37, 16]` has a single A axis, and happens not to reach it. See 3.4 for the defect, fixed on 2026-10-02.

```cpp
uint32_t v147 = (v108 + 8 - 1) / 8;   // v108 = A_actual
uint32_t v148 = v147 * 8;             // align(A_actual)
int32_t  v153 = (int32_t)v148;
if (v146) { AscendC::DataCopy(v110, v143, v153); }
else      { AscendC::Add(v110, v110, v143, v153); }
```

The count takes `align(A_actual)`, unrelated to R — after S4 changed `firstActual` to be materialized from the semantic A axis group,
this holds for RA naturally. The first draft's Functional Requirement 3 ("cross-tile accumulation along the A dimension") is **confirmed retired**, leaving only
a parameter rename.

## 6.4 The S1 Implementation Record (2026-09-23)

**What changed** (only the one file `Reduce.cpp`, +106 / -47):

- Added `isSupportedReduceLayout(const ReducePlan &)`, **whose semantics this phase are still `pattern == AR`**,
  with both the capability query and the rewrite switched to call it — first doing the structural "same source" thing, so S2 only needs to change this function's body.
- Added `PhysicalReduceShape` and `materializePhysicalReduceShape`, converging the previously scattered
  `firstActual` / `last` / `lastActual` / `innerActual` in the rewrite body into the four **physical** quantities
  `outerActual` / `innerFootprint` / `innerActualFootprint` / `innermostInnerActual`, plus one **semantic** quantity `resultActual`.
- `emitAccumulation`'s parameter renamed from `firstActual` to `resultActual` (renamed again to `resultSpan` on 2026-10-02 with 3.4's fix).
- Two outdated comment blocks rewritten: the original comment said "the accumulation count takes `first_actual`, which comes from `blockCount`,
  the tile's physical outer dimension" — no longer true after S4; the count is already semantic A.

**The two anchors guaranteeing AR stays byte-for-byte unchanged**:

1. The materialization order follows the **physical** outer/inner rather than semantic A/R. Under AR the outer group is the first group, so `materializeScheduledAxisExtents`
   's two call order matches the pre-change order exactly, and the emitted expression IR therefore corresponds one to one.
2. Under AR, `resultActual` **reuses** the `outerActual` SSA value without re-running `multiplyAll`.
   Recomputing would add a run of equivalent `arith.muli`, and the artifact would no longer be byte-for-byte identical.

**Verification**:

| Item | Result |
|---|---|
| `AFIRToAscendC` compilation | Passed, no warnings |
| **AR artifact diff** | **44 / 44 byte-for-byte unchanged** (22 cases × `kernel.cpp` + `autofuse_tiling_data.h`) |
| `make check-e2e-cpu` | rc=0, no FAILED |
| `make check-ut` | rc=0, no FAILED |
| lit | 125 / 125 |
| `ctest --test-dir build/autofuse/mlir` | 33 / 33 |

**The one thing only S2 eliminates**: `materializePhysicalReduceShape`'s `if (!isAR)` branch
(RA's `resultActual` separately `multiplyAll`ed) is currently unreachable — the gates keep RA out. That is phasing's
cost and also its value: S1 is pure structure with provably unchanged artifacts, and S2 leaves only three behavior changes (the gate condition,
ReduceInit's emission condition, the layout mapping), so the two kinds of risk never mix in one diff.

## 6.5 The S2 Implementation Record (2026-09-23)

**Three behavior changes** (`Reduce.cpp`):

1. `isSupportedReduceLayout`'s body changed from `pattern == AR` to
   `pattern == AR || last.axes.size() == 1`. S1 had already merged both gates onto this one predicate, so opening
   RA touched only this line.
2. `ReduceInit` and the `PIPE_V` barrier after it are emitted only under AR.
3. `layout` selected by `pattern`.

**One correction S1 did not foresee**: `innerActualFootprint` / `innermostInnerActual` are needed only by AR's
`ReduceInit`, but they are materialized by `alignUp` / `multiplyChecked`, and these two helpers drag in
`cf.assert` — **side effects, which DCE cannot remove**. With RA not emitting `ReduceInit`, that run becomes a per-round
wasted ceildiv + mul + two cmps + and + assert in the kernel. Changed to materialize only under AR. The dead computation was visible in the first version's
IR — found while reading the dump, not deduced.

**Tests**:

| File | Change |
|---|---|
| `test/lit/conversion/afir-to-ascendc-reduce-sum-ra.mlir` | **New positive case** |
| `test/lit/conversion/afir-to-ascendc-reduce-sum-ra-rejected.mlir` | **New negative case**: two R axes still rejected |
| `test/lit/conversion/afir-to-ascendc-reduce-sum-invalid.mlir` | **Deleted**: it pinned "RA rejected across the board", superseded by the two above |
| `test/ut/dialect/ReducePlanTest.cpp` | Added `RaWithMultipleReducedAxesStillBuildsAPlan` |

Both lit inputs are **real scheduling artifacts**, not hand-edited strides. The old `-invalid.mlir` flipped only
`vectorized_strides` without flipping `strides`, so the same axis said "reduced" in one place and "retained" in the other — for a
rejection case that is harmless (it never reaches lowering), but as a positive case it pins a shape that can never occur, so it was deleted rather than remade.

The new UT and that negative lit are paired: the capability query maps both "the plan cannot be built" and "the axis count unsupported" to
`UnsupportedShape`, indistinguishable from the diagnostic alone; the UT proves the shape's plan **can be built** (pattern RA,
`last.axes` with two axes), so the lit rejection can only come from the axis count.

The positive lit pins four things, all anchored by `#afir.axis_binding`'s axis ids, independent of SSA numbering:

| Assertion | Value |
|---|---|
| No `ascendc.reduce_init` | Covered whole-file with `--implicit-check-not` |
| `layout` | `1` (RA) |
| `srcShape` outer term | Axis 5 (R)'s **actual**, unaligned |
| `srcShape` inner term | Axis 3 (A) **nominal**'s 32B alignment |
| Accumulation count | Axis 3 (A) **actual**'s 32B alignment, **not** R (correct under a single A axis; multiple axes see 3.4) |

**Verification**:

| Item | Result |
|---|---|
| **AR artifact diff** | **44 / 44 byte-for-byte unchanged** |
| `make check-e2e-cpu` | rc=0, no FAILED |
| `make check-ut` | rc=0, no FAILED; `ReducePlanTest` 13 / 13 |
| lit | **126 / 126** (net +1 over S1's 125: two added, one deleted) |
| `ctest --test-dir build/autofuse/mlir` | 33 / 33 |

**Not yet verified**: RA's **numerics**. lit only proves the emitted ops and parameter sources are right, not that it computes right. That is S3's
(CPU E2E) and S4's (real 910B) business, with the corresponding acceptance boxes still unchecked.

## 6.6 The S3 Implementation Record (2026-09-23)

RA's **numerical** acceptance. Before S2 only the emitted ops and parameter sources were proven right; this phase proves it computes right.

**Three cases** (all under `test/e2e/cpu/cases/load_sum_store/`, via CPU tikicpulib):

| Case | Shape | Boundary pressed |
|---|---|---|
| `load_sum_store_ra_37x16` | `[37, 16] -> [1, 16]` | R tail block |
| `load_sum_store_ra_32x17` | `[32, 17] -> [1, 17]` | A tail block (A=17 not 32B aligned) |
| `load_sum_store_ra_37x17` | `[37, 17] -> [1, 17]` | R / A double tail block |

All three measured reaching cross-round accumulation (one `DataCopy` / one `Add` each in the generated kernels), so the design's separately listed
"multiple R tiles" needs no fourth case — R=37 is already split into multiple tiles.

The A tail block case presses S2's least intuitive claim: RA emits no `ReduceInit`, so the slots padded out along A hold
**uninitialized garbage**, relying on "they only produce extra result slots, ultimately not Stored back to GM". If this case's
numerics were wrong, that claim would be wrong.

**The reduction axis's selection adds no registration parameter**, being decided by the existing `OUTPUT_SHAPE`: `[M, 1]` reduces the last
dimension (`[A, R]`, AR), and `[1, N]` reduces the first dimension (`[R, A]`, RA). The graph building (`Case.cpp`) and the reference implementation
(`KernelTest.cpp`) read the same source and cannot diverge.

**One assertion strengthened along the way**: `CheckGeneratedKernel` originally unconditionally required the generated kernel to inline
`reduce_init.h` — an AR-only thing. Now split by the same criterion: the AR path stays as-is, while the RA path asserts in reverse that the kernel has
**no** `ReduceInit<`, with both paths additionally checking that the `Pattern::Reduce::{AR,RA}` template
argument matches the registered output shape. This assertion blocked all three RA cases on its first run, proving it effective.

**Verification**:

| Item | Result |
|---|---|
| The three RA cases' numerics | All passed |
| RA kernel form measured | `Pattern::Reduce::RA`, `ReduceInit` count 0, with Copy/Add accumulation |
| **AR baseline diff** | **44 / 44 byte-for-byte unchanged** |
| `make check-e2e-cpu` | rc=0, no FAILED, 32 cases passing |
| `make check-ut` | rc=0, no FAILED |
| lit | 126 / 126 |
| `ctest --test-dir build/autofuse/mlir` | **36 / 36** (3 more than S2's 33) |

**Still unverified**: 910B real-device numerics and device compilation (S4), and the integration verification of real RCore phase 2 artifacts entering
RA lowering. CPU E2E uses tikicpulib's software simulation and cannot substitute for the real machine.

## 6.7 The S4 Implementation Record (2026-09-23)

S4's two halves **did not** complete per the original plan, for different reasons, neither RA's own fault. Item by item below: how far it got,
what blocked it, and what fallback evidence was provided.

### What worked: the descriptor-level phase 2 prerequisite proof

Added the UT `ReducePlanTest.PhaseTwoDescriptorIsRaWithASingleReducedAxis`. Its input was not captured by running but **copied from the code that constructs phase 2** —
`optimize/task_generator/reduce_schedule_case_generator.cpp`'s `RMulticorePhase2Graph`:

| Source | Content |
|---|---|
| `CreateVarAxis()` (`:924`) | Builds two axes: `Rm` (id 0, size `Rm_org_size`), `A` (id 1, size `A_org_size`) |
| `CompleteNodeAttr(..., before_reduce=true)` (`:940`) | `strides = {A_org_size, 1}`, `repeats = {Rm_org_size, A_org_size}` |
| Same, `before_reduce=false` | `strides = {0, 1}`, `repeats = {1, A_org_size}` |

The reduced dimension is always the **first** dimension `Rm`, and always **only one**. So phase 2 is not "happens to possibly be RA" — by construction it
can only be RA, and necessarily falls in this phase's opened "single R axis" scope (3.3). The UT asserts `pattern == RA`,
`last.axes == {0}`, `first.axes == {1}` — and `last.axes.size() == 1` is exactly `Reduce.cpp`
's `isSupportedReduceLayout` criterion for admitting RA.

`vectorized_*` does not exist when phase 2's construction completes (produced by later tiling), so the UT fills it as a fully vectorized two-axis
UB tensor per the unsplit 2D form. This part is a **rebuild**, not a capture, as the UT's comment states.

The lowering side (`layout = RA`, no `ReduceInit`) is pinned by
`test/lit/conversion/afir-to-ascendc-reduce-sum-ra.mlir`, whose input is a real scheduling artifact's `[R, A]`, the same shape as phase 2. No hand-built "phase 2 shape"
lit was made — hand-building a scheduling artifact that never ran is exactly why this design's opening deleted that invalid negative case.

### What did not work, part 1: the real phase 2 artifact cannot enter the lowering

Not "the scheduler does not produce RCore". With a temporarily registered large-R case (`[8192, 128] -> [1, 128]`, deleted after probing),
opening the `AUTOFUSE_DFX_FLAGS` dump shows the complete RCore chain:

```
ascgraph_00008_..._r_multicore_phase_2_graph_phase2graph_construct_0.txt
ascgraph_00012_..._r_multicore_phase_1_graph_B1Y1R0_AfterDoTiling_0.txt
ascgraph_00014_..._r_multicore_phase_2_graph_B0Y1R0_AfterDoTiling_0.txt
ascgraph_00016_..._r_multicore_phase_1_graph_B1Y1R0_S1G0C0_AutoFuseAfterOptimize_0.txt
ascgraph_00017_..._r_multicore_phase_2_graph_B0Y1R0_S1G1C0_AutoFuseAfterOptimize_0.txt
```

Phase 1 / phase 2 both completed scheduling and tiling and entered the final result, and the MLIR side can list it as plan 1.
`AUTOFUSE_DFX_FLAGS="--force_schedule_result=1"` fails earlier, unrelated to reduce lowering; details in **3.9**: ATT and MLIR
each have a naming scheme for "what a multi-stage plan's tiling_key is called", so the cross-validation errors out and the AFIR module is never
constructed. Fixing it means touching the tiling schema's naming convention; recorded only per red line 7.

Historical conclusion (superseded): at the time "the real RCore phase 2 artifact completing RA lowering" was unreachable,
its prerequisite not being RA but 3.9. The acceptance box stayed unchecked.

### Historical unfinished item 2: the real 910B machine (completed later)

No NPU in this environment: `/dev/davinci*` does not exist, `npu-smi` is not in PATH, and `/usr/local/Ascend/driver` does not exist.
The NPU numerics and device compilation acceptance boxes stayed unchecked, to be filled in an environment with a card.

### A probe methodology correction along the way (affecting this phase's earlier readings)

Running `MlirE2eCpu_*_generator` bare directly is **wrong** and yields false conclusions. It must carry the two things ctest provides
(exactly how the custom command at `test/e2e/cpu/AddCpuCase.cmake:173-181` invokes it):

- `AF_ENABLE_MLIR_CODEGEN=1` — without it codegen returns failure immediately, looking like "this plan does not exist";
- ctest's `LD_LIBRARY_PATH` (that long string in `build/.../CTestTestfile.cmake`, with **the
  repo-built `libaihac_codegen.so` etc. listed first**). The container's default `LD_LIBRARY_PATH` lets CANN 9.2.0's preinstalled
  `/usr/local/Ascend/cann-9.2.0/lib64/libaihac_codegen.so` (the 2026-02 release build) win,
  and mixing it with the repo headers segfaults inside `Optimizer::Optimize` — presenting as "some shapes crash on run",
  easily misread as a scheduler defect.

The correct bare-run posture:

```bash
D=/workspace/build/autofuse/mlir/test/e2e/cpu/cases/<suite>
LP=$(grep -oE 'LD_LIBRARY_PATH=[^"]*' $D/CTestTestfile.cmake | head -1 | cut -d= -f2-)
cd $D/generated/<case>
AF_ENABLE_MLIR_CODEGEN=1 LD_LIBRARY_PATH=$LP \
  AUTOFUSE_DFX_FLAGS="--force_schedule_result=1" \
  $D/MlirE2eCpu_<case>_generator
```

Add `ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=2` to see diagnostics — `PrepareMlirCandidates`
's failure reason goes only to `GELOGW`, invisible with logging off.

### Verification

| Item | Result |
|---|---|
| `AFIRDialectTest` (including the new phase 2 UT) | Passed |
| The new case run targeted | `PhaseTwoDescriptorIsRaWithASingleReducedAxis` OK |

This phase added only one UT and touched no product code, so AR artifacts are unaffected.

# Acceptance Criteria

- [x] The S0 probe has a clear conclusion recorded in this document (see 6.3).
- [x] A legal 2D f32 RA (one axis in group R) returns supported at the capability stage.
- [x] RA lowering emits `layout = RA`, with no `ReduceInit` or its `PIPE_V` barrier before `ReduceSum`.
- [x] RA's `srcShape` is `{Π R_actual, align(A_inner_nominal) × Π A_outer_nominal}`, with
      both terms' SSA sources pinned by lit (this phase restricts group R to one axis and the corpus's group A also has one axis, so the
      multiplication part of the formula is not yet covered by a case).
- [x] RA's cross-tile Copy/Add count comes from `align(Π A_actual)`, not from R.
- [x] RA with more than one axis in group R still returns `UnsupportedShape`, pinned by one UT and one lit each.
- [x] `[37,16]`, `[32,17]`, `[37,17]`, and multiple-R-tile CPU E2E numerics correct (all three cases reach cross-round accumulation).
- [x] Phase 2's descriptor is judged RA with exactly one R axis, pinned by the UT
      `PhaseTwoDescriptorIsRaWithASingleReducedAxis` (input rebuilt per `RMulticorePhase2Graph`
      's construction code, see 6.7).
- [x] A real RCore phase 2 `[Rm, A]` artifact can complete RA lowering (covering only lowering; workspace
      addressing is in 3.8 and not guaranteed by this item).
      — The first draft recorded "not achievable this phase", with the prerequisite being 3.9's tiling_key naming divergence; **that prerequisite and 3.10's
      `Workspace` node were both removed by earlier commits, and this item was re-verified passing on 2026-10-02**:
      `conversion/afir-to-ascendc-reduce-rcore.mlir` pins both stages using `load_sum_store_rcore_ar_8x1024`'s
      real plan 1 dump, where stage 1 (phase 2) is exactly RA over `[Rm, A]`
      (`layout = 1`, and **no** `ReduceInit`); numerics covered by the two CPU E2Es `load_sum_store_rcore_{ar,ra}` and 3/3 each of the real 910B `rcore_ar` / `rcore_ra`. See 3.10's retest note.
- [x] At least one 910B NPU RA case numerically correct, with device compilation passing.
      — **Completed on the real 910B on 2026-10-02**: `test/e2e/npu/reduce_template_matrix.py`'s
      `--form ra` (pinning plan 0 = RCommon) passed all three: `(37,16)` R tail block, `(32,17)` A tail block, and
      `(37,17)` with tail blocks on both sides. `--form ara` (pinning plan 3 = AllLoad)'s `(4,32,8)` also passed,
      that one being the first real-device corpus of **group-A multiplication** under RA.
- [x] AR's existing lit / UT / CPU E2E all green, **44 artifacts byte-for-byte unchanged** (measured in S3, see 6.6).
- [x] 3.4's "inner A axis with tail block" probe case has a clear conclusion: **failed, a real defect**, holding only under RA
      (the first draft recorded it as AR, wrongly). Not filed as a ticket — fixed on the spot per "one tracked blocker per commit", see 3.4; regression cases
      `load_sum_store_ra_agap_64x32x5` / `_64x8x5`.
- [x] No ABI, TilingData schema, or packaging path changes; no new logging or runtime calls.
- [x] The "RA is rejected" comments in `ReducePlan.h` and `Reduce.cpp` are rewritten;
      `2026-09-20-two-dim-transfer-addressing-design.md`'s S5 items 7/8 rewritten as new blockers
      (910B / RCore tiling_key / AllLoad), with RA no longer listed among them. **2026-10-01 note**: AllLoad turned out to compile as-is,
      was cleared from the blockers, and along the way supplied this document's 3.3 `srcShape` formula with its first **group-A multiplication** corpus
      (3D ARA, see [the AllLoad template design](2026-10-01-afir-reduce-allload-template-design_en.md)).

### Design Document Check Results

- [x] Cross-feature impact: checked item by item per `cross_feature_check.md`; affects Autofuse Codegen/Backend,
      AscendC API emission, graph-optimization inputs, and tests, and does not affect SuperKernel, Python/C++ bindings, or packaging.
- [x] Coding red lines: checked item by item per `编码红线.md` (see the "Security Check" table). Highlights: all new multiplications go through
      `multiplyChecked` / `alignUp`'s overflow checks; 3.4's pre-existing problem recorded only per red line 7, not fixed casually.
- [x] Test design: includes the S0 probe, ReducePlan UT, positive/negative lit, CPU E2E numerics, byte-for-byte AR artifact diffs,
      RCore phase 2 integration, and NPU verification.
- [x] Performance evaluation: AR's instruction sequence byte-for-byte unchanged; RA saves one `ReduceInit` and one barrier; no new movement,
      launches, or logging.
