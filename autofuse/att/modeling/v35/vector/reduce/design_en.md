# Introduction

## Purpose

Make the RA Reduce estimates of ATT for symbolic inner axes consistent with the branch selection of production `ReduceRAImpl`. This document targets ATT model maintainers.

## Scope

This change modifies the formula dispatch of the v35 normal aligned RA Reduce and reuses the existing concat, less-than-VL and over-VL formulas and coefficients. It does not change the device Reduce implementation, the Codegen templates, the VF instruction accounting or the shared head cost.

# Overview

## Software Overview

### Project Description

When ATT constructs estimates, the tile inner axis of a static input can also be symbolic. Previously this path used the over-VL formula directly, while the device might actually execute concat. This raised the estimates of small-inner-axis RA candidates and affected the default solution selection.

### Product Environment Description

This change belongs to the Autofuse v35 ATT and reuses the existing expressions, parameter tables and the CANN AscendC Reduce. External APIs, ABI, installation and package layout are unchanged.

## Software Functions

The dispatch selects the existing cost branches by the resolved actual inner axis A, keeping the static and symbolic descriptors consistent.

## Design Constraints

There is no special case on device total core counts, cases or network names; VEC is not compensated with MTE2/MTE3 deviation; only bounded conditional expressions are added.

## Assumptions and Dependencies

Production `reduce_common_ra_reuse_align_3510_impl.h::ReduceRAImpl` uses `REGULAR_FOLD_NUM=2`, and the normal VL is decided by the dtype. If the production boundary changes, synchronize the model and the boundary tests accordingly.

# Requirements Analysis and Design

## Overall Description

The symbolic-A branch of `BuildRaNormalAlignedCost` reuses `SelectByLessEqual` and establishes the same judgment chain as constant A.

## Functional Requirements

### Functional Requirement 1: symbolic inner-axis dispatch

1. Description: concat for A≤VL/2 or A>65535; less-than-VL for VL/2<A≤VL; over-VL for the rest.
2. Input: the dtype, reduce_extent, inner_extent and reuse_source of normal aligned RA. The existing positive-dimension contract is kept.
3. Processing: compute the three existing branches first and then generate the three conditional expressions. Errors keep returning through `GE_ASSERT_SUCCESS`, with no silent swallowing.
4. Output: the AIV_VEC estimate and a bounded ternary table. The constant path, other Reduce paths and the parameters keep their original values.

## Non-functional Requirements

### Maintainability

The existing branches and helpers are reused, with no second instruction model or naming table. The semantic names of device templates follow the existing classification, because the production APIs and the actual strategies are unchanged.

### Testability

The [cases](cases.csv) fix the dtype, reuse and both sides of the thresholds; they verify, separately, symbolic A against constant A, and symbolic R/A against symbolic R with constant A.

### Portability

Only the v35 model; other platforms are not modified. The existing C++ and expression APIs are used, with no new build dependency.

### Reliability

There are no new resources or shared states. The estimate expressions of unselected branches are maintained by the existing generator, and the construction complexity is constant.

### Cross-feature Impact

| Scenario | Applicability and conclusion |
| --- | --- |
| SuperKernel Python / C++ / AOT | Not applicable; the source code and APIs are unchanged |
| Autofuse graph optimization | Not applicable; no graph rewrite |
| Autofuse Codegen/Backend | Applicable; the generated Host cost dispatch changes, while device templates and naming are unchanged |
| AscendC / Runtime | Not applicable; no new call, synchronization or resource |
| Python/C++ bindings | Not applicable; the APIs are unchanged |
| Build and packaging | Not applicable; the artifact layout and dependencies are unchanged |
| Tests and coverage | Applicable; model UTs and default solution selection verification |
| Performance and logging | Applicable; 3 conditions are added per symbolic RA, with no new solving or logging |
| Compatibility | Applicable; the default ordering changes to the correct branch, while ABI/API is unchanged |

## Performance

### Compile Time

3 conditions are generated per symbolic RA, reusing the existing cost functions, with no graph traversal or extra candidate solving. For the Host first-hit and cache-hit timings and the comparison of generated artifacts, see the [companion validation report](../../mte2/load/results/dense-bulk-v1/report_en.md#impact-screening-and-engineering-performance).

### Execution Performance

No device instruction is added. The new default of transpose+Softmax selects the PGO case1/1/4 combination; the actual tile and core count may differ from PGO. The related Load calibration has separate independent data, and not all of its benefit is attributed to this fix.

### Memory and Artifact Size

Only bounded Host expressions; the device source code and ABI layout are unchanged, and no runtime cache or logging is added.

## API Design

### New/Changed API Description

No external API is added; the signature of the internal `BuildRaNormalAlignedCost` is unchanged, and failures return the original af::Status.

### API Checklist

| Item | Sub-item | Involved | Notes |
| --- | --- | --- | --- |
| API description | API review | No | No API is added |
| API description | Supplementary documentation | Yes | This design and the cases |
| API compatibility | Behavior compatibility | Yes | Wrong estimates are corrected; the constant path is unchanged |
| API compatibility | ABI/API | No | No layout or signature change |
| API constraints | Failure error reporting | No | The original status propagation is kept |
| API testing | Independent cases | Yes | UTs for threshold and symbolic equivalence |

## Software Design

### Key Data Structures

`PerfOutputInfo.ternary_ops` is reused; its lifecycle is managed by the existing generator, with no new member.

### Key Technique/Algorithm

```mermaid
flowchart TD
  A[symbolic inner axis A] --> B{A > 65535?}
  B -- yes --> C[existing concat cost]
  B -- no --> D{A ≤ VL/2?}
  D -- yes --> C
  D -- no --> E{A ≤ VL?}
  E -- yes --> F[existing less-than-VL cost]
  E -- no --> G[existing over-VL cost]
```

### Flow Design

Build the model → generate conditions by A → solve the costs → select the default. Constant A keeps the original code, and out-of-domain APIs keep the original entry; no device implementation rollback is needed.

### Changes to Submodules

`reduce_api_perf_v2.cpp` adds the symbolic dispatch; `test_reduce_min_max_api_perf_v2.cpp` covers the rule. The original BF16 test no longer forbids 1/64 at any position of the formulas: a valid concat fold can legitimately simplify to that value, so the test instead checks that the BF16 and FP16 branches agree numerically.

### Error Handling

#### System Errors

No new memory, file or runtime call; the model-construction status propagation is kept.

#### API Errors

No new error code is added, and the original model input contract is unchanged.

## Security Check

Checked against the coding red lines: no sensitive information, external indices, new memory offsets, division by zero or asynchronous lifetimes; no ABI or graph-rewrite risk. The constant thresholds are the same as the device implementation, and no core-count or address special case is introduced.

## Compatibility Check

Shared scripts, installation paths, configuration and device APIs all keep the original conventions. The model only fixes the symbolic dispatch of the v35 normal aligned RA.

## Test Design

### Test Boundary

Real NodeDetail objects are constructed from the upper-level ReducePerf entry, and the numbers are compared after the ternary expressions are parsed; the coverage spans F32/F16/BF16, reuse and non-reuse, and the VL/2, VL and 65535 boundaries.

### Test Case Design

| Category | Test item | Method | Type |
| --- | --- | --- | --- |
| Function | Symbolic A equivalent to constant A | Numeric evaluation; string forms are not compared | UT |
| Function | Symbolic R/A dispatch | Keep the symbolic R and compare against a fixed A | UT |
| Boundary/compatibility | Multiple dtypes, reuse, 65536 | Confirm the original device dispatch boundaries | UT |
| Performance | Default versus known PGO independent replay | Check the current package and the complete identity | On-device |
| Cross-feature | 17/48 complete identity | Recompute on Host; only changed inputs go on-device | Incremental regression |

### Test Commands

The build is limited to `-j 8`; the already-built test targets are executable as:

```bash
"$ut_binary" --gtest_filter='UTestReduceMinMaxApiPerfV2.*:UTestAscirPerfV2.*Load*:UTestAscirPerfV2.*Transpose*:UTestAscirPerfV2.*Nddma*:NddmaModelV2.*'
```

195 items passed in this round; the new symbolic-inner-axis test failed before the change. The complete results are in the companion report.

## Acceptance Criteria

The symbolic/constant dispatch UTs above pass; the real default selects the fast template and passes the precision check; the related regressions show no execution-identity change, and any change requires supplementary on-device testing. This design does not claim that the absolute estimate errors of all Reduce paths are calibrated, and it does not refit the VF coefficients from candidate profiles.

## INT64 prod AR over-VL Branch Calibration

For `Prod` AR B64 Reduce, production `reduce_prod_3510_impl.h::ReduceProdARB64ReuseSourceCompute` differs from the generic dispatch: the aligned path (`ReduceARImpl` / `ReduceARB64OverVL`) requires the inner extent to be a multiple of one physical int64 vector (32 lanes, 256 B); otherwise an inner extent of at least 32 takes `ReduceAROverVLReuseSourceUnAlignedB64`. In addition, `ReduceProd<T, RegTraitNumTwo>` lowers to serial `DeInterleave`/`Mul` folds, while the former generic tree model only charged the outer multiplication tree and underestimated this path by roughly an order of magnitude.

For reused AR B64 over-VL `Prod`, the model now uses the measured instruction-structure cost `const + rows·p_row + const_unaligned_load·load_unaligned + p_tree_mul·(tailMuls + inplaceIters + 7·mainUnits)·rows`, where `inplaceIters = ceil(tailR / 64)` and `mainUnits` is the sum of `loopRNum` over `mainTimes` rounds; aligned loads add no unaligned-load term. Constants were fitted from an isolated `ReduceProdExtend<int64_t, AR, true>` microbenchmark. The prod alignment guard uses `Mod(last, 32) == 0` rather than byte alignment; non-reuse and other dtypes keep the existing model.

The microbenchmark covers `dimA=1/2/4/8/16/32/84` and inner extents 8–15336, with train mean relative error 3.9% (max 11.5%) and independent holdout mean 3.8% (max 5.6%) (see the private archive `vector/reduce/results/int64-prod-ar-b64-v1/report.md`). For 84×168 it predicts 11063.8 cycles versus 11376.1 measured; for 84×128 it predicts 9900.8 versus 9432.2. `prod_dy_0027` now selects result0 by default and passes at 43.7 us versus 65.8 us for no_af. UT coverage is `UTestReduceMinMaxApiPerfV2.ReduceProdInt64ArB64UsesMeasuredTreeCost`.

## INT64 prod AR B64 small-R Branch Calibration

The previous over-VL calibration skipped `last<=64` (the fit script used `if last<=64: continue`), so small-R
still used the generic VF instruction table. That table sums issue throughput and takes one maximum latency,
which underestimates the serial per-row six-fold `DeInterleave`/`Mul` chain in `ReduceARLessThanVL` by about 5x.
For `tc_af_inductor_prod_0003` (`prod(int8[12,7,1024], dim=-1)`), the default two-phase RCore template
(Phase1 `a0t=42, a1t=32, a1Tt=2, block_dim=32`) measures about 9590 VEC cycles per core versus 3112.61 modeled;
the reduce node formula `28 + 21*rows` gives 910 cycles/call for `rows=42`, while the microbenchmark measures
4456.07 cycles/call. Production dispatch (`reduce_prod_3510_impl.h::ReduceProdARB64ReuseSourceCompute`) is:
`last%32==0 && last<=64` uses `ReduceARLessThanVL`; `last<32` non-multiple uses `ReduceARReuseSourceUnAlignedVF`;
`32<last<64` non-multiple uses `ReduceAROverVLReuseSourceUnAlignedB64` (`mainR=32`).

For reuse-source int64 AR Prod, the three domains are fitted linearly in rows (`dimA`):
`aligned_less = 60.99493478260882 + 102.64361739130432 * rows`,
`unaligned_less = 79.54642753623197 + 89.85769710144926 * rows`,
`unaligned_over = 112.96839130434773 + 107.07502898550727 * rows`.
The non-aligned dispatch threshold is synchronized to 32 (aligned stays 64); non-reuse, other dtypes and
`last>64` keep the existing formulas. `probe.asc` covers `dimA=1/2/4/8/16/32/42/84` and `last=8..64`;
an unfitted independent holdout (`dimA=6/12/24/48/63` in `probe_validate.asc`) gives mean 0.1%–2.0% (max 3.0%)
error; training mean is 0.1%–3.6% (max 7.6%). Evidence is in the private archive
`vector/reduce/results/int64-prod-ar-b64-small-r-v1/report.md`. After the fix, the default selection of
`tc_af_inductor_prod_0003` changes from result1 to result2 (`a0t=14, block_dim=6`), passing with PGO disabled
(TOPN=1) and an isolated cache at 5.525 us versus 7.714 us no_af (ratio 1.396). UT:
`UTestReduceMinMaxApiPerfV2.ReduceProdInt64ArB64SmallRUsesMeasuredRowCost`.
