# Overall NDDMA Model Summary

This archive describes the mathematical formulas and coefficients currently used by ATT:
a contiguous base, one-dimensional noncontiguous corrections, per-axis composition, and a two-dimensional
N_G2 specialization, a physical 1D refit, and an NG2 refit. Later calibrations replace or adjust these base costs
within their domains. See the [addition design](design_en.md) for formulas and measurements; this summary
describes base formulas and their selection relationship with the additions.

The formulas follow `BuildNddma1DResidual`, `BuildNddmaCoreCycles`, `BuildNg2Cycles`, and `BuildCalibratedNg2High` in
[nddma_model.cpp](../../../../../v35/att/api_perf_register/nddma_model.cpp).
Parameters cover `GetNddma1DParams`, `GetNddmaNg2Params`, `GetCalibrated1DParams`, and
`GetCalibratedNg2Params`. The first two sets remain active in retained branches; the physical 1D refit
must not replace their multidimensional residual coefficients.

## Actual ATT Selection

The entry is `NddmaApi -> TryNewNddmaModel -> EvaluateNddmaModel` in `ascir_api_perf_v2.cpp`.
The result is an `AIV_MTE2` cost excluding the shared pipe head; NDDMA cacheline padding and the shared head
are computed separately. CV UB fusion, invalid descriptors/dtypes,
statically nonpositive core counts or final cycles, and other rejected inputs fall back to `GetDmaPerf`.
Selection uses the effective descriptor shared with codegen, rather than raw rank.

- `BuildPhysical1DView` ignores unit axes and requires remaining axes to merge contiguously in both
  GM and UB. The innermost non-unit GM stride must not be statically zero. This selects
  `GetCalibrated1DParams` even at effective rank greater than one. All-unit descriptors do not qualify.
- Other multidimensional layouts use `GetNddma1DParams` per axis. Physical 1D refit coefficients
  are not calibrated as independent multidimensional residuals.
- NG2 requires exactly two axes not statically unit, provable `is2<is1`, and unit inner UB stride.
  A provably equal or unknown outer UB pitch versus N retains the original NG2 candidate;
  a provable inequality retains the per-axis model.
- The NG2 refit supports w=1/2/4, provable `is2=1`, `is1<M` not statically true, and k not statically <=2.
  Provably packed UB replaces the high-core branch. An unproven symbolic pitch equality adds a runtime
  `pitch==N` guard selecting the refit high-core cost or the retained estimate. Low cores retain the
  original cost. w=8 and non-unit source outer steps retain the original NG2 or per-axis model as a base
  estimate before applying the additions below.

Base model names are `NDDMA_1D_MULTICORE_V2`, `NDDMA_ND_MULTICORE_V1`,
`NDDMA_ND_MULTICORE_NG2`, and `NDDMA_ND_MULTICORE_NG2_V2`. Current ATT applies the following additions
to the high-core cost in order. Low-core costs retain base formulas; out-of-domain inputs retain their previous
estimate, and symbolic conditions use guards and ternaries.

| Order | Relationship to Base Models | Formulas, Domains, and Evidence |
| --- | --- | --- |
| 1 | For non-NG2, non-physical-1D layouts, try packed rank 3, then sparse rank 3/4 if unmatched | [Addition design](design_en.md), [calibration report](results/pr2921-d68/report_en.md) |
| 2 | Try the padded high-core fit for non-packed FP32 2D NG2 candidates; a symbolic pitch equal to N still selects the packed NG2 refit | [Addition design](design_en.md) |
| 3 | Replace qualifying small INT64 2D candidates within the measured pitch/core domain | [Addition design](design_en.md) |
| 4 | Replace qualifying FP32 narrow-source high-core costs, including unit axes normalized into physical 1D | [Narrow-source report](results/narrow-source-v1/report_en.md) |
| 5 | Add separately calibrated contention for FP32 packed 2D descriptors with direct-store structural evidence | [Direct-store design](results/direct-store-v1/design_en.md), [report](results/direct-store-v1/report_en.md) |

`EvaluateNddmaModel` defines the complete dispatch order. Addition names and conditions are in the linked designs.
`NDDMA_RUNTIME_DISPATCH[match|else]` preserves symbolic branch identities; raw rank or an old model name alone
does not identify the final formula.

## Inputs and Units

| Symbol | Meaning |
| --- | --- |
| `w` | Element size; 1/2/4/8 bytes use B8/B16/B32/B64, with shared coefficients for equal sizes |
| `k` | block_dim |
| `B` | Logical bytes per core per call |
| `is/os` | GM/UB strides in elements |
| `ls_j` | Model-axis length; j=0 is innermost |
| `N_1'` | One-dimensional correction excluding Base |

Predictions are cycles per core per call, not kernel wall-clock time. Compare measurements using:

```text
actual_cycles = aiv_total_cycles * normalized(aiv_mte2_ratio) / k / repeat
B = logical_total_bytes / k
```

## Contiguous Base

```text
N_base(B,k) = B/T_1+H_1, k<=2
N_base(B,k) = B/T_2+H_2, k>2
```

T is bytes/cycle and H is cycles. The [baseline record](one_dimensional/baseline_en.md#current-parameters)
contains parameters and experimental planning. Physical 1D uses `calibrated_physical_1d` in
`parameters.json`; multidimensional and retained NG2 branches use its top-level `parameter_groups`.
The NG2 refit high-core cost predicts the whole API and does not add Base.

## One-Dimensional Corrections

```text
s = min(is*w,128)
q = min(1,os-1)
N_G  = (a1+a2*B)*s
N_GU = ((b1+b2*s)+(b3+b4*s)*B)*q
rho  = (c1+c2*s)+q*(c3+c4*s)

N_1'(B,is,os,k) = N_G+N_GU,        k<=2
N_1'(B,is,os,k) = (N_G+N_GU)*rho,  k>2
N_1 = N_base+N_1'
```

The formulas use nonnegative input and positive output strides. At is=0, s=0; broadcast accuracy still
requires independent validation. The [parameter table](one_dimensional/stride_multicore_en.md#current-parameters)
and [parameters.json](one_dimensional/parameters.json) contain Base and a1..c4. Top-level groups feed
multidimensional and retained NG2 branches; physical 1D uses independent refit groups with the same arithmetic.
The 4/8-byte low-core refits use T_1=1e30 to represent near-zero inverse bandwidth.
Multicore scaling multiplies only the correction, not Base. All-unit descriptors retain only Base.

## Per-Axis Multidimensional Model

For D=1..5 model axes, ignore unit axes and order the rest from inner to outer, retaining Base once:

```text
B = w*product_j(ls_j)
B_j = w*product_{t=j..D-1}(ls_t)
is_hat_0 = is_0
os_hat_0 = os_0

is_hat_j = abs(is_j-sum_{t<j}(ls_t*is_t))+1, j>0
os_hat_j = abs(os_j-sum_{t<j}(ls_t*os_t))+1, j>0

N_D = N_base(B,k)+sum_j N_1'(B_j,is_hat_j,os_hat_j,k)
```

Use original strides on the innermost axis, rather than forcing them to 1; outer axes use absolute
differences plus 1. This base per-axis formula has no extra scaling coefficient. Qualifying packed/sparse rank 3/4
calibrations replace or scale high-core costs as described in the additions. Symbolic axes use `active_j=min(1,ls_j-1)`:
multiply residuals and prefixes by active and use raw strides for the first active axis.
A mergeable physical 1D descriptor instead uses the whole-descriptor 1D refit, without this per-axis sum.
The [multidimensional plan](multi_dimensional/axis_composition_en.md) defines inheritance validation.

## Two-Dimensional N_G2 Specialization

This retained formula remains active. Qualifying high-core refits use the next section instead.

Applicability uses the normalized effective descriptor: exactly two axes remain after statically unit
axes are excluded. For static sizes, `M>1` and `N>1`; UB output is contiguous with strides `[N,1]`,
and the GM outer stride must be provably smaller than the inner stride (`is2<is1`).
Standard contiguous input `is=[N,1]` fails this condition and uses the physical 1D branch.
Unit-axis pairs test degeneration and do not belong to the 2D specialization.
When a symbolic outer UB pitch cannot be proven equal or unequal to N, ATT retains an NG2 candidate;
this does not establish accuracy for noncontiguous UB. The N_G2 multiplier must also be positive:
a statically nonpositive value selects per-axis composition, while symbolic values use a runtime guard
between NG2 and per-axis costs.

The mathematical descriptor is `dims=[M,N]`, `input_stride=[is2,is1]`, `output_stride=[N,1]`,
with outer M and inner N:

```text
B = M*N*w
B1 = N*w
N_G2 = (g10+g11*M)*is2+g00+g01*M
N2 = N_base(B,k)+N_1'(B1,is1,1,k)*N_G2
```

Base uses total two-dimensional bytes B; the correction uses B1. These volumes are not interchangeable.
is2 is in elements, without multiplying by w or clamping at 128 B. os1=1 makes N_GU zero; at higher
core counts, the one-dimensional correction still includes rho. No extra two-dimensional multiplier is added.
This specialization and per-axis composition are separate models; do not add their corrections together.

See the [current coefficients](two_dimensional/results/report_en.md#current-n_g2-parameters)
and [ng2_model.json](two_dimensional/results/ng2_model.json) for values and inheritance.

## Refit NG2 High-Core Formula

Each `GetCalibratedNg2Params` group contains small_inner p0..p3 and large_inner q0..q3:

```text
B = M*N*w
shared = max(k-32,0)/24
gap = min(1,max(is1-M,0))
small = p0+p1*B/16384+p2*max(B-16384,0)/16384+p3*shared*B/16384
large = q0+q1*B/65536+q2*shared*B/65536+q3*shared*B/65536*gap
high_cycles = small, N*w<128
high_cycles = large, N*w>=128
```

This is the whole API cost: do not add Base, 1D residuals, or an N_G2 multiplier.
Symbolic inner bytes retain a threshold ternary. Full coefficients are in `calibrated_high_core`
in `ng2_model.json`.

## Model and Evidence Scope

- Groups depend on element size; integer dtype names in experiments do not restrict parameters to those names.
- Formulas and coefficients can be compared directly with the source. Adoption does not establish accuracy.
- Base experimental documents retain plans, modeling targets, and validation requirements. Metrics for other parameter combinations are not reused.
- Calibration measurements are archived by run in [results/](results/). Each report specifies descriptors, training/holdout roles, and environment; these local fits do not establish independent accuracy for every base parameter combination.
- Existing [NddmaModelV2 tests](../../../../../tests/v35/ut/att/gen_model_info/api_perf_register/test_nddma_model_v2.cpp)
  cover four element widths, unit/contiguous axes, the NG2 refit, and symbolic pitch guards.
  Behavioral coverage does not establish independent device accuracy.
- [Sensitivity](exploration/sensitivity_en.md) and [mechanism diagnostics](exploration/transaction_en.md)
  explain controlled-variable planning, rather than additional cost terms.
