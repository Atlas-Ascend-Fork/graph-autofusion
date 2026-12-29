# A5 GatherExtend single-kernel experiments and final fit

On Ascend950DT_9582 with CANN 9.3.0, 8077 fixed-address incremental records from 10 experiments cover 7 execution paths. On this data, the total-cycle model before dispatch has a MAPE of **4.29%** and a P95 of **14.26%**. Every case took part in fitting the coefficients, so these two figures describe how well the model fits the measured data, not how accurately it predicts new cases. By execution path, single-segment DataCopy has the highest average error, and Default has the largest single-case error.

The [scenario table](results/scenarios.csv) gives the complete formula, the sample count and the error of each of the 362 measured combinations. Look a scenario up by `branch, params_bits, index_bits, case_number, axes, negative`. `negative` is the template switch, and `line` is the number of the shared line. Cases with different lengths and capacities, and types of the same width, are merged under the same key. `samples` is the number of cases in the combination. Combinations that do not appear have no measured conclusion.

## Method

1. The [bench](../../../../../tools/modeling/v35/vector/gather_extend/gather_extend_perf_bench.asc) uses a single AIV block. params and indices stay in GM, and the output and the temporary buffer stay in UB. The device UB is 253952B, of which 212992B is available after the 40960B SIMT reservation. `PIPE_ALL` runs after every call, and each kernel initializes and writes back only once. The host computes the expected values independently from the output position, the axis, the indices and the layout, and validates them element by element.
2. `gather_probe` writes the path number at the return point that is actually executed, using an instrumented header. The production `gather_bench` uses the uninstrumented header. Only samples whose branch matches and whose values pass validation enter fitting. Launches are matched to the `op_summary` records of `msprof` by stream, task order, template and block count. The result set [results/results.csv](results/results.csv) holds the measured incremental cycles of every case. The raw task numbers and cycles of each launch stay in the profiling directory on the collection device.
3. Each tile calls the API 1, 2 and 4 times. Each group is usually launched 5 times, with 11 launches for the boundary and final small-tile groups and 9 for the final VReg group, and no warm-up is inserted. T1, T2 and T4 are the medians of `aiv_total_cycles`. `T=(T4-T1)/3` estimates the cycles of one additional call at a fixed address. Both `T2-T1` and `(T4-T2)/2` are checked to be positive. Synchronization and loop costs are kept, while the fixed initialization and CopyOut cancel out.
4. The total cost is fitted by ordinary least squares, and Vector and MTE2 separately by non-negative least squares. For each launch, the active cycles are computed as `aiv_total_cycles × aiv_<pipe>_time / aiv_time` and then processed with the same median-difference method. The active cycles of the two pipelines are stored in the `vec_cycles` and `mte2_cycles` columns of the result set. At dispatch, the predictions of the two pipelines are compared so that the total cost is not counted twice.

## Experiment design and decisions

The modeling was done in stages, and each stage varies one kind of factor. The table below states what each stage compared and the formula form it determined. Cases used only for model selection and validation were not kept. Every case in the archive took part in fitting the coefficients or in the error statistics.

| Stage | Comparison | Conclusion and evidence |
|---|---|---|
| Data width | 110 tiles crossing 8 params types with INT32 and INT64 indices, 1760 points in total, comparing the cycles of one tile after changing its type | For the cases whose `batch` is `width` in the [result set](results/results.csv), the median difference between types of the same width is 0.70% and the P95 is 7.03%. FP16, BF16, INT16 and UINT16 share the 16-bit coefficients. FP32, INT32 and UINT32 share the 32-bit coefficients. INT64 is separate |
| Axis count and copying | 3600 cases cover 1 to 8 vectorized axes, and 216 cases vary the number of copy segments at a fixed total byte count | Cycles increase markedly with the axis count, so the correction is made per template. DataCopy keeps the number of unaligned segments and drops the unstable separate segment-count term. The fallback after crossing an interval reuses the Default formula of CASE4 |
| Shared coefficients | Within one path, lines whose predictions at 512 and at 16384 output elements differ by no more than 5% at both ends share one set of coefficients | 320 template combinations are mapped to 151 lines. The types measured with multiple axes are FP16, FP32 and INT64 |
| Negative indices | 384 pairs compare the switch, equivalent positive and negative indices, and fixed with rotating addresses | Enabling the template raises the median VReg cycles by 12.70%. With the switch on, the median absolute difference between positive and negative index values is 0.19%. VReg therefore has separate coefficients for the template switch only. The raw data of that batch has been removed from the archive |
| Final calibration | 798 VReg points and 912 small-tile points, varying the params size, the output length, the index width, the temporary buffer and the negative-index switch | The three groups whose `batch` starts with `fixed_` total 1710 points. They are used to fit VReg, the small-tile corrections and the coefficients of the two pipelines. The small-tile correction joins the regular line at 512 elements |

In the first boundary collection, the second call of `a3393` took fewer cycles than the first, so the whole batch was collected again with 11 repetitions. These are the cases whose `batch` is `edges_0`.

## Final formulas

All values are in cycles. `N` is the number of valid output elements, `P` is the total number of params bytes, and `B` is the number of output bytes. `R` is the number of VF repeats. `C` is the number of VReg chunks. `U` is the number of copy segments whose destination UB offset is not aligned to 32B, and `H` is 1 when U is greater than zero and 0 otherwise. `S=max(0,1-N/512)` is used for a single axis only and is zero for multiple axes. The values below are rounded for readability. The full values are in the [scenario table](results/scenarios.csv) and in the [generated header](../../../../../v35/att/api_perf_register/gather_coefficients.h).

### VReg

`T=d+aP+bR+cC`. The VF length is 128 for a 16-bit type and 64 for 32-bit and 64-bit types. `R=ceil(N/vf_len)`. The 32B-aligned table size is subtracted from the temporary buffer, and another 63B for INT64 indices. The capacity is computed with 4B or 12B per index and rounded down to a multiple of the VF length. VReg is left when the capacity cannot hold one full vector. Otherwise `C=ceil(N/capacity)`.

| Params width | Index width | Negative-index switch | d | a | b | c |
|---|---|---|---|---|---|---|
| 16 | 32 | off | 135.526 | 0.005003 | 15.071 | 242.546 |
| 16 | 32 | on | 157.932 | 0.005117 | 20.559 | 261.705 |
| 16 | 64 | off | 128.556 | 0.005551 | 32.280 | 281.884 |
| 16 | 64 | on | 138.269 | 0.006198 | 37.243 | 318.531 |
| 32 | 32 | off | 129.174 | 0.008623 | 6.153 | 214.436 |
| 32 | 32 | on | 145.907 | 0.008315 | 8.879 | 239.090 |
| 32 | 64 | off | 129.594 | 0.008529 | 14.651 | 260.979 |
| 32 | 64 | on | 139.021 | 0.007939 | 17.122 | 301.370 |
| 64 | 32 | off | 124.036 | 0.009291 | 14.251 | 224.234 |
| 64 | 32 | on | 136.371 | 0.009405 | 16.892 | 256.632 |
| 64 | 64 | off | 118.334 | 0.008937 | 22.194 | 290.399 |
| 64 | 64 | on | 123.907 | 0.009113 | 24.819 | 325.838 |

### DataCopy

| Params width | T for single-segment and multi-segment copies |
|---|---|
| 16 | `320.020 + 0.007970B + 173.751U` |
| 32 | `305.141 + 0.009369B + 124.871U` |
| 64 | `309.283 + 0.009520B + 106.933U` |

Single-segment copies, and multi-segment copies that are fully aligned, take U=0. U is accumulated over the destination address of each following segment. A tile that crosses a pre-gather interval becomes `copy_fallback` and uses the CASE4 formula below. The copy cost is not added again.

### ShortVector and Default

`T=b+mN+cS+dP`. Only `short_full` has the full-load term. `c` is the signed small-tile residual correction, constrained by `m-c/512 ≥ 0`. For example, the negative correction of `short_gm` means that the baseline overestimates small tiles. The table below lists representative formulas for 32-bit params, INT32 indices, a single axis and the negative-index switch off. The actual `line` mapping and the expanded values for each axis count are in the [scenario table](results/scenarios.csv).

| Path | CASE | Total cycles T |
|---|---|---|
| short_full | 2 | `875.296 + 0.212461N - 37.723S + 0.002542P` |
| short_full | 4 | `839.060 + 0.248152N + 34.515S + 0.009229P` |
| short_gm | 2 | `712.940 + 0.219753N - 32.125S` |
| short_gm | 4 | `745.778 + 0.234685N + 10.019S` |
| default | 1 | `505.619 + 0.291262N + 149.126S` |
| default | 2 | `616.476 + 0.316514N + 115.731S` |
| default | 3 | `543.561 + 0.334939N + 124.467S` |
| default, copy_fallback | 4 | `694.240 + 0.388322N - 2.615S` |

## Fitting errors

The table below compares T before dispatch with the measured incremental cycles. Every case took part in fitting, so the table shows the quality of the fit. No case was held out for validation. MAPE is the arithmetic mean of the per-case absolute relative errors, and P95 is the 95th percentile.

| Execution path | Cases | MAPE | P95 | Maximum error |
|---|---|---|---|---|
| vreg | 1220 | 3.63% | 10.59% | 25.55% |
| copy_single | 185 | 14.89% | 26.44% | 39.55% |
| copy_multi | 520 | 8.93% | 18.52% | 37.12% |
| copy_fallback | 71 | 3.28% | 8.37% | 11.65% |
| short_full | 1291 | 3.23% | 10.08% | 32.46% |
| short_gm | 1142 | 3.46% | 9.50% | 29.36% |
| default | 3648 | 3.97% | 12.25% | 64.11% |
| All | 8077 | 4.29% | 14.26% | 64.11% |

## Pipeline fitting and limitations

The `vector` and `mte2` columns of the scenario table give V and M. ATT outputs `(T,0)` when `V≥2M`, `(0,T)` when `M≥2V`, and `(V,M)` otherwise. Default, the fallback after crossing an interval, ShortVector GM and the multi-axis full load are assigned to Vector directly. Aligned copies have V=0 and are assigned to MTE2 directly.

| Scenario | Example active-cycle formulas (32-bit params, INT32 indices) | Cases whose routed pipeline matches the measured one | V / M WAPE of the measured mixed cases |
|---|---|---|---|
| VReg, negative-index switch off | `V=4.124+3.720R+52.405C`, `M=19.866+0.009379P+0.036733N+150.162C` | 94.75% | 1.70% / 2.57% |
| DataCopy | `V=26.440H+211.441U`, `M=138.479+0.010053B+6.990U` | 98.44% | 2.34% / 5.59% |
| ShortVector, single-axis full load, CASE2 | `V=380.556+0.222004N`, `M=162.376+0.008662P` | 98.81% | 8.14% / 2.59% |
| Default and the fallback after crossing an interval | `V=T`, `M=0` | 100.00% | No measured mixed cases |

The ratios and WAPE values above are computed over all cases of each model family. WAPE is the sum of absolute deviations divided by the sum of the measured values. ATT takes the maximum after accumulating each pipeline, which can underestimate serial waiting. The Python replay knows the exact offset, while ATT uses a conservative estimate when only the stride is known. Every archived case uses sequential indices. Random indices, repeated indices and multi-axis layouts whose outer extent is not 2 are not covered. These scenarios, and real fused graphs, can still show large errors. Dynamic shapes are covered by tests that compare symbolic and static values. This report does not verify TF end-to-end accuracy.

To look up a single case, search the [result set](results/results.csv) by `case_id`. The `batch` column names its experiment. The measured cycles are in `measured_cycles`, the active pipeline cycles in `vec_cycles` and `mte2_cycles`, and the model prediction in `predicted_cycles`. The collection commands are in the [data file description](README_en.md), and the implementation and the branch conditions are in the [design](design_en.md).
