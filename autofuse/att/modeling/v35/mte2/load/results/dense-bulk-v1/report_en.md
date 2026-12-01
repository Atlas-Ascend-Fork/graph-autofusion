# FP32 Dense Narrow-Row Ordinary Load Calibration

Business candidates, full tilings, Host timings, and the 17/48-case end-to-end regression records are tracked at a pinned revision by [CANN-DevTools](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/README.md). This directory retains the API modeling rationale, independent training/holdout data, and validation summaries.

## Conclusion

The `LoadStoreFunc` form is retained: `cycles = h + bytes / (a + b/active_cores)`.
Newly added applicable domain: FP32, exactly two dimensions after removing static unit axes, 512–2048 rows, row width of 8–32 elements aligned to 32B, zero GM/UB row gaps, 16–64KiB, and 16–56 active cores.
Hardware LoopMode, single-row, non-contiguous layout, other dtypes, and out-of-domain candidates continue to use the existing models. The range is the collection coverage domain, not a total-device-core special case.
The coefficients are h=142.17870407217006, a=1.1266553015411542, and b=1126.6553015411544.

| Data Role | Points | Maximum Relative Error |
| --- | ---: | ---: |
| Training | 7 | 9.20% |
| Independent holdout | 5 | 11.24% |
| Known target candidates, not involved in fitting | 1 | 12.39% |
| Holdout added after coefficient freezing | 3 | 8.12% |

The coefficients are solved using only the train rows. Holdout, known points, and subsequent frozen holdouts do not participate in parameter selection. The coefficients of other dtypes are not modified.
[Fit plot](fit.svg), [fit result](fit.json), [cases](cases.csv), and [predictions versus measurements](samples.csv) can be checked offline.

## Why the Ordinary Load Is Corrected

For the same contiguous source, `[2048,8]` FP32 with 56 active cores, the per-core and per-API MTE2 slopes are obtained using the same collector and synchronization protocol:

| API | cycle |
| --- | ---: |
| Ordinary two-dimensional Pad Load, L2 disabled | 3683.19 |
| Hardware LoopMode, L2 disabled | 18839.87 |
| NDDMA, L2 disabled | 4515.75 |
| NDDMA, NORMAL hint | 4812.14 |

The old ordinary Load estimate is about 5100 cycles, and the NDDMA estimate is about 4918 cycles. The overestimate of the ordinary Load ranks candidates that are measured faster behind.
This calibration corrects its own cost and does not inflate NDDMA for compensation. LoopMode is one production API call plus a hardware loop, not 2048 C++ API calls. Its out-of-domain error is not covered by this branch.
For the complete control points and per-K medians, see [api-control-samples.csv](api-control-samples.csv).

## Data Collection and Reproduction

Use the in-repo `autofuse/tools/modeling/v35/dma` and the same `att_dma_load_loop` binary to collect all descriptors in batch.
The production API, queue, tail-store consumption, guard zone, and synchronization checks keep the original implementations. A 4GiB input pool is used. Cores, calls, and launches advance to different GM offsets.
The main fit uses the disabled-L2 hint in `C` mode, and the NORMAL control of NDDMA is recorded separately. There is no extra point flush.
K=1/2/4/10, with 16 warmups and 16 valid samples per K. The linear slope against K uses the median of `aiv_total_cycles × aiv_mte2_ratio / Block Num`.
All descriptors pass the precision and guard-zone checks. For the binary, package, and environment summaries, see [versions.json](versions.json).

Run from the repository root. `work` and `lock` are set by the caller to a private output directory and a unified device lock. For the build method, see the [DMA README](../../../../../../../tools/modeling/v35/dma/README_en.md).

```bash
archive=autofuse/att/modeling/v35/mte2/load/results/dense-bulk-v1
tool=autofuse/tools/modeling/v35/dma
# build/att_dma_load_loop is compiled once and reused by subsequent batches.
ATT_HOST_THREADS=2 ATT_FIXED_POOL_GIB=4 bash "$tool/collect.sh" \
  loop "$work/build" "$archive/api-controls.csv" C "$lock" "$work/train-controls"
python3 "$tool/summarize_nddma.py" "$archive/api-controls.csv" \
  "$work/train-controls" "$work/train-controls.json" --samples-per-k 16
# extra-train.csv and frozen-holdout.csv are collected into new directories separately to keep the roles isolated.
python3 autofuse/tools/modeling/v35/mte2/calibrate.py "$archive/cases.csv" "$archive/samples.csv" \
  --fit LoadAlignedDenseBulkPayload --policy C_fresh_disable
```

`api-controls.csv` retains the raw descriptors and sampling configurations of the three APIs. `extra-train.csv` only supplements training points. `frozen-holdout.csv` is collected after the coefficients are frozen.
The raw small op_summary files, launch JSONL files, precision receipts, and source code snapshots are placed by the caller in a fixed experiment directory. The archive manifests and summaries are used for association. Complete profiler directories and binaries are not committed to the repository.

## Default Solution Selection and Independent PGO Retest

In this round, the loaded package `libaihac_codegen.so` summary is `41d11e66bc198619da8e2a92e7eb53b5ca26590884e26a458015b58d60200550`.
Native PGO is disabled by default and the outer `TORCHINDUCTOR_ASCENDC_AUTOTUNE_TOPN=1` is set, avoiding misreporting the measured results of outer candidates as the ATT default.
The PGO control independently replays the frozen fast solutions from the previous Top10 search and verifies the full tiling, device dispatch, source code, and dependencies. This round does not re-run the Top10 search.
All results are medians of the 5 valid steps in kernel_details on the current 56-AIV real device, and pass the precision check of `rtol=1e-4, atol=1e-5`.

| Segment | Default μs before the change | Default μs in this round | PGO μs in this round | Default/PGO | Actual device case of the default |
| --- | ---: | ---: | ---: | ---: | --- |
| FP32 `[2048,2048,8]` materialized permute(2,0,1) | 200.597 | 200.435 | 200.280 | 1.0008 | result0/g0/case0 |
| Same input permute+amax/sub/exp/sum/div | 1133.721 | 444.757 | 439.568 | 1.0118 | result0, with g0/g1/g2 as case1/1/4 |

The new defaults in this round are 200.459 / 443.565μs in the first round, and the independent retest results are consistent.
The local tiling_key values of the chain are 1/1/2, and the actual device function cases are 1/1/4. The local key2 of g2 must not be treated as the device case2.
The new default uses 56 cores per group, and PGO uses 54/54/55 cores. The two have the same template combination and device source code, but the full tilings are different.
For the standalone transpose, the default and PGO have the same full tiling, source code, and binary.

The chain also includes the Reduce RA symbolic-inner-axis branch correction. For details, see the [Reduce design](../../../../vector/reduce/design_en.md). The two items are verified independently in sequence:
With only the RA correction, g0 first selects NDDMA at about 500μs. Only after the ordinary Load is calibrated does the PGO fast template of g0/g1 get selected. The device algorithm, schedule templates, and NDDMA parameters are not modified.
Recalculating the full candidates with the new formula, the old default is 964056 cycles, the new default is 754998 cycles, and the frozen PGO configuration is 766161 cycles;
the old formula instead ranks the old default of 1365455 cycles ahead of the PGO's 1404261 cycles. For details, see [candidate-costs.json](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/dense-bulk-v1/candidate-costs.json).
[Per-segment results](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/dense-bulk-v1/target-results.json) contain the full tiling, local keys, actual device functions, key profile rows, and fingerprints.

## Impact Screening and Engineering Performance

[regression-identities.json](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/dense-bulk-v1/regression-identities.json) records the 40 inputs of the 17 cases and the 36 deduplicated inputs of the 48 transpose cases.
Compared with the pre-change private package e273, the full tiling, workspace, block dims, and device source code are all identical. The invocation entry, configuration, and other library identities reuse the frozen inputs.
The device performance results are reused with authorization, and 0 changed inputs need on-device runs. This is not a claim that 65 cases newly pass the performance test. This round does not add the 453 cases.

For 64/72 cores, only the native Host resource recalculation is performed. The standalone transpose still selects case0, and the chain still selects cases 1/1/4.
For the 64-core chain, the groups are 56/64/64, and for 72 cores, 56/71/72. The total core count is not written into the production branch.

With CPU core binding and one independent process per configuration, one first tiling plus 100 repeated calls of the same shape, in μs:

| Segment / Available AIVs | First, before the change → this round | Median of repeated calls in the same process, before the change → this round |
| --- | ---: | ---: |
| Chain / 56 | 702.885→718.929 | 0.691→0.672 |
| Chain / 64 | 718.718→725.509 | 0.681→0.691 |
| Chain / 72 | 729.815→760.241 | 0.681→0.681 |
| Transpose / 56 | 150.315→149.224 | 0.661→0.631 |
| Transpose / 64 | 160.271→167.561 | 0.651→0.631 |
| Transpose / 72 | 164.667→162.664 | 0.641→0.661 |

These are a few Host samples and do not serve as precise statistical bounds. [host-checks.json](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/dense-bulk-v1/host-checks.json) stores the complete inputs and results.
The model adds 3 conditional expressions per symbolic RA and 1 guard for the dense two-dimensional Load. There is no candidate traversal, extra tiling solving, device instructions, or logging.
In the 17 cases, 31/40 Host source files change with the estimation formula, and the device source code is completely unchanged. The total time of independent cold compilation is affected by the compilation cache and process startup, and no compilation speedup is claimed based on this.
In this round, 195 related Reduce, Load, Transpose, and NDDMA UT items pass. The source code and applicable-domain boundary tests keep the static/symbol paths consistent.

### End-to-End Inputs and Run Configuration

The inputs are all FP32 `[2048,2048,8]` with seed=0. The following pure functions are compiled with `torch.compile(fullgraph=True)` in the current framework. Compile after importing `torch_npu` and the Autofuse backend. A permute-only view is not a materialized transpose.

```python
def materialized(x):
    return x.permute(2, 0, 1).contiguous()

def chain(x):
    t = x.permute(2, 0, 1)
    e = (t - t.amax(-1, keepdim=True)).exp()
    return e / e.sum(-1, keepdim=True)
```

The new default uses an independent compilation cache, with `AUTOFUSE_FLAGS=--autofuse_enable_pgo=false`, `TORCHINDUCTOR_ASCENDC_AUTOTUNE_TOPN=1`, and `AUTOFUSE_DFX_FLAGS=--att_accuracy_level=1` set. The PGO search uses native PGO=true and the outer TopN=10, keeps the complete configuration after finding a fast solution, and replays it in an independent process.
There are 20 warmups. Event timing runs 5 groups with 40 calls per group. Precision is compared with eager separately. The final kernel comparison comes from the Level2 PipeUtilization profiler with wait=1, warmup=2, and active=5. The process calls synchronize and profiler.step after each round of calls. Only key CSVs, full tilings, device source summaries, and versions are saved.

Measured Host compilation: the chain median is 3.0073→3.0311s (+0.79%); the standalone transpose median is 4.2158→4.2247s (+0.21%). The measurement uses the production host_compile, the same toolchain/SDK, an independent output per run, CCACHE_DISABLE=1, and a single worker, in 3 rounds of reverse-order A/B pairing. This metric includes only Host compilation and excludes frontend/device compilation. The few samples do not serve as a worst-case time guarantee. See [host-compile-timing.json](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/dense-bulk-v1/host-compile-timing.json).

The Host generated source code of the chain is 3742331→4740103B (+26.66%), and the Host tiling dynamic library is 2087408→2099168B (+0.56%). For the standalone transpose, they are 350748→351778B and 525816→526360B respectively. Retaining three cost branches simultaneously for symbolic RA increases the Host expression source code. The actual median compilation increase is 0.79%, and the device source code stays the same.
