# Direct Store NDDMA: Frozen Results

Business candidates, full tilings, Host timings, and the 17/48-case end-to-end regression records are tracked at a pinned revision by [CANN-DevTools](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/README.md). This directory retains the API modeling rationale, independent training/holdout data, and validation summaries.

The product baseline is caeee3d1e64cfd57a5765291a5ec9c046ef09d3a of PR #3065. The real device is Ascend950PR_9579 with 56 AIVs.
This result does not mean the user's 64-core whole-network is verified.

## Independent Collection and Fitting

The initial collection had 19 descriptors. The final applicable domain is GM contiguous sources ≤32B, i.e. FP32 M=2–8. In-domain there are 7 train, 5 holdout, and 2 known points,
and the other 5 points serve only as out-of-domain controls. After freezing the new domain and coefficients, 5 unseen independent holdout points were collected additionally, making 19 in-domain points in total. Every point passed the output and guard-zone checks.
Collection used the padded 5D NDDMA, TQueBind double buffering, and NORMAL hint of the in-repo `tools/modeling/v35/dma/src/steady_load.asc`, with a
4 GiB GM pool and call/core/launch address rotation. Each point has 3 warmups and 10 valid samples, with K=1/2/4/10.
The per-core MTE2 cycles are `aiv_total_cycles*aiv_mte2_ratio/Block Num`, and the slope of the median cycle against K is the per-API cost.

`isolated-samples.json` uses tail_store, and `samples.json` uses span_store with full write-back.
The full-write-back collector also includes the guard zone, while the production Store uses actual data and inter-row pitch, so this experiment is a controlled intervention rather than an identical production kernel.
The MTE2 of known `[8,3952]` increased from 9637.1 to 16107.2 cycles. The real production main block is `[8,3960]`,
verified through the adjacent, identically aligned 3952 due to the collection guard-zone budget. The two must not be conflated as one descriptor.
Additional controls ruled out padded5D versus native2D and the inter-core address advance order as the main explanation.

The original packed NG2 API form is retained, adding `k*max(B*C-U,0)` only to the full read/write pipeline hit by the structural condition.
When the source width exceeds 32B, the simple concurrency term makes candidates reduce cores excessively, so the out-of-domain control `[1024,1536,12]` keeps the original model.
The full tiling of that control is restored to the original 55 cores, avoiding the degradation where the first version dropped it to 38 cores when extended to 48B contiguous sources.
This narrowing is divided by the physical granularity of the DMA block, not by cases or total device cores.
The coefficients are refitted only from the 7 in-domain training points, and the 5 new independent points have a maximum error of 26.06%, not participating in fitting.
No holdout or known points are used when freezing the coefficients. The fitting tool can rebuild from samples.json:

| Set | Points | Mean absolute relative error | Maximum absolute relative error |
| --- | ---: | ---: | ---: |
| Train | 7 | 10.27% | 23.73% |
| Holdout (original 5 + 5 new independent) | 10 | 13.04% | 26.06% |
| Known | 2 | 15.88% | 22.54% |

k=0.0038940645164791633 and U=4456448 bytes. For the applicable domain, extrapolation limits, and fallback, see design.md.
The highest active core count in sampling is 56. 64/72 have only formula UTs and do not count as real-device verification.

## Default Solution Selection

PyTorch's pure permute returns a view and does not produce this transfer kernel. This round materializes the same input-output transpose with permute(2,0,1).contiguous(),
with input FP32 `[2048,2048,8]` and output `[8,2048,2048]`. It is not equivalent to the whole-network compilation boundary of BMM→standalone transpose→softmax.
Each process has an independent cache; warmup 20, Event 5 groups × 40 calls; profiler warmup 2 and active 5.

| Version | PGO | Kernel median μs | Event median μs | Dominant pipeline | Precision |
| --- | --- | ---: | ---: | --- | --- |
| #3065 original default | Off | 217.780 | 219.722 | MTE2 99.2% | Pass |
| Default after the final fix | Off | 200.597 | 202.868 | VEC 98.3% | Pass |
| Fast solution of the same final package | Requested Top10 | 200.580 | 202.304 | VEC 98.3% | Pass |

The original default codegen SHA256 is `9046392aebea224846602973bfbb20565252f9eaf6495d488ad9688dc5cf2d1e`;
the final package is `0aa255b9ebd8db824168b4339a3c070e2a182220bcb64643c39a164ba345adae`.
Both the final default and the same-package PGO are result0/group0/case0, with tile=[8,1585], 48 loop iterations per core, and block_dim=56,
and q0/q1/index buffers all 50720B. The original default is case1, with tile=[8,3960], 19 loop iterations per core, and q0=126720B.
This entry dispatches directly on the result/local key conditions in the tiling data, with no separate TILING_KEY macro number.
The full tiling data and device source SHAs are identical, and the actual call is `graph_hint_0_b0_x0_y1_s0_g0_c0`.
Fixing the index Store type alone is not enough to change the default template. No forcing of the flip by modifying MTE3 or the search rules.

[The condensed verification evidence](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/direct-store-v1/verification.json) contains the source file and actual library digests, the final tiling, dispatch, and profiler summaries.
[The fit comparison plot](fit-comparison.svg) distinguishes train, holdout, and known.

## Host and Control Set

30 groups of reverse-order interleaved new processes measure the native static Inductor `AutofuseTiling` entry, with one first call and 1000 repeated calls per process.
The median of first calls is 84.0865→85.2830μs (+1.42%), and the median of repeated-call means is 0.029524→0.029539μs.
The static cache of the same process is not re-resolved on reuse. This does not mean the first tiling is free. The raw scalar records are in [host-timing.json](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/direct-store-v1/host-timing.json).
No device runtime logic is added, and the final kernel source is identical to the same-package PGO.

| Control | Base kernel μs | Measured control after the fix μs | Full solution identity |
| --- | ---: | ---: | --- |
| FP32 transpose+softmax | 1135.920 | 1139.869 | Same |
| FP16 materialized transpose | 115.880 | 109.538 | Same |
| FP32 contiguous source 48B | 107.623 | 94.985 | Same, restored to 55 cores |
| FP32 contiguous source 128B | 354.561 | 352.631 | Same |

The control set is first measured with the narrowing package, then the Host/device sources are regenerated with the final package. The two packages' code generation results are verbatim identical, reusing the existing control measurements.
Each control's full tiling and actual kernel source match Base. The timing changes of the control samples are not attributed to this fix, and the fluctuation is not counted as a gain.

`att_accuracy_level=0` is used only for isolating AutoTuning in the early stage. The main acceptance keeps accuracy_level=1.

## Verification Status

All 297 native NddmaModelV2 / UTestAscirPerfV2 UTs pass, covering static/symbolic paths, dtypes, padding, source-width boundaries, and real graph consumer gates.
The full tiling, the actual result/group/case calls, and the kernel source have been checked. The same-package default/PGO hit the same execution identity.
The control set covers the softmax vector consumer, FP16, and the 48B and 128B contiguous sources, with final full tilings and kernel sources matching Base.
The Host incremental impact of this change has been verified for 17/48, with no per-case solution change and no re-run on devices under authorization. See [the verification report](https://gitcode.com/zhang_shengjie/CANN-DevTools/blob/6733c737b04f2e6289ebeb5784adaccb7c1e6d30/att_generalization/report/20261119/pr3065-model-regression/direct-store-v1/regression-17-48.md).
The full Host recalculations at 64/72 cores all select case0. The 453 cases are not verified this round, and the 64/72-core real-device and dynamic-shape device execution remain unverified.
