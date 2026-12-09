# v35 FP32 3D NDDMA transpose models

## Covered scenarios

Both synthetic cases perform FP32 layout transformations followed by `clone(contiguous)`; the [case source](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py) contains the operator chains.

* `afe9`: contiguous input `[39936,64]` is reshaped to `[1024,39,64]`, then `[1024,39,2,32]`, permuted by `[0,2,1,3]` and then `[0,1,3,2]`, expanded without changing shape and cloned to `[1024,2,32,39]`. Each `39×32` plane swaps its last axes. A fast NDDMA transfer has output-order dimensions `[8,64,39]`; each 39-element UB row is padded to 40 and Store writes only valid elements.
* `af67`: input `[512,150,8]` with stride `[1200,8,1]` is permuted by `[1,0,2]` into `[150,512,8]`, stride `[8,1200,1]`, and cloned to a contiguous output with stride `[4096,8,1]`. The transfer swaps the outer axes while preserving contiguous eight-element lanes. The new default transfer is `[150,8,8]`, with GM pitch 1200 and packed UB output.

The old path uses Load → VEC transpose → Store. The new path uses NDDMA to rearrange the GM/UB strides during the load, followed by Store. Both outputs are equivalent and both cases use 64 cores before and after the change. The previous MTE2 estimate overestimated the NDDMA path.

## Modeling method and domain

ATT normalizes the actual Codegen descriptor. Both fits require FP32, effective rank 3, direct NDDMA-to-Store, and 48–64 cores. Dimensions and strides below are ordered inner to outer, in FP32 elements. Let `b = 4*d0*d1*d2/1024` KiB per transfer and core.

| Layout | Physical domain | MTE2 cycles |
| --- | --- | --- |
| Batched plane transpose with UB row padding | `d0=35–45`, `d1=56–72`, `d2=5–10`, 48–100 KiB; GM strides `[d1,1,d0*d1]`; UB strides `[1,p,p*d1]`, with `p=align_up(d0,8)>d0` | Quadratic empirical fit `a0 + a1*b + a2*b²` |
| Aligned lane swap | `d0=8`, `d1=7–12`, `d2=131–168`; GM strides `[1,g,8]`; UB strides `[1,8,8*d1]`; constant `g=1088–1400`, divisible by 8 | Linear fit `a0 + a1*b` |

Device writeback is checked first. Batched transpose rotates GM addresses; lane swap reuses hot GM addresses; both use normal L2 hint. Per-call cost is the slope of median MTE2 cycles for `K=1,2,4,10` calls. Holdout, known candidates and out-of-domain controls test the fits. Out-of-domain descriptors keep the old model. See [implementation](../../../../../../v35/att/api_perf_register/nddma_model.cpp).

At 78 KiB, the batched calibration point measured 9310.3 cycles versus 8734.0666 predicted, an underestimate of about 6.19% of measured cycles. UTs pin both the formula and the error limit.

## Results

For the same 64-core `afe9` candidate, MTE2 estimated cycles fell from 220,539 to 18,243 and total cost from 221,951 to 19,655, below the old default 34,395. For `af67`, the 64-core `150×8×8` candidate estimated 5,360 versus the old default 5,565. The independent PGO replay uses the previously selected 62-core candidate.

The following are median kernel times over 30 steps on a5-box device0 with the same profiling protocol; new defaults disable PGO and both accuracy checks pass.

| Case | Old default (µs) | Top10+PGO independent replay (µs) | New default (µs) |
| --- | ---: | ---: | ---: |
| afe9 | 33.349 | 9.621 | 9.552 |
| af67 | 5.238 | 3.880 | 3.732 |

<a id="nddma-transpose-tools"></a>

## Cases and tools

Use the [NDDMA batch runner](../../../../../../tools/modeling/v35/nddma/README_en.md#batch-models), experiments `padded` and `lanes` individually or together.

| Model | Synthetic input | DMA collection | End-to-end case |
| --- | --- | --- | --- |
| Batched plane transpose | [padded CSV](fp32_transpose_padded_cases.csv) | [collect.sh](../../../../../../tools/modeling/v35/dma/collect.sh), `nddma_full_store`, `N`, output `padded` | [script](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py), `afe9` |
| Aligned lane swap | [lane CSV](fp32_transpose_lanes_cases.csv) | [collect.sh](../../../../../../tools/modeling/v35/dma/collect.sh), `nddma_full_store`, `H`, output `lanes` | [script](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py), `af67` |

[summarize_nddma.py](../../../../../../tools/modeling/v35/dma/summarize_nddma.py) produces `padded.json` and `lanes.json` with `cycles_per_api`; [fit_transpose_copy.py](../../../../../../tools/modeling/v35/dma/fit_transpose_copy.py) fits these as its first two inputs. [run_model.py](../../../../../../tools/modeling/v35/dma/run_model.py) can collect and fit either model and produce a fingerprinted report.
