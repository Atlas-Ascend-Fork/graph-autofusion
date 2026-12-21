# v35 Load Model Supplement

## Scope and Formula

The FP32 Load of v35 selects the estimate according to the actual transfer descriptor of Codegen. The following branches reuse `LoadStoreFunc`, and the unit is cycle. Let B be the effective number of bytes transferred by a single core in one transfer, and C the number of active cores. The estimate is `h + B / (a + b/C)`. Widths, gaps, and strides in the table are counted in FP32 elements. Outside the branches, a normal Load continues to use the original payload, stride, and cacheline paths.

| Branch | Descriptor condition | h | a | b |
| --- | --- | ---: | ---: | ---: |
| SmallPayload | 1–2 dimensions, no row gap in GM/UB, row width aligned to 32 B, 512–8192 B, 8–48 cores | 292.936412 | 20.724828 | 873.958753 |
| SmallPayloadCompact | 2–18 rows, row width 32–256 and aligned to 32 B, GM row gap 64–4096, no row gap in UB, 512–8192 B, 8–48 cores | 282.480993 | 20.736478 | 779.354414 |
| AlignedSingleRow | Single row of a 2D descriptor, row width 512–30680 and aligned to 32 B, at least 24 active cores, and the single row does not advance stride. An equivalent 1D descriptor with zero strides requires a row width of 2112–16384 and at least 42 active cores | 253.290566 | 0 | 1310.182034 |
| AlignedDensePayload | 1–2 dimensions after static unit axes are removed, no row gap in GM/UB, row width aligned to 32 B, 1024–4096 B, 16–56 cores | 394.947854 | 41.831205 | 1134.576300 |
| AlignedDenseBulkPayload | 2 dimensions after static unit axes are removed, 512–2048 rows, row width 8–32 and aligned to 32 B, no row gap in GM/UB, 16384–65536 B, 16–56 active cores; hardware LoopMode excluded | 142.17870407217006 | 1.1266553015411542 | 1126.6553015411544 |
| AlignedDenseWidePayload | 2 dimensions after static unit axes are removed, normal FP32 Load, 5–24 rows, row width 1024–4096 and aligned to 32 B, no row gap in GM/UB, 49152–122880 B, 6–56 active cores | 894.426736348055 | 1.4510486519501142 | 1451.0486519501142 |
| AlignedDenseWideLowCorePayload | The same FP32 dense wide-row descriptor with 4–5 active cores | 0 | 52.880513868571825 | 0 |
| AlignedDenseWideInt64Payload | 2 dimensions after static unit axes are removed, normal INT64 Load, 5–24 rows, row width 512–2048 elements and aligned to 32 B, no row gap in GM/UB, 49152–122880 B, 6–56 active cores | 14.352237925144 | 46.580164057773 | 69.694902329969 |
| AlignedWideGap | 16 or 32 rows, row width 384–768 and aligned to 32 B, GM pitch 131072, no row gap in UB, 40–56 cores | 0 | 0 | 987.983765 |
| WidePitch128B | 256–512 rows, row width 32, GM pitch a multiple of 4096 and within 4096–16384, no row gap in UB | 160 | 21.813945 | 6.4088 |
| AlignedLoopPayload | One layer of hardware LoopMode, shape `[M,N,W]`, GM stride `[W,M*W,1]`, UB stride `[(N+p)*W,W,1]`, M=24–56, N=2–6, W=32–64 and aligned to the platform cache line, p=0 or 1, 16–56 cores | 294.009388 | 32.296047 | 252.871196 |
| NarrowLoopPayload | The same LoopMode physical descriptor, M=24–56, N=2–8, W=16 (64 B), p=0 or 1, 16–56 active cores; FP32 only | 531.6421388441569 | 18.86785800658518 | 0.7583841815917162 |

One descriptor may match multiple conditions. The actual priority follows the expression coverage order of `LoadPerf` and `LoadApi`. The LoopMode branches take values from the original three-axis descriptor and keep the outer-axis address advance. The estimate formula reuses the existing tiling expression API, and the Codegen API, template semantics, and device synchronization keep the original implementations.

A 64 B row width does not hit the original cacheline-aligned branch and falls back to the stride estimate. The new branches use independent training and holdout coefficients and reuse the same formula and descriptor checks; wide-row parameters are not extrapolated to narrow rows, and the NDDMA compensation Load is not modified. Other dtypes and out-of-domain inputs keep the original paths. The branches use the candidate's active core count. The original AlignedSingleRow fit used samples of up to 56 cores. Its saturated aggregate bandwidth formula `h + B*C/b` continues to be used above that sampled range, avoiding estimate jumps between adjacent core-count candidates caused by formula switching.

## Cases and Verification

[The case list](cases.csv) keeps the original point ID, data role, device core count, shape, and stride. [The measurement archive](results/pr2921-d68/report_en.md) records the fitting source, collection criteria, and reproduction entry. The disabled-L2 results for wide pitch belong to cold-read calibration, and the results of other modes are recorded separately. LoopMode training and holdout are independent, and dense Pad Load verifies both flattening and multi-row equivalence. The model unit is the single API cycle per core, and the benefits of the whole graph and kernels are verified separately.

The UT entries are `UTestAscirPerfV2.TestSmallDmaCalibratedDomains`, `TestAlignedSingleRowLoadEstimate`, `TestAlignedLoopLoadDescriptorDomain`, `TestAlignedDenseLoadDomainAndDescriptorEquivalence`, `TestAlignedWideGapLoadEstimate`, and `TestWidePitch128BLoadEstimate`.

The narrow-row UT is `UTestAscirPerfV2.TestNarrowLoopLoadDescriptorDomain`. For independent sampling, frozen parameters, out-of-domain tail block control, and reproduction indices, see [the narrow-row report](results/pr2921-d68/report_en.md).

For on-board collection and reproduction, see [the DMA modeling collection project](../../../../../tools/modeling/v35/dma/README_en.md).

Larger dense narrow-row normal Loads use the independently fitted `AlignedDenseBulkPayload` and reuse the same formula. For training, holdout, newly added holdout after freezing, and the comparison among normal Load/LoopMode/NDDMA, see [the report](results/dense-bulk-v1/report_en.md). Other dtypes, single rows, spans, and LoopMode keep the original model. In-domain, boundary, and fallback cases are covered by `TestAlignedDenseBulkLoadKeepsPhysicalDescriptorDomain`.

Dense wide-row normal INT64 Loads use the independent `AlignedDenseWideInt64Payload` coefficients. They share the physical-descriptor guard and formula with the FP32 wide-row branch while keeping their own dtype parameters; data and boundaries are in [the cases](results/dense-wide-int64-v1/cases.csv), and in-domain, boundary, and fallback cases are covered by `TestAlignedDenseWideInt64LoadKeepsPhysicalDescriptorDomain`.

FP32 dense wide-row Loads with 4–5 active cores are in a low-core parallelism regime that has not reached the high-core contention segment. Their per-call cost is fitted as bandwidth `B / 52.880514`, separately from the 6–56 core branch. The descriptor condition keeps 5–24 rows, width 1024–4096 aligned to 32 B, no GM/UB row gaps, and 49152–122880 B; out-of-domain core counts such as 3 or 6 fall back to the original branch chain. Training, holdout, known-candidate, and out-of-domain control data are in [the cases](results/dense-wide-lowcore-v1/cases.csv), and in-domain, boundary, and fallback cases are covered by `TestAlignedDenseWideLowCoreLoadKeepsPhysicalDescriptorDomain`.

## FP32 Compact Load working-set calibration

These two fusion paths pack data into UB during load, avoiding a separate VEC transpose. One transposes `[150,512,8]` to `[512,150,8]` before scalar multiplication (128–192 rows, 32 bytes per row, 16 KiB GM pitch); the other adds bias to `[19200,96]` and rearranges three 32-element lanes (256–384 rows, 128 bytes per row, 384-byte GM pitch).

The estimates cover a single Codegen Compact Load, no extra hardware or software loop, packed UB rows, and 60–64 active cores. The source must be Data, the static GM working set must fit L2 and the resolved hint must be default. Unknown or oversized working sets and other descriptors retain the existing estimate.

Using repeated calls to the same address, the slope of median MTE2 cycles for `K=1,2,4,10` gives per-call cost: `18.261 + 2.33367*r` cycles for 32-byte rows and `61.3204 + 2.56841*r` for 128-byte rows. Holdout errors are about 0.8% and 0.7%. Rotating GM addresses measured about 1452 and 3480 cycles for the target descriptors, showing the dependence on locality.

The [Load batch runner](../../../../../tools/modeling/v35/load/README_en.md) maps `compact_short_row` and `compact_packed_row` to the [32 B](cases-compact-short-row.csv) and [128 B](cases-compact-packed-row.csv) cases for writeback checks, collection and fitting. [Reproduction](../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py) uses `sas_22a74` and `sas_f83` to compare selection, accuracy and kernel times.

## FP32 Compact LoopMode with sparse short rows

A single hardware loop uses the descriptor `[loop_count, block_count, block_len]`. A short row with a large GM pitch still requires a separate GM data block. Estimating from useful bytes alone can underprice a copy that visits many of these rows. Charge at least one 32 B data block per row using the existing `LoadSmallBlk` throughput.

```text
floor = 160 + 32 × loop_count × block_count / (13.1355 + 6.4088 / block_dim)
cycles = max(existing_load_cycles, floor)
```

The rule covers FP32 Compact copies with one active hardware loop, 16–128 loop iterations, 10–48 rows per iteration, 4–32 B row width, 128–512 B GM row pitch, a GM plane pitch of at least the row count times the GM row pitch (including the final full row pitch), packed rows in UB with 32 B plane alignment, and at least 32 active cores. The platform and tiling solver bound the available core count. Copies known to bypass L2, wide rows, ordinary DMA and two active hardware loops keep the existing estimate. When ATT prices a tail with different repeats from the full tile, it keeps the existing tail estimate. ATT reads the physical copy parameters from Codegen and estimates cycles per API invocation per core. The schedule accounts for the number of invocations. This lower bound needs no new fitted coefficients.

The [training, holdout, reference and outside-domain descriptors](cases-fp32-compact-loop-floor.csv) use the N protocol with fresh addresses and the normal L2 hint. The synthetic tile grid tests the lower bound independently of the full fused graph. See the [collection and evaluation commands](../../../../../tools/modeling/v35/dma/README_en.md#fp32-compact-loopmode-with-sparse-short-rows).

On 3510, device measurements cover 32, 48 and 64 active cores. All 12 descriptors passed correctness checks and paired with 624 profiling records. For the 10 in-domain descriptors, the lower bound was 37.6%–71.4% of the measured MTE2 slope. The reference point was 12,229 versus 18,517 cycles. The lower bound was 140.8% of the measured slope on the packed GM control, which is why the physical pitch guard is required.
