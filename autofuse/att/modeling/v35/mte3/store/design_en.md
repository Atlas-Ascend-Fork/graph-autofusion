# v35 Small Contiguous Store Model Addition

`StoreSmallPayload` applies to FP32, 1-2-dimensional descriptors with no LoopMode, no GM/UB row gap, an inner row
width aligned to 32 B, 1024-8192 B per core, and 8-56 active cores. When matched, it reuses `LoadStoreFunc`:

`cycle = 221.962839 + bytes / (23.856552 + 373.752654 / block_dim)`

The parameters come from the independent `small-tile-contiguous-store-v1` Store collection with NORMAL L2 and
rotating addresses. The per-call cost is estimated from the MTE3 cycle slope between 4 and 16 repetitions.
Training, holdout, and known candidates are stored separately. Disabled-L2 samples are controls, and the archive
computes predictions with the current product coefficients. Non-contiguous Store, other dtypes, LoopMode, and
out-of-domain descriptors keep the original model.

[Case list](cases.csv) | [Measurement and reproduction index](results/pr2921-d68/report_en.md)

UT coverage is provided by `UTestAscirPerfV2.TestSmallDmaCalibratedDomains`,
`TestSmallDmaUnsupportedDescriptorsKeepLegacy`, and `TestStoreStrideLoopModeUsesDmaBlockCount`.

Device collection and reproduction are described in the
[DMA modeling collection project](../../../../../tools/modeling/v35/dma/README_en.md).

## FP32 aligned contiguous Store

Both Normal Store branches have no GM or UB row gap and use `h + bytes / (a + b / cores)`:

| Branch | Payload/core | Active cores | h | a | b | Cases |
| --- | --- | --- | --- | --- | --- | --- |
| `StoreAlignedMediumPayload` | 12–32 KiB | 8–40 | 282.359015 | 102.591770 | 247.402733 | [cases](results/aligned-medium-v1/cases.csv) |
| `StoreAlignedConcurrentPayload` | 8448–20480 B | 42–56 | 345.98049252 | 19.67816071 | 6982.07489624 | [cases](cases-aligned-concurrent.csv) |

With NORMAL L2 hint, per-call cost is the difference between median MTE3 cycles for 4 and 16 calls. Training and holdout use different payload/core combinations; known and out-of-domain controls are retained. Samples at 42, 44 and 46 cores support offline comparison, including the known 43-core, 29952-byte candidate. Production uses the medium domain at 8–40 and the concurrent model at 42–56 when its payload domain applies.

## FP16 short-row Compact LoopMode Store

With five hardware outer iterations, the domain is 1–4 rows, 2–8 bytes per row, 1–12 cores, 48-byte GM outer stride, 12-byte GM row stride, 32-byte UB outer stride and packed UB rows. One row costs 689.7 cycles; multiple rows use `726.83856372549 + 241.911344362745*rows`. Codegen removes a static single-row axis and the physical path is modeled accordingly. [Cases](cases-compact-loop-short-row.csv) include training, holdout and known candidates. The batch runner collects K=1/4/16, with three warmups and a ten-sample K=1 median for the primary model. See the [Store runner](../../../../../tools/modeling/v35/store/README_en.md).
