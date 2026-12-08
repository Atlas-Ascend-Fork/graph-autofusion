# v35 小块连续 Store 模型增补

`StoreSmallPayload` 适用于 FP32、1–2 维、无 LoopMode、GM 与 UB 无行间隙、内行宽按 32 B 对齐、每核 1024–8192 B、8–56 活跃核的描述符。命中时复用 `LoadStoreFunc`：

`cycle = 221.962839 + bytes / (23.856552 + 373.752654 / block_dim)`

参数来源为 `small-tile-contiguous-store-v1` 的 NORMAL L2、轮换地址的独立 Store 采集。用 4/16 次重复间的 MTE3 cycle 斜率估计单次成本。训练、留出和已知候选分别保存。禁用 L2 的样本用于对照，归档按当前产品系数计算预测。非连续 Store、其他类型、LoopMode 与适用域之外的描述符沿用原模型。

[用例清单](cases.csv) · [实测与复现索引](results/pr2921-d68/report.md)

UT 覆盖见 `UTestAscirPerfV2.TestSmallDmaCalibratedDomains`、`TestSmallDmaUnsupportedDescriptorsKeepLegacy` 和 `TestStoreStrideLoopModeUsesDmaBlockCount`。

上板采集、用例映射及离线拟合见 [Store 批跑入口](../../../../../tools/modeling/v35/store/README.md)。

## FP32 对齐连续 Store

中等负载和高并发两条分支均为连续的 Normal Store，GM/UB 无行间隙。
两条分支由当前候选的每核 payload 和活跃核数决定，使用同一公式
`h + bytes / (a + b / cores)`。

| 分支 | 每核 payload | 活跃核数 | h | a | b | 用例 |
| --- | --- | --- | --- | --- | --- | --- |
| `StoreAlignedMediumPayload` | 12–32 KiB | 8–40 | 282.359015 | 102.591770 | 247.402733 | [中等负载](results/aligned-medium-v1/cases.csv) |
| `StoreAlignedConcurrentPayload` | 8448–20480 B | 42–56 | 345.98049252 | 19.67816071 | 6982.07489624 | [高并发](cases-aligned-concurrent.csv) |

采集时固定 NORMAL L2 提示，用 4/16 次调用的 MTE3 中位周期差估计单次成本。
训练与留出采用不同的 payload 和核数组合，已知及域外控制保留在清单中。
42、44、46 核的样本用于离线比较，并保留 43 核、29952 B 的已知候选。生产中负载域采用 8–40 核。
42–56 核且落在并发负载区间的候选继续由并发模型估值。

## FP16 短行 Compact LoopMode Store

硬件外层循环 5 次时，适用范围为 1–4 行、每行 2–8 B、1–12 个活跃核，
以及 GM 外层步长 48 B、GM 行距 12 B、UB 外层步长 32 B 和 UB 行内紧密。
按运行时行数用 `689.7` cycles 估值单行，用 `726.83856372549 + 241.911344362745 × rows`
估值多行。静态一行由 Codegen 删轴，仍按实际下发的物理路径估值。

[短行用例](cases-compact-loop-short-row.csv)保留训练、留出和已知候选。
批跑采集 1/4/16 次调用，每组预热 3 次，主模型使用 1 次调用的 10 个 MTE3 周期样本中位数。
