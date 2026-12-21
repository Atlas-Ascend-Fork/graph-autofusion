# v35 Load 模型增补

## 范围和公式

v35 的 FP32 Load 根据 Codegen 的实际搬运描述符选择估值。以下分支复用 `LoadStoreFunc`，单位为 cycle。设 B 为单核单次搬运的有效字节数，C 为活跃核数，估值为 `h + B / (a + b/C)`。表中宽度、间距和步长均以 FP32 元素计。普通 Load 在分支外继续使用原 payload、stride 和 cacheline 路径。

| 分支 | 描述符条件 | h | a | b |
| --- | --- | ---: | ---: | ---: |
| SmallPayload | 1–2 维，GM/UB 无行间隙，行宽按 32 B 对齐，512–8192 B，8–48 核 | 292.936412 | 20.724828 | 873.958753 |
| SmallPayloadCompact | 2–18 行，行宽 32–256 且 32 B 对齐，GM 行间隙 64–4096，UB 无行间隙，512–8192 B，8–48 核 | 282.480993 | 20.736478 | 779.354414 |
| AlignedSingleRow | 2 维描述符的单行，行宽 512–30680 且 32 B 对齐，至少 24 个活跃核，单行不推进 stride。等价的一维零步长描述符行宽 2112–16384，至少 42 个活跃核 | 253.290566 | 0 | 1310.182034 |
| AlignedDensePayload | 删除静态单位轴后为 1–2 维，GM/UB 无行间隙，行宽按 32 B 对齐，1024–4096 B，16–56 核 | 394.947854 | 41.831205 | 1134.576300 |
| AlignedDenseBulkPayload | 删除静态单位轴后为 2 维，512–2048 行，行宽 8–32 且按 32 B 对齐，GM/UB 无行间隙，16384–65536 B，16–56 个活跃核；排除硬件 LoopMode | 142.17870407217006 | 1.1266553015411542 | 1126.6553015411544 |
| AlignedDenseWidePayload | 删除静态单位轴后为 2 维，FP32 普通 Load，5–24 行，行宽 1024–4096 且按 32 B 对齐，GM/UB 无行间隙，49152–122880 B，6–56 个活跃核 | 894.426736348055 | 1.4510486519501142 | 1451.0486519501142 |
| AlignedDenseWideLowCorePayload | 同一 FP32 稠密宽行描述符，4–5 个活跃核 | 0 | 52.880513868571825 | 0 |
| AlignedDenseWideInt64Payload | 删除静态单位轴后为 2 维，INT64 普通 Load，5–24 行，行宽 512–2048 元素且 32 B 对齐，GM/UB 无行间隙，49152–122880 B，6–56 个活跃核 | 14.352237925144 | 46.580164057773 | 69.694902329969 |
| AlignedWideGap | 16 或 32 行，行宽 384–768 且 32 B 对齐，GM pitch 131072，UB 无行间隙，40–56 核 | 0 | 0 | 987.983765 |
| WidePitch128B | 256–512 行，行宽 32，GM pitch 为 4096 的倍数且在 4096–16384 内，UB 无行间隙 | 160 | 21.813945 | 6.4088 |
| AlignedLoopPayload | 一层硬件 LoopMode，shape `[M,N,W]`，GM stride `[W,M*W,1]`，UB stride `[(N+p)*W,W,1]`，M=24–56、N=2–6、W=32–64 且按平台缓存行对齐，p=0 或 1，16–56 核 | 294.009388 | 32.296047 | 252.871196 |
| NarrowLoopPayload | 同一 LoopMode 物理描述符，M=24–56、N=2–8、W=16（64 B），p=0 或 1，16–56 个活跃核；仅 FP32 | 531.6421388441569 | 18.86785800658518 | 0.7583841815917162 |

同一描述符可能命中多个条件。实际优先顺序以 `LoadPerf` 和 `LoadApi` 的表达式覆盖顺序为准。LoopMode 分支从原始三轴描述符取值，保留外轴地址推进。估值公式沿用现有 tiling 表达式接口，Codegen API、模板语义和设备同步均保持原有实现。

64 B 行宽没有命中原缓存行对齐分支，会回退 stride 估值。新增分支使用独立训练和留出系数，复用相同公式及描述符检查；不把宽行参数外推到窄行，也不修改 NDDMA 补偿 Load。其他 dtype 和域外保持原路径。分支使用候选的活跃核数。AlignedSingleRow 原始拟合采样至 56 核。其总带宽饱和公式为 `h + B*C/b`，超过采样上限后继续使用该公式，避免相邻核数候选因切换公式产生估值跳变。

## 用例和验证

[用例清单](cases.csv)保留原始点 ID、数据角色、设备核数、shape 和 stride。[实测归档](results/pr2921-d68/report.md)记录拟合来源、采集口径和复现入口。宽 pitch 的禁用 L2 结果属于冷读校准，其他模式的结果分别记录。LoopMode 训练与留出独立，稠密 Pad Load 同时核验展平和多行等价。模型单位为每核单次 API cycle，整图和 kernel 的收益另外验收。

UT 入口为 `UTestAscirPerfV2.TestSmallDmaCalibratedDomains`、`TestAlignedSingleRowLoadEstimate`、`TestAlignedLoopLoadDescriptorDomain`、`TestAlignedDenseLoadDomainAndDescriptorEquivalence`、`TestAlignedWideGapLoadEstimate` 和 `TestWidePitch128BLoadEstimate`。

窄行 UT 为 `UTestAscirPerfV2.TestNarrowLoopLoadDescriptorDomain`。独立采样、冻结参数、域外尾块控制及复现索引见 [窄行报告](results/pr2921-d68/report.md)。

上板采集、实验映射及离线复算见 [Load 批跑入口](../../../../../tools/modeling/v35/load/README.md)。

较大稠密窄行普通 Load 使用独立拟合的 `AlignedDenseBulkPayload`，沿用相同公式。训练、留出、冻结后新增留出及普通 Load／LoopMode／NDDMA 对照见[报告](results/dense-bulk-v1/report.md)。其他 dtype、单行、跨距和 LoopMode 保持原模型。域内、边界及回退由 `TestAlignedDenseBulkLoadKeepsPhysicalDescriptorDomain` 覆盖。

INT64 稠密宽行普通 Load 使用独立的 `AlignedDenseWideInt64Payload` 系数，与 FP32 宽行分支共享物理描述符守卫和公式，但保留各自 dtype 参数；数据与边界见[用例](results/dense-wide-int64-v1/cases.csv)，域内、边界及回退由 `TestAlignedDenseWideInt64LoadKeepsPhysicalDescriptorDomain` 覆盖。

FP32 稠密宽行低核区间（4–5 个活跃核）的并行度尚未进入高核竞争段，每次调用成本按带宽近似 `B / 52.880514`，与高核 6–56 核分支分开标定。描述符条件沿用 5–24 行、行宽 1024–4096 且 32 B 对齐、GM/UB 无行间隙和 49152–122880 B；核数为 3 或 6 等域外值回退原分支链。训练、留出、已知候选和域外控制见[用例](results/dense-wide-lowcore-v1/cases.csv)，域内、边界及回退由 `TestAlignedDenseWideLowCoreLoadKeepsPhysicalDescriptorDomain` 覆盖。

## FP32 Compact Load 工作集校准

两条融合路径都可在搬入时整理成连续 UB，避免后续单独做 VEC 转置。

| 合成图 | GM 单次搬运 | UB 视图与后续运算 |
| --- | --- | --- |
| 将 `[150,512,8]` 转成 `[512,150,8]` 后乘标量 | 128–192 行，每行 32 B，行距 16 KiB | 每行连续放入 UB，乘标量后写回 |
| 将 `[19200,96]` 加 bias，再按三路各 32 元素重新排布 | 256–384 行，每行 128 B，行距 384 B | Compact 搬入数据，NDDMA 广播 bias，逐元素 Add 后写回 |

估值只覆盖 Codegen 发出的单条 Compact Load、无额外硬件或软件循环、UB 无行间隙、
60–64 个活跃核的情况。生产流程要求输入来自 Data，融合核的静态 GM 工作集可放入设备 L2，
缓存策略已判定为默认 hint。工作集未知、超过容量或其他描述符沿用原有估值。

用同一地址重复调用，按 `K=1,2,4,10` 的 MTE2 周期斜率拟合每次调用成本。
令 `r` 为行数，32 B 行使用 `18.261 + 2.33367 × r` cycles，128 B 行使用
`61.3204 + 2.56841 × r` cycles。对应留出点误差约 0.8% 和 0.7%。
轮换 GM 地址的对照下，两个目标描述符分别约 1452、3480 cycles，表明公式依赖局部性。

[批跑入口](../../../../../tools/modeling/v35/load/README.md)中的
`compact_short_row` 和 `compact_packed_row` 分别读取
[32 B 用例](cases-compact-short-row.csv)和 [128 B 用例](cases-compact-packed-row.csv)，
完成写回校验、采集和拟合。[端到端脚本](../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py)
使用 `sas_22a74` 和 `sas_f83` 验证原模型、PGO 和新默认的选择、精度和 kernel 耗时。

## FP32 Compact LoopMode 稀疏短行

一层硬件 LoopMode 的描述符为 `[loop_count, block_count, block_len]`。当 GM 行间距远大于行宽时，每行仍占用独立的 GM 数据块。仅按每行有效字节数估价会低估大量短行的搬运成本。对这类描述符，按每行至少一个 32 B 数据块折算，并复用现有 `LoadSmallBlk` 吞吐。

```text
floor = 160 + 32 × loop_count × block_count / (13.1355 + 6.4088 / block_dim)
cycles = max(existing_load_cycles, floor)
```

适用域为 FP32、Compact、一层有效硬件循环、16–128 次循环、每次 10–48 行、行宽 4–32 B、GM 行距 128–512 B、GM 平面间距至少为行数乘以 GM 行距（包括末行的完整行距）、UB 行紧密且平面按 32 B 对齐、至少 32 个活跃核。核数上限由平台和 tiling 求解决定。已知关闭 L2 时沿用既有估值。长行、普通 DMA 和双层硬件循环也沿用既有估值。ATT 单独估算尾块时，若实际 repeats 与完整块不同，沿用既有尾块估值。ATT 使用 Codegen 的物理搬运参数，估值仍是每核单次 API 的周期数，调度层再乘 API 调用次数。这个下界用于补足漏计的短行成本，无需新增拟合系数。

[训练、留出、参考及域外对照描述符](cases-fp32-compact-loop-floor.csv)使用持续换址、普通 L2 策略的 N 协议。采集器使用合成 tile 网格，独立验证模型下界，不用于重建完整融合图的访存时序。[采集和复算命令](../../../../../tools/modeling/v35/dma/README.md#fp32-compact-loopmode-稀疏短行)。

在 3510 上，设备采样覆盖 32、48 和 64 核。12 个描述符均通过精度校验，并与 624 条 profiling 记录配对。10 个域内描述符的下界为 MTE2 实测斜率的 37.6%–71.4%，参考点为 12,229 对 18,517 cycle。紧密 GM 对照的下界为实测的 140.8%，说明必须保留物理行距门禁。
