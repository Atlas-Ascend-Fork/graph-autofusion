# v35 FP32 三维 NDDMA 转置建模

## 模型覆盖的场景

这两个用例均为 FP32 布局变换，最后用 `clone(contiguous)` 将重排后的视图写成连续输出。以下是合成用例实际执行的算子链。 [用例源码](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py)

### afe9：批量平面转置，UB 行尾需要填充

```text
输入 [39936, 64]，连续
  │ reshape [1024, 39, 64] → [1024, 39, 2, 32]
  │ permute [0, 2, 1, 3]
  ▼
视图 [1024, 2, 39, 32]
  │ permute [0, 1, 3, 2] → expand（形状相同）→ clone(contiguous)
  ▼
输出 [1024, 2, 32, 39]
```

变化发生在每个 `39 × 32` 平面的末两轴。以实测 NDDMA 快解的一次搬运为例，输出顺序下的三轴大小为 `[8, 64, 39]`。GM 源按原平面连续排布，UB 将输出的 39 元素有效行填充到 40 元素。后续 Store 只写出有效元素。

### af67：交换两个外轴，保留内侧 8 个连续元素

```text
输入 [512, 150, 8]，stride [1200, 8, 1]
  │ permute [1, 0, 2]
  ▼
视图 [150, 512, 8]，stride [8, 1200, 1]
  │ clone(contiguous)
  ▼
输出 [150, 512, 8]，stride [4096, 8, 1]
```

相邻的 8 个 FP32 元素始终作为一段连续搬运。交换的是这些连续段所在的两个外轴。新默认解每次搬运的三轴大小为 `[150, 8, 8]`，GM 跨外轴仍使用 1200 元素的原始行距，UB 按输出轴顺序紧致排布。

### ATT 比较的两条候选路径

```text
原默认   GM ── Load ──► UB 原布局 ── VEC transpose ──► UB 输出布局 ── Store ──► GM
新默认   GM ── NDDMA（按 GM/UB stride 一次搬运并重排）─► UB 输出布局 ── Store ──► GM
```

两条路径输出相同。旧模型将第二条路径的 MTE2 搬入估得过高，默认因而保留了带 VEC 转置的路径。两个片段修复前后均为 64 核，主要变化是转置由哪个阶段完成。

## 建模原理

ATT 先归一化实际 Codegen 描述符。两条校准分支均要求 FP32、有效 rank 3、NDDMA 输出直接交给 Store，且候选使用 48–64 核。下表按**内轴到外轴**列维度和 stride，stride 单位为 FP32 元素。令 `b = 4 × d0 × d1 × d2 / 1024` 表示每核每次调用的有效载荷（KiB）。

| 布局 | 物理适用域 | MTE2 周期模型 |
| --- | --- | --- |
| 批量平面转置，UB 行填充 | `[d0,d1,d2]` 分别为 35–45、56–72、5–10，载荷 48–100 KiB。GM stride 为 `[d1,1,d0*d1]`，UB stride 为 `[1,p,p*d1]`，其中 `p` 是 `d0` 按 8 元素对齐后的行距，且 `p > d0`。 | 对载荷拟合带固定启动项的二次式 `a0 + a1*b + a2*b²`。这是该填充布局在采样范围内的经验曲线。 |
| 对齐 lane 交换 | `d0=8`、`d1=7–12`、`d2=131–168`。GM stride 为 `[1,g,8]`，UB stride 为 `[1,8,8*d1]`。常量 `g` 在 1088–1400，且为 8 的倍数。 | 连续 lane 宽度固定，按载荷拟合启动项和线性搬运项 `a0 + a1*b`。 |

采集时先校验设备写回。批量平面转置轮换 GM 地址，lane 交换复用热 GM 地址，两组均使用 normal L2 hint。每个描述符分别采集 `K=1,2,4,10` 次调用的 MTE2 周期中位数，按周期随调用数增加的斜率估计每次调用成本。留出、已知候选和域外对照用于检验模型。候选越界时继续使用原模型。 [模型实现](../../../../../../v35/att/api_perf_register/nddma_model.cpp)

78 KiB 的批量平面校准点实测为 9310.3 cycles，按拟合公式计算为 8734.0666 cycles，低估约 6.19%（相对实测值）；UT 分别锁定公式与误差上限。

## 建模结果

- **afe9** 固定同一个 64 核 NDDMA 快解复算。MTE2 估值从 **220,539** 降至 **18,243** cycles，候选总估值从 **221,951** 降至 **19,655**，低于原默认的 **34,395**，默认选中该 NDDMA 解。
- **af67** 默认搜索已有一个 `150 × 8 × 8`、64 核的 NDDMA 候选。校准后，该候选总估值为 **5,360**，低于原默认的 **5,565**，因此默认切到这条 NDDMA 路径。独立重放列对应此前 PGO 选中的 62 核候选。

下表是 a5-box device0 使用同一 profiling 口径采集的 30 步 kernel 耗时中位数。新默认关闭 PGO，两例精度均通过。

| 片段 | 原默认（μs） | Top10+PGO 独立重放（μs） | 新默认（μs） |
| --- | ---: | ---: | ---: |
| afe9 | 33.349 | 9.621 | 9.552 |
| af67 | 5.238 | 3.880 | 3.732 |

<a id="nddma-transpose-tools"></a>

## 对应用例与工具

[NDDMA 批跑入口](../../../../../../tools/modeling/v35/nddma/README.md#batch-models)
可按 `padded`、`lanes` 单独或合并运行下表的实验。


| 模型 | 合成输入 | DMA 采集 | 端到端验证 |
| --- | --- | --- | --- |
| 批量平面转置 | [padded CSV](fp32_transpose_padded_cases.csv) | [collect.sh](../../../../../../tools/modeling/v35/dma/collect.sh)，`nddma_full_store`，协议 `N`，输出目录 `padded` | [reproduce_transpose_copy.py](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py)，用例 `afe9` |
| 对齐 lane 交换 | [lane CSV](fp32_transpose_lanes_cases.csv) | [collect.sh](../../../../../../tools/modeling/v35/dma/collect.sh)，`nddma_full_store`，协议 `H`，输出目录 `lanes` | [reproduce_transpose_copy.py](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py)，用例 `af67` |

[汇总脚本](../../../../../../tools/modeling/v35/dma/summarize_nddma.py)将两组 profile 转换成 `padded.json` 和 `lanes.json`，输出 `cycles_per_api`。[拟合脚本](../../../../../../tools/modeling/v35/dma/fit_transpose_copy.py)将它们分别作为前两个输入，对应 `Batched padded NDDMA` 和 `Aligned lane-swap NDDMA`。

通过 [run_model.py](../../../../../../tools/modeling/v35/dma/run_model.py) 可用 `padded` 或 `lanes` 单独重采、拟合并生成带指纹的报告。
