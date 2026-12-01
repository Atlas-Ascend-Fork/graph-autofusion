# GatherSimt `aiv_total_cycles` 模型

## 范围

模型对应 v35 `gather.h` 的默认 SIMT 执行路径：

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

模型不覆盖 Gather 的 VReg、DataCopy、ShortVector 和 ParamFullLoad 特化分支。实验样本必须满足默认路径准入条件，否则三阶段差分不再具有相同语义。

## 归档状态

本目录是建模方法与验证材料归档，仅验证性结果、无可用参数。未归档 `K_case,0/K_case,1/A0/A1/b_case` 的拟合系数及生成预测的代码/命令，因此不能从本目录重新生成 `pred_aiv_total_cycles` 或直接接入 ATT 估值。可使用已保存的预测与实测列复算误差；复算命令见 [round4 报告](results/round4/report.md)。

本次归档的 run ID 为 `round4`，结果位于 `results/round4/`。

## 文件

- `design.md`：源码控制流、三阶段差分、公式和路径边界。
- `cases.csv`：round4 验证集的 100 条用例，覆盖 CASE、向量化轴大小、UB 和条件项。
- `results/round4/manifest.json`：硬件、源码和数据口径。
- `results/round4/samples.csv`：预测与实测对齐结果；其中 80 条有有效 `aiv_total_cycles`。
- `results/round4/report.md`：误差统计、限制和后续工作。
- `experiments/experiment_plan.md`：总体实验目标、变量和三阶段差分。
- `experiments/model_conclusions.md`：整体模型设计、分轮实验章节、验证结果和适用边界。

## 公式

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
N_simt = ceil(ub_actual_size / 2048)
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

当前 baseline 仍是验证性模型：round4 的 `MAE` 为 `21352.573738` cycles、平均绝对百分比误差为 `0.483962`，CASE4 和 stride/x2 结构项仍需继续细化。
