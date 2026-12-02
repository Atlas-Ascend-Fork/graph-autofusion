# GatherSimt 模型设计与结论

本文作为 GatherSimt 的整体设计文档，汇总模型公式、分轮实验、验证结果和适用边界。源码控制流与三阶段定义见 [`../design.md`](../design.md)，独立实验计划见 [`experiment_plan.md`](experiment_plan.md)。

## 1. 整体模型

模型对应默认执行路径：

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

默认路径的循环深度为：

```text
N_simt = ceil(ub_actual_size / 2048)
```

当前采用分层加法模型：

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

其中 `K_pre` 表示路径选择、magic/shift 准备、向量轴设置、launch 和 event 同步；`a(V)` 表示坐标计算；`b_case(y)` 表示 CASE 对应的 copy-in 成本。四个 `CopyInCase` 路径的地址和访存行为不同，因此 `b_case` 必须按 CASE 分开处理。

## 2. Round2：跨 harness 评估

Round2 用于判断第一轮结果是否足以支撑正式 baseline。

| 观察项 | 结果 | 建模处理 |
| --- | --- | --- |
| Stage1 的 `ub` 变化 | 两种 harness 的变异系数约为 `0.2%` | `ub` 不直接进入 `K_pre`，保留边界复核 |
| Stage1 的 CASE 和 `V` | 两者都影响前处理成本 | 保留 CASE x `V` 网格 |
| Stage2 的 `a(V)` | 两种 harness 的线性拟合系数接近 | 采用 `a(V) = A0 + A1 * V` 起始形式 |
| Stage2 的 CASE 残差 | matched 差分后仍有 `15%`-`19%` 相对跨度 | 保留 CASE 修正检查 |
| Stage3 的敏感项 | `x2_tensor_size` 最稳定，stride 次之 | 核心批次优先覆盖 x2 和 stride |

推荐核心批次共 252 条：M1/M2 覆盖前处理，N1/N3 覆盖坐标计算，O1/O2/O3 覆盖主 copy 路径。条件扩展批次共 80 条，用于轴形状、`x1_gather_dim_size` 和 index locality；条件批次不能脱离核心批次单独拟合。

## 3. Round3：baseline 收敛

Round3 使用 matched 样本区分稳定项和条件修正项：

- `P1`：CASE x `V` 的 `K_pre` 锚点。
- `Q1`：baseline 网格上的 matched `a(V)` 测量。
- `R1`-`R4`：完整路径下的 CASE、`ub`、stride 和 tensor-size 检查。

迭代顺序为 baseline 锚点、CASE 复核、stride/tensor-size 结构项和独立 holdout。所有迭代沿用：

```text
T = K_pre(CASE, V) + ceil(ub / 2048) * (a(V) + b_case(y))
```

拟合规则如下：

1. `K_pre` 和 `a` 只能使用匹配的分阶段数据。
2. `b_case` 必须区分 CASE1-CASE4。
3. 轴形状、index locality 和 `x1_gather_dim_size` 在获得跨 harness 证据前只作为条件项。
4. 最终验证使用未参与拟合的 holdout 样本。

## 4. Round4：独立验证

Round4 不重新拟合参数，只验证 baseline 的泛化能力。验证集共 100 条：

| 分组 | 目的 | 数量 |
| --- | --- | ---: |
| V1 | CASE x `V` x `ub` baseline 网格 | 36 |
| V2 | stride holdout | 20 |
| V3 | tensor-size holdout | 20 |
| V4 | index pattern 与 `x1` 条件检查 | 24 |

覆盖 CASE1-CASE4、`V` 为 `{1, 4, 8}`、`ub` 为 `{2048, 4096, 6144}`。预测和实测按 `token` 对齐，当前有 80 条有效 `aiv_total_cycles`。

## 5. 当前结论

- CASE 和 `V` 是 `K_pre` 的必要变量。
- `ub` 通过 `N_simt` 进入模型，不直接进入 `K_pre`。
- `x2_tensor_size` 是完整路径中最稳定的结构变量。
- `x1_gather_dim_stride` 是次级结构变量，应在后续实验中保持显式。
- 轴形状、index locality 和 `x1_gather_dim_size` 暂作为条件修正项。

Round4 结果为 `MAE=21352.573738` cycles、`RMSE=28322.135894` cycles、平均绝对百分比误差为 `0.483962`。CASE4 误差和正偏差最大，stride/tensor-size 修正仍需继续标定。详细证据见 [`../results/round4/report.md`](../results/round4/report.md)。

## 6. 适用边界

结论只适用于默认 GatherSimt 路径以及 [`../results/round4/manifest.json`](../results/round4/manifest.json) 记录的硬件和测量口径。VReg、DataCopy、ShortVector 和 ParamFullLoad 特化路径需要单独建模。
