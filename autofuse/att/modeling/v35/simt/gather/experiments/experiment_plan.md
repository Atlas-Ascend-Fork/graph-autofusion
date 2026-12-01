# GatherSimt 实验计划

## 实验目标

本实验用于标定 [`../design.md`](../design.md) 描述的默认 v35 Gather 路径：

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

目标分解为：

```text
T_stage1 = K_pre(CASE, V)
T_stage2 = K_pre(CASE, V) + N_simt * a(V)
T_stage3 = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

默认 `SRC_NUMBER = 1` 时，`N_simt = ceil(ub_actual_size / 2048)`。

## 实验变量

主要变量包括 CASE、向量化轴大小、`ub`、`x1_gather_dim_stride` 和 `x2_tensor_size`。`indices_pattern`、`x1_gather_dim_size` 和轴形状覆盖值作为条件变量保留。

每个阶段必须匹配 CASE、向量化轴大小、数据类型、轴形状、路径准入条件及差分所需的其他输入。进入 Gather 特化路径的样本不计入默认路径模型。

## 分阶段测量

1. 第一阶段清空 GatherSimt 循环，测量 `K_pre(CASE, V)`。
2. 第二阶段保留坐标计算，去除 CASE 对应的 copy 路径，估计 `a(V)`。
3. 第三阶段恢复完整循环，通过匹配差分估计 `b_case(y)`。

验证用例归档在 [`../cases.csv`](../cases.csv)，实测样本和验证清单归档在 [`../results/round4/`](../results/round4/)。
