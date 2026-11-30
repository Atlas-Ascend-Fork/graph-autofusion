# 一维连续搬运基线

本页表格与分阶段拟合规划针对仍在使用的 `GetNddma1DParams` Base。物理一维整 API
实际使用 `GetCalibrated1DParams`，不是仅靠下表预测连续调用；独立系数见
[parameters.json](parameters.json) 的 `calibrated_physical_1d`，分支与完整公式见
[整体总结](../summary.md#att-实际选择范围)。

## 建模目标

建立连续、对齐、无额外写出的 GM -> UB 基础成本，分离每核数据量和核数的影响。
shape/dim 只作为诊断项，不预先增加到主公式中。

## 规划依据

先固定 `(dtype,block_dim)` 拟合数据量直线，再研究拟合参数随核数如何变化。
固定总量和固定每核量都换算为 `B=logical_total_bytes/block_dim`，
避免把核数增加引起的数据切分误认为吞吐率变化。

## 用例设计

[baseline_cases.csv](baseline_cases.csv) 中 A 负责数据量线性拟合，B 检查 shape/dim，
C 研究 T/alpha 随核数的变化，D 做最终留出验证。
四种 dtype 分别建模，GM/UB 连续且起始对齐，`enable_store=0`。

## 模型与分析流程

```text
y = nddma_mte2_cycles / block_dim / repeat
y = alpha(dtype,k) + B/T(dtype,k)
```

分别拟合两段核数的吞吐率与固定开销，所有后续模型继承同一组 Base：

```text
N_base(B,k) = H_1+B/T_1, k<=2
N_base(B,k) = H_2+B/T_2, k>2
```

## 当前参数

| 参数组 | T_1（k<=2） | H_1 | T_2（k>2） | H_2 |
| --- | ---: | ---: | ---: | ---: |
| B8 | 11.7626 | 194.421 | 6.05735 | 373.274 |
| B16 | 25.7579 | 204.604 | 13.259 | 399.909 |
| B32 | 57.2624 | 235.137 | 29.4096 | 453.859 |
| B64 | 57.2346 | 243.205 | 29.3906 | 468.971 |

以上 T/H 与 [parameters.json](parameters.json) 的 Base 字段一致，
该文件逐项对应当前 ATT 的 `GetNddma1DParams`。
B8/B16/B32/B64 分别对应 1/2/4/8 字节元素，同字节宽度共享系数，包含浮点类型。

## 验证要求与状态

使用连续实验拟合 T/H，再用 shape/dim 和留出核数检验适用性，不在验证时修改参数。
按数据量、stride、字节宽度及核数分别报告误差，不能只看一个整体指标。
当前完整参数组合的独立实测精度未归档，不保存旧参数、拟合统计和误差表。

公共约束见[实验约定](../exploration/experiment_conventions.md)，用例字段见[用例说明](../cases.md)。
