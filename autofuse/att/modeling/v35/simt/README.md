# SIMT 性能模型

归档当前默认 Gather SIMT 路径的建模方法、实验设计和验证性结果；无可用拟合参数，不能直接用于 ATT 估值。

## 模型

- [GatherSimt `aiv_total_cycles` 模型](gather/README.md)
- [建模设计](gather/design.md)
- [验证样本与报告](gather/results/round4/)

模型范围是 `GatherExtend -> GatherExtendDefault -> GatherSimt` 默认路径，核心表达式为：

```text
N_simt = ceil(ub_actual_size / 2048)
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

`GatherExtendVReg`、`GatherExtendDataCopy`、`GatherExtendShortVector` 和
`GatherSimtParamFullLoad` 等特化路径不在本模型范围内。

## 归档内容

`gather/` 保留可审阅的设计、用例、预测与实测样本及误差报告；`gather/experiments/` 保留各轮实验设计和阶段结论依据。

模型文件结构见 [归档约定](../README.md)。
