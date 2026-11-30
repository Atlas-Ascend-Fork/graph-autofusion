# transaction 与转置机制诊断

## 建模目标

围绕当前 N_G、N_GU 和 rho 检查非连续成本的来源。
这些诊断不引入另一套 transaction、冲突或转置拟合系数。

## 规划依据

以连续访问为基准，分别扰动 GM、UB、双侧 stride 与核数。
同地址集合使用不同描述符，检验成本是否仅由当前公式中的变量解释；
一维切片与二维转置配对，用于检查 N_G2 的参数继承假设。

## 用例设计

[transaction_cases.csv](transaction_cases.csv)分别覆盖连续基准、GM 非连续、UB 单侧、联合访问、
同地址集描述和转置配对。固定数据量及当前参数，分别观察物理 stride、访问模式和核数的变化。

## 分析方法

比较完整模型预测与实测，诊断时计算相对连续基准的增量：

```text
delta_actual = measured_pattern - measured_contiguous_anchor
delta_predicted = predicted_pattern - predicted_contiguous_anchor
```

锚点和目标保持相同数据量、元素字节宽度及核数。
只用增量诊断模型假设，最终精度仍按完整 cycles 评价。

## 验证要求与状态

按访问模式、stride、数据量、核数和字节宽度报告偏差，防止整体误差掩盖单个配置桶。
当前没有归档这套完整参数的独立测量，不保留其他机制候选的拟合或误差数据。
公共约束见[实验约定](experiment_conventions.md)，用例字段见[用例说明](../cases.md)。
