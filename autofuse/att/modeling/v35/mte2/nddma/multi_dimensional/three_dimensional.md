# 三维逐轴模型验证

本页逐轴公式仅适用于不能合为物理一维的布局；连续布局实际走物理一维重拟合。
unit 轴不贡献 stride 修正。按实际选择分支验证，不能把连续三维调用按三个残差累加。
完整规则见[整体总结](../summary.md#att-实际选择范围)。
packed/sparse rank 3 命中域内的高核成本使用[标定增补](../design.md)，
应按对应批次验证，不能归为纯逐轴公式的精度证据。

## 建模目标

检验当前多维逐轴公式在三维连续、转置和 GM 非连续布局上的适用性。
使用统一的一维修正，不另拟合三维专用成本。

## 规划依据

固定单核和三维尺寸，分别改变布局及 GM stride。
连续布局检查 Base 与逐轴项的组合，转置布局检查轴间 stride 差值，GM 非连续布局检查物理 stride 钳制。
所有组都使用同一完整参数，不以待验证布局回拟系数。

## 用例设计

[three_dimensional_cases.csv](three_dimensional_cases.csv)给出描述符与验证角色。
扫描 M、N、K 及非连续输入 stride，按实际 span 和 guard 过滤。

```text
M = [2,4,8,16,32]
N = [4,8,16,32,64]
K = [4,8,16,32,64,128]
is0 = [1,8,16,32,64,128,256,512,1024,2048,4096]
block_dim = 1
```

用例表采用外轴到内轴的描述，公式按内轴到外轴解释。

## 当前公式

```text
B = M*N*K*w
B_0 = B
B_1 = M*N*w
B_2 = M*w
N3 = N_base(B,k)+sum_{j=0..2} N_1'(B_j,is_hat_j,os_hat_j,k)
```

各轴等效 stride 使用[逐轴模型](axis_composition.md#当前公式)的绝对差定义，
系数统一来自[parameters.json](../one_dimensional/parameters.json)。

## 验证要求与状态

按布局、数据量、输入 stride 和字节宽度报告误差，标明哪些配置通过安全过滤。
当前三维规划没有归档独立实测精度，不保留三维专用拟合或历史统计。
公共约束见[实验约定](../exploration/experiment_conventions.md)。
