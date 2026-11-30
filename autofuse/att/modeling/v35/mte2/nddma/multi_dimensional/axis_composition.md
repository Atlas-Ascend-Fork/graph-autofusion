# 多维逐轴叠加

本页逐轴公式适用于未选择 NG2、且不能合为物理一维的保留分支。静态 unit 轴应先排除；
符号轴为 unit 时用 `active_j=min(1,ls_j-1)` 同时屏蔽修正与 prefix，首个 active 轴
使用原始 stride。GM/UB 同时连续合轴时应整体使用物理一维重拟合，不能逐轴相加。
完整规则见[整体总结](../summary.md#att-实际选择范围)。
命中 packed/sparse rank 3/4 增补时，高核成本按[增补设计](../design.md)替换或缩放，
本页不将这些布局视为纯逐轴模型的验证结果。

## 建模目标

使用当前一维参数描述 D=1..5 的逐轴非连续成本，保留一次连续 Base，
不新增按维数独立拟合的系数。

## 规划依据

先按轴计算相对于内侧展开的 stride 偏差，再累加各轴的一维修正。
固定所有一维系数，通过三维、四维、五维布局检查跨维度继承，避免验证时重新拟合基础项。

## 当前公式

轴按内侧到外侧排列：

```text
B = product(ls)*w
B_j = w*product_{t=j..D-1}(ls_t)
is_hat_0 = is0
os_hat_0 = os0
is_hat_j = abs(is_j-sum_{t<j}(ls_t*is_t))+1, j>0
os_hat_j = abs(os_j-sum_{t<j}(ls_t*os_t))+1, j>0
N_D = N_base(B,k)+sum_j N_1'(B_j,is_hat_j,os_hat_j,k)
```

最内侧 stride 直接参与计算；外轴使用绝对差加 1。
Base、一维修正与各轴 rho 均使用[当前参数](../one_dimensional/parameters.json)。
当前模型没有额外调和系数，Base 不因轴数重复加入。
公式与[整体总结](../summary.md#多维逐轴模型)一致。

## 实验设计

三维验证见[三维规划](three_dimensional.md)。
[四维/五维用例](axis_composition_cases.csv)覆盖连续与各两种转置布局。
固定单核和连续 UB，扫描：

```text
L4/L3/L2 = [2,4,8,16]
L1 = [4,8,16,32]
L0 = [4,8,16,32,64,128]
block_dim = 1
```

L4 只用于五维。尺寸和 stride 按实际地址关系解释，按 span 与 guard 过滤用例。
这些实验只覆盖其显式配置，不等同于多核或所有维数的独立验证。

## 验证要求与状态

按 dtype、维数、layout 和数据量分别比较预测与实测，验证期间冻结完整参数。
当前参数组合的实测精度尚未归档；不保存旧配置统计、缩放拟合或其他定义下的结果。
公共工程约束见[实验约定](../exploration/experiment_conventions.md)。
