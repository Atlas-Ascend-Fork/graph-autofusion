# 二维 N_G2 特化模型

本页冻结一维修正再标定 N_G2 的规划与公式适用于保留 NG2 分支。当前符合条件的
高核调用改用 `GetCalibratedNg2Params` 的整 API 分段公式，不继承 Base 或一维修正。
完整选择条件与公式见[整体总结](../summary.md#att-实际选择范围)，参数见
[ng2_model.json](results/ng2_model.json) 的 `calibrated_high_core`。

## 建模目标

在二维 UB 连续描述下，用一维非连续修正乘 N_G2 表达外轴带来的变化。
本页公式及系数对齐当前 ATT，二维和多维逐轴模型不重复叠加。

## 适用范围

`IsNg2Eligible` 检查归一化后的 effective descriptor。排除静态 unit 轴后须恰有两个轴，
静态尺寸为 `M>1`、`N>1`；UB 输出 stride 为 `[N,1]`，GM 输入 stride 为 `[is2,is1]`，
且 `is2<is1` 必须可证明。标准连续输入 `[N,1]` 不满足输入 stride 顺序，走物理一维模型；
外轴为 1 的配对用例仅用于退化验证。G 组的 `is2*M<=is1` 是额外的实验控制条件。

符号化 UB 外 stride 与 N 的关系未知时，当前实现仍保留 NG2 候选；静态不等则使用逐轴模型。
这不表示非连续 UB 已被标定。N_G2 乘子静态非正时使用逐轴模型；符号值使用运行时正值 guard。
高核重拟合还需满足[整体总结](../summary.md#att-实际选择范围)中的独立条件。

## 规划依据

先配对一维 `[N]/[is]/[os]` 与二维 `[1,N]/[1,is]/[1,os]`，检验长度为 1 的外轴是否等价。
再改变 M、N、is1 与 is2，分离数据量、内侧访问和外轴 stride 的影响。
固定当前一维参数，仅识别 N_G2，避免重新拟合一维误差。

## 用例设计

[cases.csv](cases.csv) 记录配对锚点、输入 stride 标定、slice 外推和多核验证。
D/F/G 用于标定 N_G2；M slice 与多核组保留为外推验证，不能回流选参。
非连续 UB 组用于检查公式的适用边界，不作为 UB 连续特化的精度证据。

## 当前公式

```text
dims = [M,N]
input_stride = [is2,is1]
output_stride = [N,1]
B = M*N*w
B1 = N*w
s = min(is1*w,128)
N_G = (a1+a2*B1)*s
rho = c1+c2*s

C1 = N_G,          k<=2
C1 = N_G*rho,      k>2
N_G2 = (g10+g11*M)*is2+g00+g01*M
N2 = N_base(B,k)+C1*N_G2
```

一维修正的输出 stride 为 1，所以 N_GU 为 0。
Base 按二维总量 B 计算，修正按一维量 B1 计算；is2 直接以元素计。
Base、a1/a2、c1/c2 全部继承[当前一维参数](../one_dimensional/parameters.json)，
N_G2 系数见[参数记录](results/report.md#当前-n_g2-参数)及 [ng2_model.json](results/ng2_model.json)。

## 验证要求

检查一维/二维配对差值、标定误差及独立的尺寸、stride、核数外推误差。
使用同一套完整系数计算所有样本，不以其他模型或其他参数的指标替代。
当前未归档该参数组合的独立实测精度，不保存旧误差表或旧图。

公共约束见[实验约定](../exploration/experiment_conventions.md)，用例字段见[用例说明](../cases.md)。

## FP32 转置与 UB 行尾填充

此分支适用于 `ApplyDensePaddedNddma` 的 `kHighCoreDensePaddedTranspose`。代表图将连续输入
`[4992,64]` 变换为 `[128,39,2,32]`，通过两次 Permute 和连续 Clone 输出
`[128,2,32,39]`。快解在 GM 到 UB 的搬运中完成末两轴转置，每个 39 元素的有效行
在 UB 内占 40 个元素。以二维平面为例，外轴到内轴的尺寸为 `[64,39]`，GM stride
为 `[1,64]`，UB stride 为 `[40,1]`。

已有模型覆盖 32–56 个活跃核。补充的独立模型覆盖 60–64 核、48–64 行、
37–43 元素有效宽度、无 GM 行间空隙和按 32 B 补齐的 UB，估值公式为
`354.5415868065 + elements × 0.2420964395` cycles，其中 elements 为一次搬运的有效元素数。
64 核代表描述符实测约 948 cycles，公式估值约 959 cycles。60、64 核的留出误差
分别为 7.48%、5.22%。未覆盖的 57–59 核和其他布局走既有估值。设备端沿用原 NDDMA
和 Store 的模板身份及 API。

- [合成描述符](cases-dense-padded-core-range.csv)覆盖 48、56、60、64 核。60、64 核使用
  独立训练和留出，48、56 核作为控制。采集按 `N` 协议轮换 GM 地址，使用 normal L2 hint。
- [NDDMA 批跑](../../../../../../tools/modeling/v35/nddma/README.md#batch-models)中的
  `dense_padded_2d` 实验可复采并输出离线拟合和留出误差，供比较冻结公式。
- [端到端复现](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py)使用
  `twin_893b` 用例，按同一输入复测默认及 PGO，并保存精度检查和 kernel profiling。
