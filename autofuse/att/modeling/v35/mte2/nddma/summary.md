# NDDMA 整体模型总结

归档以当前 ATT 使用的数学公式和系数为准，模型由连续基础项、一维非连续修正、
多维逐轴累加、物理一维重拟合和二维 N_G2 特化/重拟合组成。后续标定增补会在适用域内替换或修正
这些基础成本，公式与实测证据见[增补设计](design.md)；本文说明基础公式及其与增补分支的选择关系。

公式依据为 [nddma_model.cpp](../../../../../v35/att/api_perf_register/nddma_model.cpp) 中的
`BuildNddma1DResidual`、`BuildNddmaCoreCycles`、`BuildNg2Cycles` 和 `BuildCalibratedNg2High`。
参数表覆盖 `GetNddma1DParams`、`GetNddmaNg2Params`、`GetCalibrated1DParams` 和
`GetCalibratedNg2Params`。前两组仍用于保留分支，不能用一维重拟合参数替换其多维修正项。

## ATT 实际选择范围

入口为 `ascir_api_perf_v2.cpp` 的 `NddmaApi -> TryNewNddmaModel -> EvaluateNddmaModel`，
结果写入 `AIV_MTE2`，不包含统一添加的 pipe head；NDDMA cacheline 补齐与公共 head 分别计算。
CV UB fusion、无效 descriptor/dtype、
静态非正核数或最终静态非正 cycles 等情况回退原有 `GetDmaPerf`。
以下公式作用于 codegen 同源的 effective descriptor，不能直接按原始 rank 选择模型。

- `BuildPhysical1DView` 忽略 unit 轴，并要求其余轴的 GM/UB stride 同时满足连续合轴关系，
  最内非 unit 轴的 GM stride 不能静态为 0。满足时使用 `GetCalibrated1DParams`，
  即使 descriptor 的 effective rank 大于 1；全 unit descriptor 不走该分支。
- 其他多维布局使用 `GetNddma1DParams` 逐轴计算；不能用物理一维重拟合系数逐轴累加。
- 恰有两个未被静态判定为 unit 的轴、`is2<is1` 可证明且 UB 内 stride 为 1 时，考虑 NG2。
  UB 外 stride 与 N 静态相等或未知时保留原 NG2 候选；静态不等时保留逐轴模型。
- NG2 重拟合仅支持 w=1/2/4、`is2=1` 可证明、`is1<M` 不能静态成立且 k 不静态 <=2。
  packed UB 可证明时替换高核分支；符号化 UB pitch 与 N 的相等性不能证明时，
  以运行时 `pitch==N` 选择重拟合高核成本，否则保留原估计。低核分支始终保留原成本。
  w=8、非 unit 源外 stride 等布局保留原 NG2 或逐轴模型作为基础估值，再按下列增补条件判断。

`NDDMA_1D_MULTICORE_V2`、`NDDMA_ND_MULTICORE_V1`、`NDDMA_ND_MULTICORE_NG2` 和
`NDDMA_ND_MULTICORE_NG2_V2` 是基础模型名。当前实现在高核成本上依次应用以下增补，
低核成本保留基础公式；不满足适用域时保留原估值，符号条件通过 guard/ternary 选择。

| 顺序 | 增补与基础模型的关系 | 公式、适用域与证据 |
| --- | --- | --- |
| 1 | 非 NG2 且非物理一维时，尝试 packed rank 3；未命中再尝试 sparse rank 3/4 | [增补设计](design.md)、[标定报告](results/pr2921-d68/report.md) |
| 2 | 非 packed 的 FP32 二维 NG2 候选尝试 padded 高核标定；符号 pitch 等于 N 时仍选择 packed NG2 重拟合 | [增补设计](design.md) |
| 3 | INT64 二维候选在小尺寸及 pitch/核数域内替换为 small INT64 高核成本 | [增补设计](design.md) |
| 4 | FP32 窄连续源替换命中域内的高核成本，包含可归一化为物理一维的 unit 轴情况 | [窄连续源报告](results/narrow-source-v1/report.md) |
| 5 | 存在 direct-store 结构证据且 FP32 packed 二维描述符命中时，叠加独立标定的读写并发成本 | [直通写回设计](results/direct-store-v1/design.md)、[报告](results/direct-store-v1/report.md) |

完整分派顺序以 `EvaluateNddmaModel` 为准。增补名称及条件见对应设计，
`NDDMA_RUNTIME_DISPATCH[match|else]` 保留符号化分支身份，不能只凭原始 rank 或旧模型名判断最终公式。

## 输入与单位

| 符号 | 含义 |
| --- | --- |
| `w` | 元素字节数；1/2/4/8 字节分别使用 B8/B16/B32/B64 参数，同字节宽度共享系数 |
| `k` | block_dim |
| `B` | 每核每次搬运的逻辑字节数 |
| `is/os` | GM/UB stride，单位为元素 |
| `ls_j` | 模型轴长度，j=0 为最内侧轴 |
| `N_1'` | 一维修正项，不包含 Base |

预测单位为每核每次 cycles，不是 kernel wall-clock。与实测比较时使用：

```text
actual_cycles = aiv_total_cycles * normalized(aiv_mte2_ratio) / k / repeat
B = logical_total_bytes / k
```

## 连续基础项

```text
N_base(B,k) = B/T_1+H_1, k<=2
N_base(B,k) = B/T_2+H_2, k>2
```

T 的单位为 bytes/cycle，H 为 cycle。
[连续基线记录](one_dimensional/baseline.md#当前参数)保存参数和实验规划。
物理一维使用 `parameters.json` 的 `calibrated_physical_1d`；多维和保留 NG2 使用
顶层 `parameter_groups`。NG2 重拟合高核成本是整 API 预测，不再另加 Base。

## 一维非连续修正

```text
s = min(is*w,128)
q = min(1,os-1)
N_G  = (a1+a2*B)*s
N_GU = ((b1+b2*s)+(b3+b4*s)*B)*q
rho  = (c1+c2*s)+q*(c3+c4*s)

N_1'(B,is,os,k) = N_G+N_GU,        k<=2
N_1'(B,is,os,k) = (N_G+N_GU)*rho,  k>2
N_1 = N_base+N_1'
```

公式使用非负输入 stride 和正输出 stride；is=0 时 s=0，广播精度仍需独立验证。
[一维参数表](one_dimensional/stride_multicore.md#当前参数)及
[parameters.json](one_dimensional/parameters.json)保存完整 Base 和 a1..c4，
顶层参数供多维与保留 NG2 继承；物理一维使用独立重拟合参数和相同算术。
其中 4/8 字节低核分支的 T_1=1e30，保留拟合所得近零逆带宽。
多核只对修正项乘 rho，Base 不乘 rho。所有轴均为 unit 时只保留 Base，不加 stride 修正。

## 多维逐轴模型

对 D=1..5 个模型轴，先忽略 unit 轴，再按内轴到外轴排列，保留一次 Base：

```text
B = w*product_j(ls_j)
B_j = w*product_{t=j..D-1}(ls_t)
is_hat_0 = is_0
os_hat_0 = os_0

is_hat_j = abs(is_j-sum_{t<j}(ls_t*is_t))+1, j>0
os_hat_j = abs(os_j-sum_{t<j}(ls_t*os_t))+1, j>0

N_D = N_base(B,k)+sum_j N_1'(B_j,is_hat_j,os_hat_j,k)
```

最内侧使用原始 stride，不强制置 1；外侧使用绝对差加 1。
本节基础逐轴公式不包含额外缩放系数；命中 packed/sparse rank 3/4 标定时按增补替换或缩放高核成本。
符号轴用 `active_j=min(1,ls_j-1)` 屏蔽 unit 轴：
修正和 prefix 均乘 active，第一个 active 轴使用原 stride。若可合为物理一维，
优先整体使用重拟合一维参数，不能直接沿用本节逐轴求和。
[多维实验设计](multi_dimensional/axis_composition.md)说明逐轴继承的验证方法。

## 二维 N_G2 特化

本节是仍在使用的保留公式；满足上述重拟合条件时，高核分支改用下一节。

适用范围以归一化后的 effective descriptor 为准：忽略静态 unit 轴后恰有两个轴；
静态尺寸下 `M>1`、`N>1`，UB 输出连续，stride 为 `[N,1]`，且 GM 外轴 stride
必须可证明小于内轴 stride，即 `is2<is1`。标准连续输入 `is=[N,1]` 不满足该条件，
应走物理一维分支；unit 轴配对用例用于退化验证，不属于二维特化。
符号化 UB 外 stride 与 N 无法证明相等或不等时，当前实现仍保留 NG2 候选，
但这不构成非连续 UB 的精度证据。N_G2 乘子还须为正：静态非正时使用逐轴模型，
符号值通过运行时 guard 在 NG2 与逐轴模型之间选择。

数学描述为 `dims=[M,N]`、`input_stride=[is2,is1]`、`output_stride=[N,1]`，
外轴 M、内轴 N：

```text
B = M*N*w
B1 = N*w
N_G2 = (g10+g11*M)*is2+g00+g01*M
N2 = N_base(B,k)+N_1'(B1,is1,1,k)*N_G2
```

Base 使用二维总字节数 B，一维修正使用 B1；两者不能互换。
is2 直接以元素计，不乘 w 或钳制到 128 B。由于 os1=1，N_GU=0，
高核数的一维修正仍包含 rho。该式本身不引入额外的二维倍率。
二维特化与多维逐轴公式是独立模型，不将二者的修正再次相加。

完整系数及继承关系见 [当前二维参数](two_dimensional/results/report.md#当前-n_g2-参数)
和 [ng2_model.json](two_dimensional/results/ng2_model.json)。

## 二维 NG2 重拟合高核公式

`GetCalibratedNg2Params` 的每组参数为 small_inner 的 p0..p3 和 large_inner 的 q0..q3：

```text
B = M*N*w
shared = max(k-32,0)/24
gap = min(1,max(is1-M,0))
small = p0+p1*B/16384+p2*max(B-16384,0)/16384+p3*shared*B/16384
large = q0+q1*B/65536+q2*shared*B/65536+q3*shared*B/65536*gap
high_cycles = small, N*w<128
high_cycles = large, N*w>=128
```

这是整 API 成本，不再加 Base、一维修正或 N_G2 乘子。符号化内轴字节数保留阈值 ternary。
完整参数见 `ng2_model.json` 的 `calibrated_high_core`。

## 模型与证据范围

- 参数按元素字节宽度分组；实验中的整数 dtype 名称不表示参数只适用于这些名称。
- 当前公式与系数可由源码逐项复核，模型已采用不等于精度已达标。
- 基础实验文档保留规划、建模目标和验证要求，不把其他参数组合的指标移作当前模型结果。
- 增补实测证据按批次保存在 [results/](results/)，各报告限定描述符、训练/留出角色和环境；
  这些局部标定结论不代表全部基础参数组合均已独立验证。
- 实现行为已有 [NddmaModelV2 用例](../../../../../tests/v35/ut/att/gen_model_info/api_perf_register/test_nddma_model_v2.cpp)
  覆盖四种元素宽度、unit/连续合轴、NG2 重拟合和符号化 pitch 门禁；这不等同于独立上板精度验证。
- [敏感性摸底](exploration/sensitivity.md)与[机制诊断](exploration/transaction.md)
  用于解释控制变量规划，不构成额外的模型成本项。
