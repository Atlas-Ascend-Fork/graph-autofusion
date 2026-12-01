# GatherSimt 建模说明

## 1. 文档范围

本文档针对本仓 [autofuse/v35/ascendc/api_regbase/gather.h](../../../../../v35/ascendc/api_regbase/gather.h) 中默认 SIMT 路径整理建模方法，目标调用链为：

`GatherExtend -> GatherExtendDefault -> GatherSimt`

本文档重点说明：

1. 默认路径下外层项的正式写法。
2. 为什么外层项必须显式写成 `VECTORIZED_AXIS_SIZE` 的函数。
3. 如何重新定义三阶段实验，使 stage1、stage2、stage3 的差分关系与源码一致。
4. 哪些变量属于前处理项，哪些变量属于 `GatherSimt` 主循环内部项。

本文档不覆盖以下路径的完整建模：

- `GatherExtendVReg`
- `GatherExtendDataCopy`
- `GatherExtendShortVector`
- `GatherSimtParamFullLoad`

若样本误入上述路径，则本文模型失效。

需要区分“源码目标路径”和“当前实验 harness 覆盖路径”：

1. 本文档的源码目标仍是 `GatherExtend -> GatherExtendDefault -> GatherSimt`。
2. 当前 `SIMT/Modeling/Data_collection/common/executables/standalone_demo_ge` 已支持两种 harness：
   - `wrapper`：主要覆盖 `GatherExtendDefault`/`CallGatherSimt` 等价前处理和 `GatherSimt` 主体
   - `real_entry`：直接通过本地 `gather_real_entry.h` 调用 `GatherExtend`
3. 因此 `GatherExtend` 的真实分支判定开销只有在 `real_entry` harness 下才属于已被 standalone harness 直接实测的项。

## 2. 基础模型

当前阶段统一将 stage1 的外层项写为：

```text
K_pre(CASE, V)
```

第一版建议写成按 `V` 的一阶模型：

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
```

其中：

- `K_case,0` 吸收 `GatherExtend` 分支判定、`GatherExtendDefault` 的地址准备、`CASE` 相关 `magic/shift`、`VF_CALL`、`SetFlag/WaitFlag` 等不随 `V` 变化的部分
- `K_case,1 * V` 则对应 `GetMagicShiftForVectiorizedSize<V>` 带来的轴数线性增长项

总模型建议写为：

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V

T_total = K_case,0 + K_case,1 * V + N_simt * (A0 + A1 * V + b_case(y))
```

## 3. 记号定义

本文统一采用以下记号：

- `V`：`VECTORIZED_AXIS_SIZE`
- `CASE`：`CASE1/CASE2/CASE3/CASE4`
- `K_pre(CASE, V)`：`GatherExtend + GatherExtendDefault + 空 GatherSimt launch/event` 的前处理项
- `a(V)`：`GatherSimt` 循环内部 `ComputeDestPositionAndSrcPosition` 的每次有效迭代成本
- `b_case(y)`：`CopyInCase*` 的分 case 成本
- `N_simt`：`GatherSimt` 主循环对应的有效迭代层数
- `S_axis`：axis 形状修正特征
- `S_stride`：与 `x1_gather_dim_stride` 相关的特征
- `S_x2`：与 `x2_tensor_size` 或索引展开相关的特征

默认路径下一阶模型推荐为：

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
```

总模型写为：

```text
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

若测试框架在外层又引入重复执行 `N_outer`，则扩展为：

```text
T_total = N_outer * (K_pre(CASE, V) + N_simt * (a(V) + b_case(y)))
```

## 4. 源码控制流分析

以下函数及行号已按主仓提交 `d038d32686040da33f76b951fd9503f3d90d5b83` 核对；`gather.h` 的 Git blob 为 `388e76d98a7ac2c1aca9d3dac5050758bf8af3df`。该引用用于说明源码控制流，不代表外部历史实验使用了此源码版本。

### 4.1 `GatherExtend`

源码位置：`gather.h:896-946`

`GatherExtend` 本身不包含内部循环，主要负责路径分流：

1. `GatherExtendVReg`
2. `GatherExtendDataCopy`
3. `GatherExtendShortVector`
4. 默认落入 `GatherExtendDefault`

因此在默认路径中，`GatherExtend` 更适合视为前处理项的一部分，而不是独立循环层。

### 4.2 `GatherExtendDefault`

源码位置：`gather.h:406-452`

`GatherExtendDefault` 内部同样不包含循环，但它并不是常量壳层。其主要工作为：

1. 获取 `src1`、`src2`、`dst` 的物理地址
2. 对 `CASE2/3/4` 生成 `x1_gather_dim_stride` 或 `x2_tensor_size` 的 `magic/shift`
3. 声明 8 组向量轴 `magic/shift` 变量
4. 调用 `GetMagicShiftForVectiorizedSize<VECTORIZED_AXIS_SIZE>`
5. 获取 `event_id_v_to_mte3`
6. 发起 `VF_CALL<GatherSimt<...>>`
7. 执行 `SetFlag/WaitFlag`

其中第 4 步直接带来本次修正的核心结论：

```cpp
if constexpr (VECTORIZED_AXIS_SIZE >= 1) { ... }
if constexpr (VECTORIZED_AXIS_SIZE >= 2) { ... }
...
if constexpr (VECTORIZED_AXIS_SIZE >= 8) { ... }
```

这意味着 `GatherExtendDefault` 的前处理长度与 `V` 强相关。

### 4.3 `GatherSimt`

源码位置：`gather.h:253-289`

`GatherSimt` 的核心只有一个主循环：

```cpp
for (INDEX_SIZE_T i = threadIdx * SRC_NUMBER;
     i < ub_actual_size;
     i += threadNum * SRC_NUMBER) {
```

循环体可分为三部分：

1. 初始化局部变量 `y_offset`、`dst_p`
2. 调用 `ComputeDestPositionAndSrcPosition`
3. 根据 `CASE` 调用 `CopyInCase1/2/3/4`

因此 `GatherSimt` 内部仍可拆为：

```text
每次迭代成本 = a(V) + b_case(y)
```

### 4.4 当前三阶段模板与真实语义

当前建模实验实际使用了三份阶段模板：

- `SIMT/Modeling/Data_collection/common/input_templates/demo_ge_stage_variants/gather_simt_wrapper.stage1_k0_only.h`
- `SIMT/Modeling/Data_collection/common/input_templates/demo_ge_stage_variants/gather_simt_wrapper.stage2_compute_only.h`
- `SIMT/Modeling/Data_collection/common/input_templates/demo_ge_stage_variants/gather_simt_wrapper.stage3_full_case.h`

需要特别说明的是，`stage1_k0_only.h` 只是兼容性文件名，它当前对应的语义是：

```text
仅清空 GatherSimt 主体，保留 GatherExtendDefault 前处理、VF_CALL 和 event 同步
```

所以 stage1 的真实测量对象是：

```text
K_pre(CASE, V)
```

## 5. `K_pre(CASE, V)` 建模

### 5.1 结构分解

从源码结构看，`K_pre(CASE, V)` 可拆为：

```text
K_pre(CASE, V) =
  C_GE
+ C_case_magic(CASE)
+ C_axis_magic(V)
+ C_launch_sync
```

其中：

- `C_GE`：`GatherExtend` 的默认路径判定和参数透传
- `C_case_magic(CASE)`：`CASE2/3/4` 中额外的 `GetUintDivMagicAndShift`
- `C_axis_magic(V)`：`GetMagicShiftForVectiorizedSize<V>` 的编译期展开开销
- `C_launch_sync`：`VF_CALL`、`FetchEventID`、`SetFlag/WaitFlag`

### 5.2 一阶表达式

第一版建议直接采用分 case 的线性模型：

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
```

这个表达式便于和 stage2、stage3 做差分。

若后续实测表明四个 `CASE` 的斜率近似相同，也可收缩为：

```text
K_pre(CASE, V) = K_case,0 + K_v * V
```

### 5.3 主要影响因素

`K_pre(CASE, V)` 的主影响因素应包括：

1. `CASE`
2. `VECTORIZED_AXIS_SIZE`
3. 模板类型 `T1/T2`
4. 是否稳定命中默认路径

原则上，以下变量不应显著改变 `K_pre(CASE, V)`：

- `ub_actual_size`
- `offset`
- `x1/x2` 的具体数据内容
- `indices_pattern`

若实验发现这些变量系统性改变 stage1 结果，应优先检查：

1. stage1 模板是否仍残留 `GatherSimt` 主循环
2. 是否误触发其它特化路径
3. 是否存在测试噪声或执行环境抖动

## 6. `N_simt` 的定义

对默认路径 `GatherExtendDefault` 而言，调用的是：

```cpp
GatherSimt<..., SRC_NUMBER = 1, ...>
```

因此默认路径下：

- 循环起点为 `threadIdx`
- 循环步长为 `THREAD_NUMBER = 2048`

若建模对象是 kernel 时延，推荐采用“最忙线程迭代层数”定义：

```text
N_simt = ceil(ub_actual_size / (THREAD_NUMBER * SRC_NUMBER))
```

默认路径下 `SRC_NUMBER = 1`，因此：

```text
N_simt = ceil(ub_actual_size / 2048)
```

这一定义仍然成立，本次修正不改变 `N_simt` 的写法，只改变外层项不再是常数。

## 7. `a(V)` 建模：`ComputeDestPositionAndSrcPosition`

### 7.1 函数结构

源码位置：

- 单轴版本：`gather.h:113-124`
- 多轴展开版本：`gather.h:127-165`

多轴版本同样通过 `if constexpr (VECTORIZED_AXIS_SIZE >= 1..8)` 编译期展开，因此：

```text
a(V)` 的核心来源是“每个 axis 追加一组固定算术”
```

### 7.2 单轴指令形态

单个 axis 的逻辑可抽象为：

```text
tmp1  = UintDiv(v_offset, magic, shift)
tmp11 = v_offset - tmp1 * vectorized_axis_size
dest_position += tmp11 * vectorized_axis_stride
src_position  += tmp11 * y_vectorized_axis_size_stride
v_offset = tmp1
```

单轴成本可记为：

```text
a_axis = C_div + 2*C_mul + C_sub + 2*C_add + C_mov
```

其中主敏感项仍然是 `Simt::UintDiv`。

### 7.3 一阶模型

默认路径下第一版建议继续采用：

```text
a(V) = A0 + A1 * V
```

如需考虑 axis 形状，可扩展为：

```text
a(V, S_axis) = A0 + A1 * V + A2 * S_axis
```

但第一轮实验不建议直接把 `S_axis` 提升为主模型项。

### 7.4 与 `CASE` 的关系

`ComputeDestPositionAndSrcPosition` 自身不依赖 `CASE`。

因此，如果 stage2 在做完 matched stage1 差分后仍表现出明显 case 差异，那么差异通常不应归因于 `a(V)`，而应优先检查：

1. stage1 基线是否按同一 `CASE/V/T1/T2/axis_shape` 精确匹配
2. stage2 模板是否还保留了 case 相关残留逻辑
3. 是否存在编译实例化差异或测量噪声

## 8. `b_case(y)` 建模：`CopyInCase*`

`GatherSimt` 中的 `CASE` 选择是编译期 `if constexpr`，因此 `b_case(y)` 必须分 case 建模：

```text
b_case(y) = b_case1(y) / b_case2(y) / b_case3(y) / b_case4(y)
```

第一版建议采用：

```text
b_case1(y) = B10
b_case2(y) = B20 + B21 * S_stride
b_case3(y) = B30 + B31 * S_x2
b_case4(y) = B40 + B41 * S_stride + B42 * S_x2
```

其中：

- `S_stride`：与 `x1_gather_dim_stride` 相关的特征
- `S_x2`：与 `x2_tensor_size` 或索引展开相关的特征

下列因素暂时统一吸收到各 case 的常数项中：

- `negative_index_support`
- 负索引比例
- 越界比例

## 9. 三阶段标定方法

### 9.1 第一阶段：标定 `K_pre(CASE, V)`

第一阶段的真实目标是只保留 `GatherExtend` 和 `GatherExtendDefault` 的前处理、launch 和 event，同步清空 `GatherSimt` 主循环。

因此第一阶段应写为：

```text
T_stage1(CASE, V) = K_pre(CASE, V)
```

### 9.2 第二阶段：标定 `a(V)`

第二阶段保留：

1. `GatherExtend`
2. `GatherExtendDefault`
3. `GatherSimt` 主循环
4. `ComputeDestPositionAndSrcPosition`

同时屏蔽全部 `CopyInCase*`。

因此第二阶段应写为：

```text
T_stage2(CASE, V, ub_actual_size) = K_pre(CASE, V) + N_simt * a(V)
```

在 matched 差分下：

```text
a(V) = (T_stage2 - T_stage1_matched) / N_simt
```

其中 `T_stage1_matched` 必须与 `T_stage2` 保持相同的：

- `CASE`
- `V`
- `T1/T2`
- `negative_index_support`
- `axis_shape`
- 默认路径守护条件

### 9.3 第三阶段：标定 `b_case(y)`

第三阶段恢复完整 `GatherSimt`：

```text
T_stage3(CASE, V, ub_actual_size) =
  K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

在 matched 差分下：

```text
b_case(y) = (T_stage3 - T_stage2_matched) / N_simt
```

其中 `T_stage2_matched` 必须与 `T_stage3` 保持相同的：

- `CASE`
- `V`
- `ub_actual_size`
- `T1/T2`
- `axis_shape`
- 默认路径守护条件

### 9.4 三阶段关系总结

新的三阶段关系应统一写为：

```text
T_stage1 = K_pre(CASE, V)
T_stage2 = K_pre(CASE, V) + N_simt * a(V)
T_stage3 = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

于是：

```text
K_pre(CASE, V) = T_stage1
a(V) = (T_stage2 - T_stage1_matched) / N_simt
b_case(y) = (T_stage3 - T_stage2_matched) / N_simt
```

这是本次文档修订后最核心的标定口径。

## 10. 默认路径准入规则

所有实验样本都必须避免误触发其它三条特化路径。

### 10.1 不命中 `GatherExtendVReg`

```text
!(VECTORIZED_AXIS_SIZE == 1 && param_size <= 30000 && param_axis_size == 1 && tmp_buf_size > 8192)
```

### 10.2 不命中 `GatherExtendDataCopy`

```text
!(ub_actual_size > 2048 &&
  VECTORIZED_AXIS_SIZE == 1 &&
  Y_VECTORIZED_AXIS_SIZE_STRIDE(1) == 1 &&
  x1_gather_dim_stride >= 2048)
```

### 10.3 不命中 `GatherExtendShortVector`

```text
!(sizeof(int64_t) / sizeof(T1) > 1 &&
  Y_VECTORIZED_AXIS_SIZE_STRIDE(1) == 1 &&
  x1_gather_dim_stride < 2048 &&
  x1_gather_dim_size > 1 &&
  x1_gather_dim_stride % (sizeof(int64_t) / sizeof(T1)) == 0 &&
  ub_actual_size % (sizeof(int64_t) / sizeof(T1)) == 0 &&
  VECTORIZED_AXIS_SIZE(1) % (sizeof(int64_t) / sizeof(T1)) == 0)
```

### 10.4 推荐默认基线

建议优先采用：

```text
VECTORIZED_AXIS_SIZE >= 2
param_size > 30000
Y_VECTORIZED_AXIS_SIZE_STRIDE(1) != 1
```

在此基础上再逐步放开变量。

## 11. 建模边界与注意事项

### 11.1 `K_pre(CASE, V)` 的线性只是第一版假设

`GetMagicShiftForVectiorizedSize<V>` 从源码结构上支持线性假设，但编译器实例化、寄存器分配和 launch 抖动仍可能带来轻微非线性。第一版先按线性拟合，再看残差。

### 11.2 stage1 的 `ub_actual_size` 不变性需要实验确认

从 stage1 模板实现看，`GatherSimt` 主体已被清空，因此 `ub_actual_size` 理应不再影响时间；但这一点仍需通过实验验证，而不是只凭代码直觉直接假设。

### 11.3 stage 差分必须使用匹配样本

当前建模口径依赖 matched subtraction。若 stage1、stage2、stage3 在 `CASE/V/axis_shape/T1/T2` 上不匹配，则差分结果会把前处理项误混入 `a(V)` 或 `b_case(y)`。

### 11.4 `b_case(y)` 仍以访存模式为主

本次修正只改变外层项 `K_pre` 的表达方式，不改变第三阶段的核心判断：

```text
b_case(y)` 依然更应理解为“地址生成 + GM 访问模式”的组合成本
```

### 11.5 特化路径混入会直接破坏模型

一旦样本进入：

- `GatherExtendVReg`
- `GatherExtendDataCopy`
- `GatherExtendShortVector`

则 `K_pre(CASE, V)`、`a(V)`、`b_case(y)` 的定义全部失效。

## 12. 结论

新的默认路径建模方案应统一写为：

```text
第一阶段标定 K_pre(CASE, V)，
第二阶段在已知 K_pre(CASE, V) 的前提下标定 a(V)，
第三阶段再标定 b_case(y)，
最终组合为：

T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

第一版展开式建议为：

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
```

即：

```text
T_total = K_case,0 + K_case,1 * V + N_simt * (A0 + A1 * V + b_case(y))
```

这一定义与当前 `gather.h` 源码以及现有 stage1/stage2/stage3 模板的真实行为一致。
