# A5 TF GatherExtend 建模示例

配合[主流程](../SKILL.md)使用。以下为源码分析和实验设计。A5 实测系数、公式和精度见 [GatherExtend 归档](../../../../autofuse/att/modeling/v35/vector/gather_extend/report.md)，建模时按当前版本复核阈值和实际可达路径。

## 确认调用

从 `autofuse/v35/ascir/generator/v2_ascir_codegen_impl.h` 的 `GatherAscIrCodegenImplV2` 追到 `autofuse/v35/codegen/reg_api_call/reg_gather_api_call.cpp`。`Generate` 区分 `kComputeGather` 和 `kComputeLoad`。本页只覆盖 `GenerateComputeTypeLoad`。用 TF 生成 kernel 和 tiling 核实 compute type、dtype、CASE、负索引属性及实际容量。仅凭 API 名不能确认 TF 路径，缺少 TF 样例时标注待回放。

| 实参 | 生成来源与单位 |
| --- | --- |
| `T1, T2, CASE, VECTORIZED_AXIS_SIZE, negative_index_support` | 输出及 indices dtype、`GetGatherCase`、向量化轴数、节点属性。CASE1 至 CASE4 分别对应单轴、首轴、尾轴、中间轴 |
| `dst, src1, src2` | 输出 UB、params GM、indices GM。输入保持 GM，不做 bench CopyIn |
| `ub_actual_size, offset` | 向量化轴实际长度乘积、按输出轴和 stride 计算的元素偏移。尾块使用实际长度 |
| `x2_tensor_size, x1_gather_dim_size, x1_gather_dim_stride` | indices 元素总数、params gather 轴长度、该轴之后各维长度乘积 |
| `tmp_buf, tmp_buf_size, param_size, param_axis_size` | 实际分配的 UB 临时区及字节数、params 元素总数、params 秩。核对 `CalcGatherTmpSizeV2` 和复用 buffer 对应的 `b*_size` |
| 各向量化轴三元组 | 按 codegen 逆序传入实际 size、vectorized stride、axis stride，不能混用两种 stride |

bench 用 TPipe，按生成代码在调用后执行 `PipeBarrier<PIPE_ALL>()`。将额外写回 GM 的 CopyOut 与被测成本分离。记录内部搬运、类型转换、SIMT、同步的指标与归属，不能只采 Vector 比例。

## 按源码顺序确定叶子

查 `autofuse/v35/ascendc/api_regbase/gather.h` 的 `GatherExtend` 及同名 helper。记 `N=ub_actual_size`、`D=x1_gather_dim_stride`、`B=tmp_buf_size`、`P=param_size`、`R=VECTORIZED_AXIS_SIZE`、`S=Y_VECTORIZED_AXIS_SIZE_STRIDE(1)`、`L=VECTORIZED_AXIS_SIZE(1)`、`K=8/sizeof(T1)`。当前 `THREAD_NUMBER=2048`。区分轴数 `R` 和轴长 `L`。

1. **VReg** 在 `R==1 && P<=30000 && param_axis_size==1 && B>8192` 时尝试。只有 `GatherExtendVReg` 返回 true 才结束。失败记录原因并继续第 2 项。
2. **DataCopy** 在 `N>2048 && R==1 && S==1 && D>=2048` 时进入。按 helper 中首尾 `pre_gather_idx` 和 `index_idx` 区分同区间多 index、同区间单 index、其余回退 Default。记录首尾非对齐处理。进入此 helper 后直接返回，不再尝试 ShortVector。
3. **ShortVector** 要求 `K>1 && S==1 && D<2048 && x1_gather_dim_size>1` 且 `D,N,L` 均能被 `K` 整除。若 `P<=20000 && B>8192 && x2_tensor_size>=750` 则全量搬入 params 后执行 SIMT，否则直接访问 GM。全量加载前校验实际临时区能容纳 params，不能只凭阈值认定安全。
4. **Default** 其余情况走 `GatherExtendDefault`。单独记录直接进入和 DataCopy 回退的来源。

### VReg 容量复核

下列除法按非负整数向下取整。先检查边界再做减法，避免无符号下溢或零容量除法。

```text
vf_len = GetVecLen() / sizeof(IndexTypeGet<T1>::type)
indice_offset = align_up(P * sizeof(T1), ONE_BLK_SIZE)
if indice_offset >= B: return false
remaining = B - indice_offset
bytes_per_index = sizeof(T2)
if sizeof(T2) == 8:
    if remaining < INT64_OFFSET: return false
    remaining -= INT64_OFFSET - 1
    bytes_per_index += sizeof(int32_t)
max_out_cols = remaining / bytes_per_index / vf_len * vf_len
if max_out_cols == 0: return false
chunk_count = ceil_div(N, max_out_cols)
```

`INT64_OFFSET` 当前为 64。保留整寄存器读尾块的空间。按实际分块统计 VF 循环及 int64 转换次数，不能固定用 `256 / sizeof(T1)`。

## 用例和拟合

多维输入表头示例。`axis_params` 用带 CSV 引号的三元组数组，保存原始 shape 与 axis 以便独立验证地址范围及 golden。

```csv
case_id,split,expected_branch,value_dtype,index_dtype,gather_case,negative_index_support,params_shape,indices_shape,axis,vectorized_axis_num,ub_actual_size,offset,x2_tensor_size,gather_dim_size,gather_dim_stride,tmp_buf_size,param_size,param_axis_size,axis_params,index_pattern,seed,loop_count
```

从合法 tile 派生参数，逐项校验冗余列。先确认高优先级路径被排除，再扫描边界。不能构造的组合记录约束原因。每条路径先做诊断重放，再关联同一 `case_id` 的无探针正式测量。

| 路径 | 对照与边界 | 候选工作量，另拟合截距 |
| --- | --- | --- |
| VReg | 独立改变 P、N、B，覆盖 P 在 30000 两侧及等号、B 在 8192 附近合法对齐点、容量恰好不足和足够、N 在 vf_len 和 max_out_cols 倍数附近，比较 int32/int64 indices | params 字节、VF repeat、chunk_count、转换次数 |
| DataCopy | N、D 分别取 2047/2048/2049，改变 offset 形成单段、多段、跨区间及非对齐首尾 | 实际搬运字节、搬运次数、非对齐处理量 |
| ShortVector | P 在 20000、indices 总数在 750、B 在 8192 的等号及两侧，分别破坏 D、N、L 的打包条件 | 按 `N/K` 和线程步长推导轮数，全量加载分支另测 params 字节 |
| Default | 保持输出量改变 CASE、轴数、布局，覆盖线程轮数变化及回退入口 | 根据 `GatherSimt` 中 `SRC_NUMBER` 与 launch 推导轮数，比较元素数和地址计算开销 |

固定实参比较连续、随机、重复、固定步长和热点 indices，记录 seed。负索引和越界仅在目标语义允许且访问安全时测试。不可见的分布信息只用于验证估计误差。对同一 TF 输入重放不同合法 tile，重点检查跨分支、容量改变和尾块时的排序。

## ATT 检查

`autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp` 中 `gather_api_perf_v2` 使用 `ApiPerfRegisterV2(kGather, kGather + "V2", ...)`，由 `REGISTER_EVAL_FUNC_TAG(kGather, V2, att::GatherApiV2)` 指向独立的 `GatherApiV2`。修改前跟踪 eval 解析，确认是否复用 `autofuse/att/gen_model_info/api_perf_register/v1/ascir_api_perf_v1.cpp` 的 `GatherApi`，并逐项核对两次 Load、Cast、Muls、Gather 与实测覆盖范围。调整入口时保留 V1 和其他 compute type 的行为。

检查求解时能否从符号参数得到实际容量、offset 和尾块长度。不能获取时报告哪些条件无法判定、回退方法及验证误差。用 `autofuse/tests/v35/ut/codegen/reg_api_call/test_codegen_gather_reg_api_call.cpp` 和 `autofuse/tests/v35/ut/ascendc/api_regbase/test_gather.cpp` 核对参数及容量边界，另补 ATT 分支与计费验证。
