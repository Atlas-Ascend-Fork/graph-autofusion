/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __AUTOFUSE_REG_INDIRECT_LOAD_API_CALL_H__
#define __AUTOFUSE_REG_INDIRECT_LOAD_API_CALL_H__

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "codegen_kernel.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_index_prepass.h"
#include "indirect_load/indirect_load_simt_metadata.h"
#include "indirect_load/indirect_load_template_attrs.h"

namespace ascir_param {
struct IndirectLoadCall;
}

namespace codegen {
struct SimtOutputChain {
  std::vector<af::AscNodePtr> nodes;
  ascir::TensorId result_tensor_id{af::kIdNone};
  ascir::TensorId target_tensor_id{af::kIdNone};
  af::DataType dtype{af::DT_UNDEFINED};
  bool local_target{false};
  std::vector<af::Expression> target_sizes;
  std::vector<af::Expression> target_strides;
  af::Expression target_offset{af::ops::Zero};
};

struct LogicalTensorInfo {
  LogicalTensorInfo() = default;
  explicit LogicalTensorInfo(const ascgen_utils::indirect_load::LogicalTensorView &view)
      : sizes(view.sizes), strides(view.strides) {}
  LogicalTensorInfo(const std::vector<ascir::SizeExpr> &sizes_in, const std::vector<ascir::SizeExpr> &strides_in)
      : sizes(sizes_in), strides(strides_in) {}

  std::vector<ascir::SizeExpr> sizes;
  std::vector<ascir::SizeExpr> strides;
};

using SimtLoadMetadataMap = std::unordered_map<std::string, ascgen_utils::indirect_load::SimtLoadMetadata>;
using SimtLoadIndexOffsetExpressions = std::unordered_map<std::string, std::string>;
using SimtGraphNodeMap = std::unordered_map<std::string, af::AscNodePtr>;

// [fused 成员 value 输入张量解析] 成员 value 输入链上的 direct-GM 边界节点
// （kSimtInputBoundary/kSimtInlineTransform，skips_api_emit）不注册 tpipe、不生成
// api call——按 L4 接线约定沿【单输入】生产者链穿透回溯到 GM 源（Data 输出张量）。
// 多输入节点（Select/Mul 等）出现在 value 链上时返回 nullptr（该形态无单一 GM 值表，
// fused 单指针模型不支持，保持显式失败）。实现见 cpp 注释。
const Tensor *ResolveFusedMemberInputTensor(const TPipe &tpipe, const af::AscNodePtr &member);
namespace simt_vector_tail {
struct SimtVectorTailPlan;
}  // namespace simt_vector_tail

class IndirectLoadRegApiCall final : public ApiCall {
 public:
  explicit IndirectLoadRegApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~IndirectLoadRegApiCall() final = default;
  Status GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, std::stringstream &ss) const override;
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const override;
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  std::string &result) const override;
  // [循环不变前导段] fused 组 UB 中转形态的 policy 区（TBuf / InitBuffer / MakePolicy /
  // StorePolicyUb）：tile 不变量，由 Loop 在循环嵌套之外每 kernel 发射一次；调用体只回填
  // 指向该区对象的 __ubuf__ 指针。其余形态返回空。
  Status GenerateHoistedPreamble(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                 std::string &result) const override;
  // [双发判定唯一入口·结果缓存] 定义侧（GenerateFuncDefinition 决定发几套 body）
  // 与调用侧（GenerateSimtInvocation 决定调用点形状）必须同答案，否则生成代码
  // "定义一套、调用另一套"直接编译失败。prepass_active 依赖 CanUseSimtIndexPrepass
  // （图内容 + tmp_buf_id 时机），两处独立求值存在漂移窗口（图副本改写、tmp 填充
  // 时机差异）——首次求值缓存（-1 未算 / 0 不双发 / 1 双发），两侧物理一致。
  // 漂移最坏退化为 body 多发一套（白定义，无编译失败），自洽优先。缓存按
  // ApiCall 对象生命周期有效（工厂每任务新建实例，无跨任务残留；重解析随
  // ResolveSimtMetadata 重置）。public 供 UT 直接钉死首答生效语义（P3-c）。
  // 范围：仅单 gather 路径（GenerateFuncDefinition + GenerateSimtInvocation）。fused 组的
  // u64/u32 变体由 GenerateSimt 内 fused_dual_eligible 同时驱动定义与调用点，不经本入口。
  bool DecideDualOffsetBody(bool prepass_active) const;

 protected:
  Status ParseAttr(const ascir::NodeView &node) override;

 private:
  Status ResolveSimtMetadata(const ascir::NodeView &node,
                             const ascgen_utils::indirect_load::SimtLoweringMetadata &metadata,
                             const SimtGraphNodeMap &node_map);
  // [embedding-bag 规约直出] 本节点实现为 kEmbeddingBagReduce（调度侧形态判定
  // 标记）时，IL 段发射行槽 RA kernel，reduce 段由 RegReduce 发射侧同源特化。
  bool IsEmbeddingBagReduceEmission() const;

  // [embedding-bag 规约直出] IL 段发射，拆为行搬运调用、逐组规约、暂存搬运三步。
  Status EmitEmbeddingBagRowsInvocation(const TPipe &tpipe, const std::string &input_dtype,
                                        const std::string &body_name, const std::string &output_offset_expr,
                                        const std::string &actual_size_expr, std::stringstream &ss) const;
  Status EmitBagRowCopy(const TPipe &tpipe, const std::string &input_dtype, const std::string &body_name,
                        const std::string &output_offset_expr, const std::string &actual_size_expr,
                        std::string &ub_value, std::stringstream &ss) const;
  void EmitBagTileGeometryVars(const TPipe &tpipe, const std::string &output_offset_expr,
                               const std::string &actual_size_expr, std::stringstream &ss) const;
  void EmitBagGroupGeometryVars(std::stringstream &ss) const;
  void EmitBagGroupReduce(const std::string &input_dtype, const std::string &ub_value, std::stringstream &ss) const;
  void EmitBagStagingCopy(std::stringstream &ss) const;
  // 解析该实现的 local target value buffer（local target 链）。
  Status ResolveBagReduceTargets(const TPipe &tpipe, std::string &ub_value) const;
  // [SIMT index 闭包预计算] 判定：链计划可行 + tmp scratch 已申请 + tile 整行对齐。
  // 函数级 Index()/Context 与调用点 pre-pass 发射共用同一位点，避免形态漂移。
  bool CanUseSimtIndexPrepass(const TPipe &tpipe, ascgen_utils::indirect_load::SimtIndexPrepassPlan &plan) const;
  // 后置 Reduce 的 local target 分配（预计算开启时提升到 Context 初始化之前）。
  Status GenerateSimtLocalTargetAlloc(const TPipe &tpipe, std::stringstream &ss) const;
  // [SIMT 动态 shape 坐标分解] 空跑三个求值器收集静态方法体引用的运行期符号尺寸
  // （t->ksN 不能内联进静态方法，须走 Context）。返回按序去重的 tiler 表达式列表
  // （Context 字段 rt_size_N 的初始化表达式）；prepass 行宽表达式经 idx_inner_expr
  // 带出（首注册项）。Context 字段声明（GenerateFuncDefinition）与初始化
  // （GenerateSimt）两处按同参调用，保证字段序一致。
  // [SIMT 32 位双实例] 偏移域运行时判定可 32 位的形态才双发 body：kStrided
  // Rank3/Axis1（gather 轴内单维、共享坐标差分路径、无 post Reduce/prepass）；
  // kEmbedding Rank2/Axis0（真偏移上界 guard 逐视图逐链判定，含 post Reduce
  // 且无 prepass 的形态——prepass_active 复用 CanUseSimtIndexPrepass 结果，
  // prepass 场景首版保守排除，第二阶段单独评估）。
  bool SimtSupportsDualOffsetBody(bool prepass_active) const;
  // SIMT evaluator definitions are emitted into one source file.  Post-reduce and
  // GM-output variants of the same graph node have different Context layouts and
  // must not share generated type names or preprocessor guards.
  std::string SimtDefinitionSuffix() const;
  std::vector<std::string> CollectSimtRuntimeSizeExprs(
      const std::string &input_dtype, const std::string &index_dtype, const std::string &offset_type,
      const TPipe &tpipe, bool use_prepass, const ascgen_utils::indirect_load::SimtIndexPrepassPlan &prepass_plan,
      std::string &idx_inner_expr) const;
  Status GenerateSk(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                    const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;
  Status GenerateSimd(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                      const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                      const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;
  // 输出链只含稠密/轴局部 Load、取表值、常量与逐点二元运算时，
  // 取表一次进 UB，输出链按 tile 用向量指令计算；不满足条件返回 false，由调用方走逐元素路径。
  using SimtVectorTailPlan = ::codegen::simt_vector_tail::SimtVectorTailPlan;
  bool IsSimtVectorTailApplicable(const TPipe &tpipe) const;
  bool GenerateSimtVectorTail(const TPipe &tpipe, std::stringstream &ss, const std::string &input_dtype,
                              const std::string &body_ref, const std::string &case_ref, const std::string &params_ref,
                              const std::string &actual_size_expr, const std::string &output_offset_expr,
                              const std::string &targets_fields, const std::string &indent) const;
  bool PlanSimtVectorTail(const std::string &input_dtype, SimtVectorTailPlan &plan) const;
  bool ClassifySimtVectorTailLoad(const af::AscNodePtr &node, const std::string &input_dtype,
                                  const std::string &gm_name, std::map<ascir::TensorId, std::string> &names,
                                  SimtVectorTailPlan &plan) const;
  void EmitSimtVectorTailBuffers(std::stringstream &ss, const std::string &indent, const std::string &input_dtype,
                                 const SimtVectorTailPlan &plan) const;
  void EmitSimtVectorTailTile(std::stringstream &ss, const std::string &ind, const std::string &input_dtype,
                              const SimtVectorTailPlan &plan) const;

  bool PlanSimtVectorTailOp(const af::AscNodePtr &node, std::map<ascir::TensorId, std::string> &names,
                            SimtVectorTailPlan &plan) const;
  void EmitSimtVectorTailLocalLoad(std::stringstream &ss, const std::string &ind, const std::string &input_dtype,
                                   const SimtVectorTailPlan &plan, size_t index) const;
  Status GenerateSimtInvocation(const TPipe &tpipe, const std::string &input_dtype, const std::string &outer_tb_var,
                                const ascgen_utils::indirect_load::SimtIndexPrepassPlan *prepass_plan,
                                ascir_param::IndirectLoadCall &call, std::stringstream &ss) const;
  // SIMT 值表输入张量（inputs[值表] 在 tpipe 中的注册项）；Generate 与 GenerateHoistedPreamble 共用。
  const Tensor *SimtInputTensor(const TPipe &tpipe) const;
  // hoisted_policy：fused UB 中转形态的 policy 区前导段（kernel 作用域文本，非中转时为空），
  // 不并入 result——由 GenerateHoistedPreamble 取走、经 Loop 在循环嵌套之外发射。
  Status GenerateSimt(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &input,
                      std::string &result, std::string &hoisted_policy, bool record_emitted_call) const;

  int64_t axis_ = 0;
  ascir::AxisId outer_axis_ = af::kIdNone;
  ascir::TemplateId template_id_{ascir::TemplateId::kDefault};
  ascgen_utils::indirect_load::TemplateLogicalView logical_view_;
  ascgen_utils::indirect_load::IndirectLoadAccessInfo access_info_;
  mutable ascgen_utils::indirect_load::SimdLoweringMetadata simd_metadata_;
  bool has_post_reduce_{false};
  // [负索引支持] IndirectLoad 的 negative_index_support 开关（ParseAttr 写入，Generate* 只读）：
  // 开启时 SIMT/SIMD/SK 三路模板在索引参与寻址前做一次回绕（idx < 0 ? idx + dim : idx），
  // dim 取 logical_view_.input.sizes[axis_]；关闭或缺失时零行为变化。
  bool negative_index_support_{false};
  bool need_check_bound_{false};
  // 行写回布局无法解析时是否按对齐行回退（post-Reduce / 组员共享 Reduce / 边界化+Reduce）。
  bool prefer_aligned_row_fallback_{false};
  std::vector<af::AscNodePtr> index_nodes_;
  std::vector<af::AscNodePtr> output_nodes_;
  std::vector<SimtOutputChain> output_chains_;
  ascgen_utils::indirect_load::SimtPolicyMetadata simt_policy_;
  SimtLoadMetadataMap simt_index_loads_;
  SimtLoadMetadataMap simt_output_loads_;
  std::vector<ascgen_utils::indirect_load::SimtGmTensorMetadata> simt_gm_tensors_;
  ascir::TensorId index_result_tensor_id_{af::kIdNone};
  ascir::TensorId simt_value_tensor_id_{af::kIdNone};
  ascir::TensorId output_result_tensor_id_{af::kIdNone};
  af::DataType index_dtype_{af::DT_UNDEFINED};
  ascgen_utils::indirect_load::Implementation implementation_{ascgen_utils::indirect_load::Implementation::kDefault};
  mutable int8_t dual_offset_body_{-1};  // DecideDualOffsetBody 缓存：-1 未算 / 0 不双发 / 1 双发
};
}  // namespace codegen

#endif  // __AUTOFUSE_REG_INDIRECT_LOAD_API_CALL_H__
