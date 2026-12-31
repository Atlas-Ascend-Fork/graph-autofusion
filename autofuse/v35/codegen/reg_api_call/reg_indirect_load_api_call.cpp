/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reg_indirect_load_api_call.h"
#include "reg_api_call_utils.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <optional>
#include <sstream>
#include <unordered_map>
#include "api_call/utils/api_call_factory.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascir_node_param/ascir_node_param.h"
#include "common/checker.h"
#include "common_utils.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_lowering_metadata.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_simt_index_prepass.h"
#include "indirect_load/indirect_load_simt_metadata.h"
#include "indirect_load/indirect_load_simt_resource_model.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "v35/ascir/ascir_codegen_v2.h"

namespace codegen {
namespace semantic = ascgen_utils::template_semantic;
// [P1-2] Policy/Params 布局公式与调度侧 policy UB 预留同源（indirect_load/indirect_load_simt_group.h）。
using ascgen_utils::indirect_load::SimtFusedNeedVolatilePolicy;
using ascgen_utils::indirect_load::SimtFusedParamsBytes;
using ascgen_utils::indirect_load::SimtFusedPolicyBytes;
using ascgen_utils::indirect_load::SimtFusedVolatileDistinctThreshold;
using ascgen_utils::indirect_load::SimtFusedVolatileIndexSharedThreshold;
using ascgen_utils::indirect_load::SimtFusedVolatileShape;
namespace {
constexpr size_t kIndirectLoadInputCount = 2UL;
constexpr size_t kIndirectLoadOutputCount = 1UL;
constexpr char kSimtContextNamePrefix[] = "IndirectLoadSimtContext_";
constexpr char kSimtContextGuardPrefix[] = "AUTOFUSE_INDIRECT_LOAD_SIMT_CONTEXT_DEFINED_";
constexpr char kSimtBodyNamePrefix[] = "IndirectLoadSimtBody_";
constexpr char kSimtBodyGuardPrefix[] = "AUTOFUSE_INDIRECT_LOAD_SIMT_BODY_DEFINED_";
constexpr char kGlobalTensorNamePrefix[] = "global_";
constexpr char kSimtGmFieldNamePrefix[] = "gm_";
constexpr char kSimtValueNamePrefix[] = "v_";

// A disabled device assertion is a no-op. Never compile a checked load without its error channel.
constexpr char kBoundsCheckGuard[] =
    "\n#if defined(NDEBUG) || (defined(ASCENDC_DUMP) && ASCENDC_DUMP == 0) || !defined(ascendc_assert)\n"
    "#error \"AutoFuse Gather bounds check requires active ascendc_assert\"\n"
    "#endif\n";

using IndirectLoadCall = ascir_param::IndirectLoadCall;

void RecordIndirectLoadCall(const af::AscNodePtr &node, IndirectLoadCall call) {
  if (node == nullptr || node->inputs.Size() < kIndirectLoadInputCount) {
    GELOGW("Skip recording IndirectLoad call with invalid input count.");
    return;
  }
  using SizeKind = IndirectLoadCall::SizeKind;
  if ((call.size_kind == SizeKind::kBlockInnerExtent || call.size_kind == SizeKind::kGroupedElements) &&
      !call.full_size.IsValid()) {
    GELOGW("Skip recording IndirectLoad call with size kind %d and missing full_size.",
           static_cast<int>(call.size_kind));
    return;
  }
  if (call.size_kind == SizeKind::kGroupedElements && call.tile_group_elements <= 0) {
    GELOGW("Skip recording grouped IndirectLoad call with invalid tile_group_elements.");
    return;
  }
  if (const auto params = ascir_param::GetIndirectLoadNodeParams(node); params != nullptr) {
    call.input_dtype = node->inputs[0].attr.dtype;
    call.index_dtype = node->inputs[1].attr.dtype;
    (void)ascgen_utils::indirect_load::GetImplementation(node, call.implementation);
    if (node->attr.ir_attr != nullptr) {
      (void)node->attr.ir_attr->GetAttrValue("negative_index_support", call.negative_index_support);
    }
    params->calls.emplace_back(std::move(call));
  }
}

IndirectLoadCall MakeIndirectLoadCall(const ascgen_utils::indirect_load::TemplateLogicalView &view,
                                      ascir::TemplateId template_id, int64_t axis, ascir::AxisId outer_axis) {
  IndirectLoadCall call;
  call.template_id = template_id;
  call.axis = axis;
  call.outer_axis = outer_axis;
  call.input = view.input;
  call.index = view.index;
  call.output = view.output;
  return call;
}

std::string PromoteSizeExpr(const std::string &expr, const std::string &type) {
  if (type == "uint32_t") {
    return expr;
  }
  const size_t begin = expr.find("t->");
  if (begin == std::string::npos) {
    return "static_cast<" + type + ">(" + expr + ")";
  }
  size_t end = begin + 3U;
  while (end < expr.size() && (std::isalnum(static_cast<unsigned char>(expr[end])) != 0 || expr[end] == '_')) {
    ++end;
  }
  return expr.substr(0U, begin) + "static_cast<" + type + ">(" + expr.substr(begin, end - begin) + ")" +
         expr.substr(end);
}

// [SIMT 动态 shape 坐标分解] SIMT 静态方法体（Index/AicoreIndex/Outputs/Store）作用域
// 内没有 tiling 数据指针 t，坐标分解涉及的运行期符号尺寸/偏移（t->ksN）不能内联——与
// 后置 Reduce 的 output_inner_size 同法，经 Context 字段传入。注册表按 tiler 表达式串
// 去重；空跑收集（CollectSimtRuntimeSizeExprs / fused 空跑）产出表达式列表，Context 字
// 段声明（GenerateSimtContextDefinition，文件作用域）与初始化
// （GenerateSimtContextInitializer，kernel 作用域，t 可见）按同序复现。
class SimtRuntimeSizeRegistry {
 public:
  SimtRuntimeSizeRegistry() = default;
  // 预填已收集条目：正式发射阶段复用收集结果（同输入确定性，查找不新增条目）。
  explicit SimtRuntimeSizeRegistry(std::vector<std::string> prefill) : entries_(std::move(prefill)) {}

  // 编译期常量直接内联渲染；运行期符号注册进 Context 并返回字段引用表达式。
  std::string InlineOrContext(const af::Expression &expr, const TPipe &tpipe, const std::string &offset_type) {
    if (expr.IsConstExpr()) {
      return PromoteSizeExpr(tpipe.tiler.Size(expr), offset_type);
    }
    const std::string tiler_expr = tpipe.tiler.Size(expr);
    for (size_t i = 0UL; i < entries_.size(); ++i) {
      if (entries_[i] == tiler_expr) {
        return ContextFieldRef(i, offset_type);
      }
    }
    entries_.emplace_back(tiler_expr);
    return ContextFieldRef(entries_.size() - 1UL, offset_type);
  }

  const std::vector<std::string> &Entries() const {
    return entries_;
  }

  // 表达式已注册为运行期字段时返回 true 并给出序号（与 InlineOrContext 同一比
  // 较基准：tiler 渲染串）。调用前提：该表达式已被 InlineOrContext 注册过。
  bool TryGetContextIndex(const af::Expression &expr, const TPipe &tpipe, size_t &index) const {
    if (expr.IsConstExpr()) {
      return false;
    }
    const std::string tiler_expr = tpipe.tiler.Size(expr);
    for (size_t i = 0UL; i < entries_.size(); ++i) {
      if (entries_[i] == tiler_expr) {
        index = i;
        return true;
      }
    }
    return false;
  }

  // [SIMT 动态 shape 坐标分解加速] 运行期除数的热循环 div/mod 若直译为软件除法
  // （AIV 无硬件除法器，数十 cycle/次），逐元素坐标分解（fused 消费者的按维取
  // 模）会成为数倍于常量形态（aicc 将字面量除模折叠为乘移）的性能差源。与
  // SIMT 模板 Policy 的 AddressDecoder 同源：每个 rt_size_N 配对预计算一次
  // magic/shift（Context 初始化处），热循环 div/mod 改用 asc_uintdiv 乘移
  // 序列；静态除数保持字面量除法（编译期折叠）不变。
  static std::string MagicFieldName(size_t index) {
    return "rt_div_magic_" + std::to_string(index);
  }
  static std::string ShiftFieldName(size_t index) {
    return "rt_div_shift_" + std::to_string(index);
  }
  static std::string MagicFieldRef(size_t index) {
    return "context." + MagicFieldName(index);
  }
  static std::string ShiftFieldRef(size_t index) {
    return "context." + ShiftFieldName(index);
  }
  // [u32 变体 32 位 magic] 与 rt_size_N 配对的 32 位公式 magic/shift（仅 fused u32 变体的
  // FusedCtx 发射并预算；单 gather Context 的 magic 字段已随偏移宽度声明，无需另配）。
  // 32 位 body 的除法走 32 位乘移序列：64 位 mulhi 在 AIV 上是长序列且引发寄存器溢出。
  static std::string Magic32FieldName(size_t index) {
    return "rt_div_magic32_" + std::to_string(index);
  }
  static std::string Shift32FieldName(size_t index) {
    return "rt_div_shift32_" + std::to_string(index);
  }
  static std::string Magic32FieldRef(size_t index) {
    return "context." + Magic32FieldName(index);
  }
  static std::string Shift32FieldRef(size_t index) {
    return "context." + Shift32FieldName(index);
  }

  // 除数静态：字面量除法（aicc 折叠）；除数运行期：magic 乘移除法。返回值为商表
  // 达式；quotient_var 非空时改为「先声明商变量再引用」两段式（避免上层取模展开
  // 中重复内联同一除法表达式）。先渲染一次（含注册副作用：运行期除数进入
  // Context 字段表），再查索引分流。
  std::string MakeRuntimeDiv(const std::string &dividend, const af::Expression &divisor, const TPipe &tpipe,
                             const std::string &offset_type, std::string *quotient_var = nullptr) {
    const std::string rendered = InlineOrContext(divisor, tpipe, offset_type);
    size_t index = 0UL;
    const bool is_runtime = TryGetContextIndex(divisor, tpipe, index);
    // Context 带 32 位 magic 对且偏移类型为 uint32_t 时改走 32 位字段（三实参全 u32）。
    const bool use_magic32 = with_magic32_ && offset_type == "uint32_t";
    const std::string magic_ref = use_magic32 ? Magic32FieldRef(index) : MagicFieldRef(index);
    const std::string shift_ref = use_magic32 ? Shift32FieldRef(index) : ShiftFieldRef(index);
    if (quotient_var != nullptr && is_runtime) {
      *quotient_var = "index_div_" + std::to_string(div_quotient_count_++);
      quotient_stmts_.push_back("    const " + offset_type + " " + *quotient_var + " = asc_uintdiv(" + dividend + ", " +
                                magic_ref + ", " + shift_ref + ");");
      return *quotient_var;
    }
    if (!is_runtime) {
      return "(" + dividend + ") / " + rendered;
    }
    return "asc_uintdiv(" + dividend + ", " + magic_ref + ", " + shift_ref + ")";
  }

  // 取模展开为 x - div(x) * divisor（乘法廉价；div(x) 的除数与本层除数一致，直
  // 接内联 UintDiv——若 value 已是上层商变量则无重复展开）；除数静态保持字面量
  // 取模。注意：不能复用上层「不同除数」的商变量（语义错配）。
  std::string MakeRuntimeMod(const std::string &value, const af::Expression &divisor, const TPipe &tpipe,
                             const std::string &offset_type) {
    const std::string rendered = InlineOrContext(divisor, tpipe, offset_type);
    size_t index = 0UL;
    if (!TryGetContextIndex(divisor, tpipe, index)) {
      return "(" + value + ") % " + rendered;
    }
    const bool use_magic32 = with_magic32_ && offset_type == "uint32_t";
    const std::string magic_ref = use_magic32 ? Magic32FieldRef(index) : MagicFieldRef(index);
    const std::string shift_ref = use_magic32 ? Shift32FieldRef(index) : ShiftFieldRef(index);
    return "(" + value + " - asc_uintdiv(" + value + ", " + magic_ref + ", " + shift_ref + ") * " + rendered + ")";
  }

  // 一次坐标分解内累积的商变量声明（发射坐标行前先落地，避免重复内联）。
  void TakeQuotientStmts(std::vector<std::string> &stmts) {
    stmts = std::move(quotient_stmts_);
    quotient_stmts_.clear();
  }

  size_t div_quotient_count_ = 0UL;
  std::vector<std::string> quotient_stmts_;
  // 变体发射开关：当前 Context 是否带 32 位 magic 对（见 Magic32FieldName）。开启且偏移类型为
  // uint32_t 时 UintDiv 改走 32 位字段；u64 变体与单 gather 路径恒为关闭。
  void SetMagic32(bool enabled) {
    with_magic32_ = enabled;
  }
  bool HasMagic32() const {
    return with_magic32_;
  }
  bool with_magic32_ = false;
  std::vector<std::string> TakeEntries() {
    return std::move(entries_);
  }

  static std::string FieldName(size_t index) {
    return "rt_size_" + std::to_string(index);
  }
  static std::string ContextFieldRef(size_t index, const std::string &offset_type) {
    return "static_cast<" + offset_type + ">(context." + FieldName(index) + ")";
  }

 private:
  std::vector<std::string> entries_;
};

Status GenerateSimtContextDefinition(const std::string &context_name,
                                     const std::vector<ascgen_utils::indirect_load::SimtGmTensorMetadata> &gm_tensors,
                                     bool has_output_inner_size, bool has_idx_table, const std::string &offset_type,
                                     const std::vector<std::string> &runtime_size_exprs, bool negative_index_support,
                                     bool need_check_bound, std::stringstream &ss) {
  ss << "struct " << context_name << " {" << std::endl;
  if (need_check_bound) {
    ss << "  static constexpr bool kNeedCheckBound = true;\n";
  }
  for (const auto &tensor : gm_tensors) {
    std::string dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(tensor.dtype, dtype));
    if (tensor.is_scalar) {
      ss << "  " << dtype << " " << kSimtValueNamePrefix << tensor.value_tensor_id << ";" << std::endl;
    } else {
      ss << "  __gm__ " << dtype << " *" << kSimtGmFieldNamePrefix << tensor.value_tensor_id << ";" << std::endl;
    }
  }
  // 后置 Reduce 的局部输出按 Inner size 对齐写回；该 size 可能是运行期符号
  // （如 t->ksN），不能内联进文件作用域的 Store，需经 Context 传入。
  if (has_output_inner_size) {
    ss << "  uint64_t output_inner_size;" << std::endl;
  }
  // [SIMT index 闭包预计算] 索引表（驻留 value tensor 存储的 int32 视图）与行寻
  // 址参数；Index() 退化为一次表读。表在 UB：成员须带 __ubuf__ 地址空间限定，
  // 否则 bisheng 拒绝用 (__ubuf__ int32_t *) 实参初始化。
  if (has_idx_table) {
    ss << "  const __ubuf__ int32_t *idx_table;" << std::endl;
    ss << "  " << offset_type << " idx_base;" << std::endl;
    ss << "  " << offset_type << " idx_row_stride;" << std::endl;
  }
  // [SIMT 动态 shape 坐标分解] 静态方法体内的运行期符号尺寸/偏移（t->ksN）经以下字
  // 段传入；字段序与 GenerateSimtContextInitializer 的初始化序一致。
  for (size_t i = 0UL; i < runtime_size_exprs.size(); ++i) {
    ss << "  uint64_t " << SimtRuntimeSizeRegistry::FieldName(i) << ";" << std::endl;
  }
  // [负索引支持] 回绕尺寸经 Context 传入：kernel 在索引乘 input_axis_stride 前转正。
  // 字段置于 rt_size 区之后、magic/shift 之前——聚合初始化只覆盖到本字段为止，其后
  // magic/shift/output_inner_div 保持尾部零值省略语义，初始化序与定义序一致。
  if (negative_index_support || need_check_bound) {
    ss << "  uint64_t input_axis_size;" << std::endl;
  }
  // [SIMT 动态 shape 坐标分解加速] 与 rt_size_N 一一配对的除法 magic/shift（初
  // 始化一次，热循环 UintDiv 消费），类型随偏移宽度。
  for (size_t i = 0UL; i < runtime_size_exprs.size(); ++i) {
    ss << "  " << offset_type << " " << SimtRuntimeSizeRegistry::MagicFieldName(i) << ";" << std::endl;
    ss << "  " << offset_type << " " << SimtRuntimeSizeRegistry::ShiftFieldName(i) << ";" << std::endl;
  }
  // [后置 Reduce 行对齐写回加速] 局部目标写回索引为
  // (local_index / inner) * SizeAlign(inner, 8) + local_index % inner；静态 shape 下 inner 是
  // 编译期常量，aicc 折叠为恒等 local_index，动态 shape 下 inner 是运行期符号，直译成软件
  // 除模（AIV 无硬件除法器，数十 cycle/次）即为与融合算子/图规模无关的固定额外开销。与
  // rt_size_N 同法：Context 初始化处预算一次 magic/shift，热循环改用乘移除法。字段置于
  // 末尾，保持聚合初始化的尾部零值语义；32 位 body 另配 32 位 magic（64 位 mulhi 在 AIV
  // 上是长序列，32 位乘移序列显著更短）。
  if (has_output_inner_size) {
    ss << "  uint64_t output_inner_div_magic;" << std::endl;
    ss << "  uint64_t output_inner_div_shift;" << std::endl;
    ss << "  uint64_t output_inner_div_magic32;" << std::endl;
    ss << "  uint64_t output_inner_div_shift32;" << std::endl;
    ss << "  uint64_t output_inner_pad;" << std::endl;
  }
  ss << "};" << std::endl;
  return af::SUCCESS;
}

af::Status EmitSimtScalarExpr(const ascir::NodeView &node, const std::vector<std::string> &inputs, std::string &expr) {
  GE_ASSERT_NOTNULL(node, "SIMT scalar node is null.");
  GE_ASSERT_TRUE(!inputs.empty() && inputs.size() == node->inputs.Size(),
                 "SIMT scalar node %s[%s] expects %zu non-empty inputs, but got %zu.", node->GetTypePtr(),
                 node->GetNamePtr(), node->inputs.Size(), inputs.size());
  const auto impl = ascgen_utils::GetAscIrCodegenImpl(node->GetType());
  GE_ASSERT_NOTNULL(impl, "SIMT scalar codegen is not registered for node %s[%s].", node->GetTypePtr(),
                    node->GetNamePtr());
  const auto *v2_impl = dynamic_cast<af::ascir::AscIrCodegenV2 *>(impl.get());
  GE_ASSERT_NOTNULL(v2_impl, "SIMT scalar codegen for node %s[%s] is not a V2 implementation.", node->GetTypePtr(),
                    node->GetNamePtr());
  GE_ASSERT_TRUE(v2_impl->IsSimtScalarSupported(*node), "SIMT scalar codegen is not supported for node %s[%s].",
                 node->GetTypePtr(), node->GetNamePtr());
  return v2_impl->GenerateSimtScalarExpr(*node, inputs, expr);
}

bool IsAxisDerivedFrom(const TPipe &tpipe, ascir::AxisId axis_id, ascir::AxisId ancestor_axis_id) {
  if (axis_id == ancestor_axis_id) {
    return true;
  }
  for (ascir::AxisId from_axis_id : tpipe.tiler.GetAxis(axis_id).from) {
    if (IsAxisDerivedFrom(tpipe, from_axis_id, ancestor_axis_id)) {
      return true;
    }
  }
  return false;
}

// 判断张量向量化视图是否越出 gather 窗口：存在未被窗口维（布局轴 [axis_pos, rank)）
// 派生覆盖的轴（如窗口跨行时由模板 outer 轴派生的 tile 轴出现在视图首部）。
bool TensorViewSpansRows(const TPipe &tpipe, const Tensor &tensor,
                         const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout, size_t axis_pos) {
  for (ascir::AxisId vec_axis : tensor.vectorized_axis) {
    bool inside_window = false;
    for (size_t dim = axis_pos; dim < layout.axis_ids.size(); ++dim) {
      if (IsAxisDerivedFrom(tpipe, vec_axis, layout.axis_ids[dim])) {
        inside_window = true;
        break;
      }
    }
    if (!inside_window) {
      return true;
    }
  }
  return false;
}

// 取 layout 轴在张量物理视图中的步长，查找顺序与输出侧一致：向量化视图轴 → 张量物理
// 轴步长 → 派生后代轴（多行 tile 分裂形态，如 a0 -> a0t）的向量化步长；均未命中返回
// 空，调用方按自身语义兜底。
std::optional<ascir::SizeExpr> FindTensorPhysicalStride(const TPipe &tpipe, const Tensor &tensor,
                                                        const ascir::AxisId &axis_id) {
  const auto it = std::find(tensor.vectorized_axis.begin(), tensor.vectorized_axis.end(), axis_id);
  if (it != tensor.vectorized_axis.end()) {
    return tensor.vectorized_strides[static_cast<size_t>(std::distance(tensor.vectorized_axis.begin(), it))];
  }
  const auto axis_it = std::find(tensor.axis.begin(), tensor.axis.end(), axis_id);
  if (axis_it != tensor.axis.end()) {
    return tensor.axis_strides[static_cast<size_t>(std::distance(tensor.axis.begin(), axis_it))];
  }
  std::optional<ascir::SizeExpr> result;
  for (size_t vec_pos = 0UL; vec_pos < tensor.vectorized_axis.size(); ++vec_pos) {
    if (IsAxisDerivedFrom(tpipe, tensor.vectorized_axis[vec_pos], axis_id)) {
      result = tensor.vectorized_strides[vec_pos];
    }
  }
  return result;
}

af::Status BuildTensorWindowInfo(const TPipe &tpipe,
                                 const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout,
                                 const Tensor &tensor, size_t axis_pos, LogicalTensorInfo &info) {
  GE_ASSERT_TRUE(layout.axis_ids.size() == layout.sizes.size() && layout.sizes.size() == layout.strides.size(),
                 "IndirectLoad tensor window layout rank mismatch.");
  GE_ASSERT_TRUE(axis_pos < layout.sizes.size(), "IndirectLoad tensor window axis %zu is out of range [0, %zu).",
                 axis_pos, layout.sizes.size());
  GE_ASSERT_TRUE(tensor.vectorized_axis.size() == tensor.vectorized_strides.size(),
                 "IndirectLoad tensor vectorized axis/stride rank mismatch.");
  info = LogicalTensorInfo(layout);
  // Dense layouts keep their logical row-major strides after the local window is built. For a zero-stride-compact
  // view, preserve zero-stride axes but derive non-zero window strides from the physical vectorized tensor view;
  // bitwidth-changing producers can introduce padding between logical elements.
  if (layout.kind == ascgen_utils::indirect_load::IndirectLoadLayoutKind::kDense) {
    // 变位宽生产者（cast）的通用对齐会在行间引入物理 padding（如 int64 cast 输出行步长
    // 4*Ceil(ks1/4)）：dense 逻辑视图的紧凑步长不体现该 padding，消费者按逻辑步长寻址
    // 会漂移进 padding 区。物理跨度无法静态证明等于逻辑元素积时按物理向量化步长替换
    // 窗口步长；轴的物理步长查找与输出侧 GetSimdOutputStrides 共用同一套兜底顺序
    // （向量化视图 → 张量物理步长 → 派生后代轴），避免两处语义分叉。
    if (ascgen_utils::indirect_load::MayHaveVectorizedPadding(tensor.axis, tensor.axis_size, tensor.vectorized_axis,
                                                              tensor.vectorized_strides)) {
      for (size_t dim = 0UL; dim < info.strides.size(); ++dim) {
        if (af::SymbolicUtils::StaticCheckEq(layout.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue) {
          continue;
        }
        const auto physical_stride = FindTensorPhysicalStride(tpipe, tensor, layout.axis_ids[dim]);
        if (physical_stride.has_value()) {
          info.strides[dim] = *physical_stride;
        }
      }
    }
    return af::SUCCESS;
  }
  af::Expression compact_stride = af::sym::kSymbolOne;
  for (size_t index = info.sizes.size(); index > 0UL; --index) {
    const size_t dim = index - 1UL;
    if (af::SymbolicUtils::StaticCheckEq(layout.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      info.strides[dim] = af::sym::kSymbolZero;
      continue;
    }
    const auto vectorized_axis =
        std::find(tensor.vectorized_axis.begin(), tensor.vectorized_axis.end(), layout.axis_ids[dim]);
    if (vectorized_axis != tensor.vectorized_axis.end()) {
      info.strides[dim] =
          tensor
              .vectorized_strides[static_cast<size_t>(std::distance(tensor.vectorized_axis.begin(), vectorized_axis))];
    } else {
      // 可求解多行 tile：逻辑视图轴在张量中被分裂为 TileInner 后代轴（如 a0 -> a0t），
      // 取后代轴的向量化步长（staging 视图步长）。行维（dim < axis_pos）的 staging 按
      // 紧凑布局写入（DMA 剥离行间 padding），行步长必须取 staging 视图步长而非逻辑
      // （GM）步长，否则多行窗口按 padding 步长寻址紧凑缓冲会读错行。gather 轴
      // （dim == axis_pos）步长描述 staged 源区内被 gather 行的寻址几何：staging 按
      // GM 布局整块拷贝源区（含行间 gap，如 rank3_axis1_input_index_gap 用例的
      // 16x8 源区仅内层 5 有效），必须保留逻辑步长，不得取输出侧 tile 后代（如 a2t）
      // 的步长 1（mixed_rank4_axis2 用例回归：行 gather 退化为滑动窗口 gather）；
      // 轴内维度（dim > axis_pos）无后代时沿用 compact_stride（紧凑写回语义）。
      // 固定单行 tile 无向量化后代，保留逻辑步长：单行窗口下行步长不参与寻址（由
      // 窗口基址吸收），维持既有产物不变。
      bool derived = false;
      if (dim < axis_pos) {
        for (size_t vec_pos = 0UL; vec_pos < tensor.vectorized_axis.size(); ++vec_pos) {
          if (IsAxisDerivedFrom(tpipe, tensor.vectorized_axis[vec_pos], layout.axis_ids[dim])) {
            info.strides[dim] = tensor.vectorized_strides[vec_pos];
            derived = true;
            break;
          }
        }
        if (!derived && TensorViewSpansRows(tpipe, tensor, layout, axis_pos)) {
          // 窗口跨行但行维后代轴不可达（tile 轴派生自模板 outer 轴——其谱系根为新建的
          // 模板轴而非本维布局轴，派生查找失败）：staging 将各行按窗口跨度紧凑写入
          // （多块 DMA，dstStride=0），行步长取紧凑累积步长。模板 OuterOffset 按
          // strides 逐维分解 merged outer 行号，紧凑布局下各 row 维步长恰为
          // compact_stride 的逐级累积（最内 row 维为窗口跨度，更外层逐级乘以内层
          // 尺寸），与 staging 逐块紧凑写入的布局一致（如 torch_gather_frontend
          // 用例：GM 64-stride 行 staged 为 32 紧凑块，行步长须 32 而非 64）。
          info.strides[dim] = compact_stride;
          derived = true;
        }
      }
      if (!derived && dim > axis_pos) {
        info.strides[dim] = compact_stride;
      }
    }
    if (af::SymbolicUtils::StaticCheckEq(info.strides[dim], af::sym::kSymbolZero) != af::TriBool::kTrue) {
      compact_stride = af::sym::Mul(info.strides[dim], info.sizes[dim]);
    }
  }
  return af::SUCCESS;
}

std::string JoinSizeExprs(const std::vector<ascir::SizeExpr> &exprs, const TPipe &tpipe,
                          const std::string &type = "uint32_t") {
  std::stringstream ss;
  for (size_t i = 0; i < exprs.size(); ++i) {
    if (i > 0) {
      ss << ", ";
    }
    ss << PromoteSizeExpr(tpipe.tiler.Size(exprs[i]), type);
  }
  return ss.str();
}

// [strided 视图扁平化] 调度器把节点视图 merge/split 到模板轴空间（如 a0 拆为
// [128/Tb, Tb, 1]）后，strided index load 的物理视图与逻辑输出 rank 不再对齐，
// 坐标折叠循环无法直接消费。去掉退化轴（size==1；stride==0 且 size>1 的广播轴
// 承载重复语义、不可去）后，把满足 strides[i] == strides[i+1] * sizes[i+1] 的
// 相邻轴合并（merged size = sizes[i] * sizes[i+1]，merged stride = strides[i+1]），
// 得到遍历顺序不变的语义等价低 rank 视图。符号乘积化简（如 (128/Tb)*Tb == 128）
// 与 IsDenseEquivalentView 的总量比较同源，已被生产 dense 等价路径验证。
void FlattenSimtStridedView(ascgen_utils::indirect_load::LogicalTensorView &view) {
  if (view.sizes.size() != view.strides.size()) {
    return;
  }
  const bool has_axis_ids = view.axis_ids.size() == view.sizes.size();
  std::vector<af::AxisId> axis_ids;
  std::vector<af::Expression> sizes;
  std::vector<af::Expression> strides;
  for (size_t dim = 0UL; dim < view.sizes.size(); ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::ops::One) == af::TriBool::kTrue) {
      continue;
    }
    if (has_axis_ids) {
      axis_ids.emplace_back(view.axis_ids[dim]);
    }
    sizes.emplace_back(view.sizes[dim]);
    strides.emplace_back(view.strides[dim]);
  }
  bool merged = true;
  while (merged && sizes.size() > 1UL) {
    merged = false;
    for (size_t dim = 0UL; dim + 1UL < sizes.size(); ++dim) {
      if (af::SymbolicUtils::StaticCheckEq(strides[dim], af::sym::Mul(strides[dim + 1UL], sizes[dim + 1UL])) !=
          af::TriBool::kTrue) {
        continue;
      }
      sizes[dim] = af::sym::Mul(sizes[dim], sizes[dim + 1UL]);
      strides[dim] = strides[dim + 1UL];
      if (has_axis_ids) {
        axis_ids.erase(axis_ids.begin() + static_cast<int64_t>(dim) + 1);
      }
      sizes.erase(sizes.begin() + static_cast<int64_t>(dim) + 1);
      strides.erase(strides.begin() + static_cast<int64_t>(dim) + 1);
      merged = true;
      break;
    }
  }
  view.axis_ids = std::move(axis_ids);
  view.sizes = std::move(sizes);
  view.strides = std::move(strides);
}

// 旁路 Load 可先经 Transpose 重排轴序再参与逐元素计算（Load→Transpose→Broadcast→Mul）：
// 求值器统一按输出轴序分解 output_index，Load 的尺寸与步长须按轴 id 对齐到输出轴，按位置
// 配对会把不同轴的尺寸与步长错配。两侧 axis_ids 齐备且为同一组轴时，把视图的各项重排到输出
// 轴序；其余形态（调度期轴 split/merge 后轴空间不同）原样返回，保持按位置配对。
ascgen_utils::indirect_load::LogicalTensorView ReorderSimtViewToOutput(
    const ascgen_utils::indirect_load::LogicalTensorView &view,
    const ascgen_utils::indirect_load::LogicalTensorView &output) {
  if (view.axis_ids.size() != output.sizes.size() || output.axis_ids.size() != output.sizes.size() ||
      !std::is_permutation(view.axis_ids.begin(), view.axis_ids.end(), output.axis_ids.begin())) {
    return view;
  }
  ascgen_utils::indirect_load::LogicalTensorView reordered;
  for (const auto axis : output.axis_ids) {
    const auto found = std::find(view.axis_ids.begin(), view.axis_ids.end(), axis);
    const size_t pos = static_cast<size_t>(found - view.axis_ids.begin());
    reordered.axis_ids.emplace_back(axis);
    reordered.sizes.emplace_back(view.sizes[pos]);
    reordered.strides.emplace_back(view.strides[pos]);
  }
  return reordered;
}

af::Status BuildSimtPerLoadIndexOffsetExpressions(const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                                  const std::vector<af::AscNodePtr> &nodes,
                                                  const SimtLoadMetadataMap &load_metadata, const TPipe &tpipe,
                                                  const std::string &offset_type, const std::string &output_index_expr,
                                                  const std::string &direct_offset_expr, bool has_post_reduce,
                                                  int64_t gather_axis, SimtRuntimeSizeRegistry &runtime_sizes,
                                                  SimtLoadIndexOffsetExpressions &expressions, std::stringstream &ss) {
  expressions.clear();
  const size_t rank = logical_view.output.sizes.size();
  GE_ASSERT_TRUE(logical_view.output.strides.size() == rank, "SIMT output view rank mismatch for index offsets.");
  std::map<std::pair<size_t, std::string>, std::string> coordinates;
  for (const af::AscNodePtr &node : nodes) {
    const auto load = load_metadata.find(node->GetName());
    if (load == load_metadata.end()) {
      continue;
    }
    af::Expression load_offset = af::ops::Zero;
    if (node->attr.ir_attr != nullptr) {
      (void)node->attr.ir_attr->GetAttrValue("offset", load_offset);
    }
    const bool has_load_offset = af::SymbolicUtils::StaticCheckEq(load_offset, af::ops::Zero) != af::TriBool::kTrue;
    const std::string load_offset_expr =
        has_load_offset ? runtime_sizes.InlineOrContext(load_offset, tpipe, offset_type) : "";
    const auto append_load_offset = [&load_offset_expr, has_load_offset](std::string offset) {
      if (has_load_offset) {
        offset += " + " + load_offset_expr;
      }
      return offset;
    };
    if (!load->second.use_logical_offset) {
      if (has_load_offset) {
        std::string base_offset;
        switch (load->second.address_source) {
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kZeroOffset:
            base_offset = "0";
            break;
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kIndexOffset:
            base_offset = "index_offset";
            break;
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kOutputOffset:
            base_offset = direct_offset_expr;
            break;
        }
        expressions[node->GetName()] = append_load_offset(base_offset);
      }
      continue;
    }
    auto view = ReorderSimtViewToOutput(load->second.physical_view, logical_view.output);
    // 调度会把普通节点的 tensor view merge/split 到模板轴空间（如 a0 拆为
    // [64/a0Tb, a0Tb]），视图 rank 可与输出逻辑视图不同但语义 dense 同构：等价时
    // 直接使用 output_index，避免在 SIMT 静态成员函数（无 tiling data 参数）内生成
    // 引用 t-> 求解变量的坐标表达式。dense 判定不要求 rank 相等，置于 rank 断言之前。
    if (ascgen_utils::indirect_load::IsDenseEquivalentView(view, logical_view.output)) {
      expressions[node->GetName()] = append_load_offset(output_index_expr);
      continue;
    }
    if (view.sizes.size() != rank || view.strides.size() != rank) {
      // gather+norm 复合图的 side-input Load 可能是退化视图（全部轴 size==1，任意
      // 位置读同一元素）：偏移恒为 0，无需坐标重建。
      const bool degenerate = view.sizes.size() == view.strides.size() &&
                              std::all_of(view.sizes.begin(), view.sizes.end(), [](const af::Expression &size) {
                                return af::SymbolicUtils::StaticCheckEq(size, af::ops::One) == af::TriBool::kTrue;
                              });
      if (degenerate) {
        expressions[node->GetName()] = append_load_offset("0");
        continue;
      }
      // 归约为『零贡献前缀（stride==0 广播维或 size==1 单例维）+ 单位步长稠密尾段』的
      // 形态（如生产 softmax 图 load4 的 [1,1,1,2048]）：正确寻址是对尾段尺寸取模
      // （每 tail_size 个输出元素重复一轮）。尾段尺寸可为运行期符号（动态 shape 图的
      // index 源 Load：[1,ks0]/[0,1] 经调度期轴 split 改写为 [1,1,ks0]/[0,0,1]）：常量
      // 走字面量取模，符号经注册表落 rt_size_N Context 字段并以 magic 乘移取模。
      // [输出侧对齐校验] 取模语义成立的前提是稠密尾段逐维对齐到输出的最内层后缀——
      // 稠密维落在输出前导轴时（如 [1,s2]/[0,1] 对 [s2,s3] 输出、稠密维在 z2）取模会
      // 静默错址。判据分级：1) 双侧 axis_ids 齐备 → 按轴 id 对齐输出尾侧逐维比较（尺寸
      // 巧合不误放，最稳）；2) 否则 → 位置尾对齐 + 逐维 size 相等（axis_ids 基数失配
      // 的防御回退，GetNodeOutputView 恒带 axis_ids，残余巧合风险近零）；3) 均不满足 →
      // 不取模，落回后续路径。该校验对常量尾段同样生效（常量路径的校验缺失先于本次
      // 修改存在）。稠密段必须是尾侧连续块（零贡献维全部在前）：稠密维在前的形态由
      // 轴对齐分解路径按除法坐标处理，此处不得窃占。另隐含假设：输出尾段为连续
      // row-major（output.strides 链式递减、最内层为 1）——与坐标循环以 output.strides
      // 为除数的既有假设同源（非本次引入），模板归一化保证输出视图连续。
      std::vector<size_t> dense_dim_indices;
      bool has_dense_tail = true;
      for (size_t dim = 0UL; dim < view.sizes.size(); ++dim) {
        const bool zero_contribution =
            (af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::Zero) == af::TriBool::kTrue) ||
            (af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::ops::One) == af::TriBool::kTrue);
        if (zero_contribution) {
          if (!dense_dim_indices.empty()) {
            has_dense_tail = false;  // 稠密段之后再现零贡献维：非尾侧块，取模语义不成立
            break;
          }
          continue;
        }
        const bool unit_stride =
            af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::One) == af::TriBool::kTrue;
        if (!unit_stride) {
          has_dense_tail = false;
          break;
        }
        dense_dim_indices.emplace_back(dim);
      }
      bool dense_tail_aligned = false;
      if (has_dense_tail && !dense_dim_indices.empty() && dense_dim_indices.size() <= rank) {
        dense_tail_aligned = true;
        const bool axis_ids_usable =
            view.axis_ids.size() == view.sizes.size() && logical_view.output.axis_ids.size() == rank;
        for (size_t index = 0UL; index < dense_dim_indices.size(); ++index) {
          const size_t out_dim = rank - dense_dim_indices.size() + index;
          if (af::SymbolicUtils::StaticCheckEq(view.sizes[dense_dim_indices[index]],
                                               logical_view.output.sizes[out_dim]) != af::TriBool::kTrue) {
            dense_tail_aligned = false;
            break;
          }
          if (axis_ids_usable && view.axis_ids[dense_dim_indices[index]] != logical_view.output.axis_ids[out_dim]) {
            dense_tail_aligned = false;
            break;
          }
        }
      }
      if (dense_tail_aligned) {
        af::Expression dense_tail_expr = view.sizes[dense_dim_indices.front()];
        for (size_t index = 1UL; index < dense_dim_indices.size(); ++index) {
          dense_tail_expr = af::sym::Mul(dense_tail_expr, view.sizes[dense_dim_indices[index]]);
        }
        int64_t dense_tail_size = 0;
        if (dense_tail_expr.GetConstValue(dense_tail_size) && dense_tail_size > 1) {
          expressions[node->GetName()] =
              append_load_offset(output_index_expr + " % " + std::to_string(dense_tail_size));
          continue;
        }
        if (!dense_tail_expr.IsConstExpr()) {
          // 符号尾段（如 ks0）：取模经 rt_size_N 字段 + magic 乘移展开；尾段运行期真值
          // 为 1 时取模退化为 0（视图仅一个活跃元素，偏移 0 语义正确）；为 0（空张量）
          // 时 magic 计算退化，但 actual_size=0 循环体不执行、值不被消费。
          // [类型契约] FusedCtx 的 magic/shift 字段恒为 uint64、单 gather 双实例 Context
          // 宽度亦可高于 body——除法统一在宽类型上求值后截断回 offset_type（对齐下方
          // 坐标循环的 wide_type 模式，避免 UintDiv 混参）。
          const std::string wide_type = (offset_type == "uint32_t") ? "uint64_t" : offset_type;
          const std::string wide_mod = runtime_sizes.MakeRuntimeMod(
              "static_cast<" + wide_type + ">(" + output_index_expr + ")", dense_tail_expr, tpipe, wide_type);
          expressions[node->GetName()] = append_load_offset("static_cast<" + offset_type + ">(" + wide_mod + ")");
          continue;
        }
      }
      // [行级广播 side-input] 尾轴零贡献（stride==0 且 size==1、其余轴稠密）的广播
      // 形态（如生产 gather+softmax 图 load3 [8,2048,1]/[2048,1,0]）：每行读一个
      // 值，正确寻址=行号×行宽。调度期 SIMT 边界的轴 split 会把视图改写为 rank
      // 不匹配且尺寸符号化（tiling 变量）形态——稠密尾段取模兜底要求编译期常量而
      // 失效（历史回归：带 arange/matmul 的图 e46cedb6）。行号定位不依赖被 split
      // 改写的尺寸：行宽=logical 输出除首轴外的元素积（logical_view 与 split 无关）。
      {
        const auto load_it = load_metadata.find(node->GetName());
        if (load_it != load_metadata.end() && load_it->second.is_row_broadcast && !logical_view.output.sizes.empty()) {
          // 语义：读 [行,列] 的值沿尾轴广播（原始视图 [行,列,1]/strides=[行宽,1,0]）。
          // 正确寻址 = output_index 去掉零贡献尾维：/ 尾轴宽（logical 输出尾轴，与
          // split 改写无关）。行首×行宽的折叠是错误语义（会把列方向也折叠）。
          const auto &tail_size = logical_view.output.sizes.back();
          int64_t tail_const = 0;
          if (tail_size.GetConstValue(tail_const) && tail_const > 0) {
            expressions[node->GetName()] =
                append_load_offset("(" + output_index_expr + ") / " + std::to_string(tail_const));
            continue;
          }
        }
      }
      int64_t payload_size = 0;
      if (has_post_reduce && !view.sizes.empty() && !view.strides.empty() &&
          af::SymbolicUtils::StaticCheckEq(view.sizes.back(), af::ops::One) == af::TriBool::kTrue &&
          af::SymbolicUtils::StaticCheckEq(view.strides.back(), af::ops::Zero) == af::TriBool::kTrue &&
          !logical_view.output.sizes.empty() && logical_view.output.sizes.back().GetConstValue(payload_size) &&
          payload_size > 1) {
        expressions[node->GetName()] = append_load_offset(output_index_expr + " / " + std::to_string(payload_size));
        continue;
      }
      // [轴对齐坐标分解] rank 失配视图的通用兜底：负载各维按 axis id 对齐到输出维，
      // 坐标经输出侧 stride 反解（div + mod，宽类型求值后截断回 offset_type）。维度
      // 分类（精确语义，勿混淆）：
      // - 广播维（stride==0 且 size>1）：值沿该轴重复，地址贡献 0，位置不限；
      // - 单例维（size==1，stride 可非 0）：物理存在的单元素（坐标恒 0），地址贡献
      //   0，位置不限——覆盖尾侧单例形态（[1,ks0,1]/[0,1,5]：正确寻址
      //   (output_index/E2) % ks0，E2 为单例维所映射输出维的尺寸，经输出 stride
      //   除法自然涌现，非简单取模）；
      // - 稠密维（stride!=0 且 size>1）：按 axis id 在输出维中查找同轴维并要求 size
      //   相等，坐标 = (output_index / 输出stride) % size——含稠密维在前导轴的形态
      //   （[1,s2,1]/[0,1,0]：s2 落在输出 dim0 → output_index / s3）。
      // 稠密维轴无法直接匹配（split/merged 部分轴、axis_ids 基数失配）时落回 flatten
      // 路径（保留原断言兜底）。坐标表达式按 (输出维, size) 入共享表，与 rank 相等
      // 坐标循环复用同一键空间。
      if (view.axis_ids.size() == view.sizes.size() && view.strides.size() == view.sizes.size() &&
          logical_view.output.axis_ids.size() == rank) {
        const size_t kNoOutDim = SIZE_MAX;
        std::vector<size_t> out_dim_of(view.sizes.size(), kNoOutDim);
        // [R2 唯一性守卫] view.axis_ids 可能含重复 id（split 视图两侧同轴）：两个稠密维
        // 映射到同一输出维会使坐标被加两次（静默多算）——同轴多稠密维的形态交还
        // flatten 路径（其相邻轴合并正是处理该形态的机制）。
        std::vector<bool> out_dim_used(rank, false);
        bool alignable = true;
        for (size_t dim = 0UL; dim < view.sizes.size() && alignable; ++dim) {
          const bool broadcast_dim =
              af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::Zero) == af::TriBool::kTrue &&
              af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::ops::One) != af::TriBool::kTrue;
          const bool singleton_dim =
              af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::ops::One) == af::TriBool::kTrue;
          if (broadcast_dim || singleton_dim) {
            continue;  // 地址零贡献，位置不限
          }
          size_t matched = rank;
          for (size_t out_dim = 0UL; out_dim < rank; ++out_dim) {
            if (logical_view.output.axis_ids[out_dim] == view.axis_ids[dim]) {
              matched = out_dim;
              break;
            }
          }
          if (matched == rank || af::SymbolicUtils::StaticCheckEq(
                                     view.sizes[dim], logical_view.output.sizes[matched]) != af::TriBool::kTrue) {
            alignable = false;
            break;
          }
          if (out_dim_used[matched]) {
            alignable = false;
            break;
          }
          out_dim_used[matched] = true;
          out_dim_of[dim] = matched;
        }
        if (alignable) {
          const std::string wide_type = (offset_type == "uint32_t") ? "uint64_t" : offset_type;
          std::string axis_aligned_offset;
          for (size_t dim = 0UL; dim < view.sizes.size(); ++dim) {
            if (out_dim_of[dim] == kNoOutDim) {
              continue;
            }
            const size_t out_dim = out_dim_of[dim];
            const std::string output_size = runtime_sizes.InlineOrContext(view.sizes[dim], tpipe, wide_type);
            const auto key = std::make_pair(out_dim, output_size);
            auto found = coordinates.find(key);
            if (found == coordinates.end()) {
              const std::string name = "index_coord_" + std::to_string(coordinates.size());
              std::string quotient_var;
              // [R3 快路径] 输出 stride==1（最内层维）时被积元直取 output_index（宽类型
              // 包装），免去 /1 除法——与 rank 相等坐标循环的 unit_output_stride 优化
              // 同款（对齐 :647-653）。
              const bool unit_output_stride = af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[out_dim],
                                                                               af::ops::One) == af::TriBool::kTrue;
              const std::string wide_output = "static_cast<" + wide_type + ">(" + output_index_expr + ")";
              const std::string dividend =
                  unit_output_stride ? wide_output
                                     : runtime_sizes.MakeRuntimeDiv(wide_output, logical_view.output.strides[out_dim],
                                                                    tpipe, wide_type, &quotient_var);
              const std::string mod_expr = runtime_sizes.MakeRuntimeMod(dividend, view.sizes[dim], tpipe, wide_type);
              std::vector<std::string> quotient_stmts;
              runtime_sizes.TakeQuotientStmts(quotient_stmts);
              for (const std::string &stmt : quotient_stmts) {
                ss << stmt << std::endl;
              }
              ss << "    const " << offset_type << " " << name << " = static_cast<" << offset_type << ">(" << mod_expr
                 << ");" << std::endl;
              found = coordinates.emplace(key, name).first;
            }
            const bool unit_load_stride =
                af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::One) == af::TriBool::kTrue;
            const std::string load_stride = runtime_sizes.InlineOrContext(view.strides[dim], tpipe, wide_type);
            const std::string term = unit_load_stride ? found->second : found->second + " * " + load_stride;
            axis_aligned_offset += (axis_aligned_offset.empty() ? "" : " + ") + term;
          }
          expressions[node->GetName()] = append_load_offset(axis_aligned_offset.empty() ? "0" : axis_aligned_offset);
          continue;
        }
      }
      // [strided 视图扁平化] 调度器 split 改写产生的 rank 差 strided 视图（如
      // [128]/[39]+offset 列切片被改写为 [128/Tb, Tb, 1]/[39*Tb, 39, 39]）此前
      // 均走 dense 线性路径，折叠路径从未覆盖：先符号化扁平化（去退化轴 + 相邻
      // 轴合并）再与输出 rank 对齐。折叠循环按输出轴逐维取模，要求扁平化后各维
      // 尺寸与输出逻辑视图一致，否则语义未对齐（如过度合并成 [4,4]/[8,1] 对
      // [2,8] 输出），保留原断言兜底。
      FlattenSimtStridedView(view);
      bool flattened_aligns = view.sizes.size() == rank && view.strides.size() == rank;
      for (size_t dim = 0UL; flattened_aligns && dim < rank; ++dim) {
        flattened_aligns =
            af::SymbolicUtils::StaticCheckEq(view.sizes[dim], logical_view.output.sizes[dim]) == af::TriBool::kTrue;
      }
      if (!flattened_aligns) {
        GE_ASSERT_TRUE(false, "SIMT index Load[%s] physical view rank mismatch.", node->GetNamePtr());
        continue;
      }
    }

    std::string offset;
    for (size_t dim = 0UL; dim < rank; ++dim) {
      if (af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::Zero) == af::TriBool::kTrue ||
          af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::ops::One) == af::TriBool::kTrue) {
        continue;
      }
      const std::string output_size = runtime_sizes.InlineOrContext(view.sizes[dim], tpipe, offset_type);
      const std::string load_stride = runtime_sizes.InlineOrContext(view.strides[dim], tpipe, offset_type);
      // Different physical extents on the same axis must not share a modulo expression.
      const auto key = std::make_pair(dim, output_size);
      auto found = coordinates.find(key);
      if (found == coordinates.end()) {
        const std::string name = "index_coord_" + std::to_string(coordinates.size());
        // [SIMT 分解共享] fused 视图与输出视图按维对齐时直接复用 Policy 分解结果
        // （随 Address 透传），坐标零除法：gather 轴维取 address.coord_axis（要求
        // 同轴宽）；轴内单维（dim == gather_axis + 1 == rank - 1，两侧单位步长）
        // 用差分 output_index - address.axis_prefix * inner_size。其余形态回退
        // magic div/mod（除数运行期时 UintDiv 乘移序列，静态字面量除模由 aicc
        // 折叠）；商先落局部变量供取模复用。
        bool shared_coord = false;
        if (gather_axis >= 0L && !has_load_offset &&
            af::SymbolicUtils::StaticCheckEq(view.sizes[dim], logical_view.output.sizes[dim]) == af::TriBool::kTrue) {
          if (static_cast<int64_t>(dim) == gather_axis) {
            ss << "    const " << offset_type << " " << name << " = coord_axis;" << std::endl;
            shared_coord = true;
          } else if (static_cast<int64_t>(dim) == gather_axis + 1L && dim + 1UL == rank &&
                     af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::One) == af::TriBool::kTrue &&
                     af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[dim], af::ops::One) ==
                         af::TriBool::kTrue) {
            const std::string inner_total = runtime_sizes.InlineOrContext(view.sizes[dim], tpipe, offset_type);
            ss << "    const " << offset_type << " " << name << " = " << output_index_expr << " - axis_prefix" << " * "
               << inner_total << ";" << std::endl;
            shared_coord = true;
          }
        }
        if (!shared_coord) {
          // [SIMT 32 位双实例] magic 表按 64 位公式预算，32 位 body 的除法回退在
          // 宽类型上求值后截断回 offset_type（共享坐标路径无除法，不受影响）。
          const std::string wide_type = (offset_type == "uint32_t") ? "uint64_t" : offset_type;
          const bool unit_output_stride =
              af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[dim], af::ops::One) == af::TriBool::kTrue;
          std::string quotient_var;
          const std::string wide_output = "static_cast<" + wide_type + ">(" + output_index_expr + ")";
          const std::string dividend = unit_output_stride
                                           ? wide_output
                                           : runtime_sizes.MakeRuntimeDiv(wide_output, logical_view.output.strides[dim],
                                                                          tpipe, wide_type, &quotient_var);
          const std::string mod_expr = runtime_sizes.MakeRuntimeMod(dividend, view.sizes[dim], tpipe, wide_type);
          std::vector<std::string> quotient_stmts;
          runtime_sizes.TakeQuotientStmts(quotient_stmts);
          for (const std::string &stmt : quotient_stmts) {
            ss << stmt << std::endl;
          }
          ss << "    const " << offset_type << " " << name << " = static_cast<" << offset_type << ">(" << mod_expr
             << ");" << std::endl;
        }
        found = coordinates.emplace(key, name).first;
      }
      const bool unit_load_stride =
          af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::ops::One) == af::TriBool::kTrue;
      const std::string term = unit_load_stride ? found->second : found->second + " * " + load_stride;
      offset += (offset.empty() ? "" : " + ") + term;
    }
    expressions[node->GetName()] = append_load_offset(offset.empty() ? "0" : offset);
  }
  return af::SUCCESS;
}

std::string GetSimtOffsetType(const ascgen_utils::indirect_load::SimtPolicyMetadata &policy) {
  return policy.offset_width == ascgen_utils::indirect_load::SimtOffsetWidth::kUint32 ? "uint32_t" : "uint64_t";
}

std::string GetSimtCaseTag(const ascgen_utils::indirect_load::SimtPolicyMetadata &policy, size_t rank, int64_t axis,
                           const std::string &offset_type_override = std::string()) {
  const std::string offset_type = offset_type_override.empty() ? GetSimtOffsetType(policy) : offset_type_override;
  std::stringstream ss;
  ss << "AscendC::IndirectLoadSimtCaseTag<static_cast<AscendC::IndirectLoadSimtCase>("
     << static_cast<int64_t>(policy.policy) << "), " << offset_type << ", " << rank << ", " << axis << ", "
     << policy.inner_span << "ULL, " << policy.output_axis_span << "ULL, " << policy.input_axis_stride << "ULL, "
     << policy.input_axis_span << "ULL, " << policy.input_stride_mask << "ULL, " << policy.index_stride_mask << "ULL>";
  return ss.str();
}

// [分层共享] 策略参数的逐段 token：每个 runtime_params 表达式一段（即 policy 入参构造式的各个实参），
// 序列化时段间以 ", " 相连。层键直接取本向量的切片，不对序列化串做切分——尺寸表达式串本身可能
// 含 ", "（如多参调用），按分隔符回切会切错。
std::vector<std::string> GetSimtPolicyParamTokens(const ascgen_utils::indirect_load::SimtPolicyMetadata &policy,
                                                  const TPipe &tpipe, const std::string &offset_type) {
  std::vector<std::string> tokens;
  tokens.reserve(policy.runtime_params.size());
  for (const af::Expression &param : policy.runtime_params) {
    const std::string expr = PromoteSizeExpr(tpipe.tiler.Size(param), offset_type);
    tokens.push_back("static_cast<" + offset_type + ">(" + expr + ")");
  }
  return tokens;
}

std::string GetSimtPolicyParams(const ascgen_utils::indirect_load::SimtPolicyMetadata &policy, const TPipe &tpipe,
                                const std::string &offset_type_override = std::string()) {
  const std::string offset_type = offset_type_override.empty() ? GetSimtOffsetType(policy) : offset_type_override;
  const std::vector<std::string> tokens = GetSimtPolicyParamTokens(policy, tpipe, offset_type);
  std::stringstream ss;
  for (size_t i = 0UL; i < tokens.size(); ++i) {
    if (i != 0UL) {
      ss << ", ";
    }
    ss << tokens[i];
  }
  return ss.str();
}

const Axis *FindCurrentAxis(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, Axis::Type axis_type,
                            ascir::AxisId ancestor_axis_id) {
  for (ascir::AxisId axis_id : current_axis) {
    const Axis &axis = tpipe.tiler.GetAxis(axis_id);
    if (axis.type == axis_type && IsAxisDerivedFrom(tpipe, axis_id, ancestor_axis_id)) {
      return &axis;
    }
  }
  return nullptr;
}

af::Status CheckDenseStrides(const LogicalTensorInfo &tensor, const char *tensor_name) {
  af::Expression expected_stride = af::ops::One;
  for (int64_t i = static_cast<int64_t>(tensor.sizes.size()) - 1; i >= 0; --i) {
    if (af::SymbolicUtils::StaticCheckEq(tensor.sizes[i], af::ops::One) == af::TriBool::kTrue) {
      continue;
    }
    GE_ASSERT_TRUE(af::SymbolicUtils::StaticCheckEq(tensor.strides[i], expected_stride) == af::TriBool::kTrue,
                   "IndirectLoad %s must be dense contiguous.", tensor_name);
    expected_stride = af::sym::Mul(expected_stride, tensor.sizes[i]);
  }
  return af::SUCCESS;
}

af::Status CheckIndirectLoadShape(const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                  const Tensor &output_tensor) {
  const auto &input = logical_view.input;
  const auto &index = logical_view.index;
  const auto &output = logical_view.output;
  GE_ASSERT_TRUE(input.sizes.size() == index.sizes.size(), "Invalid IndirectLoad logical rank, input:%zu, index:%zu.",
                 input.sizes.size(), index.sizes.size());
  GE_ASSERT_TRUE(index.sizes.size() == output.sizes.size(), "Invalid IndirectLoad logical rank, index:%zu, output:%zu.",
                 index.sizes.size(), output.sizes.size());
  GE_ASSERT_TRUE(input.kind != ascgen_utils::indirect_load::IndirectLoadLayoutKind::kUnsupported &&
                     index.kind != ascgen_utils::indirect_load::IndirectLoadLayoutKind::kUnsupported,
                 "IndirectLoad input or index layout is unsupported.");
  GE_ASSERT_TRUE(input.sizes.size() == input.strides.size() && index.sizes.size() == index.strides.size(),
                 "IndirectLoad logical sizes/strides rank mismatch.");
  GE_ASSERT_SUCCESS(CheckDenseStrides(LogicalTensorInfo(output.sizes, output.strides), "output logical view"));
  GE_ASSERT_TRUE(output_tensor.axis_size.size() == output_tensor.axis_strides.size(),
                 "IndirectLoad output tensor sizes/strides rank mismatch.");
  GE_ASSERT_SUCCESS(
      CheckDenseStrides(LogicalTensorInfo(output_tensor.axis_size, output_tensor.axis_strides), "output tensor"));
  return af::SUCCESS;
}

af::Status EmitSimtScalarInput(const af::AscNodePtr &node, std::map<ascir::TensorId, std::string> &values) {
  std::string value;
  GE_ASSERT_NOTNULL(node->attr.ir_attr, "IndirectLoad SIMT Scalar node[%s] has no IR attr.", node->GetNamePtr());
  GE_ASSERT_GRAPH_SUCCESS(node->attr.ir_attr->GetAttrValue("value", value));
  const auto output = node->outputs()[0];
  std::string dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(output->attr.dtype, dtype));
  std::string processed_value;
  GE_ASSERT_SUCCESS(ascgen_utils::ScalarValuePreProcess(value, dtype, processed_value));
  values[output->attr.mem.tensor_id] = "static_cast<" + dtype + ">(" + processed_value + ")";
  return af::SUCCESS;
}

af::Status EmitSimtTransform(const af::AscNodePtr &node, std::map<ascir::TensorId, std::string> &values,
                             std::stringstream &ss) {
  std::vector<std::string> inputs;
  inputs.reserve(node->inputs.Size());
  for (size_t i = 0UL; i < node->inputs.Size(); ++i) {
    const auto found = values.find(node->inputs()[i]->attr.mem.tensor_id);
    GE_ASSERT_TRUE(found != values.end(), "SIMT node[%s] input[%zu] has no scalar value.", node->GetNamePtr(), i);
    inputs.emplace_back(found->second);
  }
  std::string expr;
  GE_ASSERT_SUCCESS(EmitSimtScalarExpr(node, inputs, expr));
  const auto output = node->outputs()[0];
  // Scalar identity expressions need no intermediate. Keep GM loads materialized to avoid duplicate reads.
  const bool is_gm_load = expr.rfind("context.gm_", 0UL) == 0UL && expr.find('[') != std::string::npos;
  if (inputs.size() == 1UL && expr == inputs.front() && !is_gm_load) {
    values[output->attr.mem.tensor_id] = expr;
    return af::SUCCESS;
  }
  std::string output_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(output->attr.dtype, output_dtype));
  const std::string variable = kSimtValueNamePrefix + std::to_string(output->attr.mem.tensor_id);
  ss << "    " << output_dtype << " " << variable << " = " << expr << ";" << std::endl;
  values[output->attr.mem.tensor_id] = variable;
  return af::SUCCESS;
}

af::Status EmitSimtArangeExpr(const af::AscNodePtr &node,
                              const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                              const std::string &offset_expr, const TPipe &tpipe,
                              SimtRuntimeSizeRegistry &runtime_sizes, const std::string &offset_type,
                              std::map<ascir::TensorId, std::string> &values) {
  const auto impl = ascgen_utils::GetAscIrCodegenImpl(node->GetType());
  GE_ASSERT_NOTNULL(impl, "SIMT zero-input codegen is not registered for node %s[%s].", node->GetTypePtr(),
                    node->GetNamePtr());
  const auto *v2_impl = dynamic_cast<af::ascir::AscIrCodegenV2 *>(impl.get());
  GE_ASSERT_NOTNULL(v2_impl, "SIMT zero-input codegen for node %s[%s] is not V2.", node->GetTypePtr(),
                    node->GetNamePtr());
  GE_ASSERT_TRUE(v2_impl->IsSimtScalarSupported(*node), "SIMT scalar codegen is not supported for node %s[%s].",
                 node->GetTypePtr(), node->GetNamePtr());
  const auto &output = node->outputs()[0]->attr;
  const auto varying = std::find_if(output.strides.begin(), output.strides.end(), [](const af::Expression &stride) {
    return af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) != af::TriBool::kTrue;
  });
  GE_ASSERT_TRUE(varying != output.strides.end(), "Arange has no varying axis.");
  const auto axis = output.axis[static_cast<size_t>(std::distance(output.strides.begin(), varying))];
  const auto logical_axis = std::find(logical_view.output.axis_ids.begin(), logical_view.output.axis_ids.end(), axis);
  GE_ASSERT_TRUE(logical_axis != logical_view.output.axis_ids.end(), "Arange varying axis is absent from output view.");
  const size_t logical_pos = static_cast<size_t>(std::distance(logical_view.output.axis_ids.begin(), logical_axis));
  GE_ASSERT_TRUE(logical_pos < logical_view.output.sizes.size() && logical_pos < logical_view.output.strides.size(),
                 "Arange output view metadata is incomplete.");
  // [SIMT 动态 shape 节点链] Arange 坐标的视图步长/尺寸与坐标分解同源：动态 shape 下
  // 是运行期符号（ksN），静态方法体内既无 tiling 指针 t 也不能裸渲染符号名，须与坐标
  // 分解同法经 Context（rt_size_N）传入；静态 shape 保持常量内联（uint32 产物不变）。
  std::string coordinate = std::string("(") + offset_expr;
  if (af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[logical_pos], af::sym::kSymbolOne) !=
      af::TriBool::kTrue) {
    coordinate += std::string(" / ") +
                  runtime_sizes.InlineOrContext(logical_view.output.strides[logical_pos], tpipe, offset_type);
  }
  coordinate += std::string(") % (") +
                runtime_sizes.InlineOrContext(logical_view.output.sizes[logical_pos], tpipe, offset_type) + ")";
  std::string expr;
  GE_ASSERT_GRAPH_SUCCESS(v2_impl->GenerateSimtScalarExpr(*node, {coordinate}, expr));
  values[node->outputs()[0]->attr.mem.tensor_id] = expr;
  return af::SUCCESS;
}

af::Status EmitSimtEvaluatorNodes(const std::vector<af::AscNodePtr> &nodes, const SimtLoadMetadataMap &load_metadata,
                                  const SimtLoadIndexOffsetExpressions *index_offset_expressions,
                                  const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                  const std::string &output_offset_expr, const std::string &arange_offset_expr,
                                  const TPipe &tpipe, SimtRuntimeSizeRegistry &runtime_sizes,
                                  const std::string &offset_type, std::map<ascir::TensorId, std::string> &values,
                                  std::stringstream &ss) {
  for (const af::AscNodePtr &node : nodes) {
    const auto load = load_metadata.find(node->GetName());
    if (load != load_metadata.end()) {
      const auto output = node->outputs()[0];
      if (values.count(output->attr.mem.tensor_id) != 0UL) {
        continue;
      }
      const char *offset = nullptr;
      std::string custom_offset;
      if (index_offset_expressions != nullptr) {
        const auto expression = index_offset_expressions->find(node->GetName());
        if (expression != index_offset_expressions->end()) {
          custom_offset = expression->second;
          offset = custom_offset.c_str();
        }
      }
      if (offset == nullptr) {
        switch (load->second.address_source) {
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kZeroOffset:
            offset = "0";
            break;
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kIndexOffset:
            offset = "index_offset";
            break;
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kOutputOffset:
            offset = output_offset_expr.c_str();
            break;
        }
      }
      values[output->attr.mem.tensor_id] = "context." + std::string(kSimtGmFieldNamePrefix) +
                                           std::to_string(output->attr.mem.tensor_id) + "[" + offset + "]";
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Scalar>(node)) {
      GE_ASSERT_SUCCESS(EmitSimtScalarInput(node, values));
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::ScalarData>(node)) {
      const auto output = node->outputs()[0];
      const std::string variable =
          "context." + std::string(kSimtValueNamePrefix) + std::to_string(output->attr.mem.tensor_id);
      values[output->attr.mem.tensor_id] = variable;
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Arange>(node)) {
      GE_ASSERT_SUCCESS(
          EmitSimtArangeExpr(node, logical_view, arange_offset_expr, tpipe, runtime_sizes, offset_type, values));
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Transpose>(node)) {
      GE_ASSERT_TRUE(node->inputs.Size() == 1UL && !node->outputs().empty(), "SIMT transpose node[%s] must be unary.",
                     node->GetNamePtr());
      const auto input = node->inputs()[0];
      const auto output = node->outputs()[0];
      const auto found = values.find(input->attr.mem.tensor_id);
      GE_ASSERT_TRUE(found != values.end(), "SIMT transpose node[%s] input has no scalar value.", node->GetNamePtr());
      // Load->Transpose is represented as a layout-only boundary in SIMT;
      // each lane already addresses the corresponding scalar, so preserve
      // the value while transferring it to the transpose output tensor id.
      values[output->attr.mem.tensor_id] = found->second;
      continue;
    }
    GE_ASSERT_SUCCESS(EmitSimtTransform(node, values, ss));
  }
  return af::SUCCESS;
}

af::Status GenerateSimtEvaluatorBody(const std::vector<af::AscNodePtr> &nodes,
                                     std::map<ascir::TensorId, std::string> &values, ascir::TensorId result_tensor_id,
                                     const SimtLoadMetadataMap &load_metadata, std::stringstream &ss,
                                     const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                     const std::string &output_offset_expr, const std::string &arange_offset_expr,
                                     const TPipe &tpipe, SimtRuntimeSizeRegistry &runtime_sizes,
                                     const std::string &offset_type,
                                     const SimtLoadIndexOffsetExpressions *index_offset_expressions = nullptr) {
  GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(nodes, load_metadata, index_offset_expressions, logical_view,
                                           output_offset_expr, arange_offset_expr, tpipe, runtime_sizes, offset_type,
                                           values, ss));
  const auto result = values.find(result_tensor_id);
  GE_ASSERT_TRUE(result != values.end(), "SIMT evaluator result tensor[%ld] has no scalar value.", result_tensor_id);
  ss << "    return " << result->second << ";" << std::endl;
  ss << "  }" << std::endl;
  return af::SUCCESS;
}

bool IsAicoreScalarCastSupported(af::DataType input_dtype, af::DataType output_dtype) {
  const bool input_supported = input_dtype == af::DT_FLOAT || input_dtype == af::DT_DOUBLE ||
                               input_dtype == af::DT_INT8 || input_dtype == af::DT_INT16 ||
                               input_dtype == af::DT_INT32 || input_dtype == af::DT_INT64 ||
                               input_dtype == af::DT_UINT8 || input_dtype == af::DT_UINT16 ||
                               input_dtype == af::DT_UINT32 || input_dtype == af::DT_UINT64;
  const bool output_supported = output_dtype == af::DT_FLOAT || output_dtype == af::DT_DOUBLE ||
                                output_dtype == af::DT_INT8 || output_dtype == af::DT_INT16 ||
                                output_dtype == af::DT_INT32 || output_dtype == af::DT_INT64 ||
                                output_dtype == af::DT_UINT8 || output_dtype == af::DT_UINT16 ||
                                output_dtype == af::DT_UINT32 || output_dtype == af::DT_UINT64;
  return input_supported && output_supported;
}

bool CanGenerateAicoreIndexEvaluator(const std::vector<af::AscNodePtr> &nodes,
                                     const SimtLoadMetadataMap &load_metadata) {
  for (const af::AscNodePtr &node : nodes) {
    if (load_metadata.count(node->GetName()) != 0UL || af::ops::IsOps<af::ascir_op::Scalar>(node) ||
        af::ops::IsOps<af::ascir_op::ScalarData>(node) || af::ops::IsOps<af::ascir_op::Store>(node) ||
        af::ops::IsOps<af::ascir_op::Transpose>(node)) {
      continue;
    }
    if (!af::ops::IsOps<af::ascir_op::Cast>(node) || node->inputs().size() != 1UL || node->outputs().empty() ||
        !IsAicoreScalarCastSupported(node->inputs()[0]->attr.dtype, node->outputs()[0]->attr.dtype)) {
      return false;
    }
  }
  return true;
}

af::Status EmitAicoreIndexEvaluatorNodes(const std::vector<af::AscNodePtr> &nodes,
                                         const SimtLoadMetadataMap &load_metadata,
                                         const SimtLoadIndexOffsetExpressions &index_offset_expressions,
                                         std::map<ascir::TensorId, std::string> &values, std::stringstream &ss) {
  for (const af::AscNodePtr &node : nodes) {
    const auto load = load_metadata.find(node->GetName());
    if (load != load_metadata.end()) {
      const auto output = node->outputs()[0];
      std::string offset;
      const auto custom_offset = index_offset_expressions.find(node->GetName());
      if (custom_offset != index_offset_expressions.end()) {
        offset = custom_offset->second;
      } else {
        switch (load->second.address_source) {
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kZeroOffset:
            offset = "0";
            break;
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kIndexOffset:
            offset = "index_offset";
            break;
          case ascgen_utils::indirect_load::SimtLoadAddressSource::kOutputOffset:
            offset = "output_index";
            break;
        }
      }
      values[output->attr.mem.tensor_id] = "context." + std::string(kSimtGmFieldNamePrefix) +
                                           std::to_string(output->attr.mem.tensor_id) + "[" + offset + "]";
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Scalar>(node)) {
      GE_ASSERT_SUCCESS(EmitSimtScalarInput(node, values));
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::ScalarData>(node)) {
      const auto output = node->outputs()[0];
      values[output->attr.mem.tensor_id] =
          "context." + std::string(kSimtValueNamePrefix) + std::to_string(output->attr.mem.tensor_id);
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Transpose>(node)) {
      const auto found = values.find(node->inputs()[0]->attr.mem.tensor_id);
      GE_ASSERT_TRUE(found != values.end(), "AICore index Transpose node[%s] input has no scalar value.",
                     node->GetNamePtr());
      values[node->outputs()[0]->attr.mem.tensor_id] = found->second;
      continue;
    }

    GE_ASSERT_TRUE(af::ops::IsOps<af::ascir_op::Cast>(node) && node->inputs().size() == 1UL && !node->outputs().empty(),
                   "AICore index node[%s] is unsupported.", node->GetNamePtr());
    const auto found = values.find(node->inputs()[0]->attr.mem.tensor_id);
    GE_ASSERT_TRUE(found != values.end(), "AICore index Cast node[%s] input has no scalar value.", node->GetNamePtr());
    std::string output_dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(node->outputs()[0]->attr.dtype, output_dtype));
    const std::string variable = kSimtValueNamePrefix + std::to_string(node->outputs()[0]->attr.mem.tensor_id);
    ss << "    " << output_dtype << " " << variable << " = static_cast<" << output_dtype << ">(" << found->second
       << ");" << std::endl;
    values[node->outputs()[0]->attr.mem.tensor_id] = variable;
  }
  return af::SUCCESS;
}

af::Status GenerateAicoreIndexEvaluatorBody(const std::vector<af::AscNodePtr> &nodes,
                                            std::map<ascir::TensorId, std::string> &values,
                                            ascir::TensorId result_tensor_id, const SimtLoadMetadataMap &load_metadata,
                                            const SimtLoadIndexOffsetExpressions &index_offset_expressions,
                                            std::stringstream &ss) {
  GE_ASSERT_SUCCESS(EmitAicoreIndexEvaluatorNodes(nodes, load_metadata, index_offset_expressions, values, ss));
  const auto result = values.find(result_tensor_id);
  GE_ASSERT_TRUE(result != values.end(), "AICore index evaluator result tensor[%ld] has no scalar value.",
                 result_tensor_id);
  ss << "    return " << result->second << ";" << std::endl;
  ss << "  }" << std::endl;
  return af::SUCCESS;
}

bool IsSimtFloatingType(af::DataType dtype) {
  return dtype == af::DT_FLOAT16 || dtype == af::DT_BF16 || dtype == af::DT_FLOAT || dtype == af::DT_DOUBLE;
}

bool IsSimtSignedIntegerType(af::DataType dtype) {
  return dtype == af::DT_INT8 || dtype == af::DT_INT16 || dtype == af::DT_INT32 || dtype == af::DT_INT64;
}

bool IsSimtUnsignedIntegerType(af::DataType dtype) {
  return dtype == af::DT_UINT8 || dtype == af::DT_UINT16 || dtype == af::DT_UINT32 || dtype == af::DT_UINT64;
}

bool IsSameSimtCastCategory(af::DataType lhs, af::DataType rhs) {
  return (IsSimtFloatingType(lhs) && IsSimtFloatingType(rhs)) ||
         (IsSimtSignedIntegerType(lhs) && IsSimtSignedIntegerType(rhs)) ||
         (IsSimtUnsignedIntegerType(lhs) && IsSimtUnsignedIntegerType(rhs));
}

bool IsLosslessSimtCastChain(const std::vector<af::AscNodePtr> &nodes, ascir::TensorId value_tensor_id,
                             ascir::TensorId result_tensor_id) {
  ascir::TensorId current_tensor_id = value_tensor_id;
  af::DataType source_dtype = af::DT_UNDEFINED;
  std::vector<af::DataType> cast_dtypes;
  for (const af::AscNodePtr &node : nodes) {
    if (af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    if (!af::ops::IsOps<af::ascir_op::Cast>(node) || node->inputs().size() != 1UL || node->outputs().empty() ||
        node->inputs()[0]->attr.mem.tensor_id != current_tensor_id) {
      return false;
    }
    if (cast_dtypes.empty()) {
      source_dtype = node->inputs()[0]->attr.dtype;
    }
    current_tensor_id = node->outputs()[0]->attr.mem.tensor_id;
    cast_dtypes.emplace_back(node->outputs()[0]->attr.dtype);
  }
  if (current_tensor_id != result_tensor_id) {
    return false;
  }
  if (cast_dtypes.empty()) {
    return true;
  }
  if (source_dtype != cast_dtypes.back() || !IsSameSimtCastCategory(source_dtype, cast_dtypes.front())) {
    return false;
  }
  const uint32_t source_size = af::GetSizeByDataType(source_dtype);
  for (const af::DataType dtype : cast_dtypes) {
    const uint32_t dtype_size = af::GetSizeByDataType(dtype);
    if (!IsSameSimtCastCategory(source_dtype, dtype) || dtype_size < source_size ||
        (dtype_size == source_size && dtype != source_dtype)) {
      return false;
    }
  }
  return true;
}

namespace {
// 后置 Reduce 的局部输出按 Inner size 对齐写回。该 size 仅当不是编译期常量（如动态 shape
// 下的 t->ksN）时才需经 Context 运行期传入；编译期常量应直接内联，避免每个输出元素做
// 一次运行期整型除/模而破坏常量折叠。
bool UseRuntimeOutputInnerSize(bool has_post_reduce,
                               const ascgen_utils::indirect_load::TemplateLogicalView &logical_view) {
  return has_post_reduce && !logical_view.output.sizes.empty() && !logical_view.output.sizes.back().IsConstExpr();
}

// 解析 target 视图的行 stride（inner 必为最后一个轴）。vectorized 视图优先：PR3219
// 垫整 / Reduce 对齐推断改写后的真实行距落在 vectorized_strides；轴集不完整或末轴不是
// inner 时退回完整视图。单轴（inner 即首轴）行距退化为 inner。
static bool IsNonDegenerateRowAxis(const af::Expression &stride, const af::Expression &size) {
  return af::SymbolicUtils::StaticCheckEq(stride, af::ops::Zero) != af::TriBool::kTrue &&
         af::SymbolicUtils::StaticCheckEq(size, af::ops::One) != af::TriBool::kTrue;
}

bool ResolveSimtLocalRowStride(const Tensor &target, const af::Expression &inner_size, af::Expression &row_stride) {
  if (!target.vectorized_axis.empty() && target.vectorized_axis.size() == target.vectorized_strides.size() &&
      target.vectorized_axis_pos.size() == target.vectorized_axis.size()) {
    const size_t last = target.vectorized_axis.size() - 1UL;
    const size_t pos = target.vectorized_axis_pos[last];
    if (pos < target.axis_size.size() &&
        af::SymbolicUtils::StaticCheckEq(target.axis_size[pos], inner_size) == af::TriBool::kTrue &&
        af::SymbolicUtils::StaticCheckEq(target.vectorized_strides[last], af::ops::One) == af::TriBool::kTrue) {
      for (size_t i = last; i > 0UL; --i) {
        const size_t prev_pos = target.vectorized_axis_pos[i - 1UL];
        if (prev_pos < target.axis_size.size() &&
            IsNonDegenerateRowAxis(target.vectorized_strides[i - 1UL], target.axis_size[prev_pos])) {
          row_stride = target.vectorized_strides[i - 1UL];
          break;
        }
      }
      return true;
    }
  }
  if (target.axis.size() == target.axis_size.size() && target.axis.size() == target.axis_strides.size() &&
      !target.axis.empty()) {
    const size_t last = target.axis.size() - 1UL;
    if (af::SymbolicUtils::StaticCheckEq(target.axis_size[last], inner_size) == af::TriBool::kTrue &&
        af::SymbolicUtils::StaticCheckEq(target.axis_strides[last], af::ops::One) == af::TriBool::kTrue) {
      for (size_t i = last; i > 0UL; --i) {
        if (IsNonDegenerateRowAxis(target.axis_strides[i - 1UL], target.axis_size[i - 1UL])) {
          row_stride = target.axis_strides[i - 1UL];
          break;
        }
      }
      return true;
    }
  }
  return false;
}

// [局部目标行写回索引] 视图明确为对齐行（行 stride != inner）→ 按视图真实行距；视图紧凑
// 或无法解析但本 IL 是 post-Reduce 输入或有下游 Reduce（组员共享 AR Reduce、index
// prepass 表）→ 回退 SizeAlign(inner, 32B/dtype)；其余形态 packed（local_index）。
// 视图紧凑不能说明消费侧紧凑（MaskedEmbeddingSum 形态的 Reduce 按 SizeAlign 行读），
// 故 post-Reduce 必须以回退公式覆盖 compact 视图；CanUseSimtIndexPrepass 仅在
// has_post_reduce_ 为真时生效，回退同时保证 prepass 表与 Store 行距一致。
af::Status BuildSimtLocalRowWriteIndex(const Tensor *target, const af::Expression &inner_size, const std::string &dtype,
                                       const TPipe &tpipe, const std::string &offset_type, bool prefer_aligned_fallback,
                                       SimtRuntimeSizeRegistry &runtime_sizes, std::string &write_index) {
  write_index = "local_index";
  af::Expression row_stride = inner_size;
  const bool resolved = target != nullptr && ResolveSimtLocalRowStride(*target, inner_size, row_stride);
  const bool packed = resolved && af::SymbolicUtils::StaticCheckEq(row_stride, inner_size) == af::TriBool::kTrue;
  if (resolved && !packed) {
    const std::string inner_expr = runtime_sizes.InlineOrContext(inner_size, tpipe, offset_type);
    const std::string stride_expr = runtime_sizes.InlineOrContext(row_stride, tpipe, offset_type);
    if (inner_size.IsConstExpr()) {
      write_index = "(local_index / (" + inner_expr + ")) * (" + stride_expr + ") + local_index % (" + inner_expr + ")";
      return af::SUCCESS;
    }
    // [动态行宽乘移除法] AIV 无硬件除法器，运行期行宽直译软件除/模是逐元素固定开销；复
    // 用注册表 MakeRuntimeDiv/MakeRuntimeMod（Context 初始化处预算 magic/shift，热循环
    // UintDiv 乘移序列）；静态行宽保持字面量除模（aicc 折叠），与既有静态产物一致。
    // [类型契约] asc_uintdiv 为单模板参数 T UintDiv(T, T, T)，三实参必须同型；双发 32
    // 位 body 的 Context 与 FusedCtx 的 rt_div magic/shift 字段恒为 uint64，被积元须在宽类
    // 型上求值后截断回 offset_type（与 Load 侧 / Store 目标偏移侧的 wide_type 同法）。
    // Context 带 32 位 magic 对（fused u32 变体）时三实参全 u32 走 32 位乘移，不提升被积元；
    // 否则按 wide_type 契约提升到 uint64 求值后截断回 offset_type。
    const bool u32_magic = runtime_sizes.HasMagic32() && offset_type == "uint32_t";
    const std::string wide_type = (offset_type == "uint32_t" && !u32_magic) ? "uint64_t" : offset_type;
    const std::string wide_local = "static_cast<" + wide_type + ">(local_index)";
    const std::string quotient = runtime_sizes.MakeRuntimeDiv(wide_local, inner_size, tpipe, wide_type);
    const std::string remainder = runtime_sizes.MakeRuntimeMod(wide_local, inner_size, tpipe, wide_type);
    write_index = "static_cast<" + offset_type + ">((" + quotient + ") * (" + stride_expr + ") + " + remainder + ")";
    return af::SUCCESS;
  }
  if (!prefer_aligned_fallback) {
    return af::SUCCESS;
  }
  if (!resolved) {
    GELOGD("[IndirectLoad] SIMT local target row layout is unresolved; fall back to 32B aligned row writeback.");
  }
  const std::string inner_expr = runtime_sizes.InlineOrContext(inner_size, tpipe, offset_type);
  const std::string aligned_stride = "KernelUtils::SizeAlign(" + inner_expr + ", 32/sizeof(" + dtype + "))";
  write_index = "(local_index / (" + inner_expr + ")) * (" + aligned_stride + ") + local_index % (" + inner_expr + ")";
  return af::SUCCESS;
}
}  // namespace

bool SimtStoreViewMatchesLogicalShape(const SimtOutputChain &chain,
                                      const ascgen_utils::indirect_load::LogicalTensorView &output) {
  return chain.target_sizes.size() == output.sizes.size() && chain.target_strides.size() == output.sizes.size() &&
         chain.target_sizes == output.sizes;
}

// [非连续 Store 目标寻址] 尾部 Store 目标视图与逻辑输出视图同 rank 同 sizes 且 strides 不同
// （NonOwningLayout 切片 / cat 输出切片，行 stride 大于逻辑行宽）时，逻辑线性 output_index 不再
// 等于物理元素偏移：按输出轴逐维折叠坐标（offset + Σ coord×stride）。坐标按逻辑 stride 取商、
// 按目标维宽取模，商/模与 Load 侧同法（静态除数编译期折叠，运行期除数走 magic 乘移，符号尺寸
// 经 Context 传入，见 SimtRuntimeSizeRegistry）。目标视图与逻辑视图不一致（ApplyMerge 合并视图、
// post Reduce 并行写回）时保持既有线性寻址，其稠密序不变性由调度门控保证。
std::string BuildSimtStoreTargetOffsetExpr(const SimtOutputChain &chain,
                                           const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                           const TPipe &tpipe, const std::string &offset_type,
                                           SimtRuntimeSizeRegistry &runtime_sizes,
                                           std::map<std::pair<size_t, std::string>, std::string> &coordinates,
                                           std::stringstream &ss) {
  const size_t rank = logical_view.output.sizes.size();
  std::string offset;
  if (af::SymbolicUtils::StaticCheckEq(chain.target_offset, af::ops::Zero) != af::TriBool::kTrue) {
    offset = runtime_sizes.InlineOrContext(chain.target_offset, tpipe, offset_type);
  }
  const std::string linear = offset.empty() ? "output_index" : offset + " + output_index";
  if (!SimtStoreViewMatchesLogicalShape(chain, logical_view.output)) {
    return linear;
  }
  if (chain.target_strides == logical_view.output.strides) {
    return linear;
  }
  std::string expression;
  for (size_t dim = 0UL; dim < rank; ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(chain.target_strides[dim], af::ops::Zero) == af::TriBool::kTrue ||
        af::SymbolicUtils::StaticCheckEq(chain.target_sizes[dim], af::ops::One) == af::TriBool::kTrue) {
      continue;
    }
    const std::string target_size = runtime_sizes.InlineOrContext(chain.target_sizes[dim], tpipe, offset_type);
    // Different target extents on the same axis must not share a modulo expression.
    const auto key = std::make_pair(dim, target_size);
    auto found = coordinates.find(key);
    if (found == coordinates.end()) {
      const std::string name = "store_coord_" + std::to_string(coordinates.size());
      // [SIMT 32 位双实例] 与 Load 侧同法：div/mod 在宽类型上求值后截断回 offset_type。
      const std::string wide_type = (offset_type == "uint32_t") ? "uint64_t" : offset_type;
      const bool unit_logical_stride =
          af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[dim], af::ops::One) == af::TriBool::kTrue;
      std::string quotient_var;
      const std::string wide_output = "static_cast<" + wide_type + ">(output_index)";
      const std::string dividend = unit_logical_stride
                                       ? wide_output
                                       : runtime_sizes.MakeRuntimeDiv(wide_output, logical_view.output.strides[dim],
                                                                      tpipe, wide_type, &quotient_var);
      const std::string mod_expr = runtime_sizes.MakeRuntimeMod(dividend, chain.target_sizes[dim], tpipe, wide_type);
      std::vector<std::string> quotient_stmts;
      runtime_sizes.TakeQuotientStmts(quotient_stmts);
      for (const std::string &stmt : quotient_stmts) {
        ss << stmt << std::endl;
      }
      ss << "    const " << offset_type << " " << name << " = static_cast<" << offset_type << ">(" << mod_expr << ");"
         << std::endl;
      found = coordinates.emplace(key, name).first;
    }
    const bool unit_target_stride =
        af::SymbolicUtils::StaticCheckEq(chain.target_strides[dim], af::ops::One) == af::TriBool::kTrue;
    std::string target_stride;
    if (!unit_target_stride) {
      target_stride = runtime_sizes.InlineOrContext(chain.target_strides[dim], tpipe, offset_type);
    }
    const std::string term = unit_target_stride ? found->second : found->second + " * " + target_stride;
    expression += (expression.empty() ? "" : " + ") + term;
  }
  if (!offset.empty()) {
    expression = expression.empty() ? offset : offset + " + " + expression;
  }
  return expression.empty() ? "0" : expression;
}

bool HasSimtIdentityOutput(const std::vector<SimtOutputChain> &chains, const IndirectLoadCall::View &output,
                           const std::vector<af::AscNodePtr> &nodes, ascir::TensorId value_tensor_id) {
  return chains.size() == 1UL && !chains[0].local_target && chains[0].target_strides == output.strides &&
         af::SymbolicUtils::StaticCheckEq(chains[0].target_offset, af::ops::Zero) == af::TriBool::kTrue &&
         IsLosslessSimtCastChain(nodes, value_tensor_id, chains[0].result_tensor_id);
}

af::Status GenerateSimtOutputsEvaluator(const std::string &input_dtype, const std::string &offset_type,
                                        int64_t gather_axis, ascir::TensorId value_tensor_id,
                                        const std::vector<SimtOutputChain> &chains,
                                        const std::vector<af::AscNodePtr> &nodes,
                                        const SimtLoadMetadataMap &load_metadata,
                                        const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                        const TPipe &tpipe, bool has_post_reduce, bool prefer_aligned_fallback,
                                        SimtRuntimeSizeRegistry &runtime_sizes, std::stringstream &ss) {
  GE_ASSERT_TRUE(!chains.empty(), "IndirectLoad SIMT output chains are empty.");
  std::string primary_output_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(chains[0].dtype, primary_output_dtype));
  ss << "  using PrimaryOutputType = " << primary_output_dtype << ";" << std::endl;
  // 只有输出为gm，纯搬运操作，无element算子操作，且目标为 dense 零偏移布局，才走mte快速搬运路径
  if (HasSimtIdentityOutput(chains, logical_view.output, nodes, value_tensor_id)) {
    ss << "  static constexpr bool kSimtOutputIdentity = true;" << std::endl;
  }
  ss << "  struct OutputPack {" << std::endl;
  for (size_t i = 0UL; i < chains.size(); ++i) {
    std::string dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(chains[i].dtype, dtype));
    ss << "    " << dtype << " output" << i << ";" << std::endl;
  }
  ss << "  };" << std::endl;
  ss << "  struct OutputTargets {" << std::endl;
  for (size_t i = 0UL; i < chains.size(); ++i) {
    std::string dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(chains[i].dtype, dtype));
    ss << "    " << (chains[i].local_target ? "__ubuf__ " : "__gm__ ") << dtype << " *output" << i << ";" << std::endl;
  }
  ss << "  };" << std::endl;
  std::map<ascir::TensorId, std::string> values{{value_tensor_id, "value"}};
  // [SIMT 分解共享] Policy 分解的 gather 轴坐标与轴前压平商以标量透传（bisheng
  // -x asc 的 SIMT 通道限制 __simt_callee__ 签名引用 Internal 类模板），fused
  // consumer 可差分免除逐元素除法（不可差分维回退除法）。
  ss << "  __simt_callee__ __aicore__ inline static OutputPack Outputs(" << input_dtype << " value, " << offset_type
     << " output_index, " << offset_type << " index_offset, " << offset_type << " coord_axis, " << offset_type
     << " axis_prefix, const Context &context) {" << std::endl;
  SimtLoadIndexOffsetExpressions offsets;
  GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(logical_view, nodes, load_metadata, tpipe, offset_type,
                                                           "output_index", "output_index", has_post_reduce, gather_axis,
                                                           runtime_sizes, offsets, ss));
  GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(nodes, load_metadata, &offsets, logical_view, "output_index", "output_index",
                                           tpipe, runtime_sizes, offset_type, values, ss));
  // index 生产链尾部的外部 store 收为空节点输出链：链值由 Index() 求值器结果注入
  // （与 gather 值的 "value" 种子同构）。已由值侧求值产出（含输出侧 GM load 产出）
  // 的张量不注入，避免合流链双写。
  for (size_t i = 0UL; i < chains.size(); ++i) {
    const ascir::TensorId chain_result_tensor_id = chains[i].result_tensor_id;
    if (chain_result_tensor_id == value_tensor_id || values.count(chain_result_tensor_id) != 0UL) {
      continue;
    }
    const bool produced_by_output_load = std::any_of(nodes.begin(), nodes.end(), [&](const af::AscNodePtr &node) {
      return load_metadata.count(node->GetName()) != 0UL && !node->outputs().empty() &&
             node->outputs()[0]->attr.mem.tensor_id == chain_result_tensor_id;
    });
    if (produced_by_output_load) {
      continue;
    }
    values[chain_result_tensor_id] = "Index(output_index, index_offset, context)";
  }
  ss << "    OutputPack outputs;" << std::endl;
  for (size_t i = 0UL; i < chains.size(); ++i) {
    const auto found = values.find(chains[i].result_tensor_id);
    GE_ASSERT_TRUE(found != values.end(), "SIMT output chain[%zu] result tensor[%ld] has no scalar value.", i,
                   chains[i].result_tensor_id);
    ss << "    outputs.output" << i << " = " << found->second << ";" << std::endl;
  }
  ss << "    return outputs;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  __simt_callee__ __aicore__ inline static void Store(const OutputTargets &targets, " << offset_type
     << " output_index, " << offset_type << " local_index, const Context &context, const OutputPack &outputs) {"
     << std::endl;
  std::map<std::pair<size_t, std::string>, std::string> coordinates;
  std::vector<std::string> store_exprs(chains.size());
  for (size_t i = 0UL; i < chains.size(); ++i) {
    if (chains[i].local_target) {
      continue;
    }
    store_exprs[i] =
        BuildSimtStoreTargetOffsetExpr(chains[i], logical_view, tpipe, offset_type, runtime_sizes, coordinates, ss);
  }
  size_t local_target_div_count = 0UL;
  for (size_t i = 0UL; i < chains.size(); ++i) {
    std::string dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(chains[i].dtype, dtype));
    if (!chains[i].local_target) {
      ss << "    targets.output" << i << "[" << store_exprs[i] << "] = outputs.output" << i << ";" << std::endl;
      continue;
    }
    if (logical_view.output.sizes.empty()) {
      ss << "    targets.output" << i << "[local_index] = outputs.output" << i << ";" << std::endl;
      continue;
    }
    if (!UseRuntimeOutputInnerSize(has_post_reduce, logical_view)) {
      // [局部目标行写回] 行距按调度后 target tensor 的实际视图生成（密集视图退化为
      // local_index；对齐视图按行 stride）。不能用 has_post_reduce 推测：组员与边界化
      // 形态的 metadata has_post_reduce 恒为 false，但其消费链可能是对齐行（共享 AR
      // Reduce 组员、边界化+下游 Reduce 的 producer 链）。
      // 常量直接内联；运行期符号（如 t->ksN）经 Context 传入，避免静态 Store 引用 t->。
      // 未注册的局部目标（AllocOutputs 跳过的声明路径 / 单测）不得因此失败：静默探测
      // 后按回退规则（post-Reduce 对齐 / 其余 packed）写回。
      const Tensor *local_target =
          tpipe.HasTensor(chains[i].target_tensor_id) ? tpipe.GetTensor(chains[i].target_tensor_id) : nullptr;
      std::string write_index;
      GE_ASSERT_SUCCESS(BuildSimtLocalRowWriteIndex(local_target, logical_view.output.sizes.back(), dtype, tpipe,
                                                    offset_type, prefer_aligned_fallback, runtime_sizes, write_index));
      ss << "    targets.output" << i << "[" << write_index << "] = outputs.output" << i << ";" << std::endl;
      continue;
    }
    // [后置 Reduce 行对齐写回加速] 行宽是运行期符号时，写回索引
    // (local_index / inner) * SizeAlign(inner, 8) + local_index % inner 若逐元素直译为软件
    // 除模（AIV 无硬件除法器，数十 cycle/次），会成为与融合算子/图规模无关的固定开销
    // （同图定/动态实测 49us/68us；静态常量形态的行距由 BuildSimtLocalRowWriteIndex
    // 直接内联/退化为 local_index）。
    // 行尾补齐量 pad 由 Context 初始化处预算一次：pad == 0（行宽已 32B 对齐，主流形态）
    // 时写回索引恒等于 local_index，与静态常量路径完全同构；非对齐形态才走 magic/shift
    // 乘移除法（与 rt_size_N 坐标分解同法），取余展开为 local_index - 商 * inner。
    const std::string quotient = "local_target_div_" + std::to_string(local_target_div_count++);
    std::string output_offset;
    ss << "    if constexpr (kAlignedLocalRow) {" << std::endl;
    ss << "      targets.output" << i << "[local_index] = outputs.output" << i << ";" << std::endl;
    ss << "    } else {" << std::endl;
    if (offset_type == "uint32_t") {
      // 32 位 body：索引全链保持 32 位（偏移域 < 2^31），商走 32 位乘移序列。
      const std::string inner_size = "static_cast<uint32_t>(context.output_inner_size)";
      ss << "      const uint32_t " << quotient << " = asc_uintdiv(local_index, static_cast<uint32_t>(context."
         << "output_inner_div_magic32), static_cast<uint32_t>(context.output_inner_div_shift32));" << std::endl;
      output_offset = quotient + " * KernelUtils::SizeAlign(" + inner_size + ", 32/sizeof(" + dtype + ")) + (" +
                      "local_index - " + quotient + " * " + inner_size + ")";
    } else {
      const std::string wide_local = "static_cast<uint64_t>(local_index)";
      const std::string inner_size = "static_cast<uint64_t>(context.output_inner_size)";
      ss << "      const uint64_t " << quotient << " = asc_uintdiv(" << wide_local
         << ", context.output_inner_div_magic, context.output_inner_div_shift);" << std::endl;
      output_offset = quotient + " * KernelUtils::SizeAlign(" + inner_size + ", 32/sizeof(" + dtype + ")) + (" +
                      wide_local + " - " + quotient + " * " + inner_size + ")";
    }
    ss << "      targets.output" << i << "[" << output_offset << "] = outputs.output" << i << ";" << std::endl;
    ss << "    }" << std::endl;
  }
  ss << "  }" << std::endl;
  return af::SUCCESS;
}

namespace {
// 单 gather 的输出目标实参串（UB 局部目标 / GM 直出逐链 GetPhyAddr）：调用点与目标表达式
// 解耦预计算，供行对齐双实例复用同一份实参。
af::Status BuildSimtOutputTargetFields(const TPipe &tpipe, const std::vector<SimtOutputChain> &chains,
                                       std::string &fields) {
  std::stringstream tss;
  for (size_t i = 0UL; i < chains.size(); ++i) {
    const auto &chain = chains[i];
    std::string dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(chain.dtype, dtype));
    if (i != 0UL) {
      tss << ", ";
    }
    if (chain.local_target) {
      const Tensor *output_tensor = tpipe.GetTensor(chain.target_tensor_id);
      GE_ASSERT_NOTNULL(output_tensor, "IndirectLoad SIMT local output tensor[%ld] is missing.",
                        chain.target_tensor_id);
      tss << "(__ubuf__ " << dtype << " *)" << output_tensor->name << ".GetPhyAddr()";
    } else {
      tss << "(__gm__ " << dtype << " *)" << kGlobalTensorNamePrefix << chain.target_tensor_id << ".GetPhyAddr()";
    }
  }
  fields = tss.str();
  return af::SUCCESS;
}
}  // namespace

std::string GetSimdLogicalOutputSize(const TPipe &tpipe, const Tensor &tensor) {
  std::stringstream ss;
  ss << "1";
  for (size_t i = 0; i < tensor.vectorized_axis.size(); ++i) {
    const uint32_t axis_pos = tensor.vectorized_axis_pos[i];
    if (axis_pos >= tensor.axis_size.size()) {
      continue;
    }
    const auto &axis = tpipe.tiler.GetAxis(tensor.vectorized_axis[i]);
    const auto &axis_size = tensor.axis_size[axis_pos];
    const bool use_actual = axis.type == Axis::Type::kAxisTypeTileInner ||
                            af::SymbolicUtils::StaticCheckEq(axis_size, axis.size_expr) == af::TriBool::kTrue;
    ss << " * " << (use_actual ? "(" + axis.actual_size.Str() + ")" : "(" + tpipe.tiler.Size(axis_size) + ")");
  }
  return ss.str();
}

af::Status GenSimtIndexEvaluator(const std::string &index_dtype, const std::string &offset_type,
                                 ascir::TensorId result_tensor_id, const std::vector<af::AscNodePtr> &nodes,
                                 const SimtLoadMetadataMap &load_metadata,
                                 const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                 const TPipe &tpipe, bool has_post_reduce, bool use_idx_table,
                                 const std::string &idx_inner_expr, SimtRuntimeSizeRegistry &runtime_sizes,
                                 std::stringstream &ss) {
  std::map<ascir::TensorId, std::string> values;
  ss << "  __simt_callee__ __aicore__ inline static " << index_dtype << " Index(" << offset_type << " output_index, "
     << offset_type << " index_offset, const Context &context) {" << std::endl;
  if (use_idx_table) {
    // [SIMT index 闭包预计算] 链值已按 tile 预计算进索引表：本调用点元素相对表基址
    // 定位（行布局与 Store 一致），Index() 退化为一次表读。
    ss << "    const " << offset_type << " local_index = output_index - context.idx_base;" << std::endl;
    ss << "    return context.idx_table[static_cast<uint64_t>((local_index / " << idx_inner_expr
       << ") * "
          "context.idx_row_stride + local_index % "
       << idx_inner_expr << ")];" << std::endl;
    ss << "  }" << std::endl;
    return af::SUCCESS;
  }
  SimtLoadIndexOffsetExpressions offsets;
  GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(logical_view, nodes, load_metadata, tpipe, offset_type,
                                                           "output_index", "index_offset", has_post_reduce, -1L,
                                                           runtime_sizes, offsets, ss));
  return GenerateSimtEvaluatorBody(nodes, values, result_tensor_id, load_metadata, ss, logical_view, "index_offset",
                                   "output_index", tpipe, runtime_sizes, offset_type, &offsets);
}

af::Status GenAicoreIndexEvaluator(const std::string &index_dtype, const std::string &offset_type,
                                   ascir::TensorId result_tensor_id, const std::vector<af::AscNodePtr> &nodes,
                                   const SimtLoadMetadataMap &load_metadata,
                                   const ascgen_utils::indirect_load::TemplateLogicalView &logical_view,
                                   const TPipe &tpipe, bool has_post_reduce, SimtRuntimeSizeRegistry &runtime_sizes,
                                   std::stringstream &ss) {
  std::map<ascir::TensorId, std::string> values;
  ss << "  static constexpr bool kSupportsAicoreIndex = true;" << std::endl;
  ss << "  __aicore__ inline static " << index_dtype << " AicoreIndex(" << offset_type
     << " output_index, const Context &context) {" << std::endl;
  SimtLoadIndexOffsetExpressions offsets;
  GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(logical_view, nodes, load_metadata, tpipe, offset_type,
                                                           "output_index", "output_index", has_post_reduce, -1L,
                                                           runtime_sizes, offsets, ss));
  return GenerateAicoreIndexEvaluatorBody(nodes, values, result_tensor_id, load_metadata, offsets, ss);
}

// [SIMT index 闭包预计算] 发射 pre-pass：按行（逻辑输出尾轴宽度）向量化重放 index
// 链。值为 fp32 域（区间分析已证 int 值逐位精确；float→int 截断经 int32 槽往返，
// 用向量 Cast 支持的 CAST_TRUNC（to-zero）模式），比较落 uint8 mask 槽，Select 回
// 值域；行末将链结果截断写入
// 驻留 value tensor 存储的 int32 索引表（行布局与 Store 一致，行宽 = SizeAlign(inner,
// 32B/dtype_size)，表容量由 value tensor 自身的行对齐需求保证）。scratch 槽布局与
// CalcTmpBufSize 的申请一致：槽 i 位于 tmp 偏移 i*Align(inner*4,32B)，mask 槽位于
// 4B 槽区之后按 4B 槽宽对齐覆盖。
af::Status EmitSimtIndexPrepass(const ascgen_utils::indirect_load::SimtIndexPrepassPlan &plan, const TPipe &tpipe,
                                const std::string &offset_type, const std::string &local_target_name, int64_t tmp_id,
                                const std::string &inner_expr, const std::string &slot_stride_expr,
                                const std::string &row_stride_expr, const std::string &actual_size_expr,
                                const std::string &output_offset_expr, std::stringstream &ss) {
  using ascgen_utils::indirect_load::SimtIndexPrepassNodeKind;
  const std::string tmp_name = tpipe.tmp_buf.name + "_" + std::to_string(tmp_id);
  const auto four_byte_slot = [&slot_stride_expr](size_t slot) {
    return "pp_val[" + std::to_string(slot) + " * (" + slot_stride_expr + ")]";
  };
  const auto int32_slot = [&slot_stride_expr](size_t slot) {
    return "pp_i32[" + std::to_string(slot) + " * (" + slot_stride_expr + ")]";
  };
  const auto mask_slot = [&plan, &tmp_name, &slot_stride_expr](size_t slot) {
    return tmp_name + "[" + std::to_string(plan.four_byte_slot_count + slot) + " * (4U * (" + slot_stride_expr + "))]";
  };
  const auto scalar_expr = [](const std::string &value) { return "static_cast<float>(" + value + ")"; };
  // Where 掩码来源：沿透传/同域 Cast 回溯到比较节点的 mask 槽。
  const auto resolve_mask_slot = [&plan](const ascgen_utils::indirect_load::SimtIndexPrepassOperand &operand) {
    size_t cursor = operand.node_index;
    for (size_t hop = 0UL; hop < plan.nodes.size() && cursor < plan.nodes.size(); ++hop) {
      const auto &current = plan.nodes[cursor];
      if (current.kind == SimtIndexPrepassNodeKind::kOpCompare) {
        return current.slot;
      }
      if ((current.kind == SimtIndexPrepassNodeKind::kPassthrough ||
           current.kind == SimtIndexPrepassNodeKind::kCastNoop) &&
          !current.operands.empty() && current.operands.front().is_node) {
        cursor = current.operands.front().node_index;
        continue;
      }
      break;
    }
    return static_cast<size_t>(-1);
  };
  bool has_row_constant = false;
  for (const auto &node_plan : plan.nodes) {
    has_row_constant = has_row_constant || node_plan.kind == SimtIndexPrepassNodeKind::kLeafArangeRowConstant;
  }
  ss << "  // [IndirectLoad SIMT] index 闭包向量化预计算（fp32 域重放，表写 value tensor 存储）。" << std::endl;
  ss << "  {" << std::endl;
  ss << "    const uint32_t pp_inner = " << inner_expr << ";" << std::endl;
  ss << "    const uint32_t pp_rows = (static_cast<uint32_t>(" << actual_size_expr << ") + pp_inner - 1U) / pp_inner;"
     << std::endl;
  ss << "    const uint32_t pp_stride = " << slot_stride_expr << ";" << std::endl;
  ss << "    const uint32_t pp_row_stride = " << row_stride_expr << ";" << std::endl;
  ss << "    LocalTensor<float> pp_val = " << tmp_name << ".ReinterpretCast<float>();" << std::endl;
  ss << "    LocalTensor<int32_t> pp_i32 = " << tmp_name << ".ReinterpretCast<int32_t>();" << std::endl;
  ss << "    LocalTensor<int32_t> pp_idx = " << local_target_name << ".ReinterpretCast<int32_t>();" << std::endl;
  ss << "    for (uint32_t pp_r = 0U; pp_r < pp_rows; ++pp_r) {" << std::endl;
  if (has_row_constant) {
    ss << "      const " << offset_type << " pp_row_base = " << output_offset_expr << " + static_cast<" << offset_type
       << ">(pp_r) * static_cast<" << offset_type << ">(pp_inner);" << std::endl;
  }
  for (const auto &node_plan : plan.nodes) {
    switch (node_plan.kind) {
      case SimtIndexPrepassNodeKind::kLeafArangeInnerRamp: {
        // 列坐标 ramp [0, inner)：int32 ramp → fp32，叠加 base/step。
        const size_t ramp_slot = node_plan.temp_slots.front();
        ss << "      GenOneInnerDimTransposeIndex<int32_t>((__ubuf__ int32_t *)" << int32_slot(ramp_slot)
           << ".GetPhyAddr(), 1, pp_inner);" << std::endl;
        ss << "      AscendC::Cast(" << four_byte_slot(node_plan.slot) << ", " << int32_slot(ramp_slot)
           << ", AscendC::RoundMode::CAST_NONE, pp_inner);" << std::endl;
        int64_t base_const = 0L;
        int64_t step_const = 1L;
        (void)node_plan.arange.base.GetConstValue(base_const);
        (void)node_plan.arange.step.GetConstValue(step_const);
        if (step_const != 1L) {
          ss << "      AscendC::Muls(" << four_byte_slot(node_plan.slot) << ", " << four_byte_slot(node_plan.slot)
             << ", " << scalar_expr(std::to_string(step_const)) << ", pp_inner);" << std::endl;
        }
        if (base_const != 0L) {
          ss << "      AscendC::Adds(" << four_byte_slot(node_plan.slot) << ", " << four_byte_slot(node_plan.slot)
             << ", " << scalar_expr(std::to_string(base_const)) << ", pp_inner);" << std::endl;
        }
        break;
      }
      case SimtIndexPrepassNodeKind::kLeafArangeRowConstant: {
        // 行常量坐标：coord = (row_base / stride) % size，value = base + coord*step。
        int64_t base_const = 0L;
        int64_t step_const = 1L;
        (void)node_plan.arange.base.GetConstValue(base_const);
        (void)node_plan.arange.step.GetConstValue(step_const);
        const std::string stride_expr = PromoteSizeExpr(tpipe.tiler.Size(node_plan.arange.view_stride), offset_type);
        const std::string size_expr = PromoteSizeExpr(tpipe.tiler.Size(node_plan.arange.view_size), offset_type);
        ss << "      AscendC::Duplicate(" << four_byte_slot(node_plan.slot) << ", static_cast<float>((static_cast<"
           << "int64_t>(" << base_const << ") + static_cast<int64_t>((pp_row_base / " << stride_expr << ") % "
           << size_expr << ") * static_cast<int64_t>(" << step_const << "))), pp_inner);" << std::endl;
        break;
      }
      case SimtIndexPrepassNodeKind::kOpBinary: {
        const auto &lhs = node_plan.operands[0];
        const auto &rhs = node_plan.operands[1];
        const std::string &dst = four_byte_slot(node_plan.slot);
        static const char *kTensorApis[] = {"Add", "Sub", "Mul", "Min", "Max"};
        static const char *kScalarApis[] = {"Adds", "Subs", "Muls", "Mins", "Maxs"};
        if (lhs.is_node && rhs.is_node) {
          ss << "      AscendC::" << kTensorApis[node_plan.op_code] << "(" << dst << ", "
             << four_byte_slot(plan.nodes[lhs.node_index].slot) << ", "
             << four_byte_slot(plan.nodes[rhs.node_index].slot) << ", pp_inner);" << std::endl;
        } else {
          // 标量操作数走 *s 变体；Add/Mul/Min/Max 可交换（标量在左时换边），Sub 的
          // 被减数为标量的形态在计划期已拒绝。
          const auto &tensor_operand = lhs.is_node ? lhs : rhs;
          const auto &scalar_operand = lhs.is_node ? rhs : lhs;
          ss << "      AscendC::" << kScalarApis[node_plan.op_code] << "(" << dst << ", "
             << four_byte_slot(plan.nodes[tensor_operand.node_index].slot) << ", "
             << scalar_expr(scalar_operand.scalar_value) << ", pp_inner);" << std::endl;
        }
        break;
      }
      case SimtIndexPrepassNodeKind::kOpUnary: {
        const std::string api = node_plan.op_code == 0UL ? "Abs" : "Ln";
        ss << "      AscendC::" << api << "(" << four_byte_slot(node_plan.slot) << ", "
           << four_byte_slot(plan.nodes[node_plan.operands.front().node_index].slot) << ", pp_inner);" << std::endl;
        break;
      }
      case SimtIndexPrepassNodeKind::kOpCompare: {
        static const char *kCmpModes[] = {"GT", "GE", "LT", "LE", "EQ", "NE"};
        static const char *kMirroredModes[] = {"LT", "LE", "GT", "GE", "EQ", "NE"};
        const auto &lhs = node_plan.operands[0];
        const auto &rhs = node_plan.operands[1];
        if (lhs.is_node && rhs.is_node) {
          ss << "      AscendC::Compare(" << mask_slot(node_plan.slot) << ", "
             << four_byte_slot(plan.nodes[lhs.node_index].slot) << ", "
             << four_byte_slot(plan.nodes[rhs.node_index].slot)
             << ", AscendC::CMPMODE::" << kCmpModes[node_plan.op_code] << ", pp_inner);" << std::endl;
        } else {
          // 标量比较走 Compares；标量在左时按镜像模式换边（a>b 等价 b<a）。
          const auto &tensor_operand = lhs.is_node ? lhs : rhs;
          const auto &scalar_operand = lhs.is_node ? rhs : lhs;
          const char *mode = lhs.is_node ? kCmpModes[node_plan.op_code] : kMirroredModes[node_plan.op_code];
          ss << "      AscendC::Compares(" << mask_slot(node_plan.slot) << ", "
             << four_byte_slot(plan.nodes[tensor_operand.node_index].slot) << ", "
             << scalar_expr(scalar_operand.scalar_value) << ", AscendC::CMPMODE::" << mode << ", pp_inner);"
             << std::endl;
        }
        break;
      }
      case SimtIndexPrepassNodeKind::kOpWhere: {
        const size_t mask_slot_index = resolve_mask_slot(node_plan.operands[0]);
        GE_ASSERT_TRUE(mask_slot_index != static_cast<size_t>(-1),
                       "IndirectLoad SIMT prepass Where mask slot is unresolved.");
        size_t temp_cursor = 0UL;
        std::string branch_exprs[2];
        for (size_t branch_pos = 0UL; branch_pos < 2UL; ++branch_pos) {
          const auto &operand = node_plan.operands[1UL + branch_pos];
          if (operand.is_node) {
            branch_exprs[branch_pos] = four_byte_slot(plan.nodes[operand.node_index].slot);
          } else {
            // 标量分支物化到节点内临时槽。
            const size_t temp = node_plan.temp_slots[temp_cursor++];
            ss << "      AscendC::Duplicate(" << four_byte_slot(temp) << ", " << scalar_expr(operand.scalar_value)
               << ", pp_inner);" << std::endl;
            branch_exprs[branch_pos] = four_byte_slot(temp);
          }
        }
        ss << "      AscendC::Select(" << four_byte_slot(node_plan.slot) << ", " << mask_slot(mask_slot_index) << ", "
           << branch_exprs[0] << ", " << branch_exprs[1] << ", AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, pp_inner);"
           << std::endl;
        break;
      }
      case SimtIndexPrepassNodeKind::kCastTruncToInt: {
        // float→int 截断：向量 Cast 无 CAST_ZERO 模式（dav 仅 SIMT 标量路径支持，
        // 其余落入 impl 的 default 分支并 ASCENDC_ASSERT 报 illegal cast mode），
        // CAST_TRUNC（to-zero）与参考链 (int64_t)float 截断语义一致。
        const size_t roundtrip = node_plan.temp_slots.front();
        ss << "      AscendC::Cast(" << int32_slot(roundtrip) << ", "
           << four_byte_slot(plan.nodes[node_plan.operands.front().node_index].slot)
           << ", AscendC::RoundMode::CAST_TRUNC, pp_inner);" << std::endl;
        ss << "      AscendC::Cast(" << four_byte_slot(node_plan.slot) << ", " << int32_slot(roundtrip)
           << ", AscendC::RoundMode::CAST_NONE, pp_inner);" << std::endl;
        break;
      }
      case SimtIndexPrepassNodeKind::kPassthrough:
      case SimtIndexPrepassNodeKind::kCastNoop:
      case SimtIndexPrepassNodeKind::kLeafScalar:
        break;
    }
  }
  ss << "      AscendC::Cast(pp_idx[pp_r * pp_row_stride], " << four_byte_slot(plan.result_slot)
     << ", AscendC::RoundMode::CAST_TRUNC, pp_inner);" << std::endl;
  ss << "    }" << std::endl;
  ss << "    AscendC::PipeBarrier<PIPE_V>();" << std::endl;
  ss << "  }" << std::endl;
  return af::SUCCESS;
}

std::vector<ascir::SizeExpr> GetSimdOutputStrides(const TPipe &tpipe, const Tensor &tensor,
                                                  const ascgen_utils::indirect_load::LogicalTensorView &layout) {
  std::vector<ascir::SizeExpr> strides(layout.axis_ids.size(), af::sym::kSymbolOne);
  for (size_t dim = 0; dim < layout.axis_ids.size(); ++dim) {
    strides[dim] = FindTensorPhysicalStride(tpipe, tensor, layout.axis_ids[dim]).value_or(af::sym::kSymbolOne);
  }
  return strides;
}

const char *GetSimdApiName(ascgen_utils::indirect_load::SimdFallback fallback) {
  switch (fallback) {
    case ascgen_utils::indirect_load::SimdFallback::kStrided:
      return "IndirectLoadSimdStrided";
    case ascgen_utils::indirect_load::SimdFallback::kGatherApi:
      return "IndirectLoadSimdGatherApi";
    case ascgen_utils::indirect_load::SimdFallback::kRegisterGather:
      return "IndirectLoadSimd";
  }
  return "IndirectLoadSimd";
}

const char *IndexPolicyArgs(bool negative_support, bool check_bound) {
  if (check_bound) {
    return negative_support ? ", true, true" : ", false, true";
  }
  return negative_support ? ", true" : "";
}

// FusedEval addresses GM directly instead of calling the single-load kernel. Check the full-width
// expression once, before normalization and before casting to the (possibly 32-bit) address type.
void EmitFusedIndex(std::stringstream &ss, size_t member, const std::string &expr, bool negative_support,
                    bool check_bound) {
  if (!negative_support && !check_bound) {
    ss << "        const OffsetType idx" << member << " = static_cast<OffsetType>(" << expr << ");\n";
    return;
  }
  const std::string suffix = std::to_string(member);
  const std::string raw = "raw_idx" + suffix;
  const std::string extent = "context.input_axis_size" + suffix;
  ss << "        const auto " << raw << " = static_cast<int64_t>(" << expr << ");\n";
  if (check_bound) {
    ss << "        if (!AscendC::Internal::IndirectLoadSimtCheckBound<" << (negative_support ? "true" : "false") << ">("
       << raw << ", " << extent << ")) { return OutputPack{}; }\n";
  }
  ss << "        const OffsetType idx" << member << " = static_cast<OffsetType>(";
  if (negative_support) {
    ss << raw << " < 0 ? " << raw << " + static_cast<int64_t>(" << extent << ") : ";
  }
  ss << raw << ");\n";
}

void EmitSimdParams(const TPipe &tpipe, const std::string &output_offset, const Tensor &input, const Tensor &output,
                    const LogicalTensorInfo &input_info, const LogicalTensorInfo &index_info,
                    const ascgen_utils::indirect_load::LogicalTensorView &output_layout,
                    const ascgen_utils::indirect_load::SimdLoweringMetadata &metadata, size_t axis_pos,
                    bool negative_index_support, bool need_check_bound, std::stringstream &ss) {
  const size_t rank = input_info.sizes.size();
  ss << "  using IndirectLoadSimdCase = AscendC::IndirectLoadSimdCaseTag<"
     << "static_cast<AscendC::IndirectLoadSimdFallback>(" << static_cast<int64_t>(metadata.fallback) << "), "
     << (metadata.try_embedding ? "true" : "false") << IndexPolicyArgs(negative_index_support, need_check_bound) << ">;"
     << std::endl;
  ss << "  AscendC::IndirectLoadSimdParams<IndirectLoadSimdCase, " << rank << "> indirect_load_simd_params{";
  if (metadata.try_embedding) {
    const std::string logical_output_size = GetSimdLogicalOutputSize(tpipe, output);
    const auto output_strides = GetSimdOutputStrides(tpipe, output, output_layout);
    ss << "static_cast<uint32_t>(" << logical_output_size << "), static_cast<uint32_t>(" << output.actual_size
       << "), static_cast<uint32_t>(" << input.actual_size << "), " << output_offset << ", "
       << tpipe.tiler.Size(input_info.sizes[axis_pos]) << ", {" << JoinSizeExprs(index_info.sizes, tpipe) << "}, {"
       << JoinSizeExprs(input_info.strides, tpipe) << "}, {" << JoinSizeExprs(index_info.strides, tpipe) << "}, {"
       << JoinSizeExprs(output_strides, tpipe) << "}";
  } else if (metadata.fallback == ascgen_utils::indirect_load::SimdFallback::kStrided) {
    const std::string logical_output_size = GetSimdLogicalOutputSize(tpipe, output);
    const auto output_strides = GetSimdOutputStrides(tpipe, output, output_layout);
    // [负索引支持] strided 布局无 input_axis 字段：开关开启时补发射回绕尺寸（Params 结构
    // 尾部字段，聚合初始化省略时零值——关闭时保持现有文本，golden 不变）。回绕尺寸恒取
    // 输入张量 gather 轴逻辑 size（不能取 max 或 stride）。
    ss << "static_cast<uint32_t>(" << logical_output_size << "), static_cast<uint32_t>(" << output.actual_size << "), "
       << output_offset << ", {" << JoinSizeExprs(index_info.sizes, tpipe) << "}, {"
       << JoinSizeExprs(input_info.strides, tpipe) << "}, {" << JoinSizeExprs(index_info.strides, tpipe) << "}, {"
       << JoinSizeExprs(output_strides, tpipe) << "}"
       << ((negative_index_support || need_check_bound) ? ", " + tpipe.tiler.Size(input_info.sizes[axis_pos]) : "");
  } else {
    const auto count = need_check_bound ? GetSimdLogicalOutputSize(tpipe, output) : output.actual_size.Str();
    ss << "static_cast<uint32_t>(" << count << "), static_cast<uint32_t>(" << input.actual_size << "), "
       << output_offset << ", " << tpipe.tiler.Size(input_info.sizes[axis_pos]) << ", {"
       << JoinSizeExprs(index_info.sizes, tpipe) << "}, {" << JoinSizeExprs(input_info.strides, tpipe) << "}";
  }
  ss << "};" << std::endl;
}

void EmitSimdInvocation(const Tensor &input, const Tensor &index, const Tensor &output,
                        const LogicalTensorInfo &input_info, int64_t axis,
                        ascgen_utils::indirect_load::SimdFallback fallback, const std::string &input_dtype,
                        const std::string &index_dtype, const std::string &tmp_name, std::stringstream &ss) {
  ss << "  AscendC::" << GetSimdApiName(fallback) << "<" << input_dtype << ", " << index_dtype << ", "
     << input_info.sizes.size() << ", " << axis << ">(\n";
  ss << "      " << input << ", " << index << ", " << output << ", ";
  if (fallback == ascgen_utils::indirect_load::SimdFallback::kStrided) {
    ss << tmp_name << ", ";
  }
  ss << "IndirectLoadSimdCase{}, indirect_load_simd_params);" << std::endl;
}

void EmitSimtPolicyParams(const TPipe &tpipe, const ascgen_utils::indirect_load::SimtPolicyMetadata &policy,
                          size_t rank, int64_t axis, std::stringstream &ss,
                          const std::string &offset_type_override = std::string(),
                          const std::string &name_suffix = std::string()) {
  ss << "  using IndirectLoadSimtCase" << name_suffix << " = "
     << GetSimtCaseTag(policy, rank, axis, offset_type_override) << ";" << std::endl;
  ss << "  AscendC::IndirectLoadSimtParams<IndirectLoadSimtCase" << name_suffix << "> indirect_load_simt_params"
     << name_suffix << "{" << GetSimtPolicyParams(policy, tpipe, offset_type_override) << "};" << std::endl;
}

af::Status GenerateSimtContextInitializer(
    const std::string &context_name, const std::vector<ascgen_utils::indirect_load::SimtGmTensorMetadata> &gm_tensors,
    const TPipe &tpipe, const std::string &output_inner_size_expr, const std::string &output_inner_dtype,
    const std::string &idx_table_expr, const std::string &idx_base_expr, const std::string &idx_row_stride_expr,
    const std::vector<std::string> &runtime_size_exprs, const std::string &input_axis_size_expr,
    const std::string &offset_type, std::stringstream &ss) {
  ss << "  " << context_name << " context{";
  for (size_t i = 0UL; i < gm_tensors.size(); ++i) {
    const auto &gm_tensor = gm_tensors[i];
    std::string dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(gm_tensor.dtype, dtype));
    if (gm_tensor.is_scalar) {
      const Tensor *scalar = tpipe.GetTensor(gm_tensor.value_tensor_id);
      GE_ASSERT_NOTNULL(scalar, "IndirectLoad SIMT ScalarData tensor is missing.");
      ss << (i == 0UL ? "" : ", ") << scalar->name;
    } else {
      ss << (i == 0UL ? "" : ", ") << "(__gm__ " << dtype << " *)" << kGlobalTensorNamePrefix << gm_tensor.gm_tensor_id
         << ".GetPhyAddr()";
    }
  }
  if (!output_inner_size_expr.empty()) {
    ss << (gm_tensors.empty() ? "" : ", ") << output_inner_size_expr;
  }
  // [SIMT index 闭包预计算] 索引表与行寻址参数（表基址 = 本 tile 的 value tensor 局
  // 部目标首地址，分配已提升到本初始化之前）。
  if (!idx_table_expr.empty()) {
    ss << (gm_tensors.empty() && output_inner_size_expr.empty() ? "" : ", ") << idx_table_expr << ", " << idx_base_expr
       << ", " << idx_row_stride_expr;
  }
  // [SIMT 动态 shape 坐标分解] 运行期符号尺寸在此（kernel 作用域，t 可见）取 tiler 表达
  // 式初始化，供静态方法体经 Context 读取。
  for (size_t i = 0UL; i < runtime_size_exprs.size(); ++i) {
    ss << (gm_tensors.empty() && output_inner_size_expr.empty() && idx_table_expr.empty() && i == 0UL ? "" : ", ")
       << "static_cast<uint64_t>(" << runtime_size_exprs[i] << ")";
  }
  // [负索引支持] 回绕尺寸（输入张量 gather 轴逻辑 size）：位于 rt_size 区之后、尾部零值
  // magic/shift 之前，与 GenerateSimtContextDefinition 的字段序一致。
  if (!input_axis_size_expr.empty()) {
    const bool has_prior = !gm_tensors.empty() || !output_inner_size_expr.empty() || !idx_table_expr.empty() ||
                           !runtime_size_exprs.empty();
    ss << (has_prior ? ", " : "") << input_axis_size_expr;
  }
  ss << "};" << std::endl;
  // [SIMT 动态 shape 坐标分解加速] 聚合初始化（magic/shift 尾部零值初始化）后逐
  // 字段预算除法 magic（每 kernel 一次，几十 cycle），替代热循环逐元素软件除法。
  for (size_t i = 0UL; i < runtime_size_exprs.size(); ++i) {
    ss << "  AscendC::Internal::IndirectLoadGetUintDivMagicAndShift<" << offset_type << ">(context."
       << SimtRuntimeSizeRegistry::MagicFieldName(i) << ", context." << SimtRuntimeSizeRegistry::ShiftFieldName(i)
       << ", static_cast<" << offset_type << ">(context." << SimtRuntimeSizeRegistry::FieldName(i) << "));"
       << std::endl;
  }
  // [后置 Reduce 行对齐写回加速] 行宽 magic/shift 每 kernel 预算一次：64 位套路供 u64 body，
  // 32 位套路供 u32 body（行宽超出 32 位域时置 0 哨兵——u32 body 的偏移域本就不覆盖该情形）。
  if (!output_inner_size_expr.empty()) {
    // 行宽为 0 时整条写回不存在（actual_size 亦为 0），以 1 代除避免 0 除数；32 位 magic 仅在
    // 行宽可无损落入 32 位域时预算（u32 body 的偏移域本就覆盖不到该情形）。
    ss << "  const uint64_t output_inner_divisor = context.output_inner_size != 0U ? context.output_inner_size : 1U;"
       << std::endl;
    ss << "  AscendC::Internal::IndirectLoadGetUintDivMagicAndShift<uint64_t>(context.output_inner_div_magic, "
          "context.output_inner_div_shift, output_inner_divisor);"
       << std::endl;
    ss << "  uint32_t output_inner_magic32 = 0U;" << std::endl;
    ss << "  uint32_t output_inner_shift32 = 0U;" << std::endl;
    ss << "  if ((output_inner_divisor >> 32U) == 0U) {" << std::endl;
    ss << "    AscendC::Internal::IndirectLoadGetUintDivMagicAndShift<uint32_t>(output_inner_magic32, "
          "output_inner_shift32, static_cast<uint32_t>(output_inner_divisor));"
       << std::endl;
    ss << "  }" << std::endl;
    ss << "  context.output_inner_div_magic32 = static_cast<uint64_t>(output_inner_magic32);" << std::endl;
    ss << "  context.output_inner_div_shift32 = static_cast<uint64_t>(output_inner_shift32);" << std::endl;
    // 行尾补齐量每 kernel 预算一次：为 0 时写回索引退化为恒等 local_index（与静态常量路径
    // 完全同构，逐元素零寻址开销），否则才走 magic 乘移除法。dtype 必填——缺省会让 pad
    // 保持 0（fail-open 误选对齐实例），故在此显式断言而非静默跳过。
    GE_ASSERT_TRUE(!output_inner_dtype.empty(),
                   "IndirectLoad SIMT post Reduce row width requires the local target dtype.");
    ss << "  context.output_inner_pad = static_cast<uint64_t>(KernelUtils::SizeAlign(static_cast<uint32_t>(context."
          "output_inner_size), 32/sizeof("
       << output_inner_dtype << "))) - context.output_inner_size;" << std::endl;
  }
  return af::SUCCESS;
}

af::Status BuildSimtGraphNodeMap(const ascir::NodeView &node, SimtGraphNodeMap &node_map) {
  const auto owner_graph = node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph, "IndirectLoad SIMT node has no owner graph.");
  for (const auto &graph_node : owner_graph->GetDirectNode()) {
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(graph_node);
    GE_ASSERT_NOTNULL(asc_node, "IndirectLoad SIMT graph contains invalid node.");
    GE_ASSERT_TRUE(node_map.emplace(asc_node->GetName(), asc_node).second,
                   "IndirectLoad SIMT graph contains duplicate node name[%s].", asc_node->GetNamePtr());
  }
  return af::SUCCESS;
}

bool ContainsAllNodeNames(const std::vector<std::string> &node_names, const SimtGraphNodeMap &node_map) {
  return std::all_of(node_names.begin(), node_names.end(),
                     [&node_map](const std::string &node_name) { return node_map.count(node_name) != 0UL; });
}

bool HasCompleteSimtTensorIds(const ascgen_utils::indirect_load::SimtLoweringMetadata &simt) {
  const auto is_valid_tensor_id = [](ascir::TensorId tensor_id) { return tensor_id != af::kIdNone; };
  if (!is_valid_tensor_id(simt.index_result_tensor_id) || !is_valid_tensor_id(simt.value_tensor_id)) {
    return false;
  }
  const bool output_result_required = simt.has_post_reduce || simt.output_chains.size() == 1UL;
  if (output_result_required && !is_valid_tensor_id(simt.output_result_tensor_id)) {
    return false;
  }
  const bool gm_tensor_ids_valid =
      std::all_of(simt.gm_tensors.begin(), simt.gm_tensors.end(), [&is_valid_tensor_id](const auto &gm_tensor) {
        return is_valid_tensor_id(gm_tensor.value_tensor_id) && is_valid_tensor_id(gm_tensor.gm_tensor_id);
      });
  if (!gm_tensor_ids_valid) {
    return false;
  }
  return std::all_of(simt.output_chains.begin(), simt.output_chains.end(), [&is_valid_tensor_id](const auto &chain) {
    return is_valid_tensor_id(chain.result_tensor_id) && is_valid_tensor_id(chain.target_tensor_id);
  });
}

bool HasCurrentMetadataReferences(ascir::TemplateId template_id,
                                  const ascgen_utils::indirect_load::IndirectLoadLoweringMetadata &metadata,
                                  const SimtGraphNodeMap &node_map) {
  if (template_id == ascir::TemplateId::kIndirectLoadSimd) {
    return true;
  }
  const auto &simt = metadata.simt;
  if (!ContainsAllNodeNames(simt.index_node_names, node_map) ||
      !ContainsAllNodeNames(simt.output_node_names, node_map)) {
    return false;
  }
  const auto load_exists = [&node_map](const ascgen_utils::indirect_load::SimtLoadMetadata &load) {
    return node_map.count(load.node_name) != 0UL;
  };
  if (!std::all_of(simt.index_loads.begin(), simt.index_loads.end(), load_exists) ||
      !std::all_of(simt.output_loads.begin(), simt.output_loads.end(), load_exists)) {
    return false;
  }
  return std::all_of(simt.output_chains.begin(), simt.output_chains.end(),
                     [&node_map](const ascgen_utils::indirect_load::SimtOutputChainMetadata &chain) {
                       return ContainsAllNodeNames(chain.node_names, node_map);
                     });
}

af::Status LoadCurrentLoweringMetadata(const ascir::NodeView &node, ascir::TemplateId template_id,
                                       ascgen_utils::indirect_load::IndirectLoadLoweringMetadata &metadata,
                                       SimtGraphNodeMap &node_map) {
  if (template_id == ascir::TemplateId::kIndirectLoadSimt) {
    GE_ASSERT_SUCCESS(BuildSimtGraphNodeMap(node, node_map));
  }
  bool needs_refresh = !ascgen_utils::indirect_load::HasLoweringMetadata(node);
  if (!needs_refresh) {
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetLoweringMetadata(node, metadata));
    needs_refresh = !HasCurrentMetadataReferences(template_id, metadata, node_map);
    if (template_id == ascir::TemplateId::kIndirectLoadSimt && !HasCompleteSimtTensorIds(metadata.simt)) {
      needs_refresh = true;
    }
  }
  if (needs_refresh) {
    bool metadata_supported = false;
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::FinalizeLoweringMetadata(node, metadata_supported));
    GE_ASSERT_TRUE(metadata_supported, "IndirectLoad lowering metadata is unsupported, node[%s].", node->GetNamePtr());
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetLoweringMetadata(node, metadata));
  }
  GE_ASSERT_TRUE(HasCurrentMetadataReferences(template_id, metadata, node_map),
                 "IndirectLoad lowering metadata contains stale node references after refresh, node[%s].",
                 node->GetNamePtr());
  if (template_id == ascir::TemplateId::kIndirectLoadSimt) {
    GE_ASSERT_TRUE(HasCompleteSimtTensorIds(metadata.simt),
                   "IndirectLoad SIMT lowering metadata tensor IDs remain unassigned after refresh, node[%s].",
                   node->GetNamePtr());
  }
  return af::SUCCESS;
}

af::Status ResolveSimtNodes(const std::vector<std::string> &node_names, const SimtGraphNodeMap &node_map,
                            std::vector<af::AscNodePtr> &nodes) {
  nodes.clear();
  nodes.reserve(node_names.size());
  for (const auto &node_name : node_names) {
    const auto node = node_map.find(node_name);
    GE_ASSERT_TRUE(node != node_map.end(), "IndirectLoad SIMT metadata node[%s] is missing.", node_name.c_str());
    nodes.emplace_back(node->second);
  }
  return af::SUCCESS;
}

// [strided GM 目标寻址] SimtOutputChainMetadata → SimtOutputChain 的纯字段转换：
// ParseAttr（单 gather 链）与 fused 组 store 链共用，字段集中一处避免两份复制漂移
// （nodes 需 node_map 上下文，由调用方自行解析）。
SimtOutputChain MakeSimtOutputChain(const ascgen_utils::indirect_load::SimtOutputChainMetadata &metadata) {
  SimtOutputChain chain;
  chain.result_tensor_id = metadata.result_tensor_id;
  chain.target_tensor_id = metadata.target_tensor_id;
  chain.dtype = metadata.dtype;
  chain.local_target = metadata.local_target;
  chain.target_sizes = metadata.target_sizes;
  chain.target_strides = metadata.target_strides;
  chain.target_offset = metadata.target_offset;
  return chain;
}

}  // namespace

Status IndirectLoadRegApiCall::ParseAttr(const ascir::NodeView &node) {
  template_id_ = ::ascir::GetTemplateIdOrDefault(*node);
  GE_ASSERT_TRUE(
      template_id_ == ascir::TemplateId::kIndirectLoadSK || template_id_ == ascir::TemplateId::kIndirectLoadSimd ||
          template_id_ == ascir::TemplateId::kIndirectLoadSimt,
      "IndirectLoad node[%s] has invalid template id[%d].", node->GetNamePtr(), static_cast<int32_t>(template_id_));
  if (template_id_ == ascir::TemplateId::kIndirectLoadSK) {
    int64_t axis = 0L;
    GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("axis", axis),
                            "Failed to get IndirectLoad axis attr, node = %s", node->GetNamePtr());
    ascgen_utils::indirect_load::TemplateAxes template_axes;
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetTemplateAxes(node, template_axes));
    outer_axis_ = template_axes.outer_axis;
    has_post_reduce_ =
        ascgen_utils::indirect_load::GetPostReduceConsumer(std::dynamic_pointer_cast<af::AscNode>(node)) != nullptr;
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetTemplateLogicalView(node, logical_view_));
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::AnalyzeIndirectLoadAccess(node, logical_view_, access_info_));
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetImplementation(node, implementation_));
    const int64_t rank = static_cast<int64_t>(logical_view_.input.sizes.size());
    GE_ASSERT_TRUE(axis >= -rank && axis < rank, "IndirectLoad axis %ld is out of range [%ld, %ld).", axis, -rank,
                   rank);
    axis_ = axis < 0L ? axis + rank : axis;
  } else {
    ascgen_utils::indirect_load::IndirectLoadLoweringMetadata metadata;
    SimtGraphNodeMap node_map;
    GE_ASSERT_SUCCESS(LoadCurrentLoweringMetadata(node, template_id_, metadata, node_map));
    axis_ = metadata.axis;
    outer_axis_ = metadata.outer_axis;
    logical_view_ = metadata.logical_view;
    access_info_ = metadata.access_info;
    simd_metadata_ = metadata.simd;
    has_post_reduce_ = metadata.simt.has_post_reduce;
    if (template_id_ == ascir::TemplateId::kIndirectLoadSimt) {
      GE_ASSERT_SUCCESS(ResolveSimtMetadata(node, metadata.simt, node_map));
    }
  }
  // [负索引支持] SK 与 SIMT/SIMD 共用同一开关字段：属性缺失或读取失败按 false 处理
  // （GetNegativeIndexSupport 内部兜底），不中断编译。
  negative_index_support_ =
      ascgen_utils::indirect_load::GetNegativeIndexSupport(std::dynamic_pointer_cast<af::AscNode>(node));
  need_check_bound_ = ascgen_utils::indirect_load::GetNeedCheckBound(std::dynamic_pointer_cast<af::AscNode>(node));
  GELOGI(
      "[IndirectLoad] Parse codegen attrs for node[%s], axis[%ld], template_id[%d], negative_index_support[%d], "
      "need_check_bound[%d].",
      node->GetNamePtr(), axis_, static_cast<int32_t>(template_id_), negative_index_support_ ? 1 : 0,
      need_check_bound_ ? 1 : 0);
  return af::SUCCESS;
}

Status IndirectLoadRegApiCall::ResolveSimtMetadata(const ascir::NodeView &node,
                                                   const ascgen_utils::indirect_load::SimtLoweringMetadata &metadata,
                                                   const SimtGraphNodeMap &node_map) {
  simt_gm_tensors_.clear();
  index_nodes_.clear();
  output_nodes_.clear();
  output_chains_.clear();
  // [P3-a] 双发判定缓存随重解析重置：与 output_chains_ 等解析态同生命周期——当前每
  // 节点新建对象使缓存天然按任务隔离，此处兜底未来同一对象重解析（图改写）场景，
  // 防缓存带着上一节点的答案。
  dual_offset_body_ = -1;
  simt_index_loads_.clear();
  simt_output_loads_.clear();
  GE_ASSERT_TRUE(node->inputs.Size() == kIndirectLoadInputCount, "Invalid IndirectLoad SIMT input number:%zu.",
                 node->inputs.Size());
  GE_ASSERT_TRUE(node->outputs().size() == kIndirectLoadOutputCount, "Invalid IndirectLoad SIMT output number:%zu.",
                 node->outputs().size());
  GE_ASSERT_TRUE(logical_view_.input.sizes.size() < 64UL, "IndirectLoad SIMT rank must be smaller than 64.");
  has_post_reduce_ = metadata.has_post_reduce;
  // 行写回布局解析失败时的回退偏好：本 IL 是 post-Reduce 输入，或当前图存在下游
  // Reduce 消费者（组员共享 Reduce / 边界化+Reduce 的 producer 链）→ 对齐行。
  prefer_aligned_row_fallback_ =
      has_post_reduce_ || (node != nullptr && ascgen_utils::indirect_load::GetPostReduceConsumer(
                                                  std::dynamic_pointer_cast<af::AscNode>(node)) != nullptr);
  simt_policy_ = metadata.policy;
  simt_gm_tensors_ = metadata.gm_tensors;
  index_result_tensor_id_ = metadata.index_result_tensor_id;
  simt_value_tensor_id_ = metadata.value_tensor_id;
  output_result_tensor_id_ = metadata.output_result_tensor_id;
  index_dtype_ = metadata.index_dtype;

  GE_ASSERT_SUCCESS(ResolveSimtNodes(metadata.index_node_names, node_map, index_nodes_));
  GE_ASSERT_SUCCESS(ResolveSimtNodes(metadata.output_node_names, node_map, output_nodes_));
  for (const auto &load : metadata.index_loads) {
    GE_ASSERT_TRUE(node_map.count(load.node_name) != 0UL, "IndirectLoad SIMT index Load[%s] is missing.",
                   load.node_name.c_str());
    GE_ASSERT_TRUE(simt_index_loads_.emplace(load.node_name, load).second,
                   "IndirectLoad SIMT index Load[%s] metadata is duplicated.", load.node_name.c_str());
  }
  for (const auto &load : metadata.output_loads) {
    GE_ASSERT_TRUE(node_map.count(load.node_name) != 0UL, "IndirectLoad SIMT output Load[%s] is missing.",
                   load.node_name.c_str());
    GE_ASSERT_TRUE(simt_output_loads_.emplace(load.node_name, load).second,
                   "IndirectLoad SIMT output Load[%s] metadata is duplicated.", load.node_name.c_str());
  }
  for (const auto &chain_metadata : metadata.output_chains) {
    SimtOutputChain chain = MakeSimtOutputChain(chain_metadata);
    GE_ASSERT_SUCCESS(ResolveSimtNodes(chain_metadata.node_names, node_map, chain.nodes));
    output_chains_.emplace_back(std::move(chain));
  }
  GE_ASSERT_TRUE(!output_chains_.empty(), "IndirectLoad SIMT output chains are empty.");
  const size_t local_target_count = static_cast<size_t>(std::count_if(
      output_chains_.begin(), output_chains_.end(), [](const SimtOutputChain &chain) { return chain.local_target; }));
  GE_ASSERT_TRUE(local_target_count <= 1UL, "IndirectLoad SIMT supports at most one local output target.");
  // 与 schedule 侧 ValidateSimtOutputPlan 的放宽对齐：单 gather 的 post Reduce 与 local
  // target 成对出现；多 gather 组员 value 直接写 UB 局部目标（归并/输出链为普通向量代码），
  // 允许 local target 不伴随 post Reduce——双向等价断言会使组员（含 fused primary）在
  // ParseAttr 阶段（ApiCall::Init 逐节点调用，先于 Generate 的成员跳过）断言失败。
  GE_ASSERT_TRUE(!has_post_reduce_ || local_target_count == 1UL,
                 "IndirectLoad SIMT post Reduce requires a local output target.");
  if (has_post_reduce_) {
    GE_ASSERT_TRUE(outputs.size() == kIndirectLoadOutputCount, "Invalid IndirectLoad SIMT output number:%zu.",
                   outputs.size());
    outputs[0].id = output_result_tensor_id_;
  }
  return af::SUCCESS;
}

std::string IndirectLoadRegApiCall::SimtDefinitionSuffix() const {
  // Evaluators of the same node emitted into one source file must not share
  // type names or guards: a shared guard compiles the later definition out and
  // leaves its call site using the first definition (e.g. initializing a
  // __ubuf__ member with a __gm__ pointer). The suffix encodes the codegen
  // inputs that differ between schedule results of one node in practice:
  // 1. Output route, keyed on where the value lands: post-reduce (UB local
  //    target plus the reduce tail), UB local target without post-reduce
  //    (group member / boundary fusion, per-tile write-back), GM direct store.
  // 2. GM output chain count when it is not the route's default (one chain for
  //    the GM route, none otherwise): kGmOutputCount, the OutputTargets members
  //    and the Store branches all change with it.
  // 3. Address policy: Context fields and the body addressing differ per
  //    SimtAddressPolicy, and the policy is classified per schedule result
  //    from that result's logical view, so two results of one node may differ.
  // The remaining inputs (index prepass eligibility, runtime-size symbol set,
  // negative-index flag, per-chain dtype/stride/offset) derive from the node's
  // inputs and outputs and are assumed identical across its results; a name
  // derived from a hash of the emitted definition would close that gap.
  // Dual-offset (_u64/_u32) body emission appends its width suffix after this
  // suffix, so all variants stay distinct in one source file.
  using Policy = ascgen_utils::indirect_load::SimtAddressPolicy;
  const char *policy_tag = "_rec";
  switch (simt_policy_.policy) {
    case Policy::kStaticPowerOfTwo:
      policy_tag = "_spt";
      break;
    case Policy::kStaticInner:
      policy_tag = "_sti";
      break;
    case Policy::kStructuredMagic:
      policy_tag = "_mgc";
      break;
    case Policy::kEmbedding:
      policy_tag = "_emb";
      break;
    case Policy::kStrided:
      policy_tag = "_str";
      break;
    default:
      break;
  }
  const size_t gm_chain_count = static_cast<size_t>(std::count_if(
      output_chains_.begin(), output_chains_.end(), [](const SimtOutputChain &chain) { return !chain.local_target; }));
  const bool has_local_target = gm_chain_count < output_chains_.size();
  std::string route_tag = "_gm_output";
  size_t default_gm_chains = 1UL;
  if (has_post_reduce_) {
    route_tag = "_post_reduce";
    default_gm_chains = 0UL;
  } else if (has_local_target) {
    route_tag = "_ub_output";
    default_gm_chains = 0UL;
  }
  if (gm_chain_count != default_gm_chains) {
    route_tag += "_g" + std::to_string(gm_chain_count);
  }
  return route_tag + policy_tag;
}

bool IndirectLoadRegApiCall::SimtSupportsDualOffsetBody(bool prepass_active) const {
  // [embedding-bag 规约直出] 行搬运段只在单套 body 的分支里发射，而 post-Reduce 的搬运发射
  // 仅凭实现标记切换——两侧必须一致，行搬运形态固定不按运行期偏移域双发（偏移域可静态
  // 落入 32 位由形态判定保证）。
  if (IsEmbeddingBagReduceEmission()) {
    return false;
  }
  // 仅动态（uint64）形态双发：静态 shape 已由常量求值直接判 uint32，双发只会
  // 产生一套冗余的同类型 body 与恒真的运行时判定。
  if (GetSimtOffsetType(simt_policy_) != "uint64_t") {
    return false;
  }
  // [post-Reduce 放开] post-reduce 形态的 actual_size/output_offset 是 value tensor
  // 的全局元素偏移——真偏移上界 guard 的 output span 即 value tensor 偏移域，
  // u32 截断由 guard 保证安全（检视风险点 1/2 已论证）。prepass 场景首版保守排除
  // （tmp 索引表与两套 body 的宽度交互未单独评估，第二阶段处理）；判据复用
  // CanUseSimtIndexPrepass 的结果（调用点传入），此处不重复推导。
  if ((has_post_reduce_ && prepass_active) || template_id_ != ascir::TemplateId::kIndirectLoadSimt) {
    return false;
  }
  // 边界化形态：actual_size/output_offset 的量纲来自 value 向量化视图（逐 tile 局部
  // 目标），与双发 body 的整核/裸 gather 寻址语义未组合验证，保守排除（kEmbedding
  // rank2/axis0 会过下方既有门，但其在 has_local_target 下的消费分支不触发）。
  if (node != nullptr && ascgen_utils::indirect_load::IsSimtBoundaryFusion(node)) {
    return false;
  }
  if (simt_policy_.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding) {
    // [kEmbedding 双发] rank2/axis0 整行分裂形态（GenerateSimtInvocation 的 embedding
    // 行分裂分支同域）：u32 body 与静态字面量版本同构（IndirectLoadSimtEmbeddingPolicy
    // 按 OffsetT 全模板化），动态 shape 下运行期 guard 判定偏移域。动态 embedding 图
    // （如 inductor strides=[ks2,1] 前端视图）原先恒走 u64 寻址，地址运算与 LSU 逐元素
    // 开销约为 u32 的 ~2.6 倍（实跑 127µs vs 静态同图 43µs），双发使其在偏移域可容纳时
    // 恢复静态级吞吐。
    // [P1·真偏移上界] 早期版本以「各视图元素总数」为 guard 上界并前置 input.kind==kDense
    // （元素总数仅对 kDense 是偏移上界）；现已升级为物理跨度上界 Σ(size_i−1)×stride_i
    // （见 GenerateSimtInvocation 的 [真偏移上界] 注释），对 padded 行距视图同样严格成
    // 立，kDense 前置随之移除——padded 表按真实跨度现场判定，不再整体回落 u64。
    // [P2b·多输出链放开] 早期 guard 以元素总数为上界时，slice-strided store 目标的
    // 偏移不受元素总数约束，故对齐 kStrided 限制单输出链；guard 升级为物理跨度后，
    // GenerateSimtInvocation 已把每条非 local GM 链的目标视图跨度 + base offset 逐链
    // 计入上界（见其 output_chains_ 循环），多链偏移域与单链同法判定——限制随之放开。
    // [post-Reduce 放开] post-reduce 候选的行分裂分支不触发（has_local_target 配对
    // post Reduce，走 value tile 的 actual_size/output_offset 形态），u32 截断由
    // output span 覆盖——kEmbedding 分类与 post-reduce 的链收集正交，非双发 u64
    // 路径已被 SER 用例群实跑验证，u32 仅换寻址宽度。prepass 形态见函数头排除。
    const size_t rank = logical_view_.input.sizes.size();
    return rank == 2UL && axis_ == 0UL;
  }
  if (simt_policy_.policy != ascgen_utils::indirect_load::SimtAddressPolicy::kStrided) {
    return false;
  }
  const size_t rank = logical_view_.input.sizes.size();
  return rank == 3UL && axis_ == 1L && output_chains_.size() == 1UL;
}

// [双发判定唯一入口] 见头文件注释：缓存首答，定义侧与调用侧物理一致。首调用
// 传参（use_prepass / prepass_plan 指针）即基准；后续调用即使 CanUseSimtIndexPrepass
// 因图副本漂移返回不同值，仍以缓存为准（白定义 vs 编译失败的取舍）。
bool IndirectLoadRegApiCall::IsEmbeddingBagReduceEmission() const {
  const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
  if (asc_node == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(asc_node)) {
    return false;
  }
  if (::ascir::GetTemplateIdOrDefault(*asc_node) != ::ascir::TemplateId::kIndirectLoadSimt) {
    return false;
  }
  ascgen_utils::indirect_load::Implementation implementation = ascgen_utils::indirect_load::Implementation::kDefault;
  if (ascgen_utils::indirect_load::GetImplementation(asc_node, implementation) != af::SUCCESS) {
    return false;
  }
  return implementation == ascgen_utils::indirect_load::Implementation::kEmbeddingBagReduce;
}

Status IndirectLoadRegApiCall::ResolveBagReduceTargets(const TPipe &tpipe, std::string &ub_value) const {
  ub_value.clear();
  for (const auto &chain : output_chains_) {
    if (chain.local_target) {
      const Tensor *output_tensor = tpipe.GetTensor(chain.target_tensor_id);
      GE_ASSERT_NOTNULL(output_tensor, "IndirectLoad embedding-bag value tensor[%ld] is missing.",
                        chain.target_tensor_id);
      ub_value = output_tensor->name;
      break;
    }
  }
  GE_ASSERT_TRUE(!ub_value.empty(), "IndirectLoad embedding-bag emission requires a local value target.");
  return af::SUCCESS;
}

bool IndirectLoadRegApiCall::DecideDualOffsetBody(bool prepass_active) const {
  const bool current = SimtSupportsDualOffsetBody(prepass_active);
  if (dual_offset_body_ < 0) {
    dual_offset_body_ = current ? 1 : 0;
  } else if ((dual_offset_body_ != 0) != current) {
    // [P3-b 漂移可见] 缓存首答生效、两侧仍自洽，但底层判定已漂移（图副本改写/tmp 状态
    // 时机差异）——产物可能多发一套 body（白定义）。host 侧打 WARN 留信号，避免静默退化
    // 无从排查（本轮返工反复暴露的短板：能编译但行为退化时没有信号）。
    GELOGW(
        "[IndirectLoad] dual-issue judgement drift between definition and call site, node[%s] cached[%d] current[%d]",
        node_name.c_str(), static_cast<int32_t>(dual_offset_body_), static_cast<int32_t>(current));
  }
  return dual_offset_body_ != 0;
}

Status IndirectLoadRegApiCall::GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler,
                                                      std::stringstream &ss) const {
  (void)tiler;
  if (template_id_ != ascir::TemplateId::kIndirectLoadSimt) {
    return af::SUCCESS;
  }

  GE_ASSERT_TRUE(inputs.size() == kIndirectLoadInputCount, "Invalid IndirectLoad SIMT input number:%zu.",
                 inputs.size());
  const Tensor *input_tensor = tpipe.GetTensor(inputs[ascgen_utils::indirect_load::kInputTensorIndex]->id);
  GE_ASSERT_NOTNULL(input_tensor, "IndirectLoad SIMT input tensor is missing.");
  const size_t rank = logical_view_.input.sizes.size();
  const std::string offset_type = GetSimtOffsetType(simt_policy_);
  std::string input_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(input_tensor->dtype, input_dtype));
  const std::string valid_node_name = ascgen_utils::GenValidName(node_name);
  const std::string definition_suffix = SimtDefinitionSuffix();
  const std::string definition_name = valid_node_name + definition_suffix;
  const std::string context_name = kSimtContextNamePrefix + definition_name;
  const std::string body_name = kSimtBodyNamePrefix + definition_name;
  const std::string body_guard = kSimtBodyGuardPrefix + definition_name;
  std::string index_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(index_dtype_, index_dtype));
  GELOGI(
      "[IndirectLoad] Generate SIMT body for node[%s], rank[%zu], axis[%ld], index_nodes[%zu], output_nodes[%zu], "
      "gm_inputs[%zu].",
      node_name.c_str(), rank, axis_, index_nodes_.size(),
      has_post_reduce_ ? output_nodes_.size() : output_chains_.size(), simt_gm_tensors_.size());

  // A generated source file can contain several kernel variants for the same graph node
  // (for example, a SIMT variant and an NDDMA variant).  They share the evaluator type
  // name, so guard the definition while keeping every variant's invocation available.
  // [SIMT index 闭包预计算] Index() 形态与调用点 pre-pass 发射共用同一位点。
  ascgen_utils::indirect_load::SimtIndexPrepassPlan prepass_plan;
  const bool use_prepass = CanUseSimtIndexPrepass(tpipe, prepass_plan);
  // [SIMT 32 位双实例] 动态 shape 的偏移域在编译期无法证明 < 2^32（uint32 判定依
  // 赖常量求值必失败），全链路退化为 uint64：AIV 上 64 位乘加/比较成本显著高于
  // 32 位，与静态字面量版本（全 uint32）实测差数倍。此处对「偏移域运行时判定可
  // 32 位」的形态同时发射 uint64/uint32 两套 body，调用点按实际尺寸选择（保守域：
  // 各视图元素总数 <= INT32_MAX，覆盖元素偏移上界）。32 位 body 的坐标差分路径
  // 与静态版同构（零除法），仅不可差分维的回退除法在宽类型上求值后截断。
  const bool dual_offset_body = DecideDualOffsetBody(use_prepass);
  const std::vector<std::string> body_offset_types =
      dual_offset_body ? std::vector<std::string>{offset_type, "uint32_t"} : std::vector<std::string>{offset_type};
  // [SIMT 动态 shape 坐标分解] 先空跑求值器收集静态方法体引用的运行期符号尺寸
  // （t->ksN 不能内联进静态方法，须走 Context）；Context 结构体先于方法体发射，故收集
  // 先行。prepass 行宽首注册（idx_inner_expr 带出复用）；正式发射以收集结果预填注册
  // 表（同输入确定性，查找不新增条目）。Context 尺寸字段统一 64 位，32 位 body 引用
  // 时显式截断（注册键为 tiler 渲染串，与类型无关，两套 body 字段引用一致）。
  std::string idx_inner_expr;
  const std::vector<std::string> runtime_size_exprs = CollectSimtRuntimeSizeExprs(
      input_dtype, index_dtype, offset_type, tpipe, use_prepass, prepass_plan, idx_inner_expr);
  // Context 由所有偏移宽度的 Body 共享，且同名节点可能在多个 impl 中重复发射。
  // 独立保护 Context，不能只保护下方循环中的 Body 定义。
  const std::string context_guard = kSimtContextGuardPrefix + definition_name;
  ss << "#ifndef " << context_guard << std::endl;
  ss << "#define " << context_guard << std::endl;
  GE_ASSERT_SUCCESS(GenerateSimtContextDefinition(
      context_name, simt_gm_tensors_, UseRuntimeOutputInnerSize(has_post_reduce_, logical_view_), use_prepass,
      offset_type, runtime_size_exprs, negative_index_support_, need_check_bound_, ss));
  ss << "#endif" << std::endl;
  const size_t ub_output_count = static_cast<size_t>(std::count_if(
      output_chains_.begin(), output_chains_.end(), [](const SimtOutputChain &chain) { return chain.local_target; }));
  for (const std::string &body_offset_type : body_offset_types) {
    const bool is_dual_u32 = dual_offset_body && body_offset_type == "uint32_t";
    const std::string suffix = is_dual_u32 ? "_u32" : (dual_offset_body ? "_u64" : "");
    ss << "#ifndef " << body_guard << suffix << std::endl;
    ss << "#define " << body_guard << suffix << std::endl;
    SimtRuntimeSizeRegistry runtime_sizes(runtime_size_exprs);
    // [行对齐写回特化] 局部目标行宽为运行期符号时，「写回索引是否恒等于 local_index」
    // 只能在 kernel 作用域判定（行尾补齐量 pad）。模板布尔参数把该判定提到调用点
    // （每 tile 一次），body 内不再有逐元素分支——实测对齐形态下逐元素分支约 3.5us
    // （14.7M 元素）。非运行期行宽的 body 恒以 true 实例化，参数不参与代码生成。
    ss << "template <bool kAlignedLocalRow>" << std::endl;
    ss << "struct " << body_name << suffix << " {" << std::endl;
    ss << "  using Context = " << context_name << ";" << std::endl;
    ss << "  static constexpr uint32_t kGmOutputCount = " << output_chains_.size() - ub_output_count << "U;"
       << std::endl;
    ss << "  static constexpr uint32_t kUbOutputCount = " << ub_output_count << "U;" << std::endl;
    GE_ASSERT_SUCCESS(GenSimtIndexEvaluator(index_dtype, body_offset_type, index_result_tensor_id_, index_nodes_,
                                            simt_index_loads_, logical_view_, tpipe, has_post_reduce_, use_prepass,
                                            idx_inner_expr, runtime_sizes, ss));
    if (simt_policy_.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding &&
        CanGenerateAicoreIndexEvaluator(index_nodes_, simt_index_loads_)) {
      GE_ASSERT_SUCCESS(GenAicoreIndexEvaluator(index_dtype, body_offset_type, index_result_tensor_id_, index_nodes_,
                                                simt_index_loads_, logical_view_, tpipe, has_post_reduce_,
                                                runtime_sizes, ss));
    }
    GE_ASSERT_SUCCESS(GenerateSimtOutputsEvaluator(
        input_dtype, body_offset_type, axis_, simt_value_tensor_id_, output_chains_, output_nodes_, simt_output_loads_,
        logical_view_, tpipe, has_post_reduce_, prefer_aligned_row_fallback_, runtime_sizes, ss));
    ss << "};" << std::endl;
    ss << "#endif" << std::endl;
  }
  return af::SUCCESS;
}

std::vector<std::string> IndirectLoadRegApiCall::CollectSimtRuntimeSizeExprs(
    const std::string &input_dtype, const std::string &index_dtype, const std::string &offset_type, const TPipe &tpipe,
    bool use_prepass, const ascgen_utils::indirect_load::SimtIndexPrepassPlan &prepass_plan,
    std::string &idx_inner_expr) const {
  // 空跑三个求值器（与 GenerateFuncDefinition 正式发射同参同序）：静态方法体内的
  // tiler 渲染经注册表收集为 Context 字段。输出写入临时流丢弃。
  SimtRuntimeSizeRegistry runtime_sizes;
  idx_inner_expr = use_prepass ? runtime_sizes.InlineOrContext(prepass_plan.inner_size, tpipe, offset_type) : "";
  std::stringstream scratch;
  GE_ASSERT_SUCCESS(GenSimtIndexEvaluator(index_dtype, offset_type, index_result_tensor_id_, index_nodes_,
                                          simt_index_loads_, logical_view_, tpipe, has_post_reduce_, use_prepass,
                                          idx_inner_expr, runtime_sizes, scratch));
  if (simt_policy_.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding &&
      CanGenerateAicoreIndexEvaluator(index_nodes_, simt_index_loads_)) {
    GE_ASSERT_SUCCESS(GenAicoreIndexEvaluator(index_dtype, offset_type, index_result_tensor_id_, index_nodes_,
                                              simt_index_loads_, logical_view_, tpipe, has_post_reduce_, runtime_sizes,
                                              scratch));
  }
  GE_ASSERT_SUCCESS(GenerateSimtOutputsEvaluator(
      input_dtype, offset_type, axis_, simt_value_tensor_id_, output_chains_, output_nodes_, simt_output_loads_,
      logical_view_, tpipe, has_post_reduce_, prefer_aligned_row_fallback_, runtime_sizes, scratch));
  return runtime_sizes.TakeEntries();
}

Status IndirectLoadRegApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                        const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                        std::string &result) const {
  GE_ASSERT_TRUE(inputs.size() == kIndirectLoadInputCount, "Invalid IndirectLoad input number:%zu.", inputs.size());
  GE_ASSERT_TRUE(outputs.size() == kIndirectLoadOutputCount, "Invalid IndirectLoad output number:%zu.", outputs.size());
  GE_ASSERT_TRUE(
      template_id_ == ascir::TemplateId::kIndirectLoadSK || template_id_ == ascir::TemplateId::kIndirectLoadSimd,
      "IndirectLoad tensor-based Generate only supports SK and SIMD.");
  GE_ASSERT_SUCCESS(CheckIndirectLoadShape(logical_view_, outputs[0].get()));
  (void)RegisterBasicDumpParam(this->api_name_, inputs, outputs);
  if (template_id_ == ascir::TemplateId::kIndirectLoadSK) {
    GELOGI("[IndirectLoad] Generate SK API body for node[%s].", node_name.c_str());
    return GenerateSk(tpipe, current_axis, inputs, outputs, result);
  }
  GELOGI("[IndirectLoad] Generate SIMD API body for node[%s].", node_name.c_str());
  return GenerateSimd(tpipe, current_axis, inputs, outputs, result);
}

Status IndirectLoadRegApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                        std::string &result) const {
  if (template_id_ != ascir::TemplateId::kIndirectLoadSimt) {
    return ApiCall::Generate(tpipe, current_axis, result);
  }
  // seq-V1（L2/L3）：fused primary 统一发射全组，携带 fused 代发标记的非 primary 成员跳过；
  // L4（V2 多 evaluator）无该标记——各成员走标准单 gather invocation。
  if (node != nullptr && ascgen_utils::indirect_load::IsSimtFusedMemberEmitted(node)) {
    result = "// IndirectLoad SIMT group member (emitted by fused primary)\n";
    return af::SUCCESS;
  }
  const Tensor *input_tensor = SimtInputTensor(tpipe);
  // policy 区前导段不随调用体发射：由 GenerateHoistedPreamble 经 Loop 在循环嵌套之外每 kernel 发一次。
  std::string hoisted_policy;
  return GenerateSimt(tpipe, current_axis, *input_tensor, result, hoisted_policy, true);
}

const Tensor *IndirectLoadRegApiCall::SimtInputTensor(const TPipe &tpipe) const {
  GE_ASSERT_TRUE(inputs.size() == kIndirectLoadInputCount, "Invalid IndirectLoad SIMT input number:%zu.",
                 inputs.size());
  const Tensor *input_tensor = tpipe.GetTensor(inputs[ascgen_utils::indirect_load::kInputTensorIndex]->id);
  GE_ASSERT_NOTNULL(input_tensor, "IndirectLoad SIMT input tensor is missing.");
  return input_tensor;
}

Status IndirectLoadRegApiCall::GenerateHoistedPreamble(const TPipe &tpipe,
                                                       const std::vector<ascir::AxisId> &current_axis,
                                                       std::string &result) const {
  result.clear();
  if (template_id_ != ascir::TemplateId::kIndirectLoadSimt || node == nullptr ||
      !ascgen_utils::indirect_load::IsSimtFusedPrimary(node)) {
    return af::SUCCESS;
  }
  // 只有 fused primary 带前导段（policy 区）；单路 / 成员形态返回空。
  // 调用体（含 fused 调用）仍由 Generate 在调用点发射——两处同跑 GenerateSimt（纯函数，无共享
  // 状态），policy 区名字带 primary 节点标签，供调用体跨作用域引用。
  const Tensor *input_tensor = SimtInputTensor(tpipe);
  std::string call_body;
  return GenerateSimt(tpipe, current_axis, *input_tensor, call_body, result, false);
}

Status IndirectLoadRegApiCall::GenerateSk(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                          const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                          std::string &result) const {
  const Tensor &x = inputs[0].get();
  const Tensor &index = inputs[1].get();
  const Tensor &y = outputs[0].get();
  const auto tmp_iter = tmp_buf_id.find(-1L);
  GE_ASSERT_TRUE(tmp_iter != tmp_buf_id.end(), "IndirectLoad SK requires an API-level tmp buffer.");

  const size_t axis_pos = static_cast<size_t>(axis_);
  const LogicalTensorInfo x_info(logical_view_.input);
  LogicalTensorInfo index_info;
  GE_ASSERT_SUCCESS(BuildTensorWindowInfo(tpipe, logical_view_.index, index, axis_pos, index_info));
  std::string x_dtype_name;
  std::string index_dtype_name;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(x.dtype, x_dtype_name));
  GE_ASSERT_SUCCESS(Tensor::DtypeName(index.dtype, index_dtype_name));
  GE_ASSERT_TRUE(x.dtype == y.dtype, "IndirectLoad SK input/output dtype must match.");
  GELOGD("[IndirectLoad] Generate SK body for node[%s], rank[%zu], axis[%zu].", node_name.c_str(), x_info.sizes.size(),
         axis_pos);

  auto call = MakeIndirectLoadCall(logical_view_, template_id_, axis_, outer_axis_);
  const auto output_offset = tpipe.tiler.Offset(current_axis, y.axis, y.axis_strides, &call.output_offset);
  std::stringstream ss;
  ss << "// IndirectLoad SK" << std::endl;
  // [负索引语义] 开启时 facade 追加 NegativeSupport 实参并发射回绕，语义名必须区分
  // ON/OFF（ATT/TopN/cache/PGO 以名称为实现身份）；与 SIMD/SIMT 采集点及兜底路径的
  // /NegIndex 分量一致。
  std::string sk_feature = semantic::kSk;
  if (negative_index_support_) {
    sk_feature += "/";
    sk_feature += semantic::kNegIndex;
  }
  if (need_check_bound_) {
    sk_feature += "/";
    sk_feature += semantic::kBoundsCheck;
    ss << kBoundsCheckGuard;
  }
  GE_ASSERT_SUCCESS(SetSemanticFeature(sk_feature));
  ss << "{" << std::endl;
  ss << "  AscendC::IndirectLoadSk<" << x_dtype_name << ", " << index_dtype_name << ", " << x_info.sizes.size() << ", "
     << axis_ << IndexPolicyArgs(negative_index_support_, need_check_bound_) << ">(" << std::endl;
  ss << "      " << x << ", " << index << ", " << y << ", " << tpipe.tmp_buf.name << "_" << tmp_iter->second << ", "
     << y.actual_size << ", " << output_offset << ", " << tpipe.tiler.Size(x_info.sizes[axis_pos]) << ", "
     << JoinSizeExprs(index_info.sizes, tpipe) << ", " << JoinSizeExprs(x_info.strides, tpipe) << ", "
     << JoinSizeExprs(index_info.strides, tpipe) << ");" << std::endl;
  ss << "}" << std::endl;
  result = ss.str();
  (void)tpipe.tiler.TensorActualSize(y, &call.full_size);
  call.index.sizes = index_info.sizes;
  call.index.strides = index_info.strides;
  call.window_iter_axes = logical_view_.window_iter_axes;
  call.window_outer_count = logical_view_.window_outer_count;
  call.writes_ub = true;
  RecordIndirectLoadCall(node, std::move(call));
  return af::SUCCESS;
}

Status IndirectLoadRegApiCall::GenerateSimd(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                            const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                            std::string &result) const {
  const Tensor &input = inputs[ascgen_utils::indirect_load::kInputTensorIndex].get();
  const Tensor &index = inputs[ascgen_utils::indirect_load::kIndexTensorIndex].get();
  const Tensor &output = outputs[0].get();
  const size_t axis_pos = static_cast<size_t>(axis_);
  LogicalTensorInfo input_info;
  LogicalTensorInfo index_info;
  GE_ASSERT_SUCCESS(BuildTensorWindowInfo(tpipe, logical_view_.input, input, axis_pos, input_info));
  GE_ASSERT_SUCCESS(BuildTensorWindowInfo(tpipe, logical_view_.index, index, axis_pos, index_info));
  const auto tmp_iter = tmp_buf_id.find(-1L);
  if (simd_metadata_.fallback == ascgen_utils::indirect_load::SimdFallback::kStrided) {
    GE_ASSERT_TRUE(tmp_iter != tmp_buf_id.end(), "IndirectLoad SIMD requires an API-level tmp buffer.");
  }
  // [padded 视图兜底降级] codegen 期为最终视图（通用对齐已完成），不依赖 lowering
  // metadata 序列化时的视图时机：输出或索引 tensor 的向量化跨度（与 Tiler::TensorActualSize
  // 同源）无法静态证明等于逻辑元素积（Π尾轴前有效宽）即视图可能被 pad——dense facade
  // （RegGather RunReuse）线性稠密读写与 padded 视图布局冲突（index 按窗口线性读越过
  // 真实数据 → 越界读表 AIC 341；strided 解释稠密数据 → 数值错乱），强制降级 strided
  // facade（按视图 strides 逐行寻址，行内 pad 由 ReduceInit OptImpl 清中性值）。SIMD
  // 模板在内存规划期按相同最终视图判定 tmp 需求，可能降级时保留缓冲。
  {
    // codegen::Tensor 直接持有 axis/axis_size/axis_strides 与向量化视图字段，
    // axis_size 即视图轴宽（Tiler::TensorActualSize 同源）。判定与 lowering 期同向
    // 保守（物理跨度无法静态证明等于逻辑元素积即视为 padded），并覆盖索引视图。
    const bool y_padded = ascgen_utils::indirect_load::MayHaveVectorizedPadding(
        output.axis, output.axis_size, output.vectorized_axis, output.vectorized_strides);
    const bool idx_padded = ascgen_utils::indirect_load::MayHaveVectorizedPadding(
        index.axis, index.axis_size, index.vectorized_axis, index.vectorized_strides);
    GELOGI("[IndirectLoad] SIMD fallback check: node[%s] out_padded[%d] index_padded[%d] fallback[%d].",
           node_name.c_str(), static_cast<int>(y_padded), static_cast<int>(idx_padded),
           static_cast<int>(simd_metadata_.fallback));
    if ((y_padded || idx_padded) && simd_metadata_.fallback != ascgen_utils::indirect_load::SimdFallback::kStrided) {
      GELOGW("[IndirectLoad] SIMD dense fallback downgraded to strided: node[%s] out_padded[%d] index_padded[%d].",
             node_name.c_str(), static_cast<int>(y_padded), static_cast<int>(idx_padded));
      simd_metadata_.fallback = ascgen_utils::indirect_load::SimdFallback::kStrided;
      if (tmp_iter == tmp_buf_id.end()) {
        GE_ASSERT_TRUE(false, "IndirectLoad SIMD strided downgrade requires an API-level tmp buffer, node[%s].",
                       node_name.c_str());
      }
    }
  }

  std::string input_dtype;
  std::string index_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(input.dtype, input_dtype));
  GE_ASSERT_SUCCESS(Tensor::DtypeName(index.dtype, index_dtype));
  GE_ASSERT_TRUE(input.dtype == output.dtype,
                 "IndirectLoad SIMD input/output dtype must match after input preprocess.");
  GELOGD("[IndirectLoad] Generate SIMD body for node[%s], rank[%zu], axis[%zu].", node_name.c_str(),
         input_info.sizes.size(), axis_pos);

  std::stringstream ss;
  ss << "// IndirectLoad SIMD" << std::endl;
  std::string simd_feature = semantic::kSimdPrefix;
  switch (simd_metadata_.fallback) {
    case ascgen_utils::indirect_load::SimdFallback::kGatherApi:
      simd_feature += semantic::kGatherApi;
      break;
    case ascgen_utils::indirect_load::SimdFallback::kStrided:
      simd_feature += semantic::kStrided;
      break;
    case ascgen_utils::indirect_load::SimdFallback::kRegisterGather:
    default:
      simd_feature += simd_metadata_.try_embedding ? semantic::kAdaptive : semantic::kRegisterGather;
      break;
  }
  // [负索引语义] 开启时 CaseTag 追加 NegativeSupport 实参并发射回绕（strided 布局另补回绕
  // 尺寸），语义名必须区分 ON/OFF（ATT/TopN/cache/PGO 以名称为实现身份）。
  if (negative_index_support_) {
    simd_feature += "/";
    simd_feature += semantic::kNegIndex;
  }
  if (need_check_bound_) {
    simd_feature += "/";
    simd_feature += semantic::kBoundsCheck;
    ss << kBoundsCheckGuard;
  }
  GE_ASSERT_SUCCESS(SetSemanticFeature(simd_feature));
  ss << "{" << std::endl;
  auto call = MakeIndirectLoadCall(logical_view_, template_id_, axis_, outer_axis_);
  const auto output_offset = tpipe.tiler.Offset(current_axis, output.axis, output.axis_strides, &call.output_offset);
  EmitSimdParams(tpipe, output_offset, input, output, input_info, index_info, logical_view_.output, simd_metadata_,
                 axis_pos, negative_index_support_, need_check_bound_, ss);
  const std::string tmp_name = simd_metadata_.fallback == ascgen_utils::indirect_load::SimdFallback::kStrided
                                   ? tpipe.tmp_buf.name + "_" + std::to_string(tmp_iter->second)
                                   : "";
  EmitSimdInvocation(input, index, output, input_info, axis_, simd_metadata_.fallback, input_dtype, index_dtype,
                     tmp_name, ss);
  ss << "}" << std::endl;
  result = ss.str();
  (void)tpipe.tiler.TensorActualSize(output, &call.full_size);
  (void)tpipe.tiler.TensorActualSize(input, &call.input_full_size);
  call.simd = simd_metadata_;
  call.input.sizes = input_info.sizes;
  call.input.strides = input_info.strides;
  call.index.sizes = index_info.sizes;
  call.index.strides = index_info.strides;
  if (simd_metadata_.try_embedding || simd_metadata_.fallback == ascgen_utils::indirect_load::SimdFallback::kStrided) {
    call.output.strides = GetSimdOutputStrides(tpipe, output, logical_view_.output);
  }
  call.writes_ub = true;
  RecordIndirectLoadCall(node, std::move(call));
  return af::SUCCESS;
}

namespace {

// [embedding-bag 规约直出] 组内所属列区间与输出落位：首组从块起点所在列开始，末组到块终点所在列
// 结束。输出区按块内输出对序紧凑，第 bag_g 组的第 bag_c 列落在 (组序号 * payload + bag_c) - 块
// 起点，搬运下标需减去组内起始列。整组且落位地址 32B 对齐（块起点对齐 payload 时恒成立）时
// 规约结果直接写输出区。
void EmitBagGroupGeometry(const std::string &indent, std::stringstream &ss) {
  ss << indent << "const uint32_t bag_col_begin = bag_g == 0U ? bag_head_col : 0U;" << std::endl;
  ss << indent << "const uint32_t bag_col_end = bag_g + 1U == bag_groups" << std::endl;
  ss << indent << "    ? (bag_begin + bag_count - (bag_first_group + bag_g) * bag_group_size) / bag_tail : bag_payload;"
     << std::endl;
  ss << indent << "const uint32_t bag_out_base =" << std::endl;
  ss << indent << "    (bag_first_group + bag_g) * bag_payload + bag_col_begin - (bag_begin / bag_tail);" << std::endl;
  ss << indent
     << "const bool bag_direct = bag_col_begin == 0U && bag_col_end == bag_payload && "
        "bag_out_base % 8U == 0U;"
     << std::endl;
}

}  // namespace

// [embedding-bag 规约直出] 块内组几何（尺寸与偏移）：行宽、尾轴长度、组尺寸、块起点与块内
// 元素数（均为 [输出对, 尾轴] 展开的元素单位）。本轮块内元素数为 0 时打开一个跳过整个 IL 段的
// 分支（闭合括号由暂存搬运段发射）：组数由 (起点 + 元素数 - 1) 计算，元素数为 0 时在无符号域
// 下溢。
void IndirectLoadRegApiCall::EmitBagTileGeometryVars(const TPipe &tpipe, const std::string &output_offset_expr,
                                                     const std::string &actual_size_expr, std::stringstream &ss) const {
  const auto emit_size_expr = [&tpipe, &ss](const char *name, const af::Expression &expr) {
    ss << "  const uint32_t " << name << " = static_cast<uint32_t>(" << tpipe.tiler.Size(expr) << ");" << std::endl;
  };
  emit_size_expr("bag_payload", logical_view_.output.sizes[1]);
  emit_size_expr("bag_tail", logical_view_.output.sizes[2]);
  ss << "  const uint32_t bag_group_size = bag_payload * bag_tail;" << std::endl;
  ss << "  const uint32_t bag_begin = static_cast<uint32_t>(" << output_offset_expr << ");" << std::endl;
  ss << "  const uint32_t bag_count = static_cast<uint32_t>(" << actual_size_expr << ");" << std::endl;
  // 本轮无元素时直接跳过：组数由 (起点 + 元素数 - 1) 计算，元素数为 0 时在无符号域下溢。
  ss << "  if (bag_count != 0U) {" << std::endl;
}

// [embedding-bag 规约直出] 块内组划分：首组序号、末组序号、组数、首组起始列与窗口行数。列号按
// 输出对计，块起点与块内元素数须除以尾轴长度。
void IndirectLoadRegApiCall::EmitBagGroupGeometryVars(std::stringstream &ss) const {
  ss << "  const uint32_t bag_first_group = bag_begin / bag_group_size;" << std::endl;
  ss << "  const uint32_t bag_last_group = (bag_begin + bag_count - 1U) / bag_group_size;" << std::endl;
  ss << "  const uint32_t bag_groups = bag_last_group - bag_first_group + 1U;" << std::endl;
  // 块起点/块内元素数以 [输出对, 尾轴] 展开后的元素为单位（已含尾轴长度）；列号按输出对
  // 计，需除以尾轴长度。
  ss << "  const uint32_t bag_head_col = (bag_begin - bag_first_group * bag_group_size) / bag_tail;" << std::endl;
  ss << "  const uint32_t bag_rows = bag_groups * bag_tail;" << std::endl;
}

// [embedding-bag 规约直出] 行搬运调用：解析局部目标与行窗口 tmp，发射块内组几何与一次
// IndirectLoadSimtEmbeddingBagRows 调用（节点开启负索引支持时走带回绕的入口）。本轮块内
// 元素数为 0 时整段跳过：组数由 (起点 + 元素数 - 1) 计算，元素数为 0 时在无符号域下溢。
Status IndirectLoadRegApiCall::EmitBagRowCopy(const TPipe &tpipe, const std::string &input_dtype,
                                              const std::string &body_name, const std::string &output_offset_expr,
                                              const std::string &actual_size_expr, std::string &ub_value,
                                              std::stringstream &ss) const {
  GE_ASSERT_SUCCESS(ResolveBagReduceTargets(tpipe, ub_value));
  const auto bag_tmp_iter = tmp_buf_id.find(-1L);
  GE_ASSERT_TRUE(bag_tmp_iter != tmp_buf_id.end(),
                 "IndirectLoad embedding-bag row window requires an API-level tmp buffer.");
  EmitBagTileGeometryVars(tpipe, output_offset_expr, actual_size_expr, ss);
  EmitBagGroupGeometryVars(ss);
  ss << "  const LocalTensor<" << input_dtype << "> bag_window = " << tpipe.tmp_buf.name << "_" << bag_tmp_iter->second
     << ".ReinterpretCast<" << input_dtype << ">();" << std::endl;
  // 节点开启负索引支持时走带回绕的入口（与通用 SIMT 调用的 negative_index_support_ 取值一致）。
  ss << "  AscendC::IndirectLoadSimtEmbeddingBagRows" << (negative_index_support_ ? "Negative" : "") << "<"
     << input_dtype << ", " << body_name << "<true>>(" << std::endl;
  ss << "      input_ptr, (__ubuf__ " << input_dtype << " *)bag_window.GetPhyAddr(), context, bag_first_group, "
     << "bag_groups, bag_tail, bag_payload);" << std::endl;
  return af::SUCCESS;
}

// [embedding-bag 规约直出] 逐组向量 RA 规约：能直接落位的组把结果写进局部目标，其余组先规约到
// 行窗口尾部的暂存槽（行窗口按“组数 × (尾轴长度 + 1) × 行宽”申请，每组一个行宽的槽位）。
void IndirectLoadRegApiCall::EmitBagGroupReduce(const std::string &input_dtype, const std::string &ub_value,
                                                std::stringstream &ss) const {
  ss << "  uint32_t bag_reduce_shape[] = {bag_tail, bag_payload};" << std::endl;
  ss << "  const LocalTensor<" << input_dtype << "> bag_out = " << ub_value << ";" << std::endl;
  // 不完整组的规约暂存区放在行窗口尾部：行窗口按“组数 × (尾轴长度 + 1) × 行宽”申请，每组在
  // 全部行之后留一行宽的槽位。暂存容量由此与行窗口一并进入 UB 模型，不依赖局部目标缓冲的
  // 行对齐预留。
  ss << "  const uint32_t bag_scratch_base = bag_rows * bag_payload;" << std::endl;
  ss << "  for (uint32_t bag_g = 0U; bag_g < bag_groups; ++bag_g) {" << std::endl;
  EmitBagGroupGeometry("    ", ss);
  ss << "    if (bag_direct) {" << std::endl;
  ss << "      ReduceSumExtend<" << input_dtype << ", AscendC::Pattern::Reduce::RA, true>(bag_out[bag_out_base], "
     << "bag_window[bag_g * bag_group_size], bag_reduce_shape, true);" << std::endl;
  ss << "    } else {" << std::endl;
  ss << "      // RA 的 dst 需 32B 对齐：先规约到按组对齐的暂存区，再搬运到输出位置。" << std::endl;
  ss << "      ReduceSumExtend<" << input_dtype << ", AscendC::Pattern::Reduce::RA, true>("
     << "bag_window[bag_scratch_base + bag_g * bag_payload], bag_window[bag_g * bag_group_size], "
     << "bag_reduce_shape, true);" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
}

// [embedding-bag 规约直出] 暂存槽到输出位置的搬运：落位地址未 32B 对齐的组在此逐列标量搬运，
// 随后全流水同步，保证下游 Reduce 段的整段搬运可见。
void IndirectLoadRegApiCall::EmitBagStagingCopy(std::stringstream &ss) const {
  ss << "  for (uint32_t bag_g = 0U; bag_g < bag_groups; ++bag_g) {" << std::endl;
  EmitBagGroupGeometry("    ", ss);
  ss << "    if (!bag_direct) {" << std::endl;
  ss << "      for (uint32_t bag_c = bag_col_begin; bag_c < bag_col_end; ++bag_c) {" << std::endl;
  ss << "        bag_out.SetValue(bag_out_base + bag_c - bag_col_begin," << std::endl;
  ss << "                         bag_window.GetValue(bag_scratch_base + bag_g * bag_payload + bag_c));" << std::endl;
  ss << "      }" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  }" << std::endl;
}

// [embedding-bag 规约直出] IL 段：一次调用搬完本轮全部行（行 = gather 轴组 × 尾轴 lookup，行内
// payload 列，每 lane 一次 128 位读），随后逐组规约并落位。结果按块内输出对序紧凑落在局部
// 目标 [0, count)，Reduce 段按同一 implementation 特化为整段搬运。块边界对齐到 payload
// （调度侧 SetBagReduceTileAlign）时各组直接落位；未对齐或落位地址未对齐时先规约到暂存区
// 再标量搬运，正确性不依赖对齐生效。
Status IndirectLoadRegApiCall::EmitEmbeddingBagRowsInvocation(const TPipe &tpipe, const std::string &input_dtype,
                                                              const std::string &body_name,
                                                              const std::string &output_offset_expr,
                                                              const std::string &actual_size_expr,
                                                              std::stringstream &ss) const {
  std::string ub_value;
  GE_ASSERT_SUCCESS(EmitBagRowCopy(tpipe, input_dtype, body_name, output_offset_expr, actual_size_expr, ub_value, ss));
  ss << "  AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
  EmitBagGroupReduce(input_dtype, ub_value, ss);
  ss << "  AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
  EmitBagStagingCopy(ss);
  ss << "  AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
  return af::SUCCESS;
}

namespace simt_vector_tail {
enum class SimtVectorTailLoadKind {
  kDense,
  kGroupDense,
  kGroupStrided2D,
};

struct SimtVectorTailGroupDim {
  uint64_t size{0ULL};
  uint64_t divisor{1ULL};
  uint64_t stride{0ULL};
};

// 输出链上 Load 的向量形态分类。
struct SimtVectorTailLoad {
  SimtVectorTailLoadKind kind{SimtVectorTailLoadKind::kDense};
  std::string gm;
  uint32_t block_count{0U};
  uint32_t block_len{0U};
  uint32_t src_stride{0U};
  std::vector<SimtVectorTailGroupDim> group_dims;
};

struct SimtVectorTailOp {
  const char *op{nullptr};
  std::vector<std::string> inputs;
  bool is_result{false};
};

// 输出链的向量执行计划：稠密/分组搬运 Load、轴局部 Load（一行进 UB 后按行复制）、逐点二元运算。
struct SimtVectorTailPlan {
  std::vector<SimtVectorTailLoad> dense_loads;
  std::vector<SimtVectorTailLoad> local_loads;
  std::vector<SimtVectorTailOp> ops;
  uint32_t span{0U};
  uint32_t cache_bytes{0U};
  uint32_t repeat_factor{1U};
  size_t repeat_begin{0UL};
  bool uses_group_mode{false};
};

bool GetStaticUint64(const af::Expression &expr, uint64_t &value) {
  int64_t constant = 0L;
  if (!expr.GetConstValue(constant) || constant < 0L) {
    return false;
  }
  value = static_cast<uint64_t>(constant);
  return true;
}

bool IsSimtBroadcastDim(const ascgen_utils::indirect_load::LogicalTensorView &view, size_t dim) {
  return af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::Symbol(1)) == af::TriBool::kTrue ||
         af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue;
}

bool IsSimtContiguousRange(const ascgen_utils::indirect_load::LogicalTensorView &view,
                           const ascgen_utils::indirect_load::LogicalTensorView &output, size_t begin, size_t end) {
  af::Expression expected = af::sym::kSymbolOne;
  for (size_t dim = end; dim-- > begin;) {
    if (af::SymbolicUtils::StaticCheckEq(view.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue ||
        af::SymbolicUtils::StaticCheckEq(view.strides[dim], expected) != af::TriBool::kTrue) {
      return false;
    }
    expected = expected * view.sizes[dim];
  }
  return true;
}

// 视图在 gather 轴之前各维不随坐标变化、之后各维与输出同形且稠密：不同取值共后缀积个。
bool IsSimtSuffixLocalView(const ascgen_utils::indirect_load::LogicalTensorView &view,
                           const ascgen_utils::indirect_load::LogicalTensorView &output, int64_t axis) {
  if (view.sizes.size() != output.sizes.size() || axis < 0L || static_cast<size_t>(axis) >= view.sizes.size()) {
    return false;
  }
  if (!IsSimtContiguousRange(view, output, static_cast<size_t>(axis), view.sizes.size())) {
    return false;
  }
  for (size_t dim = 0UL; dim < static_cast<size_t>(axis); ++dim) {
    if (!IsSimtBroadcastDim(view, dim)) {
      return false;
    }
  }
  return true;
}

// 调度会把普通节点的视图按模板轴空间合并/拆分，dense 判定复用标量链路同一口径。
bool IsSimtDenseLoad(const ascgen_utils::indirect_load::SimtLoadMetadata &load,
                     const ascgen_utils::indirect_load::LogicalTensorView &output) {
  const bool by_address = !load.use_logical_offset &&
                          load.address_source == ascgen_utils::indirect_load::SimtLoadAddressSource::kOutputOffset;
  return by_address || ascgen_utils::indirect_load::IsDenseEquivalentView(load.physical_view, output);
}

bool AreRepeatDimsBroadcast(const ascgen_utils::indirect_load::LogicalTensorView &view, size_t repeat_begin,
                            size_t axis) {
  for (size_t dim = repeat_begin; dim < axis; ++dim) {
    if (!IsSimtBroadcastDim(view, dim)) {
      return false;
    }
  }
  return true;
}

// 剔除 [repeat_begin, axis) 公共广播维后，[0, repeat_begin) 与 [axis, rank) 物理连续。
bool IsSimtGroupDenseView(const ascgen_utils::indirect_load::LogicalTensorView &view,
                          const ascgen_utils::indirect_load::LogicalTensorView &output, size_t repeat_begin,
                          size_t axis, uint32_t span) {
  if (view.sizes.size() != output.sizes.size() || view.strides.size() != output.sizes.size() ||
      !IsSimtContiguousRange(view, output, axis, view.sizes.size()) ||
      !AreRepeatDimsBroadcast(view, repeat_begin, axis)) {
    return false;
  }
  af::Expression expected = af::Symbol(static_cast<int64_t>(span));
  for (size_t dim = repeat_begin; dim-- > 0UL;) {
    if (af::SymbolicUtils::StaticCheckEq(view.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue ||
        af::SymbolicUtils::StaticCheckEq(view.strides[dim], expected) != af::TriBool::kTrue) {
      return false;
    }
    expected = expected * view.sizes[dim];
  }
  return true;
}

bool BuildSimtGroupDims(const ascgen_utils::indirect_load::LogicalTensorView &view,
                        const ascgen_utils::indirect_load::LogicalTensorView &output, size_t repeat_begin,
                        uint32_t elem_bytes, std::vector<SimtVectorTailGroupDim> &group_dims) {
  constexpr uint64_t kAlignBytes = 32ULL;
  group_dims.clear();
  std::vector<uint64_t> sizes(repeat_begin, 0ULL);
  std::vector<uint64_t> strides(repeat_begin, 0ULL);
  for (size_t dim = 0UL; dim < repeat_begin; ++dim) {
    const bool has_size = GetStaticUint64(output.sizes[dim], sizes[dim]);
    if ((dim > 0UL && !has_size) || (has_size && sizes[dim] == 0ULL)) {
      return false;
    }
    if (IsSimtBroadcastDim(view, dim)) {
      strides[dim] = 0ULL;
      continue;
    }
    if (af::SymbolicUtils::StaticCheckEq(view.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue ||
        !GetStaticUint64(view.strides[dim], strides[dim]) || (strides[dim] * elem_bytes) % kAlignBytes != 0ULL) {
      return false;
    }
  }
  uint64_t divisor = 1ULL;
  for (size_t dim = repeat_begin; dim-- > 0UL;) {
    if (strides[dim] != 0ULL && (dim == 0UL || sizes[dim] > 1ULL)) {
      group_dims.push_back(SimtVectorTailGroupDim{dim == 0UL ? 0ULL : sizes[dim], divisor, strides[dim]});
    }
    if (dim > 0UL) {
      divisor *= sizes[dim];
    }
  }
  return !group_dims.empty();
}

bool CalcSimtStridedOuterBlock(const ascgen_utils::indirect_load::LogicalTensorView &view,
                               const ascgen_utils::indirect_load::LogicalTensorView &output, size_t axis,
                               size_t inner_begin, uint64_t &block_count, uint64_t &block_stride) {
  block_count = 1ULL;
  if (!GetStaticUint64(view.strides[inner_begin - 1UL], block_stride)) {
    return false;
  }
  uint64_t expected_outer = block_stride;
  for (size_t dim = inner_begin; dim-- > axis;) {
    uint64_t sz = 0ULL;
    uint64_t st = 0ULL;
    if (!GetStaticUint64(output.sizes[dim], sz) || sz == 0ULL ||
        af::SymbolicUtils::StaticCheckEq(view.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue ||
        !GetStaticUint64(view.strides[dim], st) || st != expected_outer) {
      return false;
    }
    expected_outer *= sz;
    block_count *= sz;
  }
  return true;
}

bool TryMatchSimtStrided2DAtSplit(const ascgen_utils::indirect_load::LogicalTensorView &view,
                                  const ascgen_utils::indirect_load::LogicalTensorView &output, size_t axis,
                                  size_t inner_begin, uint32_t elem_bytes, SimtVectorTailLoad &info) {
  constexpr uint64_t kAlignBytes = 32ULL;
  constexpr uint64_t kMaxBlockCount = 4095ULL;
  constexpr uint64_t kMaxBlockParam = 65535ULL;
  const size_t rank = output.sizes.size();
  if (!IsSimtContiguousRange(view, output, inner_begin, rank)) {
    return false;
  }
  uint64_t inner_elems = 1ULL;
  for (size_t dim = inner_begin; dim < rank; ++dim) {
    uint64_t sz = 0ULL;
    if (!GetStaticUint64(output.sizes[dim], sz) || sz == 0ULL) {
      return false;
    }
    inner_elems *= sz;
  }
  uint64_t block_count = 1ULL;
  uint64_t block_stride = 0ULL;
  if (!CalcSimtStridedOuterBlock(view, output, axis, inner_begin, block_count, block_stride) ||
      block_stride < inner_elems || block_count == 0ULL || block_count > kMaxBlockCount) {
    return false;
  }
  const uint64_t inner_bytes = inner_elems * elem_bytes;
  const uint64_t gap_bytes = (block_stride - inner_elems) * elem_bytes;
  if (inner_bytes % kAlignBytes != 0ULL || gap_bytes % kAlignBytes != 0ULL ||
      inner_bytes / kAlignBytes > kMaxBlockParam || gap_bytes / kAlignBytes > kMaxBlockParam) {
    return false;
  }
  info.kind = SimtVectorTailLoadKind::kGroupStrided2D;
  info.block_count = static_cast<uint32_t>(block_count);
  info.block_len = static_cast<uint32_t>(inner_bytes / kAlignBytes);
  info.src_stride = static_cast<uint32_t>(gap_bytes / kAlignBytes);
  return true;
}

// 匹配后缀可由单条 2D DataCopyParams 搬运的转置/步长视图（如 K: [256,4,1,10,64] strides=[2560,64,0,256,1]）。
bool TryMatchSimtGroupStrided2D(const ascgen_utils::indirect_load::LogicalTensorView &view,
                                const ascgen_utils::indirect_load::LogicalTensorView &output, size_t repeat_begin,
                                size_t axis, uint32_t elem_bytes, SimtVectorTailLoad &info) {
  const size_t rank = output.sizes.size();
  if (view.sizes.size() != rank || view.strides.size() != rank || axis + 1UL >= rank || elem_bytes == 0U ||
      !AreRepeatDimsBroadcast(view, repeat_begin, axis)) {
    return false;
  }
  for (size_t inner_begin = rank - 1UL; inner_begin > axis; --inner_begin) {
    if (!TryMatchSimtStrided2DAtSplit(view, output, axis, inner_begin, elem_bytes, info)) {
      continue;
    }
    return BuildSimtGroupDims(view, output, repeat_begin, elem_bytes, info.group_dims);
  }
  return false;
}

// 查找紧邻 gather 轴之前的公共外轴广播段 [repeat_begin, axis)，并计算 repeat_factor。
void ResolveSimtVectorTailRepeat(const std::vector<af::AscNodePtr> &chain_nodes, const SimtLoadMetadataMap &loads,
                                 const ascgen_utils::indirect_load::LogicalTensorView &output, int64_t axis,
                                 SimtVectorTailPlan &plan) {
  plan.repeat_factor = 1U;
  plan.repeat_begin = axis > 0L ? static_cast<size_t>(axis) : 0UL;
  if (axis <= 0L || static_cast<size_t>(axis) >= output.sizes.size()) {
    return;
  }
  std::vector<ascgen_utils::indirect_load::LogicalTensorView> varying_views;
  for (const auto &n : chain_nodes) {
    const auto it = loads.find(n->GetName());
    if (it == loads.end()) {
      continue;
    }
    const auto view = ReorderSimtViewToOutput(it->second.physical_view, output);
    if (!IsSimtSuffixLocalView(view, output, axis)) {
      varying_views.emplace_back(view);
    }
  }
  if (varying_views.empty()) {
    return;
  }
  uint64_t factor = 1ULL;
  for (size_t dim = static_cast<size_t>(axis); dim-- > 0UL;) {
    uint64_t out_size = 0ULL;
    if (!GetStaticUint64(output.sizes[dim], out_size) || out_size <= 1ULL) {
      break;
    }
    const bool all_brc = std::all_of(varying_views.begin(), varying_views.end(), [dim, &output](const auto &v) {
      return v.sizes.size() == output.sizes.size() && v.strides.size() == output.sizes.size() &&
             IsSimtBroadcastDim(v, dim);
    });
    if (!all_brc || factor * out_size > 256ULL) {
      break;
    }
    factor *= out_size;
    plan.repeat_begin = dim;
  }
  plan.repeat_factor = static_cast<uint32_t>(factor);
  plan.uses_group_mode = plan.repeat_factor > 1U;
}

std::string FormatSimtGroupOffsetExpr(const std::vector<SimtVectorTailGroupDim> &dims) {
  std::string expr;
  for (const auto &dim : dims) {
    if (!expr.empty()) {
      expr += " + ";
    }
    std::string coord = "vt_cg";
    if (dim.divisor > 1ULL) {
      coord = "(" + coord + " / " + std::to_string(dim.divisor) + "U)";
    }
    if (dim.size > 0ULL) {
      coord = "(" + coord + " % " + std::to_string(dim.size) + "U)";
    }
    expr += "static_cast<uint64_t>(" + coord + ") * " + std::to_string(dim.stride) + "ULL";
  }
  return expr.empty() ? "0ULL" : expr;
}

void EmitSimtVectorTailLoadCopy(std::stringstream &ss, const std::string &ind, const std::string &input_dtype,
                                const SimtVectorTailLoad &load, size_t index) {
  ss << ind << "  LocalTensor<" << input_dtype << "> vt_d" << index << " = vt_qd" << index << ".AllocTensor<"
     << input_dtype << ">();" << std::endl;
  if (load.kind == SimtVectorTailLoadKind::kDense) {
    ss << ind << "  DataCopy(vt_d" << index << ", " << load.gm << "[vt_base], vt_count);" << std::endl;
  } else if (load.kind == SimtVectorTailLoadKind::kGroupDense) {
    ss << ind << "  DataCopy(vt_d" << index << ", " << load.gm << "[static_cast<uint64_t>(vt_g0) * vt_span], vt_count);"
       << std::endl;
  } else {
    ss << ind << "  AscendC::DataCopyParams vt_p" << index << ";" << std::endl;
    ss << ind << "  vt_p" << index << ".blockCount = " << load.block_count << "U;" << std::endl;
    ss << ind << "  vt_p" << index << ".blockLen = " << load.block_len << "U;" << std::endl;
    ss << ind << "  vt_p" << index << ".srcStride = " << load.src_stride << "U;" << std::endl;
    ss << ind << "  vt_p" << index << ".dstStride = 0U;" << std::endl;
    ss << ind << "  for (uint32_t vt_grp = 0U; vt_grp < vt_rows; ++vt_grp) {" << std::endl;
    ss << ind << "    const uint32_t vt_cg = vt_g0 + vt_grp;" << std::endl;
    ss << ind << "    const uint64_t vt_off = " << FormatSimtGroupOffsetExpr(load.group_dims) << ";" << std::endl;
    ss << ind << "    DataCopy(vt_d" << index << "[vt_grp * vt_span], " << load.gm << "[vt_off], vt_p" << index << ");"
       << std::endl;
    ss << ind << "  }" << std::endl;
  }
  ss << ind << "  vt_qd" << index << ".EnQue(vt_d" << index << ");" << std::endl;
}

void EmitSimtVectorTailStoreCopy(std::stringstream &ss, const std::string &ind, const std::string &out_gm,
                                 const SimtVectorTailPlan &plan) {
  if (plan.repeat_factor == 1U) {
    ss << ind << "  DataCopy(" << out_gm << "[vt_base], vt_o, vt_count);" << std::endl;
    return;
  }
  ss << ind << "  for (uint32_t vt_grp = 0U; vt_grp < vt_rows; ++vt_grp) {" << std::endl;
  ss << ind << "    const uint64_t vt_dst_g = vt_base + static_cast<uint64_t>(vt_grp) * "
     << "(vt_span * " << plan.repeat_factor << "U);" << std::endl;
  ss << ind << "    for (uint32_t vt_r = 0U; vt_r < " << plan.repeat_factor << "U; ++vt_r) {" << std::endl;
  ss << ind << "      DataCopy(" << out_gm << "[vt_dst_g + static_cast<uint64_t>(vt_r) * vt_span], "
     << "vt_o[vt_grp * vt_span], vt_span);" << std::endl;
  ss << ind << "    }" << std::endl;
  ss << ind << "  }" << std::endl;
}

void EmitSimtVectorTailHoistRepeats(std::stringstream &ss, const std::string &ind, const SimtVectorTailPlan &plan) {
  ss << ind << "for (uint32_t vt_r = 0U; vt_r < vt_rows; ++vt_r) {" << std::endl;
  ss << ind << "  Copy(vt_g[vt_r * vt_span], vt_cache, vt_span);" << std::endl;
  for (size_t i = 0UL; i < plan.local_loads.size(); ++i) {
    ss << ind << "  Copy(vt_l" << i << "[vt_r * vt_span], vt_l" << i << "_row, vt_span);" << std::endl;
  }
  ss << ind << "}" << std::endl;
  ss << ind << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
}

bool TryClassifySimtGroupLoad(const ascgen_utils::indirect_load::LogicalTensorView &view,
                              const ascgen_utils::indirect_load::LogicalTensorView &output, int64_t axis,
                              uint32_t elem_bytes, SimtVectorTailLoad &info, SimtVectorTailPlan &plan) {
  if (axis < 0L || static_cast<size_t>(axis) >= output.sizes.size() || elem_bytes == 0U ||
      (static_cast<uint64_t>(plan.span) * elem_bytes) % 32ULL != 0ULL) {
    return false;
  }
  const size_t gather_axis = static_cast<size_t>(axis);
  if (IsSimtGroupDenseView(view, output, plan.repeat_begin, gather_axis, plan.span)) {
    info.kind = SimtVectorTailLoadKind::kGroupDense;
    plan.uses_group_mode = true;
    return true;
  }
  if (TryMatchSimtGroupStrided2D(view, output, plan.repeat_begin, gather_axis, elem_bytes, info)) {
    plan.uses_group_mode = true;
    return true;
  }
  return false;
}

uint32_t SelectSimtVectorTailRows(const SimtVectorTailPlan &plan) {
  constexpr uint32_t kVectorTailUbBudgetBytes = 160U * 1024U;
  constexpr uint32_t kVectorTailMaxRows = 8U;
  const uint32_t tile_count = static_cast<uint32_t>(plan.dense_loads.size()) * 2U + 2U + 1U +
                              static_cast<uint32_t>(plan.local_loads.size()) + static_cast<uint32_t>(plan.ops.size());
  uint32_t rows = kVectorTailMaxRows;
  while (rows > 1U && tile_count * rows * plan.cache_bytes > kVectorTailUbBudgetBytes) {
    rows /= 2U;
  }
  return rows;
}

void EmitSimtVectorTailLoopHeader(std::stringstream &ss, const std::string &ind, const std::string &actual_size_expr,
                                  const std::string &output_offset_expr, const SimtVectorTailPlan &plan,
                                  uint64_t group_out_span) {
  ss << ind << "const uint32_t vt_tiles = static_cast<uint32_t>(" << actual_size_expr << ") / vt_out_tile;"
     << std::endl;
  if (plan.uses_group_mode) {
    ss << ind << "const uint32_t vt_base_group = static_cast<uint32_t>(static_cast<uint64_t>(" << output_offset_expr
       << ") / " << group_out_span << "ULL);" << std::endl;
  }
  ss << ind << "for (uint32_t vt_i = 0U; vt_i < vt_tiles; ++vt_i) {" << std::endl;
  ss << ind << "  const uint64_t vt_base = static_cast<uint64_t>(" << output_offset_expr
     << ") + static_cast<uint64_t>(vt_i) * vt_out_tile;" << std::endl;
  if (plan.uses_group_mode) {
    ss << ind << "  const uint32_t vt_g0 = vt_base_group + vt_i * vt_rows;" << std::endl;
  }
}

const char *SimtVectorOpName(const af::AscNodePtr &node) {
  const std::string type = node->GetType();
  static const std::map<std::string, const char *> kOps = {{"Add", "Add"}, {"Mul", "Mul"}};
  const auto found = kOps.find(type);
  return found == kOps.end() ? nullptr : found->second;
}
}  // namespace simt_vector_tail
using namespace simt_vector_tail;

bool IndirectLoadRegApiCall::ClassifySimtVectorTailLoad(const af::AscNodePtr &node, const std::string &input_dtype,
                                                        const std::string &gm_name,
                                                        std::map<ascir::TensorId, std::string> &names,
                                                        SimtVectorTailPlan &plan) const {
  const auto tensor = node->outputs()[0];
  std::string dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(tensor->attr.dtype, dtype));
  if (dtype != input_dtype) {
    return false;
  }
  const auto load = simt_output_loads_.find(node->GetName());
  GE_ASSERT_TRUE(load != simt_output_loads_.end(), "SIMT load[%s] metadata is missing.", node->GetNamePtr());
  af::Expression load_offset = af::ops::Zero;
  if (node->attr.ir_attr != nullptr) {
    (void)node->attr.ir_attr->GetAttrValue("offset", load_offset);
  }
  if (af::SymbolicUtils::StaticCheckEq(load_offset, af::ops::Zero) != af::TriBool::kTrue) {
    return false;
  }
  SimtVectorTailLoad info;
  info.gm = gm_name;
  const auto view = ReorderSimtViewToOutput(load->second.physical_view, logical_view_.output);
  if (IsSimtSuffixLocalView(view, logical_view_.output, axis_)) {
    names[tensor->attr.mem.tensor_id] = "vt_l" + std::to_string(plan.local_loads.size());
    plan.local_loads.emplace_back(info);
    return true;
  }
  if (plan.repeat_factor == 1U && IsSimtDenseLoad(load->second, logical_view_.output)) {
    info.kind = SimtVectorTailLoadKind::kDense;
    names[tensor->attr.mem.tensor_id] = "vt_d" + std::to_string(plan.dense_loads.size());
    plan.dense_loads.emplace_back(info);
    return true;
  }
  const uint32_t elem_bytes = static_cast<uint32_t>(af::GetSizeByDataType(tensor->attr.dtype));
  if (!TryClassifySimtGroupLoad(view, logical_view_.output, axis_, elem_bytes, info, plan)) {
    return false;
  }
  names[tensor->attr.mem.tensor_id] = "vt_d" + std::to_string(plan.dense_loads.size());
  plan.dense_loads.emplace_back(info);
  return true;
}

// 逐点二元运算：两个操作数取自定义的名字表（取表值为 vt_g），结果为链尾时直接写输出 tile。
bool IndirectLoadRegApiCall::PlanSimtVectorTailOp(const af::AscNodePtr &node,
                                                  std::map<ascir::TensorId, std::string> &names,
                                                  SimtVectorTailPlan &plan) const {
  SimtVectorTailOp op;
  op.op = SimtVectorOpName(node);
  if (op.op == nullptr || node->inputs.Size() != 2UL || plan.ops.size() >= 8UL) {
    return false;
  }
  for (size_t i = 0UL; i < 2UL; ++i) {
    const auto id = node->inputs()[i]->attr.mem.tensor_id;
    if (id == simt_value_tensor_id_) {
      op.inputs.emplace_back("vt_g");
      continue;
    }
    const auto found = names.find(id);
    if (found == names.end()) {
      return false;
    }
    op.inputs.emplace_back(found->second);
  }
  op.is_result = node->outputs()[0]->attr.mem.tensor_id == output_chains_[0].result_tensor_id;
  names[node->outputs()[0]->attr.mem.tensor_id] = op.is_result ? "vt_o" : "vt_t" + std::to_string(plan.ops.size());
  plan.ops.emplace_back(op);
  return true;
}

bool IndirectLoadRegApiCall::PlanSimtVectorTail(const std::string &input_dtype, SimtVectorTailPlan &plan) const {
  const auto &chain = output_chains_[0];
  ResolveSimtVectorTailRepeat(chain.nodes, simt_output_loads_, logical_view_.output, axis_, plan);
  std::map<ascir::TensorId, std::string> names;
  for (const auto &node : chain.nodes) {
    if (af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    // Transpose / Broadcast 在 SIMT 里是纯视图变化（下标由各 Load 自己的视图决定），向量链同样透传。
    if (af::ops::IsOps<af::ascir_op::Transpose>(node) || af::ops::IsOps<af::ascir_op::Broadcast>(node)) {
      const auto found = names.find(node->inputs()[0]->attr.mem.tensor_id);
      if (found == names.end()) {
        return false;
      }
      names[node->outputs()[0]->attr.mem.tensor_id] = found->second;
      continue;
    }
    if (simt_output_loads_.count(node->GetName()) != 0UL) {
      // 与 Context 初始化同源：按 value tensor 找到底层 GM 张量，变量名为 global_<gm_tensor_id>。
      const auto tensor_id = node->outputs()[0]->attr.mem.tensor_id;
      const auto gm_meta = std::find_if(simt_gm_tensors_.begin(), simt_gm_tensors_.end(),
                                        [tensor_id](const ascgen_utils::indirect_load::SimtGmTensorMetadata &m) {
                                          return m.value_tensor_id == tensor_id && !m.is_scalar;
                                        });
      if (gm_meta == simt_gm_tensors_.end()) {
        return false;
      }
      if (!ClassifySimtVectorTailLoad(node, input_dtype,
                                      std::string(kGlobalTensorNamePrefix) + std::to_string(gm_meta->gm_tensor_id),
                                      names, plan)) {
        return false;
      }
      continue;
    }
    if (!PlanSimtVectorTailOp(node, names, plan)) {
      return false;
    }
  }
  return std::any_of(plan.ops.begin(), plan.ops.end(), [](const SimtVectorTailOp &op) { return op.is_result; }) &&
         !plan.dense_loads.empty();
}

// 缓冲声明：稠密输入与输出用双缓冲队列，取表值/轴局部行及其展开、中间结果用单缓冲。
void IndirectLoadRegApiCall::EmitSimtVectorTailLocalLoad(std::stringstream &ss, const std::string &ind,
                                                         const std::string &input_dtype, const SimtVectorTailPlan &plan,
                                                         size_t index) const {
  ss << ind << "TBuf<TPosition::VECCALC> vt_l" << index << "_row_buf;" << std::endl;
  ss << ind << "GetTPipePtr()->InitBuffer(vt_l" << index << "_row_buf, vt_span * sizeof(" << input_dtype << "));"
     << std::endl;
  ss << ind << "TBuf<TPosition::VECCALC> vt_l" << index << "_buf;" << std::endl;
  ss << ind << "GetTPipePtr()->InitBuffer(vt_l" << index << "_buf, vt_count * sizeof(" << input_dtype << "));"
     << std::endl;
  ss << ind << "LocalTensor<" << input_dtype << "> vt_l" << index << "_row = vt_l" << index << "_row_buf.Get<"
     << input_dtype << ">();" << std::endl;
  ss << ind << "LocalTensor<" << input_dtype << "> vt_l" << index << " = vt_l" << index << "_buf.Get<" << input_dtype
     << ">();" << std::endl;
  ss << ind << "DataCopy(vt_l" << index << "_row, " << plan.local_loads[index].gm << "[0], vt_span);" << std::endl;
  ss << ind << "const int32_t vt_ev" << index
     << " = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));" << std::endl;
  ss << ind << "SetFlag<HardEvent::MTE2_V>(vt_ev" << index << ");" << std::endl;
  ss << ind << "WaitFlag<HardEvent::MTE2_V>(vt_ev" << index << ");" << std::endl;
}

void IndirectLoadRegApiCall::EmitSimtVectorTailBuffers(std::stringstream &ss, const std::string &indent,
                                                       const std::string &input_dtype,
                                                       const SimtVectorTailPlan &plan) const {
  // kernel 入口按总数据量对大输入关闭了 L2 缓存；整块搬运下这会让读取落到内存，进入向量分支后恢复。
  for (const auto &load : plan.dense_loads) {
    ss << indent << "  " << load.gm << ".SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);" << std::endl;
  }
  const std::string ind = indent + "  ";
  for (size_t i = 0UL; i < plan.dense_loads.size(); ++i) {
    ss << ind << "TQue<QuePosition::VECIN, 2> vt_qd" << i << ";" << std::endl;
    ss << ind << "GetTPipePtr()->InitBuffer(vt_qd" << i << ", 2U, vt_count * sizeof(" << input_dtype << "));"
       << std::endl;
  }
  ss << ind << "TQue<QuePosition::VECOUT, 2> vt_qo;" << std::endl;
  ss << ind << "GetTPipePtr()->InitBuffer(vt_qo, 2U, vt_count * sizeof(" << input_dtype << "));" << std::endl;
  ss << ind << "TBuf<TPosition::VECCALC> vt_g_buf;" << std::endl;
  ss << ind << "GetTPipePtr()->InitBuffer(vt_g_buf, vt_count * sizeof(" << input_dtype << "));" << std::endl;
  ss << ind << "LocalTensor<" << input_dtype << "> vt_g = vt_g_buf.Get<" << input_dtype << ">();" << std::endl;
  for (size_t i = 0UL; i < plan.local_loads.size(); ++i) {
    EmitSimtVectorTailLocalLoad(ss, ind, input_dtype, plan, i);
  }
  EmitSimtVectorTailHoistRepeats(ss, ind, plan);
  size_t tmp_index = 0UL;
  for (const auto &op : plan.ops) {
    if (op.is_result) {
      continue;
    }
    ss << ind << "TBuf<TPosition::VECCALC> vt_t" << tmp_index << "_buf;" << std::endl;
    ss << ind << "GetTPipePtr()->InitBuffer(vt_t" << tmp_index << "_buf, vt_count * sizeof(" << input_dtype << "));"
       << std::endl;
    ss << ind << "LocalTensor<" << input_dtype << "> vt_t" << tmp_index << " = vt_t" << tmp_index << "_buf.Get<"
       << input_dtype << ">();" << std::endl;
    ++tmp_index;
  }
}

// 单个 tile：搬运输入，向量计算，结果写回 GM（含公共外轴广播时按 repeat_factor 重复写出）。
void IndirectLoadRegApiCall::EmitSimtVectorTailTile(std::stringstream &ss, const std::string &ind,
                                                    const std::string &input_dtype,
                                                    const SimtVectorTailPlan &plan) const {
  for (size_t i = 0UL; i < plan.dense_loads.size(); ++i) {
    EmitSimtVectorTailLoadCopy(ss, ind, input_dtype, plan.dense_loads[i], i);
  }
  for (size_t i = 0UL; i < plan.dense_loads.size(); ++i) {
    ss << ind << "  vt_d" << i << " = vt_qd" << i << ".DeQue<" << input_dtype << ">();" << std::endl;
  }
  size_t tmp_index = 0UL;
  for (const auto &op : plan.ops) {
    if (op.is_result) {
      ss << ind << "  LocalTensor<" << input_dtype << "> vt_o = vt_qo.AllocTensor<" << input_dtype << ">();"
         << std::endl;
    }
    ss << ind << "  " << op.op << "(" << (op.is_result ? "vt_o" : "vt_t" + std::to_string(tmp_index)) << ", "
       << op.inputs[0] << ", " << op.inputs[1] << ", vt_count);" << std::endl;
    if (!op.is_result) {
      ++tmp_index;
    }
  }
  ss << ind << "  vt_qo.EnQue(vt_o);" << std::endl;
  for (size_t i = 0UL; i < plan.dense_loads.size(); ++i) {
    ss << ind << "  vt_qd" << i << ".FreeTensor(vt_d" << i << ");" << std::endl;
  }
  ss << ind << "  vt_o = vt_qo.DeQue<" << input_dtype << ">();" << std::endl;
  const std::string out_gm = std::string(kGlobalTensorNamePrefix) + std::to_string(output_chains_[0].target_tensor_id);
  EmitSimtVectorTailStoreCopy(ss, ind, out_gm, plan);
  ss << ind << "  vt_qo.FreeTensor(vt_o);" << std::endl;
}

// 适用前提：输出链只有一路且直接写全局内存，写入位置等于输出下标；kernel 内没有其他片上缓冲——
// 向量尾链按固定的缓冲预算申请，不扣除已占用的部分。
bool IndirectLoadRegApiCall::IsSimtVectorTailApplicable(const TPipe &tpipe) const {
  if (output_chains_.size() != 1UL || output_chains_[0].local_target || node == nullptr) {
    return false;
  }
  const auto &chain = output_chains_[0];
  // 与逐元素写回同一口径：目标视图的尺寸与输出逻辑视图不同（调度合并后的视图）或步长相同时，
  // 写入位置等于输出下标；其余情况逐元素形态要按目标步长逐维计算，整块写回无法表达。
  const bool view_matches_logical = SimtStoreViewMatchesLogicalShape(chain, logical_view_.output);
  const bool linear_store = !view_matches_logical || chain.target_strides == logical_view_.output.strides;
  if (!linear_store || af::SymbolicUtils::StaticCheckEq(chain.target_offset, af::ops::Zero) != af::TriBool::kTrue) {
    return false;
  }
  if (!tpipe.bufs.empty()) {
    return false;
  }
  // 直接读取全局内存的 SIMT 输入会登记队列但不分配缓冲。
  for (const auto &que : tpipe.ques) {
    if (!que.second.skip_init_for_simt_direct_gm) {
      return false;
    }
  }
  return true;
}

// 输出链能全部翻译成向量指令时发射「缓存声明 + 运行期对齐判定 + tile 循环 + 逐元素回退」并返回 true。
bool IndirectLoadRegApiCall::GenerateSimtVectorTail(
    const TPipe &tpipe, std::stringstream &ss, const std::string &input_dtype, const std::string &body_ref,
    const std::string &case_ref, const std::string &params_ref, const std::string &actual_size_expr,
    const std::string &output_offset_expr, const std::string &targets_fields, const std::string &indent) const {
  if (!IsSimtVectorTailApplicable(tpipe)) {
    return false;
  }
  SimtVectorTailPlan plan;
  plan.cache_bytes = ascgen_utils::indirect_load::CalcSimtGatherCacheBytes(node);
  plan.span = static_cast<uint32_t>(simt_policy_.output_axis_span);
  std::string value_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(output_chains_[0].dtype, value_dtype));
  if (plan.cache_bytes == 0U || plan.span == 0U || value_dtype != input_dtype ||
      !PlanSimtVectorTail(input_dtype, plan)) {
    return false;
  }
  const uint32_t rows = SelectSimtVectorTailRows(plan);
  const uint64_t group_out_span = static_cast<uint64_t>(plan.span) * plan.repeat_factor;
  const uint64_t out_tile = group_out_span * rows;
  const std::string ind = indent + "  ";
  const auto neg = [this]() { return negative_index_support_ ? ", true" : ""; };
  ss << indent << "TBuf<TPosition::VECCALC> vt_cache_buf;" << std::endl;
  ss << indent << "GetTPipePtr()->InitBuffer(vt_cache_buf, " << plan.cache_bytes << "U);" << std::endl;
  ss << indent << "auto vt_cache = vt_cache_buf.Get<" << input_dtype << ">();" << std::endl;
  ss << indent << "if (static_cast<uint32_t>(" << actual_size_expr << ") % " << out_tile
     << "U == 0U && static_cast<uint64_t>(" << output_offset_expr << ") % " << group_out_span << "U == 0U) {"
     << std::endl;
  ss << ind << "AscendC::IndirectLoadSimtFillGatherCache<" << input_dtype << ", " << body_ref << ", " << case_ref
     << neg() << ">(input_ptr, vt_cache, context, " << params_ref << ");" << std::endl;
  ss << ind << "constexpr uint32_t vt_span = " << plan.span << "U, vt_rows = " << rows
     << "U, vt_count = vt_span * vt_rows, vt_out_tile = " << out_tile << "U;" << std::endl;
  EmitSimtVectorTailBuffers(ss, indent, input_dtype, plan);
  EmitSimtVectorTailLoopHeader(ss, ind, actual_size_expr, output_offset_expr, plan, group_out_span);
  EmitSimtVectorTailTile(ss, ind, input_dtype, plan);
  ss << ind << "}" << std::endl;
  ss << indent << "} else {" << std::endl;
  ss << ind << "AscendC::IndirectLoadSimt<" << input_dtype << ", " << body_ref << ", " << case_ref << neg()
     << ">(input_ptr, " << body_ref << "::OutputTargets{" << targets_fields << "}, context, static_cast<uint32_t>("
     << actual_size_expr << "), " << output_offset_expr << ", " << params_ref << ");" << std::endl;
  ss << indent << "}" << std::endl;
  return true;
}

Status IndirectLoadRegApiCall::GenerateSimtInvocation(
    const TPipe &tpipe, const std::string &input_dtype, const std::string &outer_tb_var,
    const ascgen_utils::indirect_load::SimtIndexPrepassPlan *prepass_plan, IndirectLoadCall &call,
    std::stringstream &ss) const {
  const size_t rank = logical_view_.input.sizes.size();
  const std::string offset_type = GetSimtOffsetType(simt_policy_);
  const std::string definition_name = ascgen_utils::GenValidName(node_name) + SimtDefinitionSuffix();
  const std::string body_name = kSimtBodyNamePrefix + definition_name;
  std::string actual_size_expr;
  std::string output_offset_expr;
  // 局部目标（UB）：post Reduce 合成链（单 gather）或多 gather 组员的 value 直写链——
  // 两者均按 value tensor 元素计数与 tile 偏移寻址（组员 value 即 IL 输出，同构复用）。
  const auto local_chain_iter = std::find_if(output_chains_.begin(), output_chains_.end(),
                                             [](const SimtOutputChain &chain) { return chain.local_target; });
  const bool has_local_target = local_chain_iter != output_chains_.end();
  call.writes_ub = has_local_target;
  call.uses_dual_offset = DecideDualOffsetBody(prepass_plan != nullptr);
  if (prepass_plan != nullptr) {
    call.has_index_prepass = true;
    call.index_prepass_inner_size = prepass_plan->inner_size;
  }
  if (has_local_target) {
    GE_ASSERT_TRUE(has_post_reduce_ || local_chain_iter->target_tensor_id == simt_value_tensor_id_,
                   "IndirectLoad SIMT local output must be the post Reduce chain, the group member value tensor, or "
                   "the boundary-fused value tensor.");
    const Tensor *local_target = tpipe.GetTensor(local_chain_iter->target_tensor_id);
    GE_ASSERT_NOTNULL(local_target, "IndirectLoad SIMT local target is missing.");
    const Tensor *value_tensor = tpipe.GetTensor(simt_value_tensor_id_);
    GE_ASSERT_NOTNULL(value_tensor, "IndirectLoad SIMT value tensor is missing.");
    // 后置 Reduce 的目标是 IndirectLoad value tensor，而 API 调用的输出会重定向到最终
    // GM result tensor。自行管理 UB 生命周期的模板已暴露该 local tensor；其他模板则需在
    // 提升后的调用前显式分配（pre-pass 开启时分配已提升到 Context 初始化之前，表基
    // 址需先于 Context 就位）。
    const bool skips_ub_lifecycle =
        node != nullptr && ascgen_utils::indirect_load::GetTemplateBehavior(node).skips_ub_lifecycle;
    // 边界化与组员空链同构（local target == value tensor == outputs[0]，无重定向分离）：
    // 行为复位使 skips_ub_lifecycle=false，GenerateBody 的通用 AllocOutputs 已声明 value
    // tensor，此处再发 TensorAlloc 即重定义——显式跳过（组员形态靠 TBuf 复用租户的
    // no_need_realloc 抑制，边界化 value tensor 非租户，必须走本跳过）。
    const bool is_boundary_fusion = node != nullptr && ascgen_utils::indirect_load::IsSimtBoundaryFusion(node);
    // 融合发射的 UB 归并（无共享 Reduce）与边界化同构：调用按逐 tile 的 actual_size/offset 发射，
    // 成员 value 写本 tile 的 UB 局部目标，由同一循环体内的向量代码消费。
    const bool is_fused_ub_merge_no_reduce = node != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(node) &&
                                             !ascgen_utils::indirect_load::GetSimtFusedMergeInfo(node).register_merge &&
                                             ascgen_utils::indirect_load::GetPostReduceConsumer(node) == nullptr;
    if (prepass_plan == nullptr && !skips_ub_lifecycle && !is_boundary_fusion && !local_target->no_need_realloc) {
      std::string local_target_alloc;
      GE_ASSERT_SUCCESS(tpipe.TensorAlloc(*local_target, local_target_alloc));
      ss << local_target_alloc;
    }
    af::Expression local_element_count;
    // [组员调用形态与表达式同分支绑定] 判据与 codegen_kernel_loop 的提升判据同源
    // （GetPostReduceConsumer，仅当前图）：无共享 Reduce 的组员（组路径 boundary=rank、
    // 整空间合并轴）被提升为一次调用覆盖整核——对齐裸 gather 形态（block_dim_offset
    // 单位=元素、actual_size=块元素数）；有共享 Reduce 的组员（boundary=first_reduce、
    // outer=G/inner=R）不被提升、逐 tile 调用——(block_dim_offset + Tb) 单位=行，×tile
    // 元素数为元素偏移。不叠加 metadata 的 has_post_reduce_（调度期快照，组员恒 false，
    // 两份图副本存在漂移可能——以当前图的 GetPostReduceConsumer 为唯一权威判据，与
    // codegen_kernel_loop:908-922 的提升条件、fused 分支的判定保持一致）。
    // 边界化（boundary=rank-1、outer=G/inner=R 的逐 tile 局部目标布局）与有共享 Reduce
    // 的组员同构：actual_size=value 向量化元素数、offset=(block_dim_offset + Tb)×tile
    // 元素数；整核形态（loop_size/block_dim_offset）仅属无 local target 的裸 gather/提升
    // 形态。
    const bool has_post_reduce_consumer =
        node != nullptr && ascgen_utils::indirect_load::GetPostReduceConsumer(node) != nullptr;
    // [判据漂移检测] 当前图的 GetPostReduceConsumer 是唯一权威判据，调度期 metadata 的
    // has_post_reduce_ 理论上应与之同值（调度器与 codegen 看同一张结构图——分区
    // (PartitionSkGraph 含 SK 段 SIMT 化) 与 workspace 化均发生在调度前，调度后仅
    // ChangeStartingOutputToWorkspace 改图且不影响 IL→Reduce 可达性）。若不一致说明
    // 上述前提被破坏（图副本结构漂移），打 WARNING 供排查，不改变行为。多 gather 组员
    // 例外：成员计划收窄使 metadata.has_post_reduce_ 恒为 false（共享归并/输出链不进
    // 组员 SIMT 计划，见 BuildSimtLoweringMetadata），与当前图判据必然不等——组员不参与
    // 比较（形态判定本就以当前图判据为唯一权威），否则该 WARN 对全部共享 Reduce 组
    // 必然误报，淹没真实漂移信号。
    if (!ascgen_utils::indirect_load::IsSimtGroupMember(node) && has_post_reduce_ != has_post_reduce_consumer) {
      GELOGW(
          "[IndirectLoad] Post-reduce judgement drift between schedule and codegen, node[%s]: "
          "metadata[%d] vs current graph[%d].",
          node_name.c_str(), has_post_reduce_ ? 1 : 0, has_post_reduce_consumer ? 1 : 0);
    }
    if (!has_post_reduce_consumer && !is_boundary_fusion && !is_fused_ub_merge_no_reduce) {
      call.size_kind = IndirectLoadCall::SizeKind::kBlockInnerExtent;
      actual_size_expr = outer_tb_var + "_loop_size";
      output_offset_expr = "static_cast<" + offset_type + ">(block_dim_offset)";
    } else {
      GE_ASSERT_SUCCESS(CalcVectorizedElementCount(*value_tensor, local_element_count));
      call.full_size = local_element_count;
      actual_size_expr = tpipe.tiler.ActualSize(local_element_count);
      const std::string local_tile_size_expr = tpipe.tiler.Size(local_element_count);
      output_offset_expr = "(static_cast<" + offset_type + ">(block_dim_offset) + static_cast<" + offset_type + ">(" +
                           outer_tb_var + ")) * " + PromoteSizeExpr(local_tile_size_expr, offset_type);
    }
    if (prepass_plan != nullptr) {
      // [SIMT index 闭包预计算] 行/槽寻址参数与 Store 行布局一致；scratch 槽宽与
      // CalcTmpBufSize 的申请同源（Align(inner*4,32B)/4 == Align(inner,8)）。
      const std::string inner_expr = PromoteSizeExpr(tpipe.tiler.Size(prepass_plan->inner_size), "uint32_t");
      const std::string slot_stride_expr =
          PromoteSizeExpr(tpipe.tiler.Size(af::sym::Align(prepass_plan->inner_size, 8U)), "uint32_t");
      const uint32_t dtype_size = static_cast<uint32_t>(af::GetSizeByDataType(value_tensor->dtype));
      const std::string row_stride_expr =
          PromoteSizeExpr(tpipe.tiler.Size(af::sym::Align(prepass_plan->inner_size, 32U / dtype_size)), "uint32_t");
      const auto tmp_iter = tmp_buf_id.find(-1L);
      GE_ASSERT_TRUE(tmp_iter != tmp_buf_id.end(), "IndirectLoad SIMT prepass requires an API-level tmp buffer.");
      GE_ASSERT_SUCCESS(EmitSimtIndexPrepass(*prepass_plan, tpipe, offset_type, local_target->name, tmp_iter->second,
                                             inner_expr, slot_stride_expr, row_stride_expr, actual_size_expr,
                                             output_offset_expr, ss));
    }
  } else {
    call.size_kind = IndirectLoadCall::SizeKind::kBlockInnerExtent;
    actual_size_expr = outer_tb_var + "_loop_size";
    output_offset_expr = "static_cast<" + offset_type + ">(block_dim_offset)";
  }
  // The fixed tile encodes elements per scheduling group. Public block
  // offsets remain in outer-axis units; convert only at the SIMT call boundary.
  ascgen_utils::indirect_load::TemplateAxes template_axes;
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetTemplateAxes(node, template_axes));
  int64_t group_size = 1L;
  const auto tile = tpipe.tiler.axis_map.find(template_axes.tile_inner_axis);
  if (tile != tpipe.tiler.axis_map.end()) {
    int64_t fixed_size = 1L;
    if (tile->second.size.GetConstValue(fixed_size) && fixed_size > 1L) {
      group_size = fixed_size;
    }
  }
  const bool standalone_direct_gm = !has_local_target && !has_post_reduce_;
  const bool grouped_direct_gm = standalone_direct_gm && group_size > 1L;
  const bool runtime_grouped = standalone_direct_gm && template_axes.tile_group_elements > 0L;
  const bool row_aligned_embedding =
      simt_policy_.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding && rank == 2UL && axis_ == 0L;
  af::Expression output_total = af::sym::kSymbolOne;
  for (const auto &size : logical_view_.output.sizes) {
    output_total = output_total * size;
  }
  const auto total_expr_of = [&]() { return PromoteSizeExpr(tpipe.tiler.Size(output_total), offset_type); };
  if (grouped_direct_gm) {
    const std::string total_expr = total_expr_of();
    ss << "  const " << offset_type << " simt_element_offset = static_cast<" << offset_type << ">(block_dim_offset) * "
       << group_size << "ULL;\n";
    ss << "  const " << offset_type << " simt_block_elements = static_cast<" << offset_type << ">(" << outer_tb_var
       << "_loop_size) * " << group_size << "ULL;\n";
    ss << "  const " << offset_type << " simt_actual_elements = simt_element_offset < " << total_expr << " ? ("
       << total_expr << " - simt_element_offset < simt_block_elements ? " << total_expr
       << " - simt_element_offset : simt_block_elements) : 0U;\n";
    call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
    call.tile_group_elements = grouped_direct_gm ? group_size : template_axes.tile_group_elements;
    actual_size_expr = "simt_actual_elements";
    output_offset_expr = "simt_element_offset";
  } else if (runtime_grouped) {
    // Runtime-sized region: tiling counts fixed element groups per block, while the tile axes above
    // still count single elements. The block start uses the tiling's constant groups per block
    // (block_dim_offset), as in the static grouped branch above; the per-block tile count only
    // sizes the block, and the tail block is clipped against the runtime total.
    const std::string total_expr = total_expr_of();
    ss << "  const " << offset_type << " simt_tile = static_cast<" << offset_type << ">(" << outer_tb_var
       << "_loop_size) * " << template_axes.tile_group_elements << "ULL;\n";
    ss << "  const " << offset_type << " simt_element_offset = static_cast<" << offset_type << ">(block_dim_offset) * "
       << template_axes.tile_group_elements << "ULL;\n";
    ss << "  const " << offset_type << " simt_actual_elements = simt_element_offset < " << total_expr << " ? ("
       << total_expr << " - simt_element_offset < simt_tile ? " << total_expr
       << " - simt_element_offset : simt_tile) : 0U;\n";
    call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
    call.tile_group_elements = grouped_direct_gm ? group_size : template_axes.tile_group_elements;
    actual_size_expr = "simt_actual_elements";
    output_offset_expr = "simt_element_offset";
  }
  if (!grouped_direct_gm && !runtime_grouped && standalone_direct_gm && row_aligned_embedding) {
    call.size_kind = IndirectLoadCall::SizeKind::kEmbeddingRows;
    call.full_size = logical_view_.output.sizes[0] * logical_view_.output.sizes[1];
    const std::string row_count_expr = PromoteSizeExpr(tpipe.tiler.Size(logical_view_.output.sizes[0]), offset_type);
    const std::string inner_size_expr = PromoteSizeExpr(tpipe.tiler.Size(logical_view_.output.sizes[1]), offset_type);
    ss << "  const " << offset_type << " embedding_rows_per_block = (" << row_count_expr << " + static_cast<"
       << offset_type << ">(t->block_dim) - 1U) / static_cast<" << offset_type << ">(t->block_dim);" << std::endl;
    ss << "  const " << offset_type << " embedding_row_offset = static_cast<" << offset_type
       << ">(block_dim) * embedding_rows_per_block;" << std::endl;
    ss << "  const " << offset_type << " embedding_actual_rows = embedding_row_offset < " << row_count_expr << " ? ("
       << row_count_expr << " - embedding_row_offset < embedding_rows_per_block ? " << row_count_expr
       << " - embedding_row_offset : embedding_rows_per_block) : 0U;" << std::endl;
    actual_size_expr = "embedding_actual_rows * (" + inner_size_expr + ")";
    output_offset_expr = "embedding_row_offset * (" + inner_size_expr + ")";
  }
  // [后置 Reduce 行对齐写回特化] 局部目标行宽运行期化时，body 以模板布尔区分「写回索引
  // 恒等（行宽已 32B 对齐）」与「magic 乘移重排」两套实现；调用点按 Context 预算的
  // pad 选择实例，逐元素零判定。
  const bool split_local_row_store = has_local_target && has_post_reduce_ && !logical_view_.output.sizes.empty() &&
                                     UseRuntimeOutputInnerSize(has_post_reduce_, logical_view_);
  std::string targets_fields;
  GE_ASSERT_SUCCESS(BuildSimtOutputTargetFields(tpipe, output_chains_, targets_fields));
  // 目标表达式与 body 名解耦预计算（GE_ASSERT_SUCCESS 宏含 return，不能放进 lambda）；
  // 调用发射本身无断言，可复用 lambda。
  const auto emit_simt_call = [&](const std::string &body_ref, const std::string &case_ref,
                                  const std::string &params_ref, const std::string &offset_arg,
                                  const std::string &indent) {
    ss << indent << "AscendC::IndirectLoadSimt" << "<" << input_dtype << ", " << body_ref << ", " << case_ref
       << (negative_index_support_ ? ", true" : "") << ">(\n";
    ss << indent << "    input_ptr, " << body_ref << "::OutputTargets{" << targets_fields << "}, context, "
       << "static_cast<uint32_t>(" << actual_size_expr << "), " << offset_arg << ", " << params_ref << ");"
       << std::endl;
  };
  const auto emit_simt_call_by_row_align = [&](const std::string &body_base, const std::string &case_ref,
                                               const std::string &params_ref, const std::string &offset_arg,
                                               const std::string &indent) {
    if (!split_local_row_store) {
      emit_simt_call(body_base + "<true>", case_ref, params_ref, offset_arg, indent);
      return;
    }
    ss << indent << "if (context.output_inner_pad == 0U) {" << std::endl;
    emit_simt_call(body_base + "<true>", case_ref, params_ref, offset_arg, indent + "  ");
    ss << indent << "} else {" << std::endl;
    emit_simt_call(body_base + "<false>", case_ref, params_ref, offset_arg, indent + "  ");
    ss << indent << "}" << std::endl;
  };
  if (!DecideDualOffsetBody(prepass_plan != nullptr)) {
    EmitSimtPolicyParams(tpipe, simt_policy_, rank, axis_, ss);
    if (IsEmbeddingBagReduceEmission()) {
      call.size_kind = IndirectLoadCall::SizeKind::kUnknown;
      GE_ASSERT_SUCCESS(
          EmitEmbeddingBagRowsInvocation(tpipe, input_dtype, body_name, output_offset_expr, actual_size_expr, ss));
      return af::SUCCESS;
    }
    // 输出链可全部用向量指令表达时，取表一次进 UB，按 tile 向量计算。
    if (!split_local_row_store && grouped_direct_gm && node != nullptr &&
        ascgen_utils::indirect_load::CalcSimtGatherCacheBytes(node) > 0U &&
        GenerateSimtVectorTail(tpipe, ss, input_dtype, body_name + "<true>", "IndirectLoadSimtCase",
                               "indirect_load_simt_params", actual_size_expr, output_offset_expr, targets_fields,
                               "  ")) {
      call.size_kind = IndirectLoadCall::SizeKind::kUnknown;
      return af::SUCCESS;
    }
    emit_simt_call_by_row_align(body_name, "IndirectLoadSimtCase", "indirect_load_simt_params", output_offset_expr,
                                "  ");
    return af::SUCCESS;
  }
  // [SIMT 32 位双实例] 运行时判定偏移域是否可 32 位；可行走 uint32 body（与静态字面
  // 量版本同构的 32 位全链路），否则回退 uint64 body。两套 body 共享同一 Context（字段
  // 64 位，32 位引用截断）。
  // [真偏移上界] 上界取视图物理跨度 Σ(size_i−1)×stride_i 而非元素总数 Πsize_i：元素
  // 总数仅在 stride[axis]==后缀稠密积（kDense）时等于偏移上界，padded 行距（如
  // [ks3,160]/[256,1]）的 max_offset ≈ 1.6×总数，元素数过检不再蕴含偏移过检，u32 截断
  // 会产出错误地址。物理跨度对 padded 视图同样严格成立（坐标 ∈ [0,size) 时偏移 ≤ 跨
  // 度），因此双发不再要求 input kDense——padded 表按真实跨度现场判定。GM store 链的
  // 目标视图（slice-strided 形态）与 base offset 同法计入。guard 表达式 emit 进设备侧
  // kernel 体，每次 launch 求值一次（非每元素），乘加开销可忽略。设备侧 kernel 无日志
  // 机制（OP_NAME 仅存在于 host tiling 上下文），guard 判负不发射诊断——量化观测由
  // host 侧 CalcScore 日志（unified/fallback 形态）覆盖。
  {
    // [跨度上界依赖] Σ(size_i−1)×stride_i 仅在 stride 非负时是视图偏移上界；负 stride
    // 在布局分类 ClassifyTensorDim 已被判 kIllegal、无法到达此处（kEmbedding 分类前置
    // 的布局校验拒绝），本 lambda 依赖该不变量，不再重复检查。
    const auto physical_span_bound = [](const std::vector<af::Expression> &sizes,
                                        const std::vector<af::Expression> &strides) {
      af::Expression bound = af::ops::Zero;
      for (size_t dim = 0UL; dim < sizes.size(); ++dim) {
        bound = bound + (sizes[dim] - af::sym::kSymbolOne) * strides[dim];
      }
      return bound;
    };
    // [guard 拼接] 收集条件 + join（与 fused 调用点同法）：不再用「尾追加 + substr 截断」
    // 的手工分隔——substr 偏移与字面量长度耦合，曾出过 P0（-5 多删一位砍掉末项闭合
    // 括号）。join 保证每对条件间恰好一个分隔符。
    std::vector<std::string> guard_conds;
    const auto views = std::vector<std::pair<const std::vector<af::Expression> *, const std::vector<af::Expression> *>>{
        {&logical_view_.input.sizes, &logical_view_.input.strides},
        {&logical_view_.index.sizes, &logical_view_.index.strides},
        {&logical_view_.output.sizes, &logical_view_.output.strides}};
    for (const auto &view : views) {
      guard_conds.emplace_back(
          "(static_cast<uint64_t>(" +
          PromoteSizeExpr(tpipe.tiler.Size(physical_span_bound(*view.first, *view.second)), "uint64_t") +
          ") <= 0x7FFFFFFFULL)");
    }
    for (const auto &chain : output_chains_) {
      if (chain.local_target) {
        continue;
      }
      const af::Expression chain_bound =
          physical_span_bound(chain.target_sizes, chain.target_strides) + chain.target_offset;
      guard_conds.emplace_back("(static_cast<uint64_t>(" + PromoteSizeExpr(tpipe.tiler.Size(chain_bound), "uint64_t") +
                               ") <= 0x7FFFFFFFULL)");
    }
    std::string guard_text;
    for (size_t cond_index = 0UL; cond_index < guard_conds.size(); ++cond_index) {
      if (cond_index != 0UL) {
        guard_text += " && ";
      }
      guard_text += guard_conds[cond_index];
    }
    ss << "  const bool indirect_load_simt_use_u32 = " << guard_text << ";" << std::endl;
    EmitSimtPolicyParams(tpipe, simt_policy_, rank, axis_, ss, "uint64_t", "_u64");
    EmitSimtPolicyParams(tpipe, simt_policy_, rank, axis_, ss, "uint32_t", "_u32");
    const std::string u32_offset_arg = "static_cast<uint32_t>(" + output_offset_expr + ")";
    ss << "  if (indirect_load_simt_use_u32) {" << std::endl;
    if (!split_local_row_store && grouped_direct_gm && node != nullptr &&
        ascgen_utils::indirect_load::CalcSimtGatherCacheBytes(node) > 0U &&
        GenerateSimtVectorTail(tpipe, ss, input_dtype, body_name + "_u32", "IndirectLoadSimtCase_u32",
                               "indirect_load_simt_params_u32", actual_size_expr, u32_offset_arg, targets_fields,
                               "    ")) {
    } else {
      emit_simt_call_by_row_align(body_name + "_u32", "IndirectLoadSimtCase_u32", "indirect_load_simt_params_u32",
                                  u32_offset_arg, "      ");
    }
    ss << "  } else {" << std::endl;
    if (!split_local_row_store && grouped_direct_gm && node != nullptr &&
        ascgen_utils::indirect_load::CalcSimtGatherCacheBytes(node) > 0U &&
        GenerateSimtVectorTail(tpipe, ss, input_dtype, body_name + "_u64", "IndirectLoadSimtCase_u64",
                               "indirect_load_simt_params_u64", actual_size_expr, u32_offset_arg, targets_fields,
                               "    ")) {
    } else {
      emit_simt_call_by_row_align(body_name + "_u64", "IndirectLoadSimtCase_u64", "indirect_load_simt_params_u64",
                                  u32_offset_arg, "      ");
    }
    ss << "  }" << std::endl;
  }
  return af::SUCCESS;
}

bool IndirectLoadRegApiCall::CanUseSimtIndexPrepass(const TPipe &tpipe,
                                                    ascgen_utils::indirect_load::SimtIndexPrepassPlan &plan) const {
  plan = ascgen_utils::indirect_load::SimtIndexPrepassPlan{};
  // [embedding-bag 规约直出] 行窗口与索引预处理槽共用同一个 API 级 tmp，而 tmp 只按行窗口
  // 申请，二者互斥：行搬运形态固定不走索引预处理（索引链在行搬运 kernel 内逐行求值）。
  if (IsEmbeddingBagReduceEmission()) {
    return false;
  }
  if (template_id_ != ascir::TemplateId::kIndirectLoadSimt || !has_post_reduce_ || node == nullptr ||
      logical_view_.output.sizes.empty()) {
    return false;
  }
  if (ascgen_utils::indirect_load::BuildSimtIndexPrepassPlan(*node, plan) != af::SUCCESS || !plan.eligible) {
    return false;
  }
  // scratch 必须已由调度期 CalcTmpBufSize 申请（同一判定；两处图副本结构漂移时以此
  // 为准回退逐元素路径）。
  if (tmp_buf_id.find(-1L) == tmp_buf_id.end()) {
    return false;
  }
  // [漂移防护] 调度期与 codegen 期各构建一次 plan，两份图副本之间图可能被改写
  // （真机日志实证 chain[40]→[36]）：scratch 预留尺寸以调度期 stash 的需求为准，
  // 重建需求超出预留时越界写会穿透同 b0 的其他 tmp 用户，必须回退逐元素路径。
  if (!ascgen_utils::indirect_load::SimtIndexPrepassPlanFitsTmpDemand(
          plan, ascgen_utils::indirect_load::GetSimtIndexPrepassTmpDemand(*node))) {
    return false;
  }
  // tile 整行对齐：向量化元素数须被尾轴整除（tile 基址 = 整数×元素数），否则
  // ramp/行常量叶的行内一致性不成立。
  const Tensor *value_tensor = tpipe.GetTensor(simt_value_tensor_id_);
  if (value_tensor == nullptr) {
    return false;
  }
  af::Expression element_count;
  GE_ASSERT_SUCCESS(CalcVectorizedElementCount(*value_tensor, element_count));
  const af::Expression row_aligned = af::sym::Mul(af::sym::Div(element_count, plan.inner_size), plan.inner_size);
  return af::SymbolicUtils::StaticCheckEq(row_aligned, element_count) == af::TriBool::kTrue;
}

Status IndirectLoadRegApiCall::GenerateSimtLocalTargetAlloc(const TPipe &tpipe, std::stringstream &ss) const {
  if (!has_post_reduce_) {
    return af::SUCCESS;
  }
  const auto local_chain = std::find_if(output_chains_.begin(), output_chains_.end(),
                                        [](const SimtOutputChain &chain) { return chain.local_target; });
  GE_ASSERT_TRUE(local_chain != output_chains_.end(), "IndirectLoad SIMT post Reduce local output is missing.");
  const Tensor *local_target = tpipe.GetTensor(local_chain->target_tensor_id);
  GE_ASSERT_NOTNULL(local_target, "IndirectLoad SIMT post Reduce local target is missing.");
  const bool skips_ub_lifecycle =
      node != nullptr && ascgen_utils::indirect_load::GetTemplateBehavior(node).skips_ub_lifecycle;
  if (skips_ub_lifecycle || local_target->no_need_realloc) {
    return af::SUCCESS;
  }
  std::string local_target_alloc;
  GE_ASSERT_SUCCESS(tpipe.TensorAlloc(*local_target, local_target_alloc));
  ss << local_target_alloc;
  return af::SUCCESS;
}

// [fused 成员 value 输入张量解析] 成员 value 输入链为 Data→Load(kSimtInputBoundary)→IL
// （或含 Transpose 的 kSimtInlineTransform 变换）：direct-GM 边界节点 skips_api_emit、
// 不注册 tpipe 也不生成 api call——L4 单成员路径经 api-call 接线自然穿透到 GM 源（Data
// 输出张量，经 input_nodes 注册），fused 路径直接读图视图上的 tensor_id 会查到未注册
// 的边界节点张量。此处对齐接线约定：先按视图 id 查找，未命中则沿 skips_api_emit
// 生产者链回溯到首个已注册张量（CompleteInputDataTensorAttrs 已把 Load 视图拷贝到
// Data，语义等价）。
// 仅穿透【单输入】节点——与生成器 CollectInputPaths"沿单输入链回溯"的物理视图语义
// 一致：单输入父链唯一、无分支歧义（Load/Broadcast/Transpose 均单输入）。多输入
// skips_api_emit 节点（Select/Mul 等）出现在 value 链上时，值不再是单一 GM 表，
// fused 的单 GM 值表指针模型本不支持——此处必须返回 nullptr 保持显式失败，禁止沿
// input 0 猜测分支把无关 Data 当值表（静默错码）。
const Tensor *ResolveFusedMemberInputTensor(const TPipe &tpipe, const af::AscNodePtr &member) {
  const auto member_inputs = member->inputs();
  const ascir::TensorId view_tensor_id =
      member_inputs[ascgen_utils::indirect_load::kInputTensorIndex]->attr.mem.tensor_id;
  // 探测性回退用 HasTensor 静默查询——逐级穿透的预期 miss 不打 ERROR（健康路径
  // 日志保持干净）；最终 GM 源仍用 GetTensor，真正缺失时 ERROR + 上游断言报错。
  if (tpipe.HasTensor(view_tensor_id)) {
    return tpipe.GetTensor(view_tensor_id);
  }
  af::AscNodePtr producer =
      ascgen_utils::indirect_load::GetInputProducer(member, ascgen_utils::indirect_load::kInputTensorIndex);
  while (producer != nullptr && !af::ops::IsOps<af::ascir_op::Data>(producer) &&
         ascgen_utils::indirect_load::GetTemplateBehavior(producer).skips_api_emit &&
         producer->inputs().size() == 1UL && !producer->outputs().empty()) {
    if (tpipe.HasTensor(producer->outputs()[0]->attr.mem.tensor_id)) {
      return tpipe.GetTensor(producer->outputs()[0]->attr.mem.tensor_id);
    }
    producer = ascgen_utils::indirect_load::GetInputProducer(producer, 0UL);
  }
  if (producer != nullptr && af::ops::IsOps<af::ascir_op::Data>(producer) && !producer->outputs().empty()) {
    return tpipe.GetTensor(producer->outputs()[0]->attr.mem.tensor_id);
  }
  return nullptr;
}

namespace {

// [分层共享] 层分组结果与懒声明状态：层1（坐标共享组）/ 层2（index 共享组）的组首与归属；嵌套发射
// （BuildFusedEvalOrder 的序）首次进入所属子树时各声明一次。
struct FusedLayerGroups {
  std::vector<size_t> l1_leaders;
  std::vector<size_t> l2_leaders;
  std::vector<size_t> l1_of;
  std::vector<size_t> l2_of;
  std::vector<bool> l1_emitted;
  std::vector<bool> l2_emitted;
};

// [分层共享·嵌套发射] 成员块发射序（全组号序列）。按 坐标共享组 → index 共享组 → 全组 的嵌套序
// 排列（六种策略全覆盖）：层1（坐标分解——最贵的除法链，只依赖 output 视图）与层2（index_offset——只
// 依赖 index 视图）变量只在所属子树内存活，同时存活的解码临时量只有当前分支的 coords +
// index_offset，不随 L1/L2 组数累加（全部前置声明时随之线性增长）。计算量不变（每 L1/L2 组
// 各算一次）；单 L1 单 L2 组的嵌套序即全组号升序。
std::vector<size_t> BuildFusedEvalOrder(const FusedLayerGroups &groups, const std::vector<size_t> &group_leaders) {
  std::vector<size_t> order;
  for (size_t g1 = 0UL; g1 < groups.l1_leaders.size(); ++g1) {
    for (size_t g2 = 0UL; g2 < groups.l2_leaders.size(); ++g2) {
      if (groups.l1_of[groups.l2_leaders[g2]] != g1) {
        continue;
      }
      for (size_t u = 0UL; u < group_leaders.size(); ++u) {
        if (groups.l2_of[group_leaders[u]] == g2) {
          order.push_back(u);
        }
      }
    }
  }
  return order;
}

// [分层共享] structured 三档（kStaticPowerOfTwo / kStaticInner / kStructuredMagic）：层1 只有外层商 /
// 内层余两个值，没有 index 步长层。
template <typename MemberT>
bool SimtMemberIsStructured(const MemberT &member) {
  using Policy = ascgen_utils::indirect_load::SimtAddressPolicy;
  return member.policy.policy != Policy::kStrided && member.policy.policy != Policy::kEmbedding &&
         member.policy.policy != Policy::kRecursive;
}

// [分层共享] index_offset 即 output_index、没有层2 的策略：structured 三档（稠密 index）与 kRecursive
// （整链 GetAddress 的 index_offset 初值即 output_index）。成员块直接以 output_index 读 index。
template <typename MemberT>
bool SimtMemberUsesOutputIndexOffset(const MemberT &member) {
  return SimtMemberIsStructured(member) ||
         member.policy.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kRecursive;
}

// [分层共享·嵌套发射] 层1/层2 变量懒声明：全组 k（组首成员）首次进入所属 L1/L2 子树时各发射一次
// （调用方须按 BuildFusedEvalOrder 的嵌套序遍历全组）。层1 入口按组首策略选：递归族产出 Rank 个
// 坐标，structured 三档产出 outer/inner；index_offset 即 output_index 的策略没有层2。
template <typename MemberT>
void EmitFusedStagedDecodeDecls(std::ostream &ss, size_t k, const std::string &offset_type,
                                const std::vector<MemberT> &members, FusedLayerGroups &groups) {
  const size_t g1 = groups.l1_of[k];
  if (!groups.l1_emitted[g1]) {
    const size_t leader = groups.l1_leaders[g1];
    ss << "      const auto coords" << g1 << " = AscendC::Internal::IndirectLoadSimt"
       << (SimtMemberIsStructured(members[leader]) ? "DecomposeOuterInnerUb" : "DecomposeCoordsUb") << "(context.policy"
       << leader << ", output_index);\n";
    groups.l1_emitted[g1] = true;
  }
  if (SimtMemberUsesOutputIndexOffset(members[k])) {
    return;
  }
  const size_t g2 = groups.l2_of[k];
  if (!groups.l2_emitted[g2]) {
    ss << "      const " << offset_type << " index_offset" << g2
       << " = AscendC::Internal::IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy" << groups.l2_leaders[g2]
       << ", coords" << g1 << ");\n";
    groups.l2_emitted[g2] = true;
  }
}

// [分层共享·层键] 六种策略全覆盖（流程与嵌套发射共用，差异只在层键切片与各层入口）：
//   层1 坐标分解只依赖 output 视图：递归族（kStrided / kEmbedding / kRecursive）键 = offset_type|rank:axis|
//       输出 dims（参数 token 的前 R 段；kRecursive 的前 R 段是 index sizes，即其除数）；structured 三档键 =
//       offset_type|档位|rank:axis|内外跨度（分解只读这些量）。kStructuredMagic 的跨度是运行期量、元数据
//       里为 0，另以参数 token 的 inner / 轴跨度两段入键，分组不依赖"融合组内 output 视图对齐"。
//       递归族的层1 键不带策略标识：坐标分解只由（尺寸、轴）决定、与策略无关（数值对照 UT
//       test_indirect_load_simt_staged_decode.py 对六种策略逐一验证分层入口 = 整链地址 = 坐标算术），
//       尺寸相同的 kStrided / kEmbedding / kRecursive 成员共用一次分解。
//   层2 index_offset 只依赖 index 视图：层1 键 + 有效 index 掩码 + index 步长切片。kEmbedding 的 R2/A0
//       纯 embedding 特化元数据掩码为 0，但其乘加式等价于掩码 0b01（与头文件 kSimtStagedEmbeddingIndexMask
//       同口径）；index_offset 即 output_index 的策略（structured 三档、kRecursive）没有此层，层2 组恒等于
//       层1 组。
//   层3 input_base 逐全组一次，沿用全组划分（case 标签 + 策略参数串 + 负索引开关）。
//   token 取 GetSimtPolicyParamTokens（逐 runtime 参数一段），不做字符串切分。
std::string JoinPolicyTokens(const std::vector<std::string> &tokens, const size_t begin, const size_t end) {
  std::string joined;
  for (size_t i = begin; i < end && i < tokens.size(); ++i) {
    if (!joined.empty()) {
      joined += ",";
    }
    joined += tokens[i];
  }
  return joined;
}

// 层2 的有效 index 掩码（见上）。
template <typename MemberT>
uint64_t SimtStagedIndexMask(const MemberT &member) {
  using Policy = ascgen_utils::indirect_load::SimtAddressPolicy;
  if (member.policy.policy == Policy::kEmbedding && member.rank == 2UL && member.axis == 0L &&
      member.policy.input_stride_mask == 0UL && member.policy.index_stride_mask == 0UL) {
    return 1UL;
  }
  return member.policy.index_stride_mask;
}

template <typename MemberT>
Status BuildFusedLayerKeys(const std::vector<MemberT> &members,
                           const std::vector<std::vector<std::string>> &policy_tokens, const std::string &offset_type,
                           std::vector<std::string> &l1_keys, std::vector<std::string> &l2_keys) {
  using Policy = ascgen_utils::indirect_load::SimtAddressPolicy;
  l1_keys.assign(members.size(), std::string());
  l2_keys.assign(members.size(), std::string());
  for (size_t k = 0UL; k < members.size(); ++k) {
    const size_t rank = members[k].rank;
    const std::vector<std::string> &tokens = policy_tokens[k];
    std::ostringstream l1;
    l1 << offset_type << "|" << rank << ":" << members[k].axis << "|";
    if (SimtMemberIsStructured(members[k])) {
      const Policy policy = members[k].policy.policy;
      l1 << "s" << static_cast<int32_t>(policy) << "|" << members[k].policy.inner_span << ","
         << members[k].policy.output_axis_span;
      // 跨度的来源分三档：kStaticPowerOfTwo 没有运行期参数，跨度只在元数据；kStaticInner 的 inner 是模板
      // 实参（= 元数据 inner_span），轴跨度是唯一的运行期参数；kStructuredMagic 的 inner / 轴跨度都是运行期
      // 参数（前两段，动态时元数据里为 0）。只取跨度两段：表步长 / 表跨度是逐成员几何（层3），不进层1 键。
      if (policy == Policy::kStaticInner) {
        GE_ASSERT_TRUE(tokens.size() == 1UL, "Fused member[%zu] params count %zu, expect 1.", k, tokens.size());
        l1 << "|" << tokens[0];
      } else if (policy == Policy::kStructuredMagic) {
        GE_ASSERT_TRUE(tokens.size() == 4UL, "Fused member[%zu] params count %zu, expect 4.", k, tokens.size());
        l1 << "|" << tokens[0] << "," << tokens[1];
      } else {
        GE_ASSERT_TRUE(tokens.size() == 0UL, "Fused member[%zu] params count %zu, expect 0.", k, tokens.size());
      }
      l1_keys[k] = l1.str();
      l2_keys[k] = l1_keys[k];
      continue;
    }
    const size_t token_count = members[k].policy.policy == Policy::kRecursive ? 2UL : 3UL;
    GE_ASSERT_TRUE(tokens.size() == token_count * rank, "Fused member[%zu] params count %zu, expect %zu.", k,
                   tokens.size(), token_count * rank);
    l1 << JoinPolicyTokens(tokens, 0UL, rank);
    l1_keys[k] = l1.str();
    l2_keys[k] = SimtMemberUsesOutputIndexOffset(members[k])
                     ? l1_keys[k]
                     : l1_keys[k] + "|" + std::to_string(SimtStagedIndexMask(members[k])) + "|" +
                           JoinPolicyTokens(tokens, 2UL * rank, 3UL * rank);
  }
  return af::SUCCESS;
}

// 按键分组：leaders 为各组首个成员的下标，of[k] 为成员 k 的组号。
void GroupByFusedKey(const std::vector<std::string> &keys, std::vector<size_t> &leaders, std::vector<size_t> &of) {
  leaders.clear();
  of.assign(keys.size(), 0UL);
  for (size_t k = 0UL; k < keys.size(); ++k) {
    size_t g = leaders.size();
    for (size_t gg = 0UL; gg < leaders.size(); ++gg) {
      if (keys[k] == keys[leaders[gg]]) {
        g = gg;
        break;
      }
    }
    if (g == leaders.size()) {
      leaders.push_back(k);
    }
    of[k] = g;
  }
}

// [policy 读 volatile 形态统计] 由分层共享分组结果统计 D（独占坐标分组）/ S（与同层成员共用坐标
// 分解，仅共享 index）/ G（S 所在 index 共享组数）/ F（完全共享）与各类的阈值，判定见
// SimtFusedNeedVolatilePolicy。阈值按成员自己的策略与 rank 查表，同类取最小（最早到阈值的成员决定）。
// 归类看成员是否独占坐标分组，不看策略：非孪生且层2 组里有别人的按 S；独占的按 D——index 互异、index
// 由多张表相加，以及组里没有同层成员的 structured / kRecursive 成员（它们没有 index 步长层，层2 组 =
// 层1 组）。后一种按 kStrided 的 D 表计权，偏保守：structured 成员的栈帧远小于同 rank 的 D 成员，且
// 这类成员每组最多 4 个（三个 structured 档位各 1 个、kRecursive 1 个），只会让 volatile 开得早；
// 与同档成员共用层1 的 structured 成员按 S 计，表值恒为"永不到阈值"。
// index 链含多个加载的成员（index 由多张表相加）一律按 D 计：共享分组的键只含最终 index 视图的
// 步长，这样的成员即使落进同一组，各自的加载链仍不相同（实测 rank 4 的 20 路三表相加 1240B）。
template <typename MemberT>
SimtFusedVolatileShape CountSimtFusedVolatileShape(const std::vector<MemberT> &members,
                                                   const std::vector<size_t> &group_of,
                                                   const std::vector<size_t> &l2_of, const uint32_t thread_tier) {
  SimtFusedVolatileShape shape;
  shape.thread_tier = thread_tier;
  std::vector<bool> shared_group_seen;
  for (size_t k = 0UL; k < group_of.size(); ++k) {
    const size_t full_peers = static_cast<size_t>(std::count(group_of.begin(), group_of.end(), group_of[k]));
    const size_t index_peers = static_cast<size_t>(std::count(l2_of.begin(), l2_of.end(), l2_of[k]));
    shape.rank_max = std::max(shape.rank_max, members[k].rank);
    const bool distinct_index = members[k].index_loads.size() > 1UL || (full_peers <= 1UL && index_peers <= 1UL);
    if (distinct_index) {
      ++shape.index_distinct;
      shape.distinct_threshold =
          std::min(shape.distinct_threshold, SimtFusedVolatileDistinctThreshold(members[k].rank, thread_tier));
    } else if (full_peers <= 1UL) {
      ++shape.index_shared;
      shape.index_shared_threshold =
          std::min(shape.index_shared_threshold,
                   SimtFusedVolatileIndexSharedThreshold(members[k].policy.policy, members[k].rank, thread_tier));
      if (l2_of[k] >= shared_group_seen.size()) {
        shared_group_seen.resize(l2_of[k] + 1UL, false);
      }
      if (!shared_group_seen[l2_of[k]]) {
        shared_group_seen[l2_of[k]] = true;
        ++shape.index_shared_groups;
      }
    } else {
      ++shape.full_shared;
    }
  }
  if (shape.index_distinct == 0UL) {
    // 没有 D 成员时 T_d 只用于 (G - 1) 的折算，取最大 rank 处的值。
    shape.distinct_threshold = SimtFusedVolatileDistinctThreshold(shape.rank_max, thread_tier);
  }
  return shape;
}

// 形态阈值判定 + 判定依据日志（D/S/G/F、最大 rank、线程档），板级回归按本行统计 volatile 命中。
template <typename MemberT>
bool DecideSimtFusedVolatilePolicy(const std::vector<MemberT> &members, const std::vector<size_t> &group_of,
                                   const std::vector<size_t> &l2_of, const uint32_t thread_tier) {
  const SimtFusedVolatileShape shape = CountSimtFusedVolatileShape(members, group_of, l2_of, thread_tier);
  const bool need_volatile = SimtFusedNeedVolatilePolicy(shape);
  GELOGI(
      "[IndirectLoad] SIMT fused policy volatile[%d] (N=%zu, D=%zu, S=%zu, G=%zu, F=%zu, R=%zu, tier=%u, staged=%d).",
      need_volatile ? 1 : 0, members.size(), shape.index_distinct, shape.index_shared, shape.index_shared_groups,
      shape.full_shared, shape.rank_max, static_cast<uint32_t>(thread_tier), 1);
  return need_volatile;
}

// [seq-V2 LICM] 形态阈值判为"不开 volatile"时，热字段（逐成员 input_axis_stride）提升到元素循环外
// 读一次：__ubuf__ 指针与 Store 目标同址空间，编译器不敢跨 Store 提升，不手动提升就是每次迭代
// 重读 UB（与 volatile 同样的代价）。组首读一次 UB，成员拷贝组首寄存器值。判为"开"时只发射
// kHasHoistedPolicy=false，FusedEval 走不带提升的签名。
void EmitFusedHoistedPolicy(std::ostream &ss, const size_t member_count, const std::string &body_suffix,
                            const std::vector<size_t> &group_leaders, const std::vector<size_t> &group_of,
                            const bool enabled) {
  ss << "    enum : bool { kHasHoistedPolicy = " << (enabled ? "true" : "false") << " };\n";
  if (!enabled) {
    return;
  }
  ss << "    struct HoistedPolicy {\n";
  for (size_t k = 0UL; k < member_count; ++k) {
    ss << "      OffsetType input_axis_stride" << k << ";\n";
  }
  ss << "    };\n";
  ss << "    __simt_callee__ __aicore__ inline static HoistedPolicy HoistPolicyFields(const FusedCtx" << body_suffix
     << " &context) {\n";
  ss << "      HoistedPolicy h;\n";
  for (size_t k = 0UL; k < member_count; ++k) {
    const size_t l = group_leaders[group_of[k]];
    if (k == l) {
      ss << "      h.input_axis_stride" << k << " = context.policy" << k << "->input_axis_stride;\n";
    } else {
      ss << "      h.input_axis_stride" << k << " = h.input_axis_stride" << l << ";\n";
    }
  }
  ss << "      return h;\n";
  ss << "    }\n";
}

}  // namespace

Status IndirectLoadRegApiCall::GenerateSimt(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                            const Tensor &input, std::string &result, std::string &hoisted_policy,
                                            bool record_emitted_call) const {
  hoisted_policy.clear();
  GE_ASSERT_TRUE(logical_view_.input.kind != ascgen_utils::indirect_load::IndirectLoadLayoutKind::kUnsupported &&
                     logical_view_.index.kind != ascgen_utils::indirect_load::IndirectLoadLayoutKind::kUnsupported,
                 "IndirectLoad SIMT input or index layout is unsupported.");
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::ValidateIndirectLoadOutputLayout(logical_view_.output));
  GELOGD("[IndirectLoad] Generate SIMT body for node[%s], output_chains[%zu].", node_name.c_str(),
         output_chains_.size());

  const auto *block_inner = FindCurrentAxis(tpipe, current_axis, Axis::Type::kAxisTypeBlockInner, outer_axis_);
  GE_ASSERT_NOTNULL(block_inner, "IndirectLoad SIMT current axes must contain the output block-inner axis.");
  const std::string outer_tb_var = block_inner->Str();
  std::string input_dtype;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(input.dtype, input_dtype));
  const std::string valid_node_name = ascgen_utils::GenValidName(node_name);
  const std::string definition_suffix = SimtDefinitionSuffix();
  const std::string definition_name = valid_node_name + definition_suffix;
  const std::string context_name = kSimtContextNamePrefix + definition_name;
  // [SIMT index 闭包预计算] 判定与计划：Context 的表字段、Index() 表读形态与调用点
  // pre-pass 发射共用同一位点，避免形态漂移。
  ascgen_utils::indirect_load::SimtIndexPrepassPlan prepass_plan;
  const bool use_prepass = CanUseSimtIndexPrepass(tpipe, prepass_plan);
  const std::string offset_type = GetSimtOffsetType(simt_policy_);
  std::stringstream ss;
  // [负索引语义] fused primary 单 evaluator 发射全组，任一成员开启即改变组级 API 集，按
  // HasIndirectLoadNegativeSupport（本节点或任一成员）计入语义身份；成员开关独立。
  const bool check_bounds = ascgen_utils::indirect_load::HasIndirectLoadNeedCheckBound(node);
  if (check_bounds) {
    ss << kBoundsCheckGuard;
  }
  const std::string simt_feature = ascgen_utils::BuildSimtSemanticFeature(
      simt_policy_.policy, offset_type == "uint32_t", ascgen_utils::indirect_load::IsSimtBoundaryFusion(node),
      ascgen_utils::indirect_load::HasIndirectLoadNegativeSupport(node), check_bounds);
  GE_ASSERT_SUCCESS(SetSemanticFeature(simt_feature));
  // [seq-V1] fused primary（六级降级阶梯 L2/L3，见设计文档）：单 evaluator 统一发射全组——
  // 一个 VF_CALL（IndirectLoadSimtFused）启动线程块，每线程逐路串行 index 链求值 →
  // AddressPolicy 寻址 → load。L2（寄存器归并）：归并树在 FusedEval 内以 N 个 value 为种子
  // 经 EmitSimtEvaluatorNodes 按拓扑序折叠为标量表达式（任意 element-wise 算子，不可交换
  // 算子按操作数序），结果直写 GM 输出链；L3（UB 归并）：各路 value 写各自 UB 局部目标
  // （行距按调度后视图推导：紧凑 packed / 对齐行按 stride；post-Reduce 回退对齐公式），
  // 归并链由向量代码执行。相比 V2（N 个 VF_CALL + N 个 PipeBarrier）→
  // 1 个 VF_CALL + 1 个 PipeBarrier。L4（V2）不进入本分支（无 fused primary 标记）。
  if (node != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(node)) {
    const auto member_names = ascgen_utils::indirect_load::GetSimtFusedMemberNames(node);
    GE_ASSERT_TRUE(!member_names.empty(), "IndirectLoad SIMT fused primary has no members.");
    const auto owner_graph = node->GetOwnerComputeGraph();
    GE_ASSERT_NOTNULL(owner_graph, "IndirectLoad SIMT fused primary has no owner graph.");
    const auto merge_info = ascgen_utils::indirect_load::GetSimtFusedMergeInfo(node);
    const size_t member_count = member_names.size();
    ss << "// IndirectLoad SIMT Fused (seq-V1: single evaluator, serial loads, " << member_count << " paths, "
       << (merge_info.register_merge ? "register merge" : "UB merge") << ")\n";
    ss << "{\n";
    // Phase 1：收集全部成员数据（input 指针、index 链节点与负载元数据、地址策略、UB 目标）。
    SimtGraphNodeMap node_map;
    GE_ASSERT_SUCCESS(BuildSimtGraphNodeMap(node, node_map));
    struct FusedMemberData {
      const Tensor *input_tensor;
      const Tensor *ub_target;
      ascir::TensorId value_tensor_id;
      ascir::TensorId index_result_tensor_id;
      std::string dtype_name;
      std::vector<af::AscNodePtr> index_nodes;
      std::vector<ascgen_utils::indirect_load::SimtLoadMetadata> index_loads;
      std::vector<ascgen_utils::indirect_load::SimtGmTensorMetadata> gm_tensors;
      ascgen_utils::indirect_load::SimtPolicyMetadata policy;
      ascgen_utils::indirect_load::TemplateLogicalView logical_view;
      size_t rank;
      int64_t axis;
      // [负索引支持] 成员间开关独立：每成员单独读取，FusedEval 内按成员转正。
      bool negative_index_support;
      bool need_check_bound;
      // [value 输入视图偏移] 成员 value 输入为 split/slice 视图时，其 Load 节点的 "offset" 属性
      // 携带基址偏移（与单 gather 路径 load_offset 同源）。fused 从 GM 直读，须把该偏移加到
      // in{k} 指针上；此前直接取张量裸基址，丢失偏移导致成员读到错误的数据段。
      af::Expression input_offset = af::ops::Zero;
      std::string input_offset_expr;
    };
    std::vector<FusedMemberData> members;
    members.reserve(member_count);
    for (const std::string &member_name : member_names) {
      const af::AscNodePtr member_node =
          std::dynamic_pointer_cast<af::AscNode>(owner_graph->FindNode(member_name.c_str()));
      GE_ASSERT_NOTNULL(member_node, "Fused group member[%s] not found.", member_name.c_str());
      const auto member_inputs = member_node->inputs();
      GE_ASSERT_TRUE(member_inputs.size() >= kIndirectLoadInputCount, "Member[%s] invalid input count.",
                     member_name.c_str());
      ascgen_utils::indirect_load::IndirectLoadLoweringMetadata meta;
      GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetLoweringMetadata(member_node, meta));
      FusedMemberData md;
      md.input_tensor = ResolveFusedMemberInputTensor(tpipe, member_node);
      GE_ASSERT_NOTNULL(md.input_tensor, "Member[%s] input tensor missing.", member_name.c_str());
      {
        // 与单 gather 路径同法：沿 skips_api_emit 单输入链回溯到 Load/Data（Load 前的
        // Transpose/Broadcast 是纯视图变换，不改变基址语义），仅当边界为 Load 时读 offset。
        // 只读直接生产者会在 Load→Transpose→IL 形态下静默丢偏移。
        af::AscNodePtr value_producer =
            ascgen_utils::indirect_load::GetInputProducer(member_node, ascgen_utils::indirect_load::kInputTensorIndex);
        while (value_producer != nullptr && !af::ops::IsOps<af::ascir_op::Load>(value_producer) &&
               !af::ops::IsOps<af::ascir_op::Data>(value_producer) &&
               ascgen_utils::indirect_load::GetTemplateBehavior(value_producer).skips_api_emit &&
               value_producer->inputs().size() == 1UL) {
          value_producer = ascgen_utils::indirect_load::GetInputProducer(value_producer, 0UL);
        }
        if (value_producer != nullptr && af::ops::IsOps<af::ascir_op::Load>(value_producer) &&
            value_producer->attr.ir_attr != nullptr) {
          (void)value_producer->attr.ir_attr->GetAttrValue("offset", md.input_offset);
        }
      }
      GE_ASSERT_TRUE(!meta.simt.output_chains.empty() && meta.simt.output_chains[0].local_target,
                     "Member[%s] has no local_target output chain.", member_name.c_str());
      md.ub_target = tpipe.GetTensor(meta.simt.output_chains[0].target_tensor_id);
      GE_ASSERT_NOTNULL(md.ub_target, "Member[%s] UB target tensor missing.", member_name.c_str());
      md.value_tensor_id = meta.simt.value_tensor_id;
      md.index_result_tensor_id = meta.simt.index_result_tensor_id;
      Tensor::DtypeName(meta.simt.output_dtype, md.dtype_name);
      md.index_loads = meta.simt.index_loads;
      md.gm_tensors = meta.simt.gm_tensors;
      md.policy = meta.simt.policy;
      md.logical_view = meta.logical_view;
      md.rank = meta.logical_view.input.sizes.size();
      md.axis = meta.axis;
      md.negative_index_support = ascgen_utils::indirect_load::GetNegativeIndexSupport(member_node);
      md.need_check_bound = ascgen_utils::indirect_load::GetNeedCheckBound(member_node);
      GE_ASSERT_TRUE(!md.need_check_bound || static_cast<size_t>(md.axis) < md.rank,
                     "IndirectLoad checked member has an invalid axis.");
      GE_ASSERT_SUCCESS(ResolveSimtNodes(meta.simt.index_node_names, node_map, md.index_nodes));
      members.emplace_back(std::move(md));
    }
    // 归并树节点解析（仅 L2）。输出链 tensor id 与 side load 寻址分类均在当前图上重建——
    // 节点名跨图副本稳定（唯一可信引用），视图/张量 id 在调度期与 codegen 期两份图副本间
    // 会漂移（见 utils「漂移防护」注释），调度期存下的 id 不可直接消费。
    std::vector<af::AscNodePtr> merge_nodes;
    std::vector<ascgen_utils::indirect_load::SimtOutputChainMetadata> merge_chains;
    SimtLoadMetadataMap merge_load_map;
    std::vector<af::AscNodePtr> merge_side_loads;
    std::vector<af::AscNodePtr> emission_nodes;
    if (merge_info.register_merge) {
      GE_ASSERT_SUCCESS(ResolveSimtNodes(merge_info.merge_node_names, node_map, merge_nodes));
      // 输出链：Store 终端按名重解析，result/target tensor id 取当前图。
      for (const std::string &store_name : merge_info.merge_store_names) {
        const auto store_iter = node_map.find(store_name);
        GE_ASSERT_TRUE(store_iter != node_map.end(), "Fused merge store terminal[%s] is missing.", store_name.c_str());
        const auto store_inputs = store_iter->second->inputs();
        GE_ASSERT_TRUE(!store_inputs.empty() && !store_iter->second->outputs().empty() &&
                           store_iter->second->outputs()[0] != nullptr,
                       "Fused merge store terminal[%s] has invalid inputs/outputs.", store_name.c_str());
        ascgen_utils::indirect_load::SimtOutputChainMetadata chain;
        chain.result_tensor_id = store_inputs[0]->attr.mem.tensor_id;
        chain.target_tensor_id = store_iter->second->outputs()[0]->attr.mem.tensor_id;
        chain.dtype = store_inputs[0]->attr.dtype;
        chain.local_target = false;
        // [strided GM 目标寻址] 补全 store 终端的目标视图元数据（与单 gather
        // CollectSimtOutputChainBuilds 同构），供 Store 侧按目标 strides/offset 铺排。
        const auto &store_target_attr = store_iter->second->outputs()[0]->attr;
        chain.target_sizes = store_target_attr.repeats;
        chain.target_strides = store_target_attr.strides;
        af::Expression merge_store_offset = af::ops::Zero;
        if (store_iter->second->attr.ir_attr != nullptr) {
          (void)store_iter->second->attr.ir_attr->GetAttrValue("offset", merge_store_offset);
        }
        chain.target_offset = merge_store_offset;
        // [检视意见·显性失败] 目标视图元数据缺失（空 target_sizes）或秩不一致
        // （sizes/strides 不等长）时拒绝发射：BuildSimtStoreTargetOffsetExpr 对空/失配
        // 视图静默回退 flat output_index——对 strided 目标即修复前的错位形态；跨度
        // guard 按target_sizes.size() 索引 target_strides，失配是 host 侧越界。真实
        // 流程该视图由 op-desc 先行填充（非空），缺失即上游异常——在首次消费处显性
        // 暴露，而非静默错算或仅对双发降级。
        GE_ASSERT_TRUE(!chain.target_sizes.empty() && chain.target_strides.size() == chain.target_sizes.size(),
                       "IndirectLoad fused register-merge store[%s] target view metadata is missing or "
                       "rank-inconsistent (sizes=%zu, strides=%zu).",
                       store_name.c_str(), chain.target_sizes.size(), chain.target_strides.size());
        merge_chains.emplace_back(std::move(chain));
      }
      // side GM load 发现 + 寻址分类（当前图，与调度期门控同一分类函数——非 GM load 的
      // side input 在此出现即为两份图副本间的结构漂移，显式断言暴露而非静默错算）。
      // merge_nodes 含 ③ side 链节点（merge_node_names 含两者），链上 Load 由同一遍历发现。
      const auto is_merge_node = [&merge_info](const std::string &name) {
        return std::find(merge_info.merge_node_names.begin(), merge_info.merge_node_names.end(), name) !=
               merge_info.merge_node_names.end();
      };
      const auto is_member_node = [&member_names](const std::string &name) {
        return std::find(member_names.begin(), member_names.end(), name) != member_names.end();
      };
      for (const af::AscNodePtr &merge_node : merge_nodes) {
        for (const auto &in_node : merge_node->GetInDataNodes()) {
          const auto producer = std::dynamic_pointer_cast<af::AscNode>(in_node);
          if (producer == nullptr || is_merge_node(producer->GetName()) || is_member_node(producer->GetName()) ||
              af::ops::IsOps<af::ascir_op::Scalar>(producer) || af::ops::IsOps<af::ascir_op::ScalarData>(producer) ||
              af::ops::IsOps<af::ascir_op::Arange>(producer)) {
            continue;
          }
          GE_ASSERT_TRUE(ascgen_utils::indirect_load::IsSimtDirectGmLoadNode(producer),
                         "Fused merge side input[%s] is not a direct GM load (schedule/codegen drift).",
                         producer->GetNamePtr());
          if (std::find(merge_side_loads.begin(), merge_side_loads.end(), producer) != merge_side_loads.end()) {
            continue;
          }
          merge_side_loads.emplace_back(producer);
        }
      }
      for (const af::AscNodePtr &side_load : merge_side_loads) {
        ascgen_utils::indirect_load::SimtLoadMetadata side_meta;
        GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::BuildSimtMergeSideLoadMetadata(side_load, side_meta));
        merge_load_map.emplace(side_meta.node_name, std::move(side_meta));
      }
      // 发射节点列表 = 归并树 + ③ side 链节点 + side load（①②③）+ 归并树内变换的
      // 常量标量生产者（Scalar/ScalarData，含经 Broadcast 间接供给），按图拓扑序
      // （GetDirectNode）排列——load/链节点/标量先于消费者，EmitSimtEvaluatorNodes 的
      // values map 传播依赖此序（side load 与标量不在闭包名单内，缺席会使归并节点
      // 输入无表达式）。Scalar 为编译期常量，经 EmitSimtScalarInput 内联；ScalarData
      // 为运行期标量，evaluator 以 context.v_N 引用——发射集内的 ScalarData 统一在
      // 下方 context_tensors 注册（与归并节点直接生产者路径合并去重），避免生成引用
      // 未声明成员的 kernel。
      const auto is_side_load = [&merge_side_loads](const std::string &name) {
        return std::find_if(merge_side_loads.begin(), merge_side_loads.end(), [&name](const af::AscNodePtr &side_load) {
                 return side_load->GetName() == name;
               }) != merge_side_loads.end();
      };
      std::set<const af::AscNode *> emission_set;
      for (const auto &graph_node : owner_graph->GetDirectNode()) {
        const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(graph_node);
        if (asc_node != nullptr && (is_merge_node(asc_node->GetName()) || is_side_load(asc_node->GetName()))) {
          emission_set.emplace(asc_node.get());
        }
      }
      for (const auto &graph_node : owner_graph->GetDirectNode()) {
        const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(graph_node);
        if (asc_node == nullptr || emission_set.count(asc_node.get()) != 0UL ||
            !(af::ops::IsOps<af::ascir_op::Scalar>(asc_node) || af::ops::IsOps<af::ascir_op::ScalarData>(asc_node))) {
          continue;
        }
        for (const auto &out_node : asc_node->GetOutDataNodes()) {
          const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
          if (consumer != nullptr && emission_set.count(consumer.get()) != 0UL) {
            emission_set.emplace(asc_node.get());
            break;
          }
        }
      }
      for (const auto &graph_node : owner_graph->GetDirectNode()) {
        const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(graph_node);
        if (asc_node != nullptr && emission_set.count(asc_node.get()) != 0UL) {
          emission_nodes.emplace_back(asc_node);
        }
      }
      GE_ASSERT_TRUE(!emission_nodes.empty(), "Fused merge emission node list is empty.");
    }
    // context 张量清单（成员序优先、归并树 side input 随后，去重）：index 链 GM load /
    // ScalarData + 归并树 ScalarData side input。字段命名与单 gather Context 一致，
    // EmitSimtEvaluatorNodes 的 context.gm_N / context.v_N 引用直接生效。
    std::vector<ascgen_utils::indirect_load::SimtGmTensorMetadata> context_tensors;
    const auto seen_context_tensor = [&context_tensors](ascir::TensorId tensor_id) {
      return std::find_if(context_tensors.begin(), context_tensors.end(),
                          [tensor_id](const ascgen_utils::indirect_load::SimtGmTensorMetadata &tensor) {
                            return tensor.value_tensor_id == tensor_id;
                          }) != context_tensors.end();
    };
    for (const FusedMemberData &member : members) {
      for (const auto &gm_tensor : member.gm_tensors) {
        if (!seen_context_tensor(gm_tensor.value_tensor_id)) {
          context_tensors.emplace_back(gm_tensor);
        }
      }
    }
    if (merge_info.register_merge) {
      for (const af::AscNodePtr &merge_node : merge_nodes) {
        for (const auto &in_node : merge_node->GetInDataNodes()) {
          const auto producer = std::dynamic_pointer_cast<af::AscNode>(in_node);
          if (producer == nullptr || !af::ops::IsOps<af::ascir_op::ScalarData>(producer) ||
              producer->outputs().empty() || producer->outputs()[0] == nullptr ||
              seen_context_tensor(producer->outputs()[0]->attr.mem.tensor_id)) {
            continue;
          }
          ascgen_utils::indirect_load::SimtGmTensorMetadata tensor;
          tensor.value_tensor_id = producer->outputs()[0]->attr.mem.tensor_id;
          tensor.gm_tensor_id = producer->outputs()[0]->attr.mem.tensor_id;
          tensor.dtype = producer->outputs()[0]->attr.dtype;
          tensor.is_scalar = true;
          context_tensors.emplace_back(std::move(tensor));
        }
      }
      // 发射集内的 ScalarData 统一注册（含经 Broadcast 间接供给的形态）——evaluator
      // 以 context.v_N 引用其值，缺失字段会生成引用未声明成员的 kernel。与上方
      // 直接生产者路径经 seen_context_tensor 合并去重。
      for (const af::AscNodePtr &emission_node : emission_nodes) {
        if (!af::ops::IsOps<af::ascir_op::ScalarData>(emission_node) || emission_node->outputs().empty() ||
            emission_node->outputs()[0] == nullptr ||
            seen_context_tensor(emission_node->outputs()[0]->attr.mem.tensor_id)) {
          continue;
        }
        ascgen_utils::indirect_load::SimtGmTensorMetadata tensor;
        tensor.value_tensor_id = emission_node->outputs()[0]->attr.mem.tensor_id;
        tensor.gm_tensor_id = emission_node->outputs()[0]->attr.mem.tensor_id;
        tensor.dtype = emission_node->outputs()[0]->attr.dtype;
        tensor.is_scalar = true;
        context_tensors.emplace_back(std::move(tensor));
      }
      // side GM load 的 context 张量（镜像单 gather AppendSimtGmTensorMetadata：Load 的
      // gm 字段名取其输入 GM 张量 id，与 evaluator 表达式引用的输出 id 同源——direct GM
      // 边界两 tensor 同一）。
      for (const af::AscNodePtr &side_load : merge_side_loads) {
        const auto output = side_load->outputs()[0];
        GE_ASSERT_TRUE(output != nullptr && !side_load->inputs().empty(),
                       "Fused merge side load[%s] has invalid inputs/outputs.", side_load->GetNamePtr());
        if (seen_context_tensor(output->attr.mem.tensor_id)) {
          continue;
        }
        ascgen_utils::indirect_load::SimtGmTensorMetadata tensor;
        tensor.value_tensor_id = output->attr.mem.tensor_id;
        tensor.gm_tensor_id = side_load->inputs()[0]->attr.mem.tensor_id;
        tensor.dtype = output->attr.dtype;
        tensor.is_scalar = false;
        context_tensors.emplace_back(std::move(tensor));
      }
    }
    // [SIMT 动态 shape 坐标分解] 空跑 FusedEval 内的 per-member index 与归并 side-load
    // 坐标分解，收集运行期符号尺寸（t->ksN 不能内联进 FusedBody 静态方法，须经 FusedCtx
    // 字段传入；FusedCtx 先于 FusedBody 发射，故收集先行；空跑输出丢弃，正式发射复用
    // 同一注册表查找）。offset_type 只影响丢弃的引用串包装，不影响收集条目（键为 tiler
    // 表达式），此处取首成员位宽。
    // [strided GM 目标寻址] 转 codegen 侧链结构（BuildSimtStoreTargetOffsetExpr 消费；
    // 空链（非 register_merge 形态）为空向量，不产生任何发射）。
    std::vector<SimtOutputChain> merge_store_chains;
    merge_store_chains.reserve(merge_chains.size());
    for (const auto &merge_chain : merge_chains) {
      merge_store_chains.emplace_back(MakeSimtOutputChain(merge_chain));
    }
    SimtRuntimeSizeRegistry fused_runtime_sizes;
    // L3 成员 value 行写回的回退偏好：组存在下游 Reduce（共享 AR Reduce）时对齐行，
    // 无 Reduce 的单行形态保持 packed。
    const bool fused_prefer_aligned_fallback =
        node != nullptr && ascgen_utils::indirect_load::GetPostReduceConsumer(node) != nullptr;
    {
      const std::string collect_offset_type = GetSimtOffsetType(members.front().policy);
      std::stringstream scratch;
      SimtLoadIndexOffsetExpressions scratch_offsets;
      for (size_t k = 0; k < member_count; ++k) {
        if (af::SymbolicUtils::StaticCheckEq(members[k].input_offset, af::ops::Zero) != af::TriBool::kTrue) {
          // 基址偏移是输入张量上的线性元素偏移，与 gather 自身的 index 寻址宽度无关：
          // 固定 uint64_t（与单 gather 路径 PromoteSizeExpr(..., "uint64_t") 同口径），否则
          // 大输入（>2^32 元素）上的小 gather 会被 policy 的 uint32 截断。
          members[k].input_offset_expr =
              fused_runtime_sizes.InlineOrContext(members[k].input_offset, tpipe, "uint64_t");
        }
        SimtLoadMetadataMap load_map;
        for (const auto &load : members[k].index_loads) {
          load_map.emplace(load.node_name, load);
        }
        GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(
            members[k].logical_view, members[k].index_nodes, load_map, tpipe, GetSimtOffsetType(members[k].policy),
            "output_index", "index_offset", false, -1L, fused_runtime_sizes, scratch_offsets, scratch));
        std::map<ascir::TensorId, std::string> scratch_values;
        GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(
            members[k].index_nodes, load_map, &scratch_offsets, members[k].logical_view, "index_offset", "output_index",
            tpipe, fused_runtime_sizes, GetSimtOffsetType(members[k].policy), scratch_values, scratch));
      }
      if (merge_info.register_merge) {
        GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(
            members.front().logical_view, emission_nodes, merge_load_map, tpipe, collect_offset_type, "output_index",
            "output_index", false, -1L, fused_runtime_sizes, scratch_offsets, scratch));
        std::map<ascir::TensorId, std::string> scratch_values;
        for (size_t k = 0; k < member_count; ++k) {
          scratch_values[members[k].value_tensor_id] = "value" + std::to_string(k);
        }
        GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(emission_nodes, merge_load_map, &scratch_offsets,
                                                 members.front().logical_view, "output_index", "output_index", tpipe,
                                                 fused_runtime_sizes, collect_offset_type, scratch_values, scratch));
        // [strided GM 目标寻址] 空跑 Store 目标偏移表达式：目标视图的运行期尺寸/步长符号
        // 在此登记进 FusedCtx 注册表（正式发射按同一条目内联或引用 context 字段）。
        std::map<std::pair<size_t, std::string>, std::string> scratch_store_coords;
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          (void)BuildSimtStoreTargetOffsetExpr(merge_store_chains[i], members.front().logical_view, tpipe,
                                               collect_offset_type, fused_runtime_sizes, scratch_store_coords, scratch);
        }
      }
      if (!merge_info.register_merge) {
        // [SIMT 动态 shape] L3 成员 value 写回行距按调度后成员 value tensor 的实际视图生成
        // （紧凑 → local_index；对齐 → 行 stride），运行期符号经 FusedCtx rt_size_N 传入；
        // FusedCtx 先于 FusedBody 发射，故先在此空跑登记（正式发射命中同一条目）。
        // [成员 inner] inner/空判定逐成员取自身 logical_view（与发射侧同参）：组语义上成员
        // 共享 inner，但取自身视图可与写回判定同源，不一致时按该成员视图回退而非静默错位。
        for (size_t k = 0; k < member_count; ++k) {
          if (members[k].logical_view.output.sizes.empty()) {
            continue;
          }
          GE_ASSERT_NOTNULL(members[k].ub_target, "IndirectLoad fused member[%zu] UB target is missing.", k);
          std::string scratch_index;
          GE_ASSERT_SUCCESS(BuildSimtLocalRowWriteIndex(
              members[k].ub_target, members[k].logical_view.output.sizes.back(), members[k].dtype_name, tpipe,
              collect_offset_type, fused_prefer_aligned_fallback, fused_runtime_sizes, scratch_index));
        }
      }
    }
    // Phase 2 前置：OffsetType 按成员策略位宽选优（全 uint32 → 32 位偏移）——FusedCtx 的
    // rt_div magic/shift 字段类型与其一致，须先于结构体发射求出。
    bool all_offset_uint32 = true;
    for (const FusedMemberData &member : members) {
      if (member.policy.offset_width != ascgen_utils::indirect_load::SimtOffsetWidth::kUint32) {
        all_offset_uint32 = false;
        break;
      }
    }
    const std::string fused_offset_type = all_offset_uint32 ? "uint32_t" : "uint64_t";
    // [组路径·fused 双发] 动态 shape（任一成员 u64）下 fused 全链路恒 u64 寻址：
    // FusedEval 每元素经 policy 的地址分解（UB 指针上的自由函数）——policy 按 CaseTag
    // 的 OffsetT 模板化，宽度必须随 body 成套，否则 u64 算术滞留热循环。对齐单 gather
    // 双发的门控（SimtSupportsDualOffsetBody 的 kEmbedding 分支）：全部成员 kEmbedding
    // rank2/axis0。input 的 padded 行距由真偏移上界 guard 现场判定（见调用点
    // [真偏移上界] 注释），不做 kDense 前置；多归并链同法放开（guard 逐链核 target
    // 跨度，见调用点）。L2/L3 之外的成员策略（strided/recursive）混入时不放行，
    // 维持 u64 单体。判据取 SimtFusedEmitsDualOffsetBody（与调度侧 policy UB 预留同源；
    // 仅 fused 组发射使用，区别于单 gather 的 SimtSupportsDualOffsetBody）。
    std::vector<ascgen_utils::indirect_load::SimtFusedMemberPolicy> fused_member_policies;
    fused_member_policies.reserve(member_count);
    for (const FusedMemberData &member : members) {
      fused_member_policies.push_back(
          {member.policy.policy, member.policy.offset_width, static_cast<uint32_t>(member.rank), member.axis});
    }
    const bool fused_dual_eligible = ascgen_utils::indirect_load::SimtFusedEmitsDualOffsetBody(fused_member_policies);
    // [strided GM 目标寻址] 目标视图元数据的空/秩一致性在 merge_chains 构建处已显式
    // 断言（register_merge 分支，见构建点注释）——此处不再需要"空则退 u64 单体"的
    // 降级防御：guard 逐链计 target 跨度时元数据必已完备。
    // [L3 调用形态与表达式同分支绑定] 判据与 codegen_kernel_loop 的提升判据同源
    // （GetPostReduceConsumer）。发射侧（见下方 fused_variant_size_offset 分支）：L2（寄存
    // 器归并）按整核一次调用——actual_size 取 <Tb>_loop_size、偏移取 block_dim_offset；
    // L3（UB 归并，含无共享 Reduce 与有共享 Reduce 两种形态）恒按逐 tile 表达式发射——
    // offset 为 (block_dim_offset + Tb)×tile 元素数（成员 value tensor 的向量化元素数），
    // 与单 gather post-Reduce 的 local-target 形态同构（成员 value 只驻留单 tile 的 UB 目
    // 标，整核一次调用会使 local_index 空间与 tile 目标错位，见 Phase 4 注释）。
    const bool fused_has_post_reduce_consumer =
        node != nullptr && ascgen_utils::indirect_load::GetPostReduceConsumer(node) != nullptr;
    // 与单路调用的漂移检测同口径：组员（含 fused primary）的 metadata.has_post_reduce_
    // 被成员计划收窄恒置 false，不参与比较（见 GenerateSimtInvocation 处注释）。
    if (!ascgen_utils::indirect_load::IsSimtGroupMember(node) && has_post_reduce_ != fused_has_post_reduce_consumer) {
      GELOGW(
          "[IndirectLoad] Fused post-reduce judgement drift between schedule and codegen, node[%s]: "
          "metadata[%d] vs current graph[%d].",
          node_name.c_str(), has_post_reduce_ ? 1 : 0, fused_has_post_reduce_consumer ? 1 : 0);
    }
    // [fused 双发变体] eligible 时同发射 u64/u32 两套（FusedCase/Ctx/Body/ftgt 全套带后缀，
    // policy 与 GetAddress 的算术宽度随之），运行期 guard 现场选；否则按既有单宽度发射
    // （suffix 空——非 eligible 形态的产物与历史逐字节一致）。fused_variant_size_offset
    // 按变体序收集调用点表达式（actual_size, output_offset），下标 = 变体序。
    af::Expression fused_full_size = block_inner->size;
    std::vector<std::pair<std::string, std::string>> fused_variant_size_offset;
    const std::vector<std::pair<std::string, std::string>> fused_variants =
        fused_dual_eligible
            ? std::vector<std::pair<std::string, std::string>>{{"uint64_t", "_u64"}, {"uint32_t", "_u32"}}
            : std::vector<std::pair<std::string, std::string>>{{fused_offset_type, ""}};
    // [P1-1/P1-2 policy 区] 前导段文本与实配字节数：前导段由 GenerateHoistedPreamble 取走、
    // 经 Loop 在循环嵌套之外每 kernel 发射一次；名字带 primary 节点标签（kernel 作用域唯一）。
    std::ostringstream fused_policy_preamble;
    size_t fused_policy_tbuf_bytes = 0UL;
    const std::string fused_policy_name_suffix = "_" + valid_node_name;
    uint32_t emitted_thread_cap = 0U;
    // [policy 读 volatile 形态阈值] 判定与位宽变体无关（分组只看成员之间键是否相等，键里的位宽前缀与
    // static_cast 包装在同一个变体内一致），每个融合组只判一次：首个变体计算，其余变体复用。
    bool fused_volatile_policy = false;
    bool fused_volatile_decided = false;
    for (const auto &fused_variant : fused_variants) {
      const std::string &body_offset_type = fused_variant.first;
      const std::string &body_suffix = fused_variant.second;
      fused_runtime_sizes.SetMagic32(body_offset_type == "uint32_t");
      const size_t fused_offset_size = (body_offset_type == "uint32_t") ? 4UL : 8UL;
      // [共享解码分组] 按"视图几何相同"分组：case 标签（Rank/Axis/掩码——
      // 决定 Policy 类型与解码形态）+ 策略参数串（kStrided shape[12] = output 尺寸 +
      // input strides + index strides，即全部视图几何）+ 负索引开关一致的成员归为一
      // 组。不要求同一 index 张量：~19 个提升字段/成员的主体（magic/shift + output/
      // input 几何 ~15 项）只依赖视图几何、与 index 内容无关；idx 值是 per-element
      // 单次 GM 读——同张量成员地址逐字节相同直接复用组首偏移，异张量成员（同视图
      // 几何）共用组首 index_offset/input_base/stride、各读各的 idx 后各乘共享 stride。
      // 动机（dy_097 板级实测 + mini 消融）：逐成员独立解码使每成员 ~19 个 u64 循环
      // 不变字段被编译器提升，8 路 = 152 个驻留值 → SIMT 帧 1264B > 1152B 预算
      // （errcode 354）；共享后 1 组 19 个 + floor，mini 实测帧 128B。无共享时每组恰
      // 一成员，TBuf 命名/参数/断言与逐成员形态逐字节等价（行为零变化）。
      std::vector<std::string> fused_case_tags(member_count);
      std::vector<std::string> fused_policy_params(member_count);
      std::vector<std::vector<std::string>> fused_policy_tokens(member_count);
      for (size_t k = 0UL; k < member_count; ++k) {
        fused_case_tags[k] = GetSimtCaseTag(members[k].policy, members[k].rank, members[k].axis, body_offset_type);
        fused_policy_tokens[k] = GetSimtPolicyParamTokens(members[k].policy, tpipe, body_offset_type);
        fused_policy_params[k] = GetSimtPolicyParams(members[k].policy, tpipe, body_offset_type);
      }
      std::vector<size_t> fused_group_of(member_count, 0UL);
      std::vector<size_t> fused_group_leaders;
      for (size_t k = 0UL; k < member_count; ++k) {
        size_t g = fused_group_leaders.size();
        for (size_t gg = 0UL; gg < fused_group_leaders.size(); ++gg) {
          const size_t l = fused_group_leaders[gg];
          if (fused_case_tags[k] == fused_case_tags[l] && fused_policy_params[k] == fused_policy_params[l] &&
              members[k].negative_index_support == members[l].negative_index_support &&
              members[k].need_check_bound == members[l].need_check_bound &&
              (!members[k].need_check_bound ||
               af::SymbolicUtils::StaticCheckEq(members[k].logical_view.input.sizes[members[k].axis],
                                                members[l].logical_view.input.sizes[members[l].axis]) ==
                   af::TriBool::kTrue)) {
            g = gg;
            break;
          }
        }
        if (g == fused_group_leaders.size()) {
          fused_group_leaders.push_back(k);
        }
        fused_group_of[k] = g;
      }
      // [分层共享] 六种策略全覆盖（层键与分组见 BuildFusedLayerKeys / GroupByFusedKey）：层1 = 坐标分解，
      // 只依赖 output 视图（键里带 output dims 或跨度，融合组内输出按构造对齐时恒可共享）；层2 = index 步长；
      // 层3/全组 = + 表步长 + 负索引——与上方全组划分一致。structured 三档只有层1/层3 两级。
      std::vector<std::string> fused_l1_keys;
      std::vector<std::string> fused_l2_keys;
      GE_ASSERT_SUCCESS(
          BuildFusedLayerKeys(members, fused_policy_tokens, body_offset_type, fused_l1_keys, fused_l2_keys));
      FusedLayerGroups fused_layers;
      GroupByFusedKey(fused_l1_keys, fused_layers.l1_leaders, fused_layers.l1_of);
      GroupByFusedKey(fused_l2_keys, fused_layers.l2_leaders, fused_layers.l2_of);
      fused_layers.l1_emitted.assign(fused_layers.l1_leaders.size(), false);
      fused_layers.l2_emitted.assign(fused_layers.l2_leaders.size(), false);
      // [policy 读 volatile 形态阈值] 见 SimtFusedNeedVolatilePolicy：栈帧随成员数、rank 与共享
      // 结构增长，只在"不禁止外提就逼近每线程栈预算"的形态上把 policy 读声明为 volatile。
      // ctx 指针字段带 volatile 时，头文件的 UB 解码入口按指针限定选 volatile 重载（字段读不得被
      // 提升出元素循环）。线程档取未裁剪的调度档位：两个位宽变体共用这一次判定，而 u64 变体的
      // 线程档在下方另裁到 1024；阈值随档位单调不增（档位越高开得越早，UT 逐格锁定），按未裁剪
      // 的档位判对被裁剪的变体偏保守。≥512 的档位在阈值表里同列。
      if (!fused_volatile_decided) {
        fused_volatile_policy =
            DecideSimtFusedVolatilePolicy(members, fused_group_of, fused_layers.l2_of, merge_info.max_thread_tier);
        fused_volatile_decided = true;
      }
      const char *fused_policy_qual = fused_volatile_policy ? "volatile " : "";
      // 热字段 input_axis_stride 的取值表达式：判为开时经 volatile 指针在循环内读，判为不开时用提升后的局部标量。
      const auto fused_stride_expr = [&fused_volatile_policy](const size_t m) {
        return fused_volatile_policy ? "context.policy" + std::to_string(m) + "->input_axis_stride"
                                     : "hoisted.input_axis_stride" + std::to_string(m);
      };
      // Phase 2：FusedCtx——N 路 input 指针 + 逐成员策略参数（常量驻留）+ context 张量。
      for (size_t k = 0UL; k < member_count; ++k) {
        ss << "  using FusedCase" << body_suffix << k << " = "
           << GetSimtCaseTag(members[k].policy, members[k].rank, members[k].axis, body_offset_type) << ";\n";
      }
      ss << "  struct FusedCtx" << body_suffix << " {\n";
      for (size_t k = 0UL; k < member_count; ++k) {
        ss << "    __gm__ " << members[k].dtype_name << " *in" << k << ";\n";
      }
      for (const auto &gm_tensor : context_tensors) {
        std::string dtype;
        GE_ASSERT_SUCCESS(Tensor::DtypeName(gm_tensor.dtype, dtype));
        if (gm_tensor.is_scalar) {
          ss << "    " << dtype << " " << kSimtValueNamePrefix << gm_tensor.value_tensor_id << ";\n";
        } else {
          // 字段名按 value_tensor_id（Load 输出 id）——与单 gather Context 定义及 evaluator
          // 引用（context.gm_<output id>）同源；初始化取值仍按 gm_tensor_id（Data 的内核
          // 参数名 global_N）。两者在调度器为 Load 输出分配独立 id 后必然不同，不可混用。
          ss << "    __gm__ " << dtype << " *" << kSimtGmFieldNamePrefix << gm_tensor.value_tensor_id << ";\n";
        }
      }
      // [SIMT 动态 shape 坐标分解] FusedBody 静态方法体内的运行期符号尺寸（t->ksN）字段；
      // 初始化序与下方 fctx 一致。
      for (size_t i = 0UL; i < fused_runtime_sizes.Entries().size(); ++i) {
        ss << "    uint64_t " << SimtRuntimeSizeRegistry::FieldName(i) << ";\n";
      }
      // [SIMT 动态 shape 坐标分解加速] 与 rt_size_N 一一配对的除法 magic/shift（热循环
      // UintDiv 消费；聚合初始化尾部零值，下方逐字段预算覆盖）——与单 gather Context
      // 的字段集对齐，此前缺失导致生成代码引用未声明成员。字段恒为 uint64：magic 按
      // 64 位公式预算，32 位 body 的除法回退在宽类型上求值后截断（wide_type，见
      // BuildSimtPerLoadIndexOffsetExpressions）——UintDiv 实参（宽类型被积元 +
      // magic/shift）类型必须一致。
      for (size_t i = 0UL; i < fused_runtime_sizes.Entries().size(); ++i) {
        ss << "    uint64_t " << SimtRuntimeSizeRegistry::MagicFieldName(i) << ";\n";
        ss << "    uint64_t " << SimtRuntimeSizeRegistry::ShiftFieldName(i) << ";\n";
      }
      // [u32 变体 32 位 magic] 32 位 body 的局部目标行写回除法走 32 位公式 magic/shift（三
      // 实参全 u32；64 位 mulhi 在 AIV 上是长序列且引发寄存器溢出）。仅 u32 变体发射，u64
      // 变体产物不变；聚合初始化尾部零值，下方逐字段预算覆盖。
      if (body_offset_type == "uint32_t") {
        for (size_t i = 0UL; i < fused_runtime_sizes.Entries().size(); ++i) {
          ss << "    uint32_t " << SimtRuntimeSizeRegistry::Magic32FieldName(i) << ";\n";
          ss << "    uint32_t " << SimtRuntimeSizeRegistry::Shift32FieldName(i) << ";\n";
        }
      }
      // Policy 对象存入 FusedCtx（向量侧每 tile 构造一次，热循环内只读）。
      // ctx 只带 __ubuf__ 指针字段：policy 数据落 UB，ctx 缩小到指针/标量级。
      // 指针的 volatile 限定按形态阈值选择：禁止外提时字段读不得被编译器提升出元素循环——被
      // 提升的常量以 spill 形式驻留每线程 SIMT 栈，是融合组栈帧随成员数增长的大头。
      for (size_t k = 0UL; k < member_count; ++k) {
        ss << "    " << fused_policy_qual << "__ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase"
           << body_suffix << k << ">::Policy *policy" << k << ";\n";
      }
      // [负索引支持] 每成员一份回绕尺寸：成员开关独立，仅开启的成员发射字段（尾部字段，
      // 聚合初始化不覆盖，下方逐字段赋值，与 policy 同法）。
      for (size_t k = 0UL; k < member_count; ++k) {
        if (members[k].negative_index_support || members[k].need_check_bound) {
          ss << "    uint64_t input_axis_size" << k << ";\n";
        }
      }
      ss << "  };\n";
      ss << "  FusedCtx" << body_suffix << " fctx" << body_suffix << " = {\n";
      for (size_t k = 0UL; k < member_count; ++k) {
        // offset 为线性元素偏移（与单 gather 路径同契约）：先转元素指针再相加，
        // 不得加在 GetPhyAddr() 的字节地址上。
        // 与单 gather 路径同形：( __gm__ T *)X.GetPhyAddr() + off —— 开头一个 "(" 转型，不在整体外加括号
        ss << "    (__gm__ " << members[k].dtype_name << " *)" << members[k].input_tensor->name << ".GetPhyAddr()"
           << (members[k].input_offset_expr.empty() ? "" : " + " + members[k].input_offset_expr) << ",\n";
      }
      for (const auto &gm_tensor : context_tensors) {
        std::string dtype;
        GE_ASSERT_SUCCESS(Tensor::DtypeName(gm_tensor.dtype, dtype));
        if (gm_tensor.is_scalar) {
          const Tensor *scalar = tpipe.GetTensor(gm_tensor.value_tensor_id);
          GE_ASSERT_NOTNULL(scalar, "IndirectLoad SIMT fused ScalarData tensor is missing.");
          ss << "    " << scalar->name << ",\n";
        } else {
          ss << "    (__gm__ " << dtype << " *)" << kGlobalTensorNamePrefix << gm_tensor.gm_tensor_id
             << ".GetPhyAddr(),\n";
        }
      }
      // [SIMT 动态 shape 坐标分解] 本作用域（kernel 函数内，t 可见）取 tiler 表达式初始化；
      // magic/shift 尾部零值初始化。
      for (size_t i = 0UL; i < fused_runtime_sizes.Entries().size(); ++i) {
        ss << "    static_cast<uint64_t>(" << fused_runtime_sizes.Entries()[i] << "),\n";
      }
      ss << "  };\n";
      // [SIMT 动态 shape 坐标分解加速] 聚合初始化后逐字段预算除法 magic（每 kernel 一次，
      // 几十 cycle），与单 gather GenerateSimtContextInitializer 的初始化序列一致（此处
      // fctx 为局部变量，经字段引用改写）；magic/shift 恒按 64 位公式预算（字段类型同）。
      for (size_t i = 0UL; i < fused_runtime_sizes.Entries().size(); ++i) {
        ss << "  AscendC::Internal::IndirectLoadGetUintDivMagicAndShift<uint64_t>(fctx" << body_suffix << "."
           << SimtRuntimeSizeRegistry::MagicFieldName(i) << ", fctx" << body_suffix << "."
           << SimtRuntimeSizeRegistry::ShiftFieldName(i) << ", static_cast<uint64_t>(fctx" << body_suffix << "."
           << SimtRuntimeSizeRegistry::FieldName(i) << "));\n";
      }
      // [u32 变体 32 位 magic] <uint32_t> 公式内部有 / divisor（u64 版本为比较/减法实现），
      // 除数须非零且无损落入 32 位域——与 post-Reduce 写回的 output_inner_div 口径一致：为 0
      // （空张量）以 1 代除，≥ 2^32 不预算（magic32/shift32 保持 0，此时 u32 body 被 guard
      // 排除或 actual_size=0 循环不执行，值不被消费）。FusedCtx 初始化在 use_u32 守卫之前
      // 无条件执行，保护不可省。
      if (body_offset_type == "uint32_t") {
        for (size_t i = 0UL; i < fused_runtime_sizes.Entries().size(); ++i) {
          const std::string ctx = "fctx" + body_suffix;
          ss << "  {\n";
          ss << "    const uint64_t div_size = " << ctx << "." << SimtRuntimeSizeRegistry::FieldName(i) << " != 0U ? "
             << ctx << "." << SimtRuntimeSizeRegistry::FieldName(i) << " : 1U;\n";
          ss << "    uint32_t magic32 = 0U;\n";
          ss << "    uint32_t shift32 = 0U;\n";
          ss << "    if ((div_size >> 32U) == 0U) {\n";
          ss << "      AscendC::Internal::IndirectLoadGetUintDivMagicAndShift<uint32_t>(magic32, shift32, "
                "static_cast<uint32_t>(div_size));\n";
          ss << "    }\n";
          ss << "    " << ctx << "." << SimtRuntimeSizeRegistry::Magic32FieldName(i) << " = magic32;\n";
          ss << "    " << ctx << "." << SimtRuntimeSizeRegistry::Shift32FieldName(i) << " = shift32;\n";
          ss << "  }\n";
        }
      }
      // Policy 构造一次，热循环内 FusedEval 只读。
      // MakePolicy 先在向量侧局部对象上算好，
      // 经 StorePolicyUb（u32 粒度，规避 u32 变体下 u64 视图错位读）落入 TBuf
      // 管理的 UB 缓冲（结构体整体赋值在 __ubuf__ 指针上被编译器禁止），ctx 持其
      // __ubuf__ 指针。TBuf 走 TPipe 预算管理，替代裸 __ubuf__ 静态数组
      // （裸数组计入 launch 期 kernel shared memory 检查，贴天花板核（TPipe 216KB）
      // 会 EE1017 拒发；TBuf 计入 TPipe 动态预算，由规划器统一记账）。
      // [P1-1 policy 区前导] TBuf 声明 / InitBuffer / MakePolicy / StorePolicyUb 全是 tile
      // 不变量，发到前导段 fused_policy_preamble（GenerateHoistedPreamble 取走、Loop 在循环
      // 嵌套之外每 kernel 发射一次），调用体只回填 __ubuf__ 指针：TPipe::InitBuffer 从单调
      // 游标切分 UB，逐 tile 调用形态下随调用体进 tile 循环会按迭代数重复消耗预算，而 tiling
      // 只扣一份。前导段位于 kernel 作用域，名字带 primary 节点标签以免多组同名冲突。
      // [S→V 可见性] 写（向量侧标量通路）与读（VF 线程）跨通路，不补显式
      // SetFlag/WaitFlag<HardEvent::S_V>：SASS 实测 async_invoke 对每次 VF 发射固定
      // 伴随 DSB（3/3 发射点前置），VF 传参中转区（scalar 写 UB→VF 线程读）
      // 同机制生产验证，本写在全部发射之前、同被覆盖。若出现融合组静默精度错值优先复查此处。
      {
        // [共享解码] 按组发射：一组一份 TBuf/MakePolicy/StorePolicyUb（类型与参数取
        // 组首成员的 CaseTag/参数串），名字以组号 g 区分——无共享时 g==k。
        // [TBuf 预算契约] 每 TBuf 恒 sizeof(Policy)（kernel 不读任何 tiling 字段做 TBuf 尺寸：
        // 历史 fused_pol_size "写顶层/读子结构从未对上"，已随字段移除，tiling ABI 回基线）。
        // 全图实配 = Σ变体 Σ组 sizeof ≤ 预留 merge_info.policy_ub_reserve_bytes
        // （调度侧按成员策略布局给的上界；候选内按 IL 节点名去重、跨候选取 max；torch 路径的
        // tiling 入口在 GetResLimit 之后从 UB 上限扣减，GE 路径不扣——水平融合只属于
        // torch 后端），变体循环后断言兜底。
        for (size_t g = 0UL; g < fused_group_leaders.size(); ++g) {
          const size_t l = fused_group_leaders[g];
          const std::string policy_name = body_suffix + std::to_string(g) + fused_policy_name_suffix;
          const std::string policy_case =
              "AscendC::Internal::IndirectLoadSimtCaseSelector<FusedPolicyCase" + policy_name + ">";
          const std::string policy_type = policy_case + "::Policy";
          fused_policy_preamble << "  using FusedPolicyCase" << policy_name << " = " << fused_case_tags[l] << ";\n";
          fused_policy_preamble << "  AscendC::TBuf<AscendC::TPosition::VECCALC> fused_pol_tbuf" << policy_name
                                << ";\n";
          fused_policy_preamble << "  tpipe.InitBuffer(fused_pol_tbuf" << policy_name
                                << ", static_cast<uint32_t>(sizeof(" << policy_type << ")));\n";
          fused_policy_preamble << "  AscendC::LocalTensor<uint8_t> fused_pol_lt" << policy_name << " = fused_pol_tbuf"
                                << policy_name << ".Get<uint8_t>();\n";
          fused_policy_preamble << "  __ubuf__ " << policy_type << " *fused_pol_ub" << policy_name << " = (__ubuf__ "
                                << policy_type << " *)fused_pol_lt" << policy_name << ".GetPhyAddr();\n";
          // [params 剥离] 不引用 fctx.paramsK（已从 FusedCtx 移除），改为直接构造临时
          // Params 聚合初始化（向量侧本地值，VF 侧不可见）；组共享时全组一份。
          fused_policy_preamble << "  const " << policy_type << " fused_pol_v" << policy_name << " = " << policy_case
                                << "::MakePolicy({" << fused_policy_params[l] << "});\n";
          fused_policy_preamble << "  AscendC::Internal::IndirectLoadSimtStorePolicyUb(fused_pol_ub" << policy_name
                                << ", fused_pol_v" << policy_name << ");\n";
          // 兜底公式漂移：逐 case 布局（SimtFusedPolicyBytes/SimtFusedParamsBytes 与调度侧
          // 预留同源），Policy/Params 布局改动会在此报错（组首成员代表全组）。
          const size_t policy_bytes =
              SimtFusedPolicyBytes(members[l].policy.policy, members[l].rank, fused_offset_size);
          fused_policy_tbuf_bytes += policy_bytes;
          fused_policy_preamble << "  static_assert(sizeof(" << policy_type << ") == " << policy_bytes
                                << "UL, \"policy size drifted from the seq-V2 estimate model\");\n";
          fused_policy_preamble << "  static_assert(sizeof(AscendC::IndirectLoadSimtParams<FusedPolicyCase"
                                << policy_name << ">) == "
                                << SimtFusedParamsBytes(members[l].policy.policy, members[l].rank, fused_offset_size)
                                << "UL, \"params size drifted from the seq-V2 estimate model\");\n";
        }
        // 逐成员 policy 指针回填：组内成员同指该组 UB 对象（类型按各自 FusedCaseK 转换，
        // 布局由分组键保证一致）。
        for (size_t k = 0UL; k < member_count; ++k) {
          ss << "  fctx" << body_suffix << ".policy" << k << " = (" << fused_policy_qual
             << "__ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase" << body_suffix << k
             << ">::Policy *)fused_pol_ub" << body_suffix << fused_group_of[k] << fused_policy_name_suffix << ";\n";
        }
      }
      // [负索引支持] 成员回绕尺寸：恒取该成员输入张量 gather 轴逻辑 size（不能取 max 或
      // stride），动态 shape 下为运行期表达式；成员开关关闭时不发射（字段与赋值均无）。
      for (size_t k = 0UL; k < member_count; ++k) {
        if (members[k].negative_index_support || members[k].need_check_bound) {
          const size_t member_axis_pos = static_cast<size_t>(members[k].axis);
          GE_ASSERT_TRUE(member_axis_pos < members[k].logical_view.input.sizes.size(),
                         "IndirectLoad fused member[%zu] axis is out of range.", k);
          ss << "  fctx" << body_suffix << ".input_axis_size" << k << " = static_cast<uint64_t>("
             << tpipe.tiler.Size(members[k].logical_view.input.sizes[member_axis_pos]) << ");\n";
        }
      }
      // Phase 3：FusedBody。线程档上限 = schedule 侧发射计划的单一真值源结果
      // （merge_info.max_thread_tier，模型与 demand 见 PlanSimtEmission）与 offset 位宽
      // 门槛取小。
      // [单一真值源] 此处仅做平台上限裁剪，禁止重算 demand——重算（尤其用旧 sum 公式）
      // 会把峰值模型提升的档位静默压回。
      // [P2c] 该 min 在当前 demand 模型下无实际约束：IL 融合组的结构项下界为
      // base 24 + 3N + max(addr, 3×chain) ≥ 33 > 32 ⟹ SimtFusedThreadTier ≤ 512 < 1024，
      // 两个分支恒等——u32 变体拿不到 2048，是"解除 64 位门槛"的防御性语义而非性能收益，
      // 勿在收益描述中引用。若未来 demand 模型细化使 tier 可达 2048，该门槛自动生效。
      // 这里的裁剪只收紧 u64 变体的线程档，不参与 policy 读 volatile 的判定：判定在循环上方按未裁剪
      // 的 merge_info.max_thread_tier 做一次（档位越高阈值越小，未裁剪即两者里更保护的那一档）。
      uint32_t max_thread_tier = merge_info.max_thread_tier;
      if (body_offset_type != "uint32_t") {
        max_thread_tier = std::min(max_thread_tier, 1024U);
      }
      if (fused_variants.size() == 1U) {
        emitted_thread_cap = max_thread_tier;
      }
      ss << "  struct FusedBody" << body_suffix << " {\n";
      ss << "    using OffsetType = " << body_offset_type << ";\n";
      // FusedBody 是函数内局部类——C++ 禁止局部类静态数据成员，枚举常量合法且为编译期
      // 常量（API 侧按 FusedBody::kMaxThreadTier 常量消费，语义等价）。
      ss << "    enum : uint32_t { kMaxThreadTier = " << max_thread_tier << "U };\n";
      // kUsesInputAxis 通过枚举下沉到 FusedBody（局部类禁止 static 数据成员）。
      for (size_t k = 0; k < member_count; ++k) {
        ss << "    enum : uint8_t { uses_input_axis" << k
           << " = AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase" << body_suffix << k
           << ">::Policy::kUsesInputAxis ? 1 : 0 };\n";
      }
      if (merge_info.register_merge) {
        ss << "    struct OutputTargets {";
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          std::string dtype;
          GE_ASSERT_SUCCESS(Tensor::DtypeName(merge_chains[i].dtype, dtype));
          ss << " __gm__ " << dtype << " *out" << i << ";";
        }
        ss << " };\n";
        ss << "    struct OutputPack {";
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          std::string dtype;
          GE_ASSERT_SUCCESS(Tensor::DtypeName(merge_chains[i].dtype, dtype));
          ss << " " << dtype << " out" << i << ";";
        }
        ss << " };\n";
      } else {
        ss << "    struct OutputTargets {";
        for (size_t k = 0; k < member_count; ++k) {
          ss << " __ubuf__ " << members[k].dtype_name << " *val" << k << ";";
        }
        ss << " };\n";
        ss << "    struct OutputPack {";
        for (size_t k = 0; k < member_count; ++k) {
          ss << " " << members[k].dtype_name << " v" << k << ";";
        }
        ss << " };\n";
      }
      // [seq-V2 LICM] 判为不开时手动提升热字段（生成文本与改动前逐字节相同）；判为开时 policy 指针
      // 带 volatile，热字段在循环内重读（见形态阈值）。
      EmitFusedHoistedPolicy(ss, member_count, body_suffix, fused_group_leaders, fused_group_of,
                             !fused_volatile_policy);
      ss << "    __simt_callee__ __aicore__ inline static OutputPack FusedEval(OffsetType output_index, "
            "const FusedCtx"
         << body_suffix << "& context" << (fused_volatile_policy ? "" : ", const HoistedPolicy &hoisted") << ") {\n";
      ss << "      // simt fused policy volatile: " << (fused_volatile_policy ? 1 : 0) << "\n";
      ss << "      OutputPack out;\n";
      // [分层共享·嵌套发射] 六种策略全覆盖：层1（坐标分解）与层2（index_offset）变量在首次进入所属
      // 子树时声明、末次使用止于该子树末，成员块按嵌套序发射（见 BuildFusedEvalOrder）；层3
      // （input_base——只依赖 input 视图）逐全组一次，成员块内发射。index_offset 即 output_index 的策略
      // （structured 三档、kRecursive）没有层2。
      const std::vector<size_t> fused_eval_order = BuildFusedEvalOrder(fused_layers, fused_group_leaders);
      // [共享解码] 按组求值：组首成员做地址分解（层3 input_base + index 链 + 负索引回绕 + stride
      // 乘加），组内其余成员仅按各自 in 基址复用组首 input_offset 取数。
      for (const size_t u : fused_eval_order) {
        const size_t k = fused_group_leaders[u];
        EmitFusedStagedDecodeDecls(ss, k, body_offset_type, members, fused_layers);
        for (size_t m = 0UL; m < member_count; ++m) {
          if (fused_group_of[m] == u) {
            ss << "      " << members[m].dtype_name << " value" << m << ";\n";
          }
        }
        ss << "      {\n";
        // 层3：input_base 逐全组一次（input 视图），共用层1/层2 变量；index 链基址变量名 = 层2 共享
        // 变量（index_offset{g2}），index_offset 即 output_index 的策略直接用 output_index。
        const bool structured = SimtMemberIsStructured(members[k]);
        ss << "        const " << body_offset_type << " input_base" << k << " = AscendC::Internal::IndirectLoadSimt"
           << (structured ? "InputBaseFromOuterInnerUb" : "InputBaseFromCoordsUb") << "(context.policy" << k
           << ", coords" << fused_layers.l1_of[k] << ");\n";
        const std::string fused_index_offset_name = SimtMemberUsesOutputIndexOffset(members[k])
                                                        ? "output_index"
                                                        : "index_offset" + std::to_string(fused_layers.l2_of[k]);
        SimtLoadMetadataMap load_map;
        for (const auto &load : members[k].index_loads) {
          load_map.emplace(load.node_name, load);
        }
        std::map<ascir::TensorId, std::string> index_values;
        SimtLoadIndexOffsetExpressions index_offsets;
        GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(
            members[k].logical_view, members[k].index_nodes, load_map, tpipe, body_offset_type, "output_index",
            fused_index_offset_name, false, -1L, fused_runtime_sizes, index_offsets, ss));
        GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(members[k].index_nodes, load_map, &index_offsets,
                                                 members[k].logical_view, fused_index_offset_name, "output_index",
                                                 tpipe, fused_runtime_sizes, body_offset_type, index_values, ss));
        const auto index_result = index_values.find(members[k].index_result_tensor_id);
        GE_ASSERT_TRUE(index_result != index_values.end(), "Fused member[%zu] index result tensor has no scalar value.",
                       k);
        EmitFusedIndex(ss, k, index_result->second, members[k].negative_index_support, members[k].need_check_bound);
        ss << "        OffsetType input_offset" << k << " = input_base" << k << ";\n";
        ss << "        if constexpr (uses_input_axis" << k << ") {\n";
        ss << "          input_offset" << k << " += idx" << k << " * static_cast<OffsetType>(" << fused_stride_expr(k)
           << ");\n";
        ss << "        }\n";
        ss << "        value" << k << " = context.in" << k << "[input_offset" << k << "];\n";
        // [共享解码] 组内其余成员按 index 张量是否同源分两型：同张量——地址逐字节相同，
        // 直接复用组首 input_offset；异张量（同视图几何）——共用组首 index_offset 与
        // input_base/stride（policy 字段的主体 = magic/shift + output/input 几何，与 index
        // 内容无关），各读各的 idx 值（per-element 单次 GM 读）后各乘共享 stride。
        for (size_t m = 0UL; m < member_count; ++m) {
          if (m == k || fused_group_of[m] != u) {
            continue;
          }
          if (members[m].index_result_tensor_id == members[k].index_result_tensor_id) {
            ss << "        value" << m << " = context.in" << m << "[input_offset" << k << "];\n";
            continue;
          }
          SimtLoadMetadataMap follow_load_map;
          for (const auto &load : members[m].index_loads) {
            follow_load_map.emplace(load.node_name, load);
          }
          std::map<ascir::TensorId, std::string> follow_index_values;
          SimtLoadIndexOffsetExpressions follow_index_offsets;
          GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(
              members[m].logical_view, members[m].index_nodes, follow_load_map, tpipe, body_offset_type, "output_index",
              fused_index_offset_name, false, -1L, fused_runtime_sizes, follow_index_offsets, ss));
          GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(members[m].index_nodes, follow_load_map, &follow_index_offsets,
                                                   members[m].logical_view, fused_index_offset_name, "output_index",
                                                   tpipe, fused_runtime_sizes, body_offset_type, follow_index_values,
                                                   ss));
          const auto follow_index_result = follow_index_values.find(members[m].index_result_tensor_id);
          GE_ASSERT_TRUE(follow_index_result != follow_index_values.end(),
                         "Fused member[%zu] index result tensor has no scalar value.", m);
          EmitFusedIndex(ss, m, follow_index_result->second, members[m].negative_index_support,
                         members[m].need_check_bound);
          ss << "        OffsetType input_offset" << m << " = input_base" << k << ";\n";
          ss << "        if constexpr (uses_input_axis" << m << ") {\n";
          ss << "          input_offset" << m << " += idx" << m << " * static_cast<OffsetType>(" << fused_stride_expr(m)
             << ");\n";
          ss << "        }\n";
          ss << "        value" << m << " = context.in" << m << "[input_offset" << m << "];\n";
        }
        ss << "      }\n";
      }
      if (merge_info.register_merge) {
        // L2：N 个 value 为种子，发射列表（归并树 + side 链 + side load，图拓扑序）按序折叠
        // （EmitSimtEvaluatorNodes：任意 element-wise 算子经各自 V2 标量表达式发射，操作数按
        // 输入序——不可交换算子语义正确）。side GM load 经 use_logical_offset 坐标折叠寻址
        // （BuildSimtPerLoadIndexOffsetExpressions，与单 gather Outputs() 同构——strided/行广播/
        // 视图匹配 index 的 ② 形态由物理 view 承载正确寻址）。
        std::map<ascir::TensorId, std::string> merge_values;
        for (size_t k = 0; k < member_count; ++k) {
          merge_values[members[k].value_tensor_id] = "value" + std::to_string(k);
        }
        SimtLoadIndexOffsetExpressions merge_offsets;
        GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(
            members.front().logical_view, emission_nodes, merge_load_map, tpipe, body_offset_type, "output_index",
            "output_index", false, -1L, fused_runtime_sizes, merge_offsets, ss));
        GE_ASSERT_SUCCESS(EmitSimtEvaluatorNodes(emission_nodes, merge_load_map, &merge_offsets,
                                                 members.front().logical_view, "output_index", "output_index", tpipe,
                                                 fused_runtime_sizes, body_offset_type, merge_values, ss));
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          const auto chain_result = merge_values.find(merge_chains[i].result_tensor_id);
          GE_ASSERT_TRUE(chain_result != merge_values.end(),
                         "Fused merge chain[%zu] result tensor has no scalar value.", i);
          ss << "      out.out" << i << " = " << chain_result->second << ";\n";
        }
      } else {
        for (size_t k = 0; k < member_count; ++k) {
          ss << "      out.v" << k << " = value" << k << ";\n";
        }
      }
      ss << "      return out;\n";
      ss << "    }\n";
      ss << "    __simt_callee__ __aicore__ inline static void Store(const OutputTargets& t, OffsetType "
            "output_index, "
            "OffsetType local_index, const FusedCtx"
         << body_suffix << "& context, const OutputPack& o) {\n";
      if (merge_info.register_merge) {
        // [strided GM 目标寻址] 复用单 gather 的目标偏移表达式（BuildSimtStoreTargetOffsetExpr）：
        // 稠密零偏移目标退化为 output_index（行为不变）；cat 等非连续输出视图（目标行距 !=
        // 逻辑稠密行距）按目标 strides/offset 坐标分解铺排，修复 flat 连续写导致的
        // 行号漂移（读写错位）。坐标表逐变体独立，store_coord_N 命名不跨变体冲突。
        std::map<std::pair<size_t, std::string>, std::string> store_coordinates;
        std::vector<std::string> merge_store_exprs(merge_chains.size());
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          merge_store_exprs[i] =
              BuildSimtStoreTargetOffsetExpr(merge_store_chains[i], members.front().logical_view, tpipe,
                                             body_offset_type, fused_runtime_sizes, store_coordinates, ss);
        }
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          ss << "      t.out" << i << "[" << merge_store_exprs[i] << "] = o.out" << i << ";\n";
        }
      } else {
        // L3：成员 value 的 UB 局部目标写回行距按调度后视图生成（与单 gather 同一
        // helper）：紧凑视图写 local_index，对齐视图（共享 AR Reduce 消费链）按实际
        // 行 stride 写回；解析失败按组是否有下游 Reduce 回退对齐/packed。inner/空判定
        // 逐成员取自身 logical_view（与上方空跑登记同参，注册表条目一致）。
        for (size_t k = 0; k < member_count; ++k) {
          if (members[k].logical_view.output.sizes.empty()) {
            ss << "      t.val" << k << "[local_index] = o.v" << k << ";\n";
            continue;
          }
          GE_ASSERT_NOTNULL(members[k].ub_target, "IndirectLoad fused member[%zu] UB target is missing.", k);
          std::string write_index;
          GE_ASSERT_SUCCESS(BuildSimtLocalRowWriteIndex(
              members[k].ub_target, members[k].logical_view.output.sizes.back(), members[k].dtype_name, tpipe,
              body_offset_type, fused_prefer_aligned_fallback, fused_runtime_sizes, write_index));
          ss << "      t.val" << k << "[" << write_index << "] = o.v" << k << ";\n";
        }
      }
      ss << "    }\n";
      ss << "  };\n";
      // Phase 4（变体循环内）：OutputTargets 初始化 + actual_size/output_offset（按变体宽度）。
      // actual_size/output_offset 语义对齐单 gather：L2（GM 直出）= loop size 与 block 偏移；
      // L3（UB 局部目标）= tile 元素计数与 tile 基址偏移（Store 仅用 local_index，基址供
      // index 链 GM load 寻址）。
      ss << "  FusedBody" << body_suffix << "::OutputTargets ftgt" << body_suffix << " = {";
      if (merge_info.register_merge) {
        for (size_t i = 0; i < merge_chains.size(); ++i) {
          std::string dtype;
          GE_ASSERT_SUCCESS(Tensor::DtypeName(merge_chains[i].dtype, dtype));
          if (i != 0) {
            ss << ", ";
          }
          ss << "(__gm__ " << dtype << " *)" << kGlobalTensorNamePrefix << merge_chains[i].target_tensor_id
             << ".GetPhyAddr()";
        }
      } else {
        for (size_t k = 0; k < member_count; ++k) {
          if (k != 0) {
            ss << ", ";
          }
          ss << "(__ubuf__ " << members[k].dtype_name << " *)" << members[k].ub_target->name << ".GetPhyAddr()";
        }
      }
      ss << "};\n";
      std::string fused_actual_size_expr;
      std::string fused_output_offset_expr;
      // 寄存器归并（L2）由 evaluator 折叠整链并直写输出，按整核一次调用；
      // UB 归并（L3，含无共享 Reduce）成员 value 只驻留单 tile 的 UB 目标，必须逐 tile 调用，
      // 否则整核 local_index 空间与 tile 目标错位。
      if (merge_info.register_merge) {
        fused_actual_size_expr = outer_tb_var + "_loop_size";
        fused_output_offset_expr = "static_cast<" + body_offset_type + ">(block_dim_offset)";
      } else {
        const Tensor *value_tensor = tpipe.GetTensor(members.front().value_tensor_id);
        GE_ASSERT_NOTNULL(value_tensor, "IndirectLoad SIMT fused value tensor is missing.");
        af::Expression local_element_count;
        GE_ASSERT_SUCCESS(CalcVectorizedElementCount(*value_tensor, local_element_count));
        fused_full_size = local_element_count;
        const std::string local_tile_size_expr = tpipe.tiler.Size(local_element_count);
        fused_actual_size_expr = tpipe.tiler.ActualSize(local_element_count);
        fused_output_offset_expr = "(static_cast<" + body_offset_type + ">(block_dim_offset) + static_cast<" +
                                   body_offset_type + ">(" + outer_tb_var + ")) * " +
                                   PromoteSizeExpr(local_tile_size_expr, body_offset_type);
      }
      fused_variant_size_offset.emplace_back(fused_actual_size_expr, fused_output_offset_expr);
    }
    // [P1-2 预算契约] 实配 policy 区 ≤ 预留（调度侧按成员策略布局给的上界，同一公式；torch 路径的
    // tiling 入口从 UB 上限扣减这份预留）。超限即显性失败，不再静默越出规划预算。
    GE_ASSERT_TRUE(fused_policy_tbuf_bytes <= merge_info.policy_ub_reserve_bytes,
                   "IndirectLoad SIMT fused policy region[%zuB] of node[%s] exceeds the schedule-side UB "
                   "reserve[%uB].",
                   fused_policy_tbuf_bytes, node_name.c_str(), merge_info.policy_ub_reserve_bytes);
    hoisted_policy = fused_policy_preamble.str();
    // 调用点（变体循环外）：单变体直接调用（产物与历史一致）；双变体按运行期 guard
    // 现场选宽——[真偏移上界] 与单 gather 双发同法（物理跨度 Σ(size_i−1)×stride_i，
    // 对 padded 视图同样严格成立）：逐成员 input/index + 共享 output 视图全量检查。
    // GM store 链与 output 视图共享坐标空间（output_index 直写），output 跨度即覆盖；
    // L3 UB 局部目标不经 GM 偏移。guard 表达式 emit 进设备侧 kernel 体，每次 launch
    // 求值一次（非每元素），乘加开销可忽略；设备侧无日志机制，判负不发射诊断。
    if (fused_dual_eligible) {
      // [跨度上界依赖] 同单 gather physical_span_bound：依赖 ClassifyTensorDim 对负
      // stride 已判 kIllegal、无法到达此处（上游布局校验拒绝），不再重复检查。
      const auto fused_span_bound = [](const ascgen_utils::indirect_load::LogicalTensorView &view) {
        af::Expression bound = af::ops::Zero;
        for (size_t dim = 0UL; dim < view.sizes.size(); ++dim) {
          bound = bound + (view.sizes[dim] - af::sym::kSymbolOne) * view.strides[dim];
        }
        return bound;
      };
      // [guard 拼接] 收集条件 + join：不再使用「前项尾分隔/后项头分隔」的手工拼接
      // （历史 P0：成员循环尾缀 && 叠加归并链头缀 && 产生双 && ，链项与 output 项之间
      // 缺运算符 )( ——UT 存在性断言拦不住）。逐项独立成串，join 保证每对条件间恰好
      // 一个分隔符，无从产生悬空/重复。
      std::vector<std::string> fused_conds;
      for (size_t k = 0UL; k < member_count; ++k) {
        fused_conds.emplace_back(
            "(static_cast<uint64_t>(" +
            PromoteSizeExpr(tpipe.tiler.Size(fused_span_bound(members[k].logical_view.input)), "uint64_t") +
            ") <= 0x7FFFFFFFULL)");
        fused_conds.emplace_back(
            "(static_cast<uint64_t>(" +
            PromoteSizeExpr(tpipe.tiler.Size(fused_span_bound(members[k].logical_view.index)), "uint64_t") +
            ") <= 0x7FFFFFFFULL)");
      }
      if (merge_info.register_merge) {
        // [P2b·多归并链放开] 与单 gather 同法：L2 直写按 output_index 寻址
        // （t.outN[output_index]，既有假设 target 视图与 output 共享坐标空间），
        // output 跨度覆盖之外再逐链核 target 视图跨度——防御性对齐单 gather 的
        // per-chain guard，覆盖 slice-strided 目标偏移不受视图跨度约束的形态。
        for (const auto &merge_chain : merge_chains) {
          af::Expression chain_bound = merge_chain.target_offset;
          for (size_t dim = 0UL; dim < merge_chain.target_sizes.size(); ++dim) {
            chain_bound =
                chain_bound + (merge_chain.target_sizes[dim] - af::sym::kSymbolOne) * merge_chain.target_strides[dim];
          }
          fused_conds.emplace_back("(static_cast<uint64_t>(" +
                                   PromoteSizeExpr(tpipe.tiler.Size(chain_bound), "uint64_t") + ") <= 0x7FFFFFFFULL)");
        }
      }
      fused_conds.emplace_back(
          "(static_cast<uint64_t>(" +
          PromoteSizeExpr(tpipe.tiler.Size(fused_span_bound(members.front().logical_view.output)), "uint64_t") +
          ") <= 0x7FFFFFFFULL)");
      std::string fused_guard_text;
      for (size_t cond_index = 0UL; cond_index < fused_conds.size(); ++cond_index) {
        if (cond_index != 0UL) {
          fused_guard_text += " && ";
        }
        fused_guard_text += fused_conds[cond_index];
      }
      ss << "  const bool indirect_load_simt_fused_use_u32 = " << fused_guard_text << ";\n";
      ss << "  if (indirect_load_simt_fused_use_u32) {\n";
      ss << "    AscendC::IndirectLoadSimtFused<FusedBody_u32>(ftgt_u32, fctx_u32, static_cast<uint32_t>("
         << fused_variant_size_offset[1UL].first << "), " << fused_variant_size_offset[1UL].second << ");\n";
      ss << "  } else {\n";
      ss << "    AscendC::IndirectLoadSimtFused<FusedBody_u64>(ftgt_u64, fctx_u64, static_cast<uint32_t>("
         << fused_variant_size_offset[0UL].first << "), " << fused_variant_size_offset[0UL].second << ");\n";
      ss << "  }\n";
    } else {
      ss << "  AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx, static_cast<uint32_t>("
         << fused_variant_size_offset.front().first << "), " << fused_variant_size_offset.front().second << ");\n";
    }
    ss << "}\n";
    result = ss.str();
    // The preamble pass discards this invocation. Only Generate records an emitted call.
    if (!record_emitted_call) {
      return af::SUCCESS;
    }
    auto call = MakeIndirectLoadCall(logical_view_, template_id_, axis_, outer_axis_);
    call.simt = simt_policy_;
    call.uses_dual_offset = fused_dual_eligible;
    call.max_thread_tier = emitted_thread_cap;
    call.size_kind = merge_info.register_merge ? IndirectLoadCall::SizeKind::kBlockInnerExtent
                                               : IndirectLoadCall::SizeKind::kTensorActualSize;
    call.full_size = fused_full_size;
    call.writes_ub = !merge_info.register_merge;
    for (size_t k = 0; k < member_count; ++k) {
      call.fused_members.push_back({member_names[k], members[k].axis, members[k].policy, members[k].logical_view,
                                    members[k].index_nodes.size()});
    }
    RecordIndirectLoadCall(node, std::move(call));
    for (const auto &name : member_names) {
      if (name == node->GetName()) {
        continue;
      }
      const auto member = node_map.find(name);
      if (member != node_map.end()) {
        if (const auto params = ascir_param::GetIndirectLoadNodeParams(member->second); params != nullptr) {
          params->owner = node->GetName();
        }
      }
    }
    return af::SUCCESS;
  }
  ss << "// IndirectLoad SIMT" << std::endl;
  ss << "{" << std::endl;
  // [SIMT gather 基址视图偏移透传] x1 生产链的 direct-GM 边界 Load 是 skips_api_emit
  // 节点：接线层把 IL 输入穿透成 Data 裸张量，CompleteInputDataTensorAttrs 只拷视图
  // 不拷 offset——前端编码在 Load.ir_attr.offset 的视图基址（如 index_select(split(x))
  // 的行窗口偏移）被整体丢弃，gather 取错数据行。契约 = gather 物理地址 =
  // data + offset + index×strides（offset 为线性元素偏移，与视图轴方向无关）。
  // 此处沿 skips_api_emit 单输入链回溯（与 ResolveFusedMemberInputTensor 同法：Load
  // 前的 Transpose/Broadcast 是纯视图变换，不影响基址语义）读回 offset 合成进
  // input_ptr；缺省或为 0 时后缀为空，产物与现状逐字节一致。
  std::string input_base_offset;
  {
    af::AscNodePtr producer = node == nullptr ? nullptr
                                              : ascgen_utils::indirect_load::GetInputProducer(
                                                    node, ascgen_utils::indirect_load::kInputTensorIndex);
    while (producer != nullptr && !af::ops::IsOps<af::ascir_op::Load>(producer) &&
           !af::ops::IsOps<af::ascir_op::Data>(producer) &&
           ascgen_utils::indirect_load::GetTemplateBehavior(producer).skips_api_emit &&
           producer->inputs().size() == 1UL) {
      producer = ascgen_utils::indirect_load::GetInputProducer(producer, 0UL);
    }
    af::Expression load_offset = af::ops::Zero;
    if (producer != nullptr && af::ops::IsOps<af::ascir_op::Load>(producer) && producer->attr.ir_attr != nullptr) {
      (void)producer->attr.ir_attr->GetAttrValue("offset", load_offset);
    }
    const std::string load_offset_expr = tpipe.tiler.Size(load_offset);
    if (af::SymbolicUtils::StaticCheckEq(load_offset, af::ops::Zero) != af::TriBool::kTrue &&
        !load_offset_expr.empty()) {
      input_base_offset = " + " + PromoteSizeExpr(load_offset_expr, "uint64_t");
    }
  }
  ss << "  __gm__ " << input_dtype << " *input_ptr = (__gm__ " << input_dtype << " *)" << input << ".GetPhyAddr()"
     << input_base_offset << ";" << std::endl;
  std::string output_inner_size_expr;
  std::string idx_table_expr;
  std::string idx_base_expr;
  std::string idx_row_stride_expr;
  if (UseRuntimeOutputInnerSize(has_post_reduce_, logical_view_)) {
    output_inner_size_expr = "static_cast<uint64_t>(" + tpipe.tiler.Size(logical_view_.output.sizes.back()) + ")";
  }
  if (use_prepass) {
    // local target 分配提升到 Context 之前：索引表基址需先于 Context 就位。
    GE_ASSERT_SUCCESS(GenerateSimtLocalTargetAlloc(tpipe, ss));
    const auto local_chain = std::find_if(output_chains_.begin(), output_chains_.end(),
                                          [](const SimtOutputChain &chain) { return chain.local_target; });
    GE_ASSERT_TRUE(local_chain != output_chains_.end(), "IndirectLoad SIMT post Reduce local output is missing.");
    const Tensor *local_target = tpipe.GetTensor(local_chain->target_tensor_id);
    GE_ASSERT_NOTNULL(local_target, "IndirectLoad SIMT post Reduce local target is missing.");
    const Tensor *value_tensor = tpipe.GetTensor(simt_value_tensor_id_);
    GE_ASSERT_NOTNULL(value_tensor, "IndirectLoad SIMT value tensor is missing.");
    af::Expression local_element_count;
    GE_ASSERT_SUCCESS(CalcVectorizedElementCount(*value_tensor, local_element_count));
    const std::string local_tile_size_expr = tpipe.tiler.Size(local_element_count);
    const uint32_t dtype_size = static_cast<uint32_t>(af::GetSizeByDataType(value_tensor->dtype));
    idx_table_expr = "(__ubuf__ int32_t *)" + local_target->name + ".GetPhyAddr()";
    idx_base_expr = "(static_cast<" + offset_type + ">(block_dim_offset) + static_cast<" + offset_type + ">(" +
                    outer_tb_var + ")) * " + PromoteSizeExpr(local_tile_size_expr, offset_type);
    idx_row_stride_expr =
        PromoteSizeExpr(tpipe.tiler.Size(af::sym::Align(prepass_plan.inner_size, 32U / dtype_size)), offset_type);
  }
  // [SIMT 动态 shape 坐标分解] 与 GenerateFuncDefinition 同参同序重算（纯函数性输入，
  // 两处结果一致），Context 初始化在本作用域（kernel 函数内，t 可见）取 tiler 表达式。
  std::vector<std::string> runtime_size_exprs;
  {
    std::string index_dtype;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(index_dtype_, index_dtype));
    std::string collect_idx_inner;
    runtime_size_exprs = CollectSimtRuntimeSizeExprs(input_dtype, index_dtype, offset_type, tpipe, use_prepass,
                                                     prepass_plan, collect_idx_inner);
  }
  std::string output_inner_dtype;
  if (!output_inner_size_expr.empty()) {
    const auto local_chain = std::find_if(output_chains_.begin(), output_chains_.end(),
                                          [](const SimtOutputChain &chain) { return chain.local_target; });
    GE_ASSERT_TRUE(local_chain != output_chains_.end(), "IndirectLoad SIMT post Reduce local output is missing.");
    GE_ASSERT_SUCCESS(Tensor::DtypeName(local_chain->dtype, output_inner_dtype));
  }
  // [负索引支持] 回绕尺寸：输入张量在 gather 轴上的逻辑 size（不能取 max 或 stride），
  // 动态 shape 下为运行期表达式；开关关闭时置空，Context 布局与初始化均保持现状。
  std::string input_axis_size_expr;
  if (negative_index_support_ || need_check_bound_) {
    const size_t axis_pos = static_cast<size_t>(axis_);
    GE_ASSERT_TRUE(axis_pos < logical_view_.input.sizes.size(), "IndirectLoad SIMT axis is out of range, node[%s].",
                   node_name.c_str());
    input_axis_size_expr = "static_cast<uint64_t>(" + tpipe.tiler.Size(logical_view_.input.sizes[axis_pos]) + ")";
  }
  GE_ASSERT_SUCCESS(GenerateSimtContextInitializer(
      context_name, simt_gm_tensors_, tpipe, output_inner_size_expr, output_inner_dtype, idx_table_expr, idx_base_expr,
      idx_row_stride_expr, runtime_size_exprs, input_axis_size_expr, offset_type, ss));
  auto call = MakeIndirectLoadCall(logical_view_, template_id_, axis_, outer_axis_);
  call.simt = simt_policy_;
  GE_ASSERT_SUCCESS(
      GenerateSimtInvocation(tpipe, input_dtype, outer_tb_var, use_prepass ? &prepass_plan : nullptr, call, ss));
  if (call.size_kind == IndirectLoadCall::SizeKind::kBlockInnerExtent) {
    call.full_size = block_inner->size;
  } else if (call.size_kind == IndirectLoadCall::SizeKind::kGroupedElements) {
    // The emitted loop-size operand is in groups, whereas the API consumes elements.
    call.full_size = block_inner->size * ge::Symbol(call.tile_group_elements);
  }
  // This fact uses exactly the predicate that emits kSimtOutputIdentity.
  call.is_simt_identity_gather =
      HasSimtIdentityOutput(output_chains_, logical_view_.output, output_nodes_, simt_value_tensor_id_);
  // Match the generated Body predicates used by IndirectLoadSimtEmbeddingMteEligible.
  call.simt_embedding_mte_body_eligible =
      simt_policy_.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding && !call.writes_ub &&
      CanGenerateAicoreIndexEvaluator(index_nodes_, simt_index_loads_) && call.is_simt_identity_gather &&
      output_chains_.front().dtype == node->inputs[0].attr.dtype;

  const bool one_index_load = index_nodes_.size() == 1U && simt_index_loads_.size() == 1U &&
                              simt_index_loads_.count(index_nodes_.front()->GetName()) == 1U;
  if (one_index_load && simt_output_loads_.empty() && !call.writes_ub && !has_post_reduce_ && !use_prepass) {
    const auto &load = simt_index_loads_.begin()->second;
    SimtRuntimeSizeRegistry runtime_sizes;
    std::map<std::pair<size_t, std::string>, std::string> coordinates;
    std::stringstream store_code;
    SimtLoadIndexOffsetExpressions index_offsets;
    GE_ASSERT_SUCCESS(BuildSimtPerLoadIndexOffsetExpressions(logical_view_, index_nodes_, simt_index_loads_, tpipe,
                                                             offset_type, "output_index", "index_offset", false, -1L,
                                                             runtime_sizes, index_offsets, store_code));
    const auto index_offset = index_offsets.find(index_nodes_.front()->GetName());
    // GenSimtIndexEvaluator passes index_offset for both direct load address sources.
    const bool direct_index =
        index_offset == index_offsets.end()
            ? load.address_source != ascgen_utils::indirect_load::SimtLoadAddressSource::kZeroOffset
            : index_offset->second == "index_offset" || index_offset->second == "output_index";
    // Every output chain must store to GM at the output index and consist only of the lossless
    // cast pair or of unary pointwise ops over the gathered value. Each extra chain adds one GM
    // store; the VF still gathers each element once.
    bool identity_chains = direct_index;
    uint32_t gm_store_count = 0U;
    uint32_t pointwise_chain_count = 0U;
    for (const auto &chain : output_chains_) {
      const auto store_offset = BuildSimtStoreTargetOffsetExpr(chain, logical_view_, tpipe, offset_type, runtime_sizes,
                                                               coordinates, store_code);
      std::vector<af::DataType> cast_outputs;
      uint32_t pointwise_ops = 0U;
      bool unary_chain = true;
      for (const auto &step : chain.nodes) {
        if (af::ops::IsOps<af::ascir_op::Store>(step)) {
          continue;
        }
        if (step->inputs().size() != 1U || step->outputs().size() != 1U) {
          unary_chain = false;
          break;
        }
        if (af::ops::IsOps<af::ascir_op::Cast>(step)) {
          cast_outputs.push_back(step->outputs().front()->attr.dtype);
        } else {
          ++pointwise_ops;
        }
      }
      const bool identity_casts = chain.dtype == af::DT_FLOAT16 || chain.dtype == af::DT_BF16
                                      ? cast_outputs == std::vector<af::DataType>{af::DT_FLOAT, chain.dtype}
                                      : chain.dtype == af::DT_FLOAT && cast_outputs.empty();
      const bool chain_ok = unary_chain && (pointwise_ops > 0U || identity_casts) && !chain.local_target &&
                            store_offset == "output_index";
      identity_chains = identity_chains && chain_ok;
      gm_store_count += chain_ok ? 1U : 0U;
      pointwise_chain_count += chain_ok && pointwise_ops > 0U ? 1U : 0U;
    }
    call.is_simt_linear_gather = identity_chains;
    call.simt_gm_store_count = identity_chains ? gm_store_count : 0U;
    call.simt_pointwise_chain_count = identity_chains ? pointwise_chain_count : 0U;
  }
  ss << "}" << std::endl;
  result = ss.str();
  if (record_emitted_call) {
    RecordIndirectLoadCall(node, std::move(call));
  }
  return af::SUCCESS;
}

static ApiCallRegister<IndirectLoadRegApiCall> register_indirect_load_reg_api_call("IndirectLoadRegApiCall");
}  // namespace codegen
