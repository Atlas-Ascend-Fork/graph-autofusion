/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ascendc_ir.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "reduce_reuse_utils.h"
#include "arg_reduce_utils.h"

namespace af {
namespace ascir {

constexpr int32_t kFloatAlignSize = 8;
constexpr int32_t kPerformanceOptimization = 256;
constexpr int32_t kBlockSize = 32;
// fp32 Sum/Mean 多轮累加启用 Kahan 补偿时，round 结果 tmp_buf 需要额外 2 行
// （补偿量 c 与暂存 t），加上原始 round 结果行共 3 行
constexpr int32_t kKahanAccumulateRows = 3;

static AscGraphAttr *GetOrCreateGraphAttrsGroup(const ComputeGraphPtr &graph) {
  GE_CHECK_NOTNULL_EXEC(graph, return nullptr;);
  auto attr = graph->GetOrCreateAttrsGroup<AscGraphAttr>();
  GE_CHECK_NOTNULL_EXEC(attr, return nullptr;);
  return attr;
}

static Expression GetAlignSize(Expression in) {
  return sym::Align(in, kFloatAlignSize);
}

static Expression GetByteSize(Expression in, ge::DataType dtype = ge::DT_FLOAT) {
  return sym::Mul(in, Symbol(GetSizeByDataType(dtype)));
}

static bool IsNeedAccumulation(const AscNode &node) {
  if (node.GetType() == "Sum" || node.GetType() == "Mean" || node.GetType() == "Prod") {
    return true;
  }
  return false;
}

static void CalcReduceTileSize(const AscNode &node, bool needs_widened_tmp, Expression &a_in_ub_exp,
                               Expression &r_in_ub_exp) {
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  auto attr = GetOrCreateGraphAttrsGroup(node.GetOwnerComputeGraph());
  for (size_t i = 0; i < node_outputs[0].attr.vectorized_strides.size(); i++) {
    uint64_t vectorized_axis_id = node_outputs[0].attr.vectorized_axis[i];
    Expression tmp_exp = attr->axis[vectorized_axis_id]->size;
    if (i == node_outputs[0].attr.vectorized_strides.size() - 1) {
      tmp_exp = needs_widened_tmp ? sym::Align(tmp_exp, kBlockSize) : GetAlignSize(tmp_exp);
    }

    if (SymbolicUtils::StaticCheckEq(node_outputs[0].attr.vectorized_strides[i], sym::kSymbolZero) == TriBool::kTrue &&
        SymbolicUtils::StaticCheckEq(node_inputs[0].attr.vectorized_strides[i], sym::kSymbolZero) != TriBool::kTrue) {
      r_in_ub_exp = sym::Mul(r_in_ub_exp, tmp_exp);
    } else {
      a_in_ub_exp = sym::Mul(a_in_ub_exp, tmp_exp);
    }
  }
}

static void AppendNonAccumulationLoopBuffers(const AscNode &node, ge::DataType dtype, const Expression &a_in_ub_exp,
                                             std::vector<std::unique_ptr<TmpBufDesc>> &tmp_buf_desc) {
  const bool is_arg_reduce =
      ascgen_utils::IsArgReduceFrontend(node.GetType()) || ascgen_utils::IsArgReducePhase1(node.GetType());
  Expression ub_size = GetByteSize(a_in_ub_exp, is_arg_reduce && dtype == ge::DT_INT64 ? ge::DT_INT64 : ge::DT_FLOAT);
  Expression index_ub_size = GetByteSize(a_in_ub_exp, ge::DT_INT32);
  if (ascgen_utils::IsArgReduceIndexFrontend(node.GetType())) {
    // ArgReduce multi_reduce（R 轴分块累加）需要 4 个 loop 级 tmp（index 统一 int32）：
    //   life_time=0: 当前 tile 的 index
    //   life_time=1: 当前 tile 的 value
    //   life_time=2: 历史最大 value
    //   life_time=3: 历史最优 index（int32 累加器，出口再 Cast 到 int64）
    TmpBufDesc desc2 = {index_ub_size, 0};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc2));
    TmpBufDesc desc3 = {ub_size, 1};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc3));
    TmpBufDesc desc4 = {ub_size, 2};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc4));
    TmpBufDesc desc5 = {index_ub_size, 3};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc5));
  } else if (ascgen_utils::IsArgReduceWithValueFrontend(node.GetType())) {
    // ArgReduceWithValue 在 R 轴被切成多个 tile 时，需要 loop 级 tmp 暂存当前 tile 的 index/value，
    // 再与 int32 index 累加器做 ArgReduceMergeRound。
    TmpBufDesc desc2 = {index_ub_size, 0};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc2));
    TmpBufDesc desc3 = {ub_size, 1};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc3));
    TmpBufDesc desc4 = {index_ub_size, 2};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc4));
  } else if (ascgen_utils::IsArgReducePhase1(node.GetType())) {
    // Phase1：当前 tile 的 int32 index 与 value（累加器直接写 int32 输出）。
    TmpBufDesc desc2 = {index_ub_size, 0};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc2));
    TmpBufDesc desc3 = {ub_size, 1};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc3));
  } else {
    TmpBufDesc desc2 = {ub_size, 0};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc2));
  }
}

// 累加类 reduce（Sum/Mean/Prod）高阶 API tmp 尺寸：a.UB * r.UB 基础上，Prod 预留性能
// 优化余量、AR 场景补一个 block；int8 Sum 加宽路径取加宽输入/输出缓冲之和的较大值
static Expression GetAccumulationApiSize(const AscNode &node, ge::DataType dtype, bool is_ar, bool needs_widened_tmp,
                                         const Expression &a_in_ub_exp, const Expression &r_in_ub_exp) {
  Expression api_size = GetByteSize(sym::Mul(a_in_ub_exp, r_in_ub_exp), dtype);
  if (node.GetType() == "Prod") {
    api_size = sym::Add(api_size, Symbol(kPerformanceOptimization));
  }
  if (is_ar) {
    api_size = sym::Add(api_size, Symbol(kBlockSize));
  }
  if (needs_widened_tmp) {
    const auto widened_input = sym::Align(GetByteSize(sym::Mul(a_in_ub_exp, r_in_ub_exp), ge::DT_INT16), kBlockSize);
    const auto widened_output = sym::Align(GetByteSize(a_in_ub_exp, ge::DT_INT16), kBlockSize);
    api_size = sym::Max(api_size, sym::Add(widened_input, widened_output));
  }
  return api_size;
}

// 累加类 reduce 的 round 结果缓冲尺寸。fp32 RA 模式多轮(跨 tile)串行 Add 累加的舍入误差
// 会随累加深度近似线性放大；输入沿被减轴为广播时(各核累加数据一致)，误差逐核同号、
// phase2 规约再放大 block_dim 倍。codegen 侧 RegReduceApiCall 对该场景改用 Kahan 补偿
// 累加，此处按 3 行申请 round 结果缓冲。
static Expression GetAccumulationRoundSize(const AscNode &node, ge::DataType dtype, bool is_ar,
                                           const Expression &output_size) {
  Expression a_size = GetByteSize(output_size, dtype);
  if ((node.GetType() == "Sum" || node.GetType() == "Mean") && !is_ar && dtype == ge::DT_FLOAT) {
    a_size = sym::Mul(a_size, Symbol(kKahanAccumulateRows));
  }
  return a_size;
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcReduceTmpSizeV2(const AscNode &node) {
  std::vector<std::unique_ptr<TmpBufDesc>> tmp_buf_desc;
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  if (node_inputs.Size() <= 0) {
    return tmp_buf_desc;
  }

  if (node_outputs[0].attr.vectorized_strides.size() <= 0) {
    return tmp_buf_desc;
  }

  const auto &in_node = GetReduceInputNode(node);
  const bool is_reuse_source = HasSingleOutNode(in_node) && !HasUpstreamBroadcastOnReduceAxis(node);

  bool isAr =
      SymbolicUtils::StaticCheckEq(node_outputs[0].attr.vectorized_strides.back(), sym::kSymbolZero) == TriBool::kTrue;
  const auto dtype = node_inputs[0].attr.dtype;

  Expression r_in_ub_exp = Symbol(1);
  Expression a_in_ub_exp = Symbol(1);
  const bool needs_widened_tmp = dtype == ge::DT_INT8 && node.GetType() == "Sum";
  CalcReduceTileSize(node, needs_widened_tmp, a_in_ub_exp, r_in_ub_exp);
  const auto output_size = isAr ? GetAlignSize(a_in_ub_exp) : a_in_ub_exp;
  if (IsNeedAccumulation(node)) {
    // 高阶API使用  a.UB * r.UB， ar场景需要加一个block，生命周期为-1
    Expression api_size = GetAccumulationApiSize(node, dtype, isAr, needs_widened_tmp, a_in_ub_exp, r_in_ub_exp);
    if (!is_reuse_source || needs_widened_tmp) {
      TmpBufDesc desc2 = {api_size, -1};
      tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc2));
    }

    // UB 间
    Expression a_size = GetAccumulationRoundSize(node, dtype, isAr, output_size);
    TmpBufDesc desc3 = {a_size, 0};
    tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc3));
  } else {
    // 高阶api部分 先按照最大的申请
    if (!is_reuse_source) {
      Expression api_size = GetByteSize(sym::Mul(a_in_ub_exp, r_in_ub_exp), dtype);
      TmpBufDesc desc1 = {api_size, -1};
      tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc1));
    }

    // UB 间
    AppendNonAccumulationLoopBuffers(node, dtype, output_size, tmp_buf_desc);
  }

  return tmp_buf_desc;
}
}  // namespace ascir
}  // namespace af
