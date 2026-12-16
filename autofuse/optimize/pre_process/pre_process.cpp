/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pre_process/pre_process.h"
#include "pre_process/improve_precision.h"
#include "pre_process/scalar_broadcast_insert.h"
#include "ascgen_log.h"
#include "ascir_ops.h"
#include "graph/utils/graph_utils.h"
#include "optimize/graph_pass/pass_utils.h"

namespace af {
namespace pre_process {

namespace {
template <typename Op, typename Attr>
bool MarkRelu(const af::AscNodePtr &node) {
  if (node->GetType() != Op::Type) {
    return false;
  }
  auto *attr = dynamic_cast<Attr *>(node->attr.ir_attr.get());
  return attr != nullptr && attr->SetHas_relu(1) == af::GRAPH_SUCCESS;
}

af::AscNodePtr GetSingleConsumer(const af::AscNodePtr &node) {
  const auto anchor = node->GetOutDataAnchor(0);
  if (anchor == nullptr) {
    return nullptr;
  }
  const auto peers = anchor->GetPeerInDataAnchors();
  return peers.size() == 1U ? std::dynamic_pointer_cast<af::AscNode>(peers.at(0)->GetOwnerNode()) : nullptr;
}

bool HasSameLayout(const AscNodePtr &a, const AscNodePtr &b) {
  const auto &x = a->outputs[0].attr;
  const auto &y = b->outputs[0].attr;
  return x.axis == y.axis && optimize::PassUtils::IsExprVectorEqual(x.repeats, y.repeats) &&
         optimize::PassUtils::IsExprVectorEqual(x.strides, y.strides);
}

bool IsReluEpilogueCast(DataType src, DataType dst, DataType cube_dtype, bool after_relu) {
  // Inductor may widen half/bfloat16 to float around ReLU. Only the round trip is legal.
  if (src == dst) {
    return true;
  }
  if (after_relu) {
    return src == ge::DT_FLOAT && dst == cube_dtype;
  }
  return (src == ge::DT_FLOAT16 || src == ge::DT_BF16) && dst == ge::DT_FLOAT;
}

bool IsReluEpilogueNode(const AscNodePtr &cube, const AscNodePtr &node) {
  return HasSameLayout(cube, node) && node->GetAllInDataAnchorsSize() == 1U && node->GetAllOutDataAnchorsSize() == 1U &&
         node->GetInControlNodesSize() == 0U && node->GetOutControlNodesSize() == 0U;
}

bool IsReluEpilogueStore(const AscNodePtr &node) {
  using namespace af::ascir_op;
  const auto *attr = dynamic_cast<const Store::AscStoreIrAttrDef *>(node->attr.ir_attr.get());
  af::Expression offset;
  if (attr == nullptr || attr->GetOffset(offset) != af::GRAPH_SUCCESS || offset != af::Symbol(0)) {
    return false;
  }
  const auto output = GetSingleConsumer(node);
  return output != nullptr && output->GetType() == Output::Type;
}

bool MatchReluEpilogue(const AscNodePtr &cube, size_t cast_count, AscNodePtr &relu, std::vector<AscNodePtr> &casts) {
  using namespace af::ascir_op;
  const af::DataType cube_dtype = cube->outputs[0].attr.dtype;
  auto current_dtype = cube_dtype;
  auto node = GetSingleConsumer(cube);
  for (; node != nullptr && node->GetType() != Store::Type; node = GetSingleConsumer(node)) {
    const auto type = node->GetType();
    const af::DataType dtype = node->outputs[0].attr.dtype;
    if (!IsReluEpilogueNode(cube, node)) {
      return false;
    }
    if (type == Relu::Type && relu == nullptr && dtype == current_dtype) {
      relu = node;
    } else if (type == Cast::Type && cast_count > 0U) {
      if (!IsReluEpilogueCast(current_dtype, dtype, cube_dtype, relu != nullptr)) {
        return false;
      }
      current_dtype = dtype;
      casts.emplace_back(node);
      --cast_count;
    } else {
      return false;
    }
  }
  if (node == nullptr || relu == nullptr || cast_count != 0U || current_dtype != cube_dtype ||
      !HasSameLayout(cube, node)) {
    return false;
  }
  return IsReluEpilogueStore(node);
}

Status UpdateInputDesc(const AscNodePtr &node) {
  const auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  const auto src_node = src->GetOwnerNode();
  GE_ASSERT_NOTNULL(src_node);
  GE_ASSERT_GRAPH_SUCCESS(node->GetOpDesc()->UpdateInputDesc(0, src_node->GetOpDesc()->GetOutputDesc(src->GetIdx())));
  return af::SUCCESS;
}

bool FindReluEpilogueCube(AscGraph &graph, AscNodePtr &cube, size_t &cast_count) {
  using namespace af::ascir_op;
  size_t output_count = 0;
  for (const auto &node : graph.GetAllNodes()) {
    const auto type = node->GetType();
    if (type == Data::Type || type == Load::Type || type == Store::Type || type == Relu::Type) {
      continue;
    }
    if (type == Output::Type) {
      ++output_count;
    } else if (type == Cast::Type) {
      ++cast_count;
    } else if (cube == nullptr && (type == MatMul::Type || type == MatMulBias::Type || type == BatchMatMul::Type ||
                                   type == BatchMatMulBias::Type)) {
      cube = node;
    } else {
      return false;
    }
  }
  return cube != nullptr && output_count == 1U;
}

Status OptimizeMatMulReluFixpipe(AscGraph &graph) {
  using namespace af::ascir_op;
  AscNodePtr cube;
  size_t cast_count = 0;
  AscNodePtr relu;
  std::vector<AscNodePtr> casts;
  if (!FindReluEpilogueCube(graph, cube, cast_count) || !MatchReluEpilogue(cube, cast_count, relu, casts)) {
    return af::SUCCESS;
  }
  // Keep the vector ReLU for tilings that do not support native Fixpipe activation.
  if (!(MarkRelu<MatMul, MatMul::AscMatMulIrAttrDef>(cube) ||
        MarkRelu<MatMulBias, MatMulBias::AscMatMulBiasIrAttrDef>(cube) ||
        MarkRelu<BatchMatMul, BatchMatMul::AscBatchMatMulIrAttrDef>(cube) ||
        MarkRelu<BatchMatMulBias, BatchMatMulBias::AscBatchMatMulBiasIrAttrDef>(cube))) {
    return af::SUCCESS;
  }
  GE_ASSERT_TRUE(af::AttrUtils::SetBool(cube->GetOpDesc(), kInductorFixpipeReluAttr, true));
  const DataType cube_dtype = cube->outputs[0].attr.dtype;
  // The Vector ReLU fallback supports FP16 and FP32. Keep the conversion for BF16.
  if (cube_dtype != ge::DT_FLOAT16 && cube_dtype != ge::DT_FLOAT) {
    return af::SUCCESS;
  }
  for (const auto &cast : casts) {
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::IsolateNodeOneIO(cast));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveNodeWithoutRelink(cast->GetOwnerComputeGraph(), cast));
  }
  relu->outputs[0].attr.dtype = cube_dtype;
  GE_ASSERT_SUCCESS(UpdateInputDesc(relu));
  GE_ASSERT_SUCCESS(UpdateInputDesc(GetSingleConsumer(relu)));
  GELOGI("Inductor graph %s marked MatMul ReLU for Fixpipe and removed %zu casts.", graph.GetName().c_str(),
         casts.size());
  return af::SUCCESS;
}
}  // namespace

af::Status PreProcess::Run(af::AscGraph &asc_graph) {
  // 对用户构图存在一些后端支持不了的场景做一些适配
  GELOGD("PreProcess::Run start, graph: %s.", asc_graph.GetName().c_str());

  GE_CHK_STATUS_RET(ImprovePrecisionForAscGraph(asc_graph), "Failed to improve precision in graph %s",
                    asc_graph.GetName().c_str());
  // Schedule runs before the launch path is selected. Keep the casts for the rtLaunch vector fallback
  // until codegen_bin can emit the Fixpipe ReLU kernel and tiling branches.
  constexpr bool kEnableInductorFixpipeRelu = false;
  if (kEnableInductorFixpipeRelu) {
    GE_CHK_STATUS_RET(OptimizeMatMulReluFixpipe(asc_graph), "Failed to optimize MatMul ReLU in graph %s",
                      asc_graph.GetName().c_str());
  }

  GE_CHK_STATUS_RET(InsertBroadcastAfterScalarForAscGraph(asc_graph), "Insert broadcast after scalar failed");
  // 后续预处理步骤在此追加

  GELOGD("PreProcess::Run end, graph: %s.", asc_graph.GetName().c_str());
  return af::SUCCESS;
}

}  // namespace pre_process
}  // namespace af
