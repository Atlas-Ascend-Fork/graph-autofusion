/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "compare_select_bit_mask_pass.h"
#include <algorithm>
#include <vector>
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "attr_utils.h"
#include "common_utils.h"

using namespace ascir;
using namespace af::ascir_op;
using namespace af::ops;

namespace {
constexpr size_t kCompareX2Index = 1U;
constexpr size_t kSelectCondIndex = 0U;
constexpr size_t kSelectTrueIndex = 1U;
constexpr size_t kSelectFalseIndex = 2U;
constexpr size_t kSelectInputNum = 3U;

bool IsFloatCompareNode(const af::AscNodePtr &node) {
  const bool is_compare =
      IsOps<Gt>(node) || IsOps<Ge>(node) || IsOps<Le>(node) || IsOps<Lt>(node) || IsOps<Eq>(node) || IsOps<Ne>(node);
  return is_compare && node->inputs.Size() == 2U && node->outputs().size() == 1U &&
         node->inputs[0].attr.dtype == af::DT_FLOAT && node->inputs[kCompareX2Index].attr.dtype == af::DT_FLOAT &&
         node->outputs[0].attr.dtype == af::DT_UINT8;
}

bool IsConstScalarInput(const af::AscNodePtr &node, const size_t input_index) {
  const auto &producer = std::dynamic_pointer_cast<af::AscNode>(
      node->GetInDataAnchor(static_cast<int32_t>(input_index))->GetPeerOutAnchor()->GetOwnerNode());
  return producer != nullptr && IsOps<Scalar>(producer);
}

bool IsFloatTensorBranches(const af::AscNodePtr &consumer) {
  // 两个数据分支与输出必须是非标量float，与比较输入类型一致
  const std::vector<const af::AscTensorAttr *> data_tensors = {
      &consumer->inputs[kSelectTrueIndex].attr, &consumer->inputs[kSelectFalseIndex].attr, &consumer->outputs[0].attr};
  return std::all_of(data_tensors.begin(), data_tensors.end(), [](const af::AscTensorAttr *tensor) {
    return tensor->dtype == af::DT_FLOAT && !ascgen_utils::IsScalarInput(tensor->repeats);
  });
}
}  // namespace

namespace optimize {
af::AscNodePtr GetBitMaskSelectConsumer(const af::AscNodePtr &compare_node) {
  const auto &peer_in_anchors = compare_node->GetOutDataAnchor(0)->GetPeerInDataAnchors();
  if (peer_in_anchors.size() != 1U) {
    return nullptr;
  }
  const auto &cond_in_anchor = *peer_in_anchors.begin();
  if (cond_in_anchor->GetIdx() != static_cast<int32_t>(kSelectCondIndex)) {
    return nullptr;
  }
  const auto &consumer = std::dynamic_pointer_cast<af::AscNode>(cond_in_anchor->GetOwnerNode());
  if (consumer == nullptr || !(IsOps<Where>(consumer) || IsOps<Select>(consumer)) ||
      consumer->inputs.Size() != kSelectInputNum || consumer->outputs().size() != 1U ||
      !IsFloatTensorBranches(consumer)) {
    return nullptr;
  }
  return consumer;
}

af::AscNodePtr GetBitMaskCompareProducer(const af::AscNodePtr &select_node) {
  if (select_node->inputs.Size() != kSelectInputNum) {
    return nullptr;
  }
  const auto &producer = std::dynamic_pointer_cast<af::AscNode>(
      select_node->GetInDataAnchor(static_cast<int32_t>(kSelectCondIndex))->GetPeerOutAnchor()->GetOwnerNode());
  if (producer == nullptr || !IsFloatCompareNode(producer)) {
    return nullptr;
  }
  bool out_is_bit_mask = false;
  (void)af::AttrUtils::GetBool(producer->GetOpDesc(), kCompareOutBitMaskAttr, out_is_bit_mask);
  return out_is_bit_mask && GetBitMaskSelectConsumer(producer) == select_node ? producer : nullptr;
}

Status CompareSelectBitMaskPass::RunPass(af::AscGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    const auto &compare_node = std::dynamic_pointer_cast<af::AscNode>(node);
    if (compare_node == nullptr || !IsFloatCompareNode(compare_node) ||
        !IsConstScalarInput(compare_node, kCompareX2Index)) {
      continue;
    }
    if (GetBitMaskSelectConsumer(compare_node) == nullptr) {
      continue;
    }
    GELOGI("CompareSelectBitMask: try to keep compare[%s] output as bit mask.", compare_node->GetNamePtr());
    GE_ASSERT_TRUE(af::AttrUtils::SetBool(compare_node->GetOpDesc(), kCompareOutBitMaskAttr, true),
                   "Set attr %s on node[%s] failed.", kCompareOutBitMaskAttr, compare_node->GetNamePtr());
  }
  return af::SUCCESS;
}
}  // namespace optimize
