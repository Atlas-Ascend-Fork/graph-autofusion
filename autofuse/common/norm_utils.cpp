/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "norm_utils.h"

namespace ascgen_utils::norm {

af::Status SetNormInfo(const af::AscNodePtr &node, const NormInfo &info) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kNormInfoAttr, info), "Set NormInfo failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::Status TryGetNormInfo(const af::AscNodePtr &node, NormInfo &info) {
  info = NormInfo{};
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return af::SUCCESS;
  }
  info = node->GetOpDesc()->TryGetExtAttr(kNormInfoAttr, NormInfo{});
  return af::SUCCESS;
}

bool HasNormInfo(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  const NormInfo stored = node->GetOpDesc()->TryGetExtAttr(kNormInfoAttr, NormInfo{});
  return stored.kind != NormInfo::Kind::kNone;
}

}  // namespace ascgen_utils::norm
