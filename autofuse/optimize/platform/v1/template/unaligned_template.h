/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_PLATFORM_COMMON_TEMPLATE_UNALIGN_TEMPLATE_H
#define OPTIMIZE_PLATFORM_COMMON_TEMPLATE_UNALIGN_TEMPLATE_H

#include "platform/common/base_template.h"

namespace optimize {
class UnalignedTemplate : public BaseTemplate {
 public:
  ~UnalignedTemplate() override = default;
  explicit UnalignedTemplate() = default;

  std::string GenName(const std::string &general_case_name) override;
  static bool NeedRemovePad(const af::AscNodePtr &node);
  static af::Status UnAlignVectorizedStrides(const af::AscNodePtr &node);
  static af::Status ReverseDfsUnAlignNode(af::AscGraph &impl_graph, const af::NodePtr &ge_node,
                                          std::set<af::NodePtr> &visited_nodes);
  static bool HasSharedUnalignConflict(const af::AscGraph &graph);
  static bool HasBadNodeInStoreDomain(const af::AscGraph &graph);
  static bool IsNormRecomputeTemplate(const af::AscGraph &graph);
  af::Status Generate(const af::AscGraph &origin_graph, const af::AscGraph &based_case,
                      af::AscGraph &new_case) override;
  bool NeedDropBasedCase(const af::AscGraph &origin_graph, const af::AscGraph &based_case,
                         const af::AscGraph &new_case) override;

  UnalignedTemplate(const UnalignedTemplate &) = delete;
  UnalignedTemplate &operator=(const UnalignedTemplate &) = delete;
  UnalignedTemplate(UnalignedTemplate &&) = delete;
  UnalignedTemplate &operator=(UnalignedTemplate &&) = delete;
};
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_TEMPLATE_UNALIGN_TEMPLATE_H
