/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRAPH_AUTOFUSION_KERNEL_NAME_PATTERN_H
#define GRAPH_AUTOFUSION_KERNEL_NAME_PATTERN_H

#include <string>

namespace kernel_name_pattern {
enum class KernelNamePatternStatus { Valid, Empty, InvalidCharacter, LeadingWildcard };

std::string TrimString(const std::string &pattern);
[[nodiscard]] KernelNamePatternStatus TrimAndValidateKernelNamePattern(const std::string &pattern,
                                                                       std::string &normalized);

struct KernelNamePatternMatchResult {
  KernelNamePatternStatus status;
  bool matched;  // False for invalid patterns and valid patterns that do not match.
  std::string normalized;
};

[[nodiscard]] KernelNamePatternMatchResult MatchKernelNamePattern(const std::string &pattern,
                                                                  const std::string &opName);
}  // namespace kernel_name_pattern

#endif
