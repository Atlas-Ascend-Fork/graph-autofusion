/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef STRING_PATTERN_H
#define STRING_PATTERN_H

#include <string>

namespace string_pattern {
enum class PatternStatus { Valid, Empty, InvalidCharacter, LeadingWildcard };

std::string TrimString(const std::string &pattern);
[[nodiscard]] PatternStatus TrimAndValidatePattern(const std::string &pattern, std::string &normalized);

struct PatternMatchResult {
  PatternStatus status;
  bool matched;  // False for invalid patterns and valid patterns that do not match.
  std::string normalized;
};

[[nodiscard]] PatternMatchResult MatchPattern(const std::string &pattern, const std::string &text);
}  // namespace string_pattern

#endif
