/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_name_pattern.h"

#include <cctype>
#include <cstddef>
#include <vector>

namespace kernel_name_pattern {
std::string TrimString(const std::string &pattern) {
  std::size_t start = 0;
  while (start < pattern.size() && std::isspace(static_cast<unsigned char>(pattern[start])) != 0) {
    ++start;
  }
  std::size_t end = pattern.size();
  while (end > start && std::isspace(static_cast<unsigned char>(pattern[end - 1])) != 0) {
    --end;
  }
  return pattern.substr(start, end - start);
}

namespace {
bool HasValidPatternCharacters(const std::string &pattern) {
  for (char ch : pattern) {
    const unsigned char uchar = static_cast<unsigned char>(ch);
    if (std::isalnum(uchar) != 0 || ch == '_' || ch == '-' || ch == '.' || ch == '*') {
      continue;
    }
    return false;
  }
  return true;
}
}  // namespace

KernelNamePatternStatus TrimAndValidateKernelNamePattern(const std::string &pattern, std::string &normalized) {
  normalized = TrimString(pattern);
  if (normalized.empty()) {
    return KernelNamePatternStatus::Empty;
  }
  if (!HasValidPatternCharacters(normalized)) {
    return KernelNamePatternStatus::InvalidCharacter;
  }
  if (normalized.front() == '*') {
    return KernelNamePatternStatus::LeadingWildcard;
  }
  return KernelNamePatternStatus::Valid;
}

namespace {
bool MatchValidatedKernelNamePattern(const std::string &trimmedPattern, const std::string &opName) {
  std::size_t m = opName.size();
  std::size_t n = trimmedPattern.size();
  constexpr std::size_t repeatPatternLen = 2;  // The repeated character and '*'.

  auto matches = [&](std::size_t i, std::size_t j) {
    if (i == 0 || j == 0) {
      return false;
    }
    if (trimmedPattern[j - 1] == '.') {
      return true;
    }
    return opName[i - 1] == trimmedPattern[j - 1];
  };

  std::vector<std::vector<std::size_t>> matchFlag(m + 1, std::vector<std::size_t>(n + 1));
  matchFlag[0][0] = true;
  for (std::size_t i = 0; i <= m; ++i) {
    for (std::size_t j = 1; j <= n; ++j) {
      if (trimmedPattern[j - 1] != '*') {
        if (matches(i, j)) {
          matchFlag[i][j] |= matchFlag[i - 1][j - 1];
        }
        continue;
      }
      if (j < repeatPatternLen) {
        continue;
      }
      matchFlag[i][j] |= matchFlag[i][j - repeatPatternLen];
      if (matches(i, j - 1)) {
        matchFlag[i][j] |= matchFlag[i - 1][j];
      }
    }
  }
  return matchFlag[m][n];
}
}  // namespace

KernelNamePatternMatchResult MatchKernelNamePattern(const std::string &pattern, const std::string &opName) {
  KernelNamePatternMatchResult result{};
  result.status = TrimAndValidateKernelNamePattern(pattern, result.normalized);
  result.matched =
      result.status == KernelNamePatternStatus::Valid && MatchValidatedKernelNamePattern(result.normalized, opName);
  return result;
}
}  // namespace kernel_name_pattern
