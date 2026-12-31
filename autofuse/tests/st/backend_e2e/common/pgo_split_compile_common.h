/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_TESTS_ST_BACKEND_E2E_COMMON_PGO_SPLIT_COMPILE_COMMON_H_
#define AUTOFUSE_TESTS_ST_BACKEND_E2E_COMMON_PGO_SPLIT_COMPILE_COMMON_H_

#include <filesystem>
#include <string>

namespace autofuse::tests {

// RunHostCompile publishes a single generation in each freshly cleaned PGO test directory.
inline std::string FindPgoGenerationDir(const std::string &tiling_so) {
  const std::filesystem::path cache_dir(tiling_so + ".pgo_v2");
  std::error_code ec;
  std::string result;
  for (const auto &entry : std::filesystem::directory_iterator(cache_dir, ec)) {
    if (entry.is_directory()) {
      if (!result.empty()) {
        return {};
      }
      result = entry.path().string();
    }
  }
  return result;
}

}  // namespace autofuse::tests

#endif  // AUTOFUSE_TESTS_ST_BACKEND_E2E_COMMON_PGO_SPLIT_COMPILE_COMMON_H_
