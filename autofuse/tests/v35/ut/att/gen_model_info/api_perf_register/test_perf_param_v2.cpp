/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "base/att_const_values.h"
#include "v35/att/api_perf_register/perf_param_v2.h"

namespace att {
namespace {

class PerfParamTableV2Test : public testing::Test {};

const VfInstructPerf *FindVfInstructPerf(const std::vector<VfInstructPerf> &entries, const std::string &data_type) {
  const auto iter = std::find_if(entries.begin(), entries.end(), [&data_type](const VfInstructPerf &entry) {
    return std::count(entry.support_data_types.begin(), entry.support_data_types.end(), data_type) > 0;
  });
  return iter == entries.end() ? nullptr : &(*iter);
}

// 64 位整数乘法曾经没有表项，查表失败后成本被静默记为 0，
// 导致 B64 归约（prod/any/all）的计算量被完全忽略。
TEST_F(PerfParamTableV2Test, MulCharges64BitIntegerAsInt32) {
  PerfParamTableV2 perf_table;
  for (const std::string &instruct : {kMul, kMuls}) {
    const auto &entries = perf_table.GetVfInstructPerfTable(instruct);
    const VfInstructPerf *int32_entry = FindVfInstructPerf(entries, kInt32);
    ASSERT_NE(int32_entry, nullptr) << instruct << " should charge int32";
    for (const std::string &data_type : {kInt64, kUInt64}) {
      const VfInstructPerf *entry = FindVfInstructPerf(entries, data_type);
      ASSERT_NE(entry, nullptr) << instruct << " should charge " << data_type;
      EXPECT_EQ(entry->latency, int32_entry->latency) << instruct << " " << data_type;
      EXPECT_EQ(entry->throughput, int32_entry->throughput) << instruct << " " << data_type;
    }
  }
}

}  // namespace
}  // namespace att
