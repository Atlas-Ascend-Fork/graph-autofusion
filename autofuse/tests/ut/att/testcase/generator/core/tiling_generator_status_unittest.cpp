/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <map>
#include <string>

#include <gtest/gtest.h>
#include "tiling_code_generator.h"
#include "stub_solver_model_info.h"
#include "reuse_group_utils/reuse_group_utils.h"

namespace att {
namespace {
FusedParsedScheduleResult MakeSingleResultWithTwoGroups() {
  FusedParsedScheduleResult fused;
  auto &result = fused[0UL][0UL];
  result.asc_graph_id = 0UL;
  result.impl_graph_id = 0UL;
  for (size_t group = 0UL; group < 2UL; ++group) {
    auto model = CreateModelInfo();
    model.schedule_group_ident = {0UL, 0UL, group};
    model.tiling_case_id = 0U;
    auto &models = result.groups_tiling_model_info[group];
    models.push_back(model);
    EXPECT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, group}, models), af::SUCCESS);
  }
  return fused;
}

class HeadFailureGenerator : public TilingCodeGenerator {
 public:
  size_t creation_count = 0UL;

 protected:
  TilingCodeGenImplPtr CreateTilingCodeGenImpl(const std::string &op_name, const TilingCodeGenConfig &config,
                                               const TilingModelInfo &models, const ScoreFuncs &scores,
                                               const bool is_unique_group) override {
    if (++creation_count == 1UL) {
      return nullptr;
    }
    return TilingCodeGenerator::CreateTilingCodeGenImpl(op_name, config, models, scores, is_unique_group);
  }
};
}  // namespace

TEST(TilingGeneratorStatusTest, HeadFailureStopsBeforeGeneratingBodies) {
  HeadFailureGenerator generator;
  std::map<std::string, std::string> sources;
  EXPECT_NE(generator.GenTilingCode("StatusTest", MakeSingleResultWithTwoGroups(), {}, sources), af::SUCCESS);
  EXPECT_EQ(generator.creation_count, 1UL);
  EXPECT_TRUE(sources.empty());
}

TEST(TilingGeneratorStatusTest, OutOfRangeForceResultPropagatesTailFailure) {
  TilingCodeGenerator generator;
  TilingCodeGenConfig config;
  config.type = TilingImplType::HIGH_PERF;
  config.tiling_data_type_name = "StatusTestTilingData";
  config.force_schedule_result = 1L;
  std::map<std::string, std::string> sources;
  EXPECT_NE(generator.GenTilingCode("StatusTest", MakeSingleResultWithTwoGroups(), config, sources), af::SUCCESS);
  EXPECT_EQ(sources.count("TilingApiHeader"), 0UL);
}

TEST(TilingGeneratorStatusTest, ValidForceResultStillGeneratesEntry) {
  TilingCodeGenerator generator;
  TilingCodeGenConfig config;
  config.type = TilingImplType::HIGH_PERF;
  config.tiling_data_type_name = "StatusTestTilingData";
  config.force_schedule_result = 0L;
  std::map<std::string, std::string> sources;
  ASSERT_EQ(generator.GenTilingCode("StatusTest", MakeSingleResultWithTwoGroups(), config, sources), af::SUCCESS);
  EXPECT_NE(sources.at("TilingApiHeader").find("bool GetTiling("), std::string::npos);
}
}  // namespace att
