/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <set>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"

#include "platform/common/base_template_generator.h"
#include "platform/v1/template_generator_v1.h"
#include "v35/optimize/template_generator_v2.h"

namespace optimize {
namespace {
// 覆盖 GetBasedCasesByGenMode 的三种返回路径：
//   kBaseCase   -> 原样返回 tiling_cases
//   kAppendCase -> tiling_cases 在前、generated_cases 在后拼接
//   其余取值    -> 走 "Unknown generation mode" 告警分支并返回空集合
class BaseTemplateGeneratorGenModeTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

template <typename Generator>
class InspectableTemplateGenerator : public Generator {
 public:
  void CheckDeclarations(const std::map<std::string, ascgen_utils::template_semantic::Source> &expected) const {
    const auto &registrations = this->GetRegisteredStrategies();
    ASSERT_EQ(registrations.size(), expected.size());
    std::set<std::string> seen;
    for (const auto &registration : registrations) {
      ASSERT_NE(registration.first, nullptr);
      const auto name = registration.first->GenName("base");
      const auto it = expected.find(name);
      ASSERT_NE(it, expected.end()) << name;
      EXPECT_TRUE(seen.insert(name).second) << name;
      EXPECT_EQ(registration.second, it->second) << name;
    }
  }
};
}  // namespace

TEST_F(BaseTemplateGeneratorGenModeTest, RegisteredStrategiesHaveExplicitSemanticPolicies) {
  InspectableTemplateGenerator<TemplateGeneratorV1> v1;
  InspectableTemplateGenerator<TemplateGeneratorV2> v2;
  using Source = ascgen_utils::template_semantic::Source;
  v1.CheckDeclarations({{"base_unaligned", Source::kInherit}, {"base_inline", Source::kAtSelection}});
  v2.CheckDeclarations({{"base_nddma", Source::kAtSelection}, {"base_load_to_nddma", Source::kAtSelection}});
}

TEST_F(BaseTemplateGeneratorGenModeTest, GetBasedCasesByGenMode_ShouldReturnTilingCases_WhenModeIsBaseCase) {
  BaseTemplateGenerator generator;
  std::vector<autoschedule::AutoScheduleOutput> tiling_cases(2);
  std::vector<autoschedule::AutoScheduleOutput> generated_cases(3);

  auto result = generator.GetBasedCasesByGenMode(GenerationMode::kBaseCase, tiling_cases, generated_cases);
  ASSERT_EQ(result.size(), tiling_cases.size());
}

TEST_F(BaseTemplateGeneratorGenModeTest, GetBasedCasesByGenMode_ShouldMergeCases_WhenModeIsAppendCase) {
  BaseTemplateGenerator generator;
  std::vector<autoschedule::AutoScheduleOutput> tiling_cases(2);
  std::vector<autoschedule::AutoScheduleOutput> generated_cases(3);

  auto result = generator.GetBasedCasesByGenMode(GenerationMode::kAppendCase, tiling_cases, generated_cases);
  ASSERT_EQ(result.size(), tiling_cases.size() + generated_cases.size());
}

TEST_F(BaseTemplateGeneratorGenModeTest, GetBasedCasesByGenMode_ShouldReturnEmpty_WhenModeIsUnknown) {
  BaseTemplateGenerator generator;
  std::vector<autoschedule::AutoScheduleOutput> tiling_cases(2);
  std::vector<autoschedule::AutoScheduleOutput> generated_cases(3);
  // 越界枚举值模拟后续新增但此处未处理的分支，触发告警并返回空集合（fail-closed，不静默当 kBaseCase）
  const auto unknown_mode = static_cast<GenerationMode>(static_cast<std::uint32_t>(GenerationMode::kAppendCase) + 1U);

  auto result = generator.GetBasedCasesByGenMode(unknown_mode, tiling_cases, generated_cases);
  ASSERT_TRUE(result.empty());
}
}  // namespace optimize
