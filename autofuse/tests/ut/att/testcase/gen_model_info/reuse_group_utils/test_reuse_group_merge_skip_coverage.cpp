/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "gtest/gtest.h"
#include "reuse_group_utils/reuse_group_utils.h"

namespace att {
namespace {

class ReuseGroupMergeSkipCoverageTest : public testing::Test {
 protected:
  void PrepareTwoGroups(FusedParsedScheduleResult &all_model_infos,
                        std::vector<std::vector<std::vector<std::vector<af::AscGraph>>>> &all_graphs_lists,
                        TilingModelInfo &tiling_model_info1, TilingModelInfo &tiling_model_info2) {
    all_graphs_lists.resize(1);
    all_graphs_lists[0].emplace_back();
    tiling_model_info1.resize(1);
    tiling_model_info2.resize(1);
    ASSERT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 0UL}, tiling_model_info1), af::SUCCESS);
    ASSERT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 1UL}, tiling_model_info2), af::SUCCESS);
    all_model_infos[0][0].groups_tiling_model_info[0] = tiling_model_info1;
    all_model_infos[0][0].groups_tiling_model_info[1] = tiling_model_info2;
    all_model_infos[0][0].impl_graph_id = 0;
  }
};

TEST_F(ReuseGroupMergeSkipCoverageTest, MergeAllSkipsWhenReuseAxesDiffer) {
  FusedParsedScheduleResult all_model_infos;
  std::vector<std::vector<std::vector<std::vector<af::AscGraph>>>> all_graphs_lists;
  TilingModelInfo tiling_model_info1;
  TilingModelInfo tiling_model_info2;
  PrepareTwoGroups(all_model_infos, all_graphs_lists, tiling_model_info1, tiling_model_info2);

  auto group1 = tiling_model_info1[0].reuse_schedule_group;
  auto group2 = tiling_model_info2[0].reuse_schedule_group;
  ASSERT_NE(group1, nullptr);
  ASSERT_NE(group2, nullptr);

  // Same sizes so IsGroupEqualSize passes, but different axis strings skip merge.
  group1->info.reuse_input_axes = {"Issue347AxisA"};
  group2->info.reuse_input_axes = {"Issue347AxisB"};
  group1->info.reuse_search_axes = {"issue347_s0"};
  group2->info.reuse_search_axes = {"issue347_s1"};
  group1->info.tiling_keys = {0};
  group2->info.tiling_keys = {1};

  // Refresh pointers stored in all_model_infos (Init assigned shared_ptrs already).
  all_model_infos[0][0].groups_tiling_model_info[0] = tiling_model_info1;
  all_model_infos[0][0].groups_tiling_model_info[1] = tiling_model_info2;

  EXPECT_EQ(ReuseGroupUtils::MergeAllReusableGroups(all_graphs_lists, all_model_infos), af::SUCCESS);
}

TEST_F(ReuseGroupMergeSkipCoverageTest, MergeAllSkipsWhenGroupSizesDiffer) {
  FusedParsedScheduleResult all_model_infos;
  std::vector<std::vector<std::vector<std::vector<af::AscGraph>>>> all_graphs_lists;
  TilingModelInfo tiling_model_info1;
  TilingModelInfo tiling_model_info2;
  PrepareTwoGroups(all_model_infos, all_graphs_lists, tiling_model_info1, tiling_model_info2);

  auto group1 = tiling_model_info1[0].reuse_schedule_group;
  auto group2 = tiling_model_info2[0].reuse_schedule_group;
  ASSERT_NE(group1, nullptr);
  ASSERT_NE(group2, nullptr);

  group1->info.reuse_input_axes = {"Issue347In"};
  group2->info.reuse_input_axes = {"Issue347In"};
  group1->info.reuse_search_axes = {"issue347_s0", "issue347_s1"};
  group2->info.reuse_search_axes = {"issue347_s0"};
  group1->info.tiling_keys = {0, 1};
  group2->info.tiling_keys = {0};

  all_model_infos[0][0].groups_tiling_model_info[0] = tiling_model_info1;
  all_model_infos[0][0].groups_tiling_model_info[1] = tiling_model_info2;

  EXPECT_EQ(ReuseGroupUtils::MergeAllReusableGroups(all_graphs_lists, all_model_infos), af::SUCCESS);
}

}  // namespace
}  // namespace att
