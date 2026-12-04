/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "vf_partition_test_fixture.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace af::ops;
using namespace optimize::autoschedule;

namespace optimize {

TEST_F(VfPartition, cv_n_broadcast_single_mul_uses_vf_without_changing_dense_or_narrow_singletons) {
  for (int variant : {0, 1, 2}) {
    SCOPED_TRACE(variant);
    af::testing::AscGraphBuilder builder("cv_single_mul");
    builder.Loops({8, 65})
        .Data("mm_data", 0)
        .Load("mm_load", "mm_data")
        .Data("v_data", 1)
        .Load("v_load", "v_data")
        .Mul("mul", "mm_load", "v_load")
        .Store("store", "mul")
        .Output("output", "store", 0);
    auto graph = builder.Build();
    ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
    const auto axes = graph.GetAllAxis();
    ASSERT_EQ(axes.size(), 2UL);
    for (const auto &node : graph.GetAllNodes()) {
      for (auto &output : node->outputs()) {
        output->attr.dtype = af::DT_FLOAT16;
        output->attr.vectorized_axis = {axes[1]->id};
        output->attr.vectorized_strides = {One};
      }
    }
    if (variant != 1) {
      const std::vector<af::Expression> narrow_shape = {af::Symbol(8), One};
      for (const auto &node : graph.GetAllNodes()) {
        if (variant == 2 || node->GetName() == "mm_data" || node->GetName() == "mm_load") {
          node->outputs[0].attr.repeats = narrow_shape;
          node->outputs[0].attr.strides = {One, Zero};
        }
      }
      ASSERT_EQ(ascir::SetCvBroadcastShape(graph.FindNode("mm_load"), {af::Symbol(8), af::Symbol(65)}, axes[1]->id,
                                           narrow_shape, axes[0]->id),
                af::SUCCESS);
    }
    ASSERT_FALSE(ascgen_utils::IsNodeContainsBrcInline(graph.FindNode("mul")));
    VectorFuncPartitioner partitioner(graph);
    ASSERT_EQ(partitioner.Partition(), af::SUCCESS);
    size_t vf_count = 0UL;
    for (const auto &node : graph.GetAllNodes()) {
      vf_count += af::ops::IsOps<af::ascir_op::VectorFunc>(node) ? 1UL : 0UL;
    }
    EXPECT_EQ(vf_count, variant == 0 ? 1UL : 0UL);
  }
}

}  // namespace optimize
