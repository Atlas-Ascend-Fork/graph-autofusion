/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"

#include "ascir.h"
#include "ascir_ops.h"

namespace af {
namespace ascir {

using namespace testing;
using namespace af::ascir_op;

class Ub2ubInferDataTypeTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/**
 * @tc.name: Ub2ubInferDataType_SupportsBf16
 * @tc.number: Ub2ubInferDataType_Test_001
 * @tc.desc: Test Ub2ub accepts DT_BF16 on both v1(2201) and v2 platforms
 */
TEST_F(Ub2ubInferDataTypeTest, Ub2ubInferDataType_SupportsBf16) {
  for (const auto *npu_arch : {"2201", "3510", "5102", "9201", "9202"}) {
    std::vector<af::DataType> input_dtypes{af::DT_BF16};
    std::vector<af::DataType> output_dtypes{af::DT_BF16};
    EXPECT_EQ(af::ascir_op::Ub2ub::InferDataType(input_dtypes, output_dtypes, npu_arch), af::SUCCESS)
        << "npu_arch=" << npu_arch;
  }
}

/**
 * @tc.name: Ub2ubInferDataType_SupportsInt64
 * @tc.number: Ub2ubInferDataType_Test_002
 * @tc.desc: Test Ub2ub accepts DT_INT64 on both v1(2201) and v2 platforms
 */
TEST_F(Ub2ubInferDataTypeTest, Ub2ubInferDataType_SupportsInt64) {
  for (const auto *npu_arch : {"2201", "3510", "5102", "9201", "9202"}) {
    std::vector<af::DataType> input_dtypes{af::DT_INT64};
    std::vector<af::DataType> output_dtypes{af::DT_INT64};
    EXPECT_EQ(af::ascir_op::Ub2ub::InferDataType(input_dtypes, output_dtypes, npu_arch), af::SUCCESS)
        << "npu_arch=" << npu_arch;
  }
}
}  // namespace ascir
}  // namespace af
