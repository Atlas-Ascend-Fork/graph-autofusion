/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "v35/att/api_perf_register/ascir_rand_api_perf_v2.h"

#include "api_perf_register/utils/vf_perf_utils.h"
#include "base/arch_param.h"
#include "base/att_const_values.h"
#include "common/checker.h"

namespace att {
namespace ascir_rand_v2 {
namespace {
// Philox 每轮产出 uint32 字，向量组数按平台向量长度折算。
constexpr int64_t kRandVectorLanes =
    static_cast<int64_t>(arch_param::kV2ArchHardwareConfig.vector_len_size) / static_cast<int64_t>(sizeof(uint32_t));
constexpr int64_t kRandXorCountPerRound = 4;
constexpr int64_t kRandAddsCountPerRound = 2;
constexpr int64_t kRandOutputsPerCounter = 4;
constexpr int64_t kRandnOutputsPerCounter = 2;
constexpr int64_t kRandRounds = 10;
constexpr int64_t kRandMullCountPerRound = 2;

// Randn 在 Philox 之后还要做 Box-Muller 变换：每个 counter 产出 2 个正态值，
// 因此每个向量组要处理两组 uniform/angle 对。该模型为近似值，按 Reg 序列逐条累加。
af::Status AddRandnNormalCost(const Expr &normal_groups, Expr &latency, Expr &throughput) {
  constexpr int64_t kNormalPairsPerGroup = 2;
  // 每组 pair 内 uniform 与 angle 各做一次减一，共 2 次 Adds。
  constexpr int64_t kAddsPerNormalPair = 2;
  // 每组 pair 内半径与角度各做一次缩放，共 2 次 Muls。
  constexpr int64_t kMulsPerNormalPair = 2;
  const Expr repeats = normal_groups * CreateExpr(kNormalPairsPerGroup);
  // 每组 pair 对应 And/Or 各 1 次、Adds 2 次、Maxs/Ln/Muls 各 1 次、Sqrt 1 次、Mul 2 次。
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAnd, kUInt32, latency, throughput, repeats));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kOr, kUInt32, latency, throughput, repeats));
  GE_ASSERT_SUCCESS(
      VfPerfUtils::AddVfInstructPerf(kAdds, kFloat32, latency, throughput, repeats * CreateExpr(kAddsPerNormalPair)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMaxs, kFloat32, latency, throughput, repeats));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kLn, kFloat32, latency, throughput, repeats));
  GE_ASSERT_SUCCESS(
      VfPerfUtils::AddVfInstructPerf(kMuls, kFloat32, latency, throughput, repeats * CreateExpr(kMulsPerNormalPair)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSqrt, kFloat32, latency, throughput, repeats));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMul, kFloat32, latency, throughput, repeats));
  // Sin/Cos 与 Scatter 都没有独立标定项，分别用 Mul 和 Gather2 的开销近似。
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMul, kFloat32, latency, throughput, repeats));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kGather2, kFloat32, latency, throughput, repeats));
  return af::SUCCESS;
}

af::Status PhiloxApi(const std::vector<TensorShapeInfo> &output_shapes, const int64_t outputs_per_counter,
                     const bool is_randn, PerfOutputInfo &perf_res) {
  if (output_shapes.empty() || output_shapes[0].dims.empty()) {
    return af::FAILED;
  }
  Expr element_count = CreateExpr(1);
  for (const auto &dim : output_shapes[0].dims) {
    element_count = element_count * dim;
  }
  const Expr counter_count = af::sym::Ceiling(element_count / CreateExpr(outputs_per_counter));
  const Expr vector_groups = af::sym::Ceiling(counter_count / CreateExpr(kRandVectorLanes));

  Expr latency = CreateExpr(0);
  Expr throughput = CreateExpr(0);
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPlaceholder, kUInt32, latency, throughput,
                                                   CreateExpr(kRandMullCountPerRound * kRandRounds) * vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kXor, kUInt32, latency, throughput,
                                                   CreateExpr(kRandXorCountPerRound * kRandRounds) * vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAdds, kUInt32, latency, throughput,
                                                   CreateExpr(kRandAddsCountPerRound * kRandRounds) * vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAnd, kUInt32, latency, throughput, vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kOr, kUInt32, latency, throughput, vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAdds, kFloat32, latency, throughput, vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kInterleave, kUInt32, latency, throughput, vector_groups));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPlaceholder, kInt32, latency, throughput, vector_groups));
  GE_ASSERT_SUCCESS(
      VfPerfUtils::AddVfInstructPerf(kStore, output_shapes[0].data_type, latency, throughput, vector_groups));
  if (is_randn) {
    GE_ASSERT_SUCCESS(AddRandnNormalCost(vector_groups, latency, throughput));
  }

  Expr result = VfPerfUtils::GetVFHeadCost() + latency + throughput;
  result.Simplify();
  perf_res.pipe_res[PipeType::AIV_VEC] = result;
  return af::SUCCESS;
}
}  // namespace

af::Status RandApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   const std::vector<TensorShapeInfo> &output_shapes, [[maybe_unused]] const NodeInfo &node,
                   PerfOutputInfo &perf_res) {
  return PhiloxApi(output_shapes, kRandOutputsPerCounter, false, perf_res);
}

af::Status RandnApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                    const std::vector<TensorShapeInfo> &output_shapes, [[maybe_unused]] const NodeInfo &node,
                    PerfOutputInfo &perf_res) {
  return PhiloxApi(output_shapes, kRandnOutputsPerCounter, true, perf_res);
}

}  // namespace ascir_rand_v2
}  // namespace att
