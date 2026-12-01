/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "base/att_const_values.h"
#include "common_utils.h"
#include "graph_construct_utils.h"

namespace att {
namespace ascir_v1 {
af::Status MoveGmtoL1Api(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status MoveL2ToL1Api(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status MoveL1toL0aApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                          PerfOutputInfo &);
af::Status MoveL1toL0bApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                          PerfOutputInfo &);
af::Status MoveL0cToL2Api(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                          PerfOutputInfo &);
af::Status MoveL0cToGmApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                          PerfOutputInfo &);
af::Status StoreApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                    PerfOutputInfo &);
af::Status LoadApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                   PerfOutputInfo &);
af::Status AbsApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status AddApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status BroadcastApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status CastApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                   PerfOutputInfo &);
af::Status CopyUbtoUbApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status DivApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status ErfApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status ExpApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status GatherApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                     PerfOutputInfo &);
af::Status LogicalAndApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status LogicalOrApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status LogicalNotApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status MaxApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status MinApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status ReciprocalApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status ReluApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                   PerfOutputInfo &);
af::Status ReduceAllApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status ReduceAnyApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status ReduceMaxApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status ArgmaxApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                     PerfOutputInfo &);
af::Status ArgMaxMultiRPhase1Api(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &,
                                 const NodeInfo &, PerfOutputInfo &);
af::Status ArgMaxMultiRPhase2Api(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &,
                                 const NodeInfo &, PerfOutputInfo &);
af::Status ReduceMeanApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status ReduceMinApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status ReduceSumApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status ReduceProdApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                         PerfOutputInfo &);
af::Status RemovePadApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status RsqrtApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                    PerfOutputInfo &);
af::Status SignApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                   PerfOutputInfo &);
af::Status SqrtApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                   PerfOutputInfo &);
af::Status SubApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                  PerfOutputInfo &);
af::Status TanhApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                   PerfOutputInfo &);
af::Status WhereApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                    PerfOutputInfo &);
af::Status CompareGeApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status CompareEqApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status CompareNeApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status CompareGtApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status CompareLeApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status CompareLtApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status ZerosLikeApi(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                        PerfOutputInfo &);
af::Status SoftmaxFlashV2(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &, const NodeInfo &,
                          PerfOutputInfo &);
}  // namespace ascir_v1

namespace {

TensorShapeInfo MakeShape(const std::vector<int64_t> &dims, const std::string &dtype = "float16",
                          uint32_t dtype_size = 2U) {
  TensorShapeInfo shape;
  shape.data_type = dtype;
  shape.data_type_size = dtype_size;
  shape.loc = HardwareDef::UB;
  for (const auto dim : dims) {
    shape.dims.push_back(CreateExpr(dim));
  }
  shape.repeats = shape.dims;
  shape.origin_repeats = shape.dims;
  if (!dims.empty()) {
    Expr stride = CreateExpr(1);
    shape.strides.assign(dims.size(), CreateExpr(1));
    shape.gm_strides.assign(dims.size(), CreateExpr(1));
    for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
      shape.strides[static_cast<size_t>(i)] = stride;
      shape.gm_strides[static_cast<size_t>(i)] = stride;
      stride = stride * CreateExpr(dims[static_cast<size_t>(i)]);
    }
  }
  return shape;
}

using V1PerfFn = af::Status (*)(const std::vector<TensorShapeInfo> &, const std::vector<TensorShapeInfo> &,
                                const NodeInfo &, PerfOutputInfo &);

af::Status Invoke(V1PerfFn perf, const std::string &op, const std::vector<TensorShapeInfo> &inputs,
                  const std::vector<TensorShapeInfo> &outputs) {
  EXPECT_NE(perf, nullptr) << op;
  if (perf == nullptr) {
    return af::FAILED;
  }
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp(op, static_cast<int32_t>(inputs.size()),
                                                         static_cast<int32_t>(outputs.size()));
  EXPECT_NE(node.node_ptr, nullptr) << op;
  PerfOutputInfo perf_res;
  return perf(inputs, outputs, node, perf_res);
}

class AscirApiPerfV1InvokeCoverageTest : public testing::Test {};

TEST_F(AscirApiPerfV1InvokeCoverageTest, MoveAndCopyOpsSucceedWithMinimalShapes) {
  const auto shape = MakeShape({16, 32});
  EXPECT_EQ(Invoke(ascir_v1::MoveGmtoL1Api, kMoveGmToL1, {shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::MoveL2ToL1Api, kMoveL2ToL1, {shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::MoveL1toL0aApi, kMoveL1ToL0a, {shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::MoveL1toL0bApi, kMoveL1ToL0b, {shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::MoveL0cToL2Api, kMoveL0cToL2, {shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::MoveL0cToGmApi, kMoveL0cToGm, {shape}, {shape}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, UnaryElementwiseOpsSucceed) {
  const auto shape = MakeShape({8, 64});
  const std::vector<std::pair<V1PerfFn, std::string>> ops = {
      {ascir_v1::AbsApi, kAbs},
      {ascir_v1::ExpApi, kExp},
      {ascir_v1::ErfApi, kErf},
      {ascir_v1::SqrtApi, kSqrt},
      {ascir_v1::RsqrtApi, kRsqrt},
      {ascir_v1::ReluApi, kRelu},
      {ascir_v1::ReciprocalApi, kReciprocal},
      {ascir_v1::SignApi, kSign},
      {ascir_v1::TanhApi, kTanh},
      {ascir_v1::RemovePadApi, kRemovePad},
      {ascir_v1::ZerosLikeApi, kZerosLike},
      {ascir_v1::CopyUbtoUbApi, kUb2ub},
  };
  for (const auto &item : ops) {
    SCOPED_TRACE(item.second);
    EXPECT_EQ(Invoke(item.first, item.second, {shape}, {shape}), af::SUCCESS);
  }
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, BinaryElementwiseOpsSucceed) {
  const auto shape = MakeShape({8, 64});
  const std::vector<std::pair<V1PerfFn, std::string>> ops = {
      {ascir_v1::AddApi, kAdd},     {ascir_v1::SubApi, kSub},     {ascir_v1::DivApi, kDiv},
      {ascir_v1::MaxApi, kMaximum}, {ascir_v1::MinApi, kMinimum},
  };
  for (const auto &item : ops) {
    SCOPED_TRACE(item.second);
    EXPECT_EQ(Invoke(item.first, item.second, {shape, shape}, {shape}), af::SUCCESS);
  }
  EXPECT_EQ(Invoke(ascir_v1::LogicalAndApi, kLogicalAnd, {shape, shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::LogicalOrApi, kLogicalOr, {shape, shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::LogicalNotApi, kLogicalNot, {shape}, {shape}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, BroadcastShapesCoverCommonPatterns) {
  auto out_2d = MakeShape({4, 8});
  auto in_11 = MakeShape({1, 1});
  auto in_41 = MakeShape({4, 1});
  EXPECT_EQ(Invoke(ascir_v1::BroadcastApi, kBroadcast, {in_11}, {out_2d}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::BroadcastApi, kBroadcast, {in_41}, {out_2d}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::BroadcastApi, kBroadcast, {MakeShape({64})}, {MakeShape({64})}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::BroadcastApi, kBroadcast, {MakeShape({8})}, {MakeShape({4, 8})}), af::SUCCESS);

  auto out_3d = MakeShape({2, 4, 8});
  auto in_3d = MakeShape({1, 4, 1});
  EXPECT_EQ(Invoke(ascir_v1::BroadcastApi, kBroadcast, {in_3d}, {out_3d}), af::SUCCESS);

  constexpr int64_t kA = 4;
  constexpr int64_t kB = 8;
  auto out_4d = MakeShape({kA, kB, kA, kB});
  auto in_4d = MakeShape({1, kB, 1, kB});
  EXPECT_EQ(Invoke(ascir_v1::BroadcastApi, kBroadcast, {in_4d}, {out_4d}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, CastFloat16ToFloat32UsesNodePtr) {
  auto input = MakeShape({16, 32}, kFloat16, 2U);
  auto output = MakeShape({16, 32}, kFloat32, 4U);
  EXPECT_EQ(Invoke(ascir_v1::CastApi, kCast, {input}, {output}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, ReduceFamilyWith2DFloat16Succeeds) {
  const auto input = MakeShape({8, 64});
  const auto output = MakeShape({8, 1});
  const std::vector<std::pair<V1PerfFn, std::string>> ops = {
      {ascir_v1::ReduceMaxApi, kReduceMax},   {ascir_v1::ReduceMinApi, kReduceMin},
      {ascir_v1::ReduceSumApi, kReduceSum},   {ascir_v1::ReduceProdApi, kReduceProd},
      {ascir_v1::ReduceMeanApi, kReduceMean}, {ascir_v1::ReduceAllApi, kReduceAll},
      {ascir_v1::ReduceAnyApi, kReduceAny},
  };
  for (const auto &item : ops) {
    SCOPED_TRACE(item.second);
    EXPECT_EQ(Invoke(item.first, item.second, {input}, {output}), af::SUCCESS);
  }
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, ArgMaxFamilySucceeds) {
  const auto input = MakeShape({8, 64});
  const auto output = MakeShape({8, 1});
  EXPECT_EQ(Invoke(ascir_v1::ArgmaxApi, kArgmax, {input}, {output}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::ArgMaxMultiRPhase1Api, kArgMaxMultiRPhase1, {input}, {output}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::ArgMaxMultiRPhase2Api, kArgMaxMultiRPhase2, {input}, {output}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, GatherWithTwoInputsSucceeds) {
  auto data = MakeShape({64, 128});
  auto indices = MakeShape({128}, kInt64, 8U);
  auto output = MakeShape({128});
  EXPECT_EQ(Invoke(ascir_v1::GatherApi, kGather, {data, indices}, {output}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, WhereAndSelectCover1DAnd2D) {
  auto mask_1d = MakeShape({64}, kUInt8, 1U);
  auto src_1d = MakeShape({64});
  auto out_1d = MakeShape({64});
  EXPECT_EQ(Invoke(ascir_v1::WhereApi, kWhere, {mask_1d, src_1d, src_1d}, {out_1d}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::WhereApi, kSelect, {mask_1d, src_1d, src_1d}, {out_1d}), af::SUCCESS);

  auto mask_2d = MakeShape({8, 64}, kUInt8, 1U);
  auto src_2d = MakeShape({8, 64});
  auto out_2d = MakeShape({8, 64});
  EXPECT_EQ(Invoke(ascir_v1::WhereApi, kWhere, {mask_2d, src_2d, src_2d}, {out_2d}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::WhereApi, kSelect, {mask_2d, src_2d, src_2d}, {out_2d}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, CompareOpsFloat16AndInt64) {
  auto fp = MakeShape({16, 32});
  const std::vector<std::pair<V1PerfFn, std::string>> ops = {
      {ascir_v1::CompareGeApi, kGe}, {ascir_v1::CompareEqApi, kEq}, {ascir_v1::CompareNeApi, kNe},
      {ascir_v1::CompareGtApi, kGt}, {ascir_v1::CompareLeApi, kLe}, {ascir_v1::CompareLtApi, kLt},
  };
  for (const auto &item : ops) {
    SCOPED_TRACE(item.second);
    EXPECT_EQ(Invoke(item.first, item.second, {fp, fp}, {fp}), af::SUCCESS);
  }
  auto i64 = MakeShape({16, 32}, kInt64, 8U);
  EXPECT_EQ(Invoke(ascir_v1::CompareEqApi, kEq, {i64, i64}, {i64}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::CompareNeApi, kNe, {i64, i64}, {i64}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, FlashSoftmaxSucceeds) {
  const auto shape = MakeShape({64, 128});
  EXPECT_EQ(Invoke(ascir_v1::SoftmaxFlashV2, kFlashSoftmax, {shape}, {shape}), af::SUCCESS);
}

TEST_F(AscirApiPerfV1InvokeCoverageTest, LoadAndStoreInvokeDmaPath) {
  const auto shape = MakeShape({16, 64});
  EXPECT_EQ(Invoke(ascir_v1::LoadApi, kLoad, {shape}, {shape}), af::SUCCESS);
  EXPECT_EQ(Invoke(ascir_v1::StoreApi, kStore, {shape}, {shape}), af::SUCCESS);
}

}  // namespace
}  // namespace att
