/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "api_tiling_gen/api_tiling_gen_register.h"
#include "ascir_ops.h"
#include "base/att_const_values.h"
#include "common_gen_utils.h"
#include "common_utils.h"
#include "graph/types_af.h"
#include "graph_construct_utils.h"

using namespace att;
using namespace af::ascir_op;

namespace af {
namespace ascir {
namespace cg {

namespace {

bool IsValidPermutation(const std::vector<int64_t> &perm) {
  std::set<int64_t> unique(perm.begin(), perm.end());
  if (unique.size() != perm.size()) {
    return false;
  }
  for (auto idx : perm) {
    if (idx < 0 || idx >= static_cast<int64_t>(perm.size())) {
      return false;
    }
  }
  return true;
}

void SetMemReuseIds(const std::vector<std::pair<std::string, int>> &id_map, af::AscGraph &graph) {
  for (const auto &[name, id] : id_map) {
    auto node = graph.FindNode(name.c_str());
    if (node != nullptr) {
      node->outputs[0].attr.mem.reuse_id = id;
    }
  }
}

std::vector<af::Expression> CalcTransposedStrides(const std::vector<af::Expression> &dims,
                                                  const std::vector<int64_t> &perm) {
  std::vector<af::Expression> strides(perm.size());
  af::Expression stride = af::Symbol(1);
  for (int i = static_cast<int>(perm.size()) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride = stride * dims[perm[i]];
  }
  return strides;
}

af::Expression One = af::Symbol(1);

}  // namespace

af::Status BuildIssue347PadGraph(af::AscGraph &graph, const std::vector<int64_t> &perm = {1, 0}) {
  if (perm.size() != 2 || !IsValidPermutation(perm)) {
    return af::FAILED;
  }
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  std::vector<af::Axis> axes = {z0, z1};
  std::vector<af::Expression> dims = {s0, s1};

  auto [z0T, z0t] = graph.TileSplit(z0.id);
  auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
  auto data1 = graph.CreateContiguousData("input1", ge::DT_FLOAT, {z0, z1}, 0, ge::FORMAT_ND);
  auto data2 = graph.CreateContiguousData("input2", ge::DT_FLOAT, {z0, z1}, 1, ge::FORMAT_ND);
  *data1.repeats = {s0, s1};
  *data2.repeats = {s0, s1};
  *data1.strides = {s1, One};
  *data2.strides = {s1, One};

  LOOP(*z0TB) {
    LOOP(*z0Tb) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 2);
      auto load2 = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto add = Add("add", load1, load2).TBuf(Position::kPositionVecCalc);
      *(add.vectorized_axis) = {z0.id, z1.id};
      *(add.axis) = {z0.id, z1.id};
      *(add.repeats) = {s0, s1};
      *(add.strides) = {s1, One};

      auto pad = Pad("pad", add).TQue(Position::kPositionVecOut, 1, 2);
      *(pad.vectorized_axis) = {axes[perm[0]].id, axes[perm[1]].id};
      *(pad.axis) = {axes[perm[0]].id, axes[perm[1]].id};
      *(pad.repeats) = {dims[perm[0]], dims[perm[1]]};
      *(pad.strides) = CalcTransposedStrides(dims, perm);
      auto store = Store("store", pad);
      auto output = Output("output", store);
      SetMemReuseIds({{"load1", 0}, {"load2", 1}, {"pad", 2}, {"add", 3}}, graph);
    }
  }

  auto pad_node = graph.FindNode("pad");
  if (pad_node == nullptr) {
    return af::FAILED;
  }
  pad_node->attr.api.unit = ComputeUnit::kUnitVector;
  GraphConstructUtils::UpdateGraphVectorizedStride(graph);
  return af::SUCCESS;
}

af::Status BuildIssue347TransposeGraph(af::AscGraph &graph, const std::vector<int64_t> &perm = {1, 0}) {
  if (perm.size() != 2 || !IsValidPermutation(perm)) {
    return af::FAILED;
  }
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  std::vector<af::Axis> axes = {z0, z1};
  std::vector<af::Expression> dims = {s0, s1};

  auto [z0T, z0t] = graph.TileSplit(z0.id);
  auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
  auto data1 = graph.CreateContiguousData("input1", ge::DT_FLOAT, {z0, z1}, 0, ge::FORMAT_ND);
  auto data2 = graph.CreateContiguousData("input2", ge::DT_FLOAT, {z0, z1}, 1, ge::FORMAT_ND);
  *data1.repeats = {s0, s1};
  *data2.repeats = {s0, s1};
  *data1.strides = {s1, One};
  *data2.strides = {s1, One};

  LOOP(*z0TB) {
    LOOP(*z0Tb) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 2);
      auto load2 = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto add = Add("add", load1, load2).TBuf(Position::kPositionVecCalc);
      *(add.vectorized_axis) = {z0.id, z1.id};
      *(add.axis) = {z0.id, z1.id};
      *(add.repeats) = {s0, s1};
      *(add.strides) = {s1, One};

      auto transpose = Transpose("transpose", add).TQue(Position::kPositionVecOut, 1, 2);
      *(transpose.vectorized_axis) = {axes[perm[0]].id, axes[perm[1]].id};
      *(transpose.axis) = {axes[perm[0]].id, axes[perm[1]].id};
      *(transpose.repeats) = {dims[perm[0]], dims[perm[1]]};
      *(transpose.strides) = CalcTransposedStrides(dims, perm);
      auto store = Store("store", transpose);
      auto output = Output("output", store);
      SetMemReuseIds({{"load1", 0}, {"load2", 1}, {"transpose", 2}, {"add", 3}}, graph);
    }
  }

  auto transpose_node = graph.FindNode("transpose");
  if (transpose_node == nullptr) {
    return af::FAILED;
  }
  transpose_node->attr.api.unit = ComputeUnit::kUnitVector;
  GraphConstructUtils::UpdateGraphVectorizedStride(graph);
  return af::SUCCESS;
}

}  // namespace cg
}  // namespace ascir
}  // namespace af

namespace att {
namespace {

class ApiTilingPadTransposeCoverageTest : public testing::Test {};

TEST_F(ApiTilingPadTransposeCoverageTest, PadDefineHeadFilesAndCall) {
  af::AscGraph graph("issue347_pad");
  ASSERT_EQ(af::ascir::cg::BuildIssue347PadGraph(graph, {1, 0}), af::SUCCESS);
  auto pad = graph.FindNode("pad");
  ASSERT_NE(pad, nullptr);

  auto &registry = ApiTilingGenRegistry::Instance();
  auto define = registry.GetApiTilingGenImplFunc(kPad);
  auto call = registry.GetApiTilingGenInvokeFunc(kPad);
  auto headers = registry.GetApiTilingGenHeadFiles(kPad);
  ASSERT_NE(define, nullptr);
  ASSERT_NE(call, nullptr);
  ASSERT_NE(headers, nullptr);

  std::string define_code;
  EXPECT_EQ(define("TilingData", graph, pad, define_code, 0U), af::SUCCESS);
  EXPECT_TRUE(define_code.empty());

  std::string head_code;
  EXPECT_EQ(headers("TilingData", graph, pad, head_code, 0U), af::SUCCESS);
  EXPECT_NE(head_code.find("lib/pad/pad_tiling.h"), std::string::npos);
  EXPECT_NE(head_code.find("lib/pad/pad_tilingdata.h"), std::string::npos);

  std::string call_code;
  EXPECT_EQ(call("TilingData", graph, pad, call_code, 0U), af::SUCCESS);
  EXPECT_FALSE(call_code.empty());
  EXPECT_NE(call_code.find("PadTiling"), std::string::npos);
}

TEST_F(ApiTilingPadTransposeCoverageTest, TransposeDefineHeadFilesAndCall) {
  af::AscGraph graph("issue347_transpose");
  ASSERT_EQ(af::ascir::cg::BuildIssue347TransposeGraph(graph, {1, 0}), af::SUCCESS);
  auto transpose = graph.FindNode("transpose");
  ASSERT_NE(transpose, nullptr);

  auto &registry = ApiTilingGenRegistry::Instance();
  auto define = registry.GetApiTilingGenImplFunc(kTranspose);
  auto call = registry.GetApiTilingGenInvokeFunc(kTranspose);
  auto headers = registry.GetApiTilingGenHeadFiles(kTranspose);
  ASSERT_NE(define, nullptr);
  ASSERT_NE(call, nullptr);
  ASSERT_NE(headers, nullptr);

  std::string define_code;
  EXPECT_EQ(define("TilingData", graph, transpose, define_code, 0U), af::SUCCESS);
  EXPECT_FALSE(define_code.empty());
  EXPECT_NE(define_code.find("GetConfusionTranspose"), std::string::npos);

  std::string head_code;
  EXPECT_EQ(headers("TilingData", graph, transpose, head_code, 0U), af::SUCCESS);
  EXPECT_NE(head_code.find("AutoFuseTransposeType"), std::string::npos);

  std::string call_code;
  EXPECT_EQ(call("TilingData", graph, transpose, call_code, 0U), af::SUCCESS);
  EXPECT_FALSE(call_code.empty());
  EXPECT_NE(call_code.find("GetConfusionTransposeTilingInfo"), std::string::npos);
}

TEST_F(ApiTilingPadTransposeCoverageTest, TransposeInvalidPermuteFailsCall) {
  af::AscGraph graph("issue347_transpose_invalid");
  ASSERT_EQ(af::ascir::cg::BuildIssue347TransposeGraph(graph, {1, 0}), af::SUCCESS);
  auto transpose = graph.FindNode("transpose");
  ASSERT_NE(transpose, nullptr);

  // Identity mapping {0,1} is not in kPermutationTable.
  transpose->outputs[0].attr.vectorized_axis = transpose->inputs[0].attr.vectorized_axis;

  auto call = ApiTilingGenRegistry::Instance().GetApiTilingGenInvokeFunc(kTranspose);
  ASSERT_NE(call, nullptr);
  std::string call_code;
  EXPECT_NE(call("TilingData", graph, transpose, call_code, 0U), af::SUCCESS);
}

}  // namespace
}  // namespace att
