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

#include <string>
#include <vector>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "codegen_kernel_loop.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

namespace {

class ShallowDoubleTileMockCall : public virtual codegen::ApiCall {
 public:
  explicit ShallowDoubleTileMockCall(const std::string &api_name) : codegen::ApiCall(api_name) {}

  Status Generate(const codegen::TPipe &tpipe, const std::vector<af::AxisId> &current_axis,
                  std::string &result) const override {
    result = this->type + "();\n";
    return 0;
  }
};

}  // namespace

TEST(CodegenKernel, ShallowDoubleTileEmitsFusedBroadcastDeclaration) {
  // double-tile 图（tensor 含两个 TileInner 向量化轴）但循环嵌套深度 <= kDoubleTileAxisSize。
  // 此时调用点按非 double-tile 生成 enable_cache_fused_brc_axis 守卫，声明点必须同步生成
  // 同名变量，否则生成的内核会因 undeclared identifier 编译失败。
  af::Axis a{.id = 0, .name = "a", .size = af::Symbol(64)};
  af::Axis r{.id = 1, .name = "r", .size = af::Symbol(64)};
  af::Axis at{.id = 2, .name = "at", .type = af::Axis::Type::kAxisTypeTileOuter, .size = af::Symbol(4)};
  af::Axis ai{.id = 3, .name = "ai", .type = af::Axis::Type::kAxisTypeTileInner, .size = af::Symbol(16)};
  af::Axis rt{.id = 4, .name = "rt", .type = af::Axis::Type::kAxisTypeTileOuter, .size = af::Symbol(4)};
  af::Axis ri{.id = 5, .name = "ri", .type = af::Axis::Type::kAxisTypeTileInner, .size = af::Symbol(16)};
  at.from = ai.from = {a.id};
  rt.from = ri.from = {r.id};
  at.split_pair_other_id = ai.id;
  ai.split_pair_other_id = at.id;
  rt.split_pair_other_id = ri.id;
  ri.split_pair_other_id = rt.id;
  codegen::Tiler tiler;
  for (const auto &axis : {a, r, at, ai, rt, ri}) {
    ASSERT_EQ(tiler.AddAxis(axis), af::SUCCESS);
    tiler.axis_map.at(axis.id).is_split_b = true;
  }
  af::AscGraph graph("shallow_double_tile_cache");
  af::ascir_op::Data input("input", graph);
  auto node = graph.FindNode("input");
  auto tensor = node->outputs[0];
  tensor.attr.dtype = ge::DT_FLOAT;
  tensor.attr.axis = {ai.id, ri.id};
  tensor.attr.repeats = {ai.size, ri.size};
  tensor.attr.strides = {ri.size, One};
  tensor.attr.vectorized_axis = {ai.id, ri.id};
  tensor.attr.vectorized_strides = {ri.size, One};
  tensor.attr.mem.position = af::Position::kPositionVecIn;
  codegen::TPipe tpipe("tpipe", tiler);
  std::string dtype_name("float");
  tpipe.tensors.emplace(0, codegen::Tensor(tensor, dtype_name));
  codegen::Loop shallow(at.id);
  shallow.is_graph_has_reduce_node = true;
  ShallowDoubleTileMockCall call("cached_call");
  call.node = node;
  call.enable_cache = true;
  call.exec_condition = af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis;
  call.unit = af::ComputeUnit::kUnitVector;
  shallow.AddCall(&call);
  std::string source;
  ASSERT_EQ(shallow.Generate(tiler, tpipe, source), af::SUCCESS);
  EXPECT_NE(source.find("bool enable_cache_fused_brc_axis = "), std::string::npos);
  EXPECT_NE(source.find("if (enable_cache_fused_brc_axis)"), std::string::npos);
}
