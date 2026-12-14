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

#include "asc_graph_builder.h"
#include "platform/v1/template/unaligned_template.h"
#include "schedule_utils.h"

namespace {
using af::AscGraph;
using af::testing::AscGraphBuilder;
using af::testing::Sym;

AscGraph BuildLoadSharedWithOutsideConsumer() {
  return AscGraphBuilder("load_shared_with_outside")
      .Loops({Sym("s0"), Sym("s1")})
      .Data("data", 0)
      .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
      .Store("store_brc", "brc")
      .Output("out_brc", "store_brc")
      .Store("store_direct", "load")
      .Output("out_direct", "store_direct")
      .Build();
}

AscGraph BuildLoadOnlyUsedByBroadcast() {
  return AscGraphBuilder("load_only_broadcast")
      .Loops({Sym("s0"), Sym("s1")})
      .Data("data", 0)
      .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
      .Store("store", "brc")
      .Output("out", "store")
      .Build();
}

AscGraph BuildNonContinuousLoadSharedWithOutsideConsumer() {
  return AscGraphBuilder("non_continuous_load_shared")
      .Loops({Sym("s0"), Sym("s1")})
      .Data("data", 0)
      .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s2"), af::sym::kSymbolOne})
      .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
      .Store("store_brc", "brc")
      .Output("out_brc", "store_brc")
      .Store("store_direct", "load")
      .Output("out_direct", "store_direct")
      .Build();
}

AscGraph BuildElementwiseSharedWithOutsideConsumer() {
  return AscGraphBuilder("elementwise_shared_with_outside")
      .Loops({Sym("s0"), Sym("s1")})
      .Data("data", 0)
      .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Mul("mul", "load", "load")
      .Broadcast("brc", "mul", {Sym("s0"), Sym("s1")})
      .Store("store_brc", "brc")
      .Output("out_brc", "store_brc")
      .Store("store_direct", "mul")
      .Output("out_direct", "store_direct")
      .Build();
}
AscGraph BuildScalarBroadcastSharedWithOutsideConsumer() {
  return AscGraphBuilder("scalar_broadcast_shared_with_outside")
      .Loops({Sym("s0"), Sym("s1")})
      .Scalar("scalar", "1", af::DT_FLOAT)
      .BroadcastFromScalar("brc_scalar", "scalar")
      .Add("add", "brc_scalar", "brc_scalar")
      .Broadcast("brc_outer", "add", {Sym("s0"), Sym("s1")})
      .Store("store_brc", "brc_outer")
      .Output("out_brc", "store_brc")
      .Store("store_direct", "brc_scalar")
      .Output("out_direct", "store_direct")
      .Build();
}
}  // namespace

TEST(UnalignedTemplateTest, DetectsLoadSharedWithOutsideConsumer) {
  const auto graph = BuildLoadSharedWithOutsideConsumer();
  EXPECT_TRUE(optimize::UnalignedTemplate::HasSharedUnalignConflict(graph));
}

TEST(UnalignedTemplateTest, IgnoresLoadOnlyUsedByBroadcast) {
  const auto graph = BuildLoadOnlyUsedByBroadcast();
  EXPECT_FALSE(optimize::UnalignedTemplate::HasSharedUnalignConflict(graph));
}

TEST(UnalignedTemplateTest, IgnoresNonContinuousLoadKeptAlignedByRemovePad) {
  // Non-continuous Load will get a RemovePad and stay aligned, so the outside consumer reads
  // the compact RemovePad output instead of forcing an in-place unalign.
  const auto graph = BuildNonContinuousLoadSharedWithOutsideConsumer();
  EXPECT_FALSE(optimize::UnalignedTemplate::HasSharedUnalignConflict(graph));
}

TEST(UnalignedTemplateTest, DetectsElementwiseSharedWithOutsideConsumer) {
  const auto graph = BuildElementwiseSharedWithOutsideConsumer();
  EXPECT_TRUE(optimize::UnalignedTemplate::HasSharedUnalignConflict(graph));
}

TEST(UnalignedTemplateTest, IgnoresMultiConsumerScalarBroadcastKeptAlignedByRemovePad) {
  // IsScalarBroadcastNode() requires exactly one output. A scalar Broadcast that is also
  // consumed outside the region has two outputs, so NeedRemovePad() treats it as non-scalar
  // and keeps it aligned via a RemovePad.
  const auto graph = BuildScalarBroadcastSharedWithOutsideConsumer();
  EXPECT_FALSE(optimize::UnalignedTemplate::HasSharedUnalignConflict(graph));
}

// ==== Store 连通域坏点判定（HasBadNodeInStoreDomain）====
// 规则：从 Store 沿输入/输出边双向 BFS；撞墙点（非 scalar Broadcast / 非连续 Load）不沿输入边扩展，
// 输出边全部消费者同域；域内触及 Reduce 或 workspace 即整个 case 不生成非对齐模板。
namespace {
size_t CountNodesOfType(const af::AscGraph &graph, const std::string &type) {
  size_t count = 0;
  for (const auto &node : graph.GetAllNodes()) {
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
    if (asc_node != nullptr && std::string(asc_node->GetTypePtr()) == type) {
      ++count;
    }
  }
  return count;
}

af::Status GenerateUnaligned(const AscGraph &graph, af::AscGraph &new_case) {
  af::AscGraph based("unaligned_based_case");
  if (!based.CopyFrom(graph)) {
    return af::FAILED;
  }
  if (!new_case.CopyFrom(graph)) {
    return af::FAILED;
  }
  optimize::UnalignedTemplate tmpl;
  return tmpl.Generate(graph, based, new_case);
}

// 模拟对齐阶段的结果：Store 输出的尾轴按 32B 槽位 pad，vectorized_strides 非紧凑。
// 非对齐模板只为非连续的 Store 触发紧凑化，GM 侧 strides 必须保持连续。
void MarkStoreVectorizedPadded(AscGraph &graph, const char *store_name) {
  const auto store = graph.FindNode(store_name);
  ASSERT_NE(store, nullptr);
  auto &attr = store->outputs[0].attr;
  attr.vectorized_axis = attr.axis;
  attr.vectorized_strides = {Sym("s1") + Sym(2), af::sym::kSymbolOne};
}
}  // namespace

// load -> brc -> mul -> sum -> store：Store 沿输入边经 mul 触及 Reduce
AscGraph BuildReduceDownstreamOfBrc() {
  auto graph = AscGraphBuilder("reduce_downstream_of_brc")
                   .Loops({Sym("s0"), Sym("s1")})
                   .Data("data", 0)
                   .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
                   .Mul("mul", "brc", "brc")
                   .Sum("sum", "mul", {0})
                   .Store("store", "sum", {af::sym::kSymbolOne, Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Output("out", "store")
                   .Build();
  MarkStoreVectorizedPadded(graph, "store");
  return graph;
}

// load -> sum -> brc -> mul -> store：Reduce 在 brc 上游，brc 阻断输入方向，不连通
AscGraph BuildReduceUpstreamOfBrc() {
  auto graph = AscGraphBuilder("reduce_upstream_of_brc")
                   .Loops({Sym("s0"), Sym("s1")})
                   .Data("data", 0)
                   .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Sum("sum", "load", {0})
                   .Broadcast("brc", "sum", {Sym("s0"), Sym("s1")})
                   .Mul("mul", "brc", "brc")
                   .Store("store", "mul", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Output("out", "store")
                   .Build();
  MarkStoreVectorizedPadded(graph, "store");
  return graph;
}

// load -> brc -+-> mul -> store1
//               +-> sum -> store2：brc 多输出，输出边全连通，store1 域经 brc 触及 Reduce
AscGraph BuildReduceDownstreamOfMultiOutputBrc() {
  auto graph = AscGraphBuilder("reduce_downstream_of_multi_output_brc")
                   .Loops({Sym("s0"), Sym("s1")})
                   .Data("data", 0)
                   .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
                   .Mul("mul", "brc", "brc")
                   .Store("store_mul", "mul", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Output("out_mul", "store_mul", 0)
                   .Sum("sum", "brc", {0})
                   .Store("store_sum", "sum", {af::sym::kSymbolOne, Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Output("out_sum", "store_sum", 1)
                   .Build();
  MarkStoreVectorizedPadded(graph, "store_mul");
  MarkStoreVectorizedPadded(graph, "store_sum");
  return graph;
}

// load -> brc -> mul -> store：无 Reduce 的基线形态
AscGraph BuildBrcElewiseNoReduce() {
  auto graph = AscGraphBuilder("brc_elewise_no_reduce")
                   .Loops({Sym("s0"), Sym("s1")})
                   .Data("data", 0)
                   .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
                   .Mul("mul", "brc", "brc")
                   .Store("store", "mul", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Output("out", "store")
                   .Build();
  MarkStoreVectorizedPadded(graph, "store");
  return graph;
}

// load -> brc -> mul -> store_src -> ws_pre(Workspace 写入侧)
// ws_post(Workspace 读取侧) -> load_ws -> mul_ws -> store_ws：两个 Store 的连通域均触及 workspace
AscGraph BuildWorkspaceInStoreDomain() {
  return AscGraphBuilder("workspace_in_store_domain")
      .Loops({Sym("s0"), Sym("s1")})
      .Data("data", 0)
      .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Broadcast("brc", "load", {Sym("s0"), Sym("s1")})
      .Mul("mul", "brc", "brc")
      .Store("store_src", "mul", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Workspace("ws_pre", "store_src")
      .Workspace("ws_post")
      .Load("load_ws", "ws_post", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Mul("mul_ws", "load_ws", "load_ws")
      .Store("store_ws", "mul_ws", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
      .Output("out_ws", "store_ws")
      .Build();
}

TEST(UnalignedTemplateReduceDomainTest, ReducePassesWhitelistButRejectedByDomain) {
  const auto graph = BuildReduceDownstreamOfBrc();
  EXPECT_TRUE(optimize::ScheduleUtils::NotNeedAlignVectorStride(graph));
  EXPECT_FALSE(optimize::UnalignedTemplate::HasSharedUnalignConflict(graph));
  EXPECT_TRUE(optimize::UnalignedTemplate::HasBadNodeInStoreDomain(graph));

  af::AscGraph new_case("reduce_downstream_case");
  EXPECT_EQ(GenerateUnaligned(graph, new_case), af::FAILED);
  EXPECT_EQ(CountNodesOfType(new_case, "RemovePad"), 0UL);
}

TEST(UnalignedTemplateReduceDomainTest, ReduceUpstreamOfBrcIsolatedByWall) {
  const auto graph = BuildReduceUpstreamOfBrc();
  EXPECT_FALSE(optimize::UnalignedTemplate::HasBadNodeInStoreDomain(graph));

  af::AscGraph new_case("reduce_upstream_case");
  ASSERT_EQ(GenerateUnaligned(graph, new_case), af::SUCCESS);
  EXPECT_EQ(CountNodesOfType(new_case, "RemovePad"), 1UL);
}

TEST(UnalignedTemplateReduceDomainTest, MultiOutputBroadcastConnectsAllConsumers) {
  const auto graph = BuildReduceDownstreamOfMultiOutputBrc();
  EXPECT_TRUE(optimize::UnalignedTemplate::HasBadNodeInStoreDomain(graph));

  af::AscGraph new_case("multi_output_brc_case");
  EXPECT_EQ(GenerateUnaligned(graph, new_case), af::FAILED);
}

TEST(UnalignedTemplateReduceDomainTest, WorkspaceInStoreDomainRejected) {
  // workspace 两侧的布局由跨子图的写入方决定，Store 连通域触及 workspace（读侧或写侧）即不生成
  const auto graph = BuildWorkspaceInStoreDomain();
  EXPECT_TRUE(optimize::UnalignedTemplate::HasBadNodeInStoreDomain(graph));

  af::AscGraph new_case("workspace_domain_case");
  EXPECT_EQ(GenerateUnaligned(graph, new_case), af::FAILED);
  EXPECT_EQ(CountNodesOfType(new_case, "RemovePad"), 0UL);
}

TEST(UnalignedTemplateReduceDomainTest, NoReduceGraphStillGenerates) {
  const auto graph = BuildBrcElewiseNoReduce();
  EXPECT_FALSE(optimize::UnalignedTemplate::HasBadNodeInStoreDomain(graph));

  af::AscGraph new_case("no_reduce_case");
  ASSERT_EQ(GenerateUnaligned(graph, new_case), af::SUCCESS);
  EXPECT_EQ(CountNodesOfType(new_case, "RemovePad"), 1UL);
}

namespace {
AscGraph BuildReduceUpstreamOfBrcWithDirectLoad(const std::string &name) {
  auto graph = AscGraphBuilder(name)
                   .Loops({Sym("s0"), Sym("s1")})
                   .Data("data", 0)
                   .Load("load", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Sum("sum", "load", {0})
                   .Broadcast("brc", "sum", {Sym("s0"), Sym("s1")})
                   .Load("load_direct", "data", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Div("div", "load_direct", "brc")
                   .Store("store", "div", {Sym("s0"), Sym("s1")}, {Sym("s1"), af::sym::kSymbolOne})
                   .Output("out", "store")
                   .Build();
  MarkStoreVectorizedPadded(graph, "store");
  return graph;
}
}  // namespace

TEST(UnalignedTemplateReduceDomainTest, NormRecomputeTemplateIsSkipped) {
  const auto graph =
      BuildReduceUpstreamOfBrcWithDirectLoad(std::string("fused") + optimize::kNormRecomputeNameSuffix + "_0");
  EXPECT_TRUE(optimize::UnalignedTemplate::IsNormRecomputeTemplate(graph));

  af::AscGraph new_case("norm_recompute_case");
  EXPECT_EQ(GenerateUnaligned(graph, new_case), af::FAILED);
  EXPECT_EQ(CountNodesOfType(new_case, "RemovePad"), 0UL);
}

TEST(UnalignedTemplateReduceDomainTest, OtherReduceTemplateStillGenerates) {
  const auto graph = BuildReduceUpstreamOfBrcWithDirectLoad("reduce_upstream_of_brc_with_direct_load");
  EXPECT_FALSE(optimize::UnalignedTemplate::IsNormRecomputeTemplate(graph));

  af::AscGraph new_case("reduce_direct_load_case");
  ASSERT_EQ(GenerateUnaligned(graph, new_case), af::SUCCESS);
  EXPECT_EQ(CountNodesOfType(new_case, "RemovePad"), 1UL);
}
