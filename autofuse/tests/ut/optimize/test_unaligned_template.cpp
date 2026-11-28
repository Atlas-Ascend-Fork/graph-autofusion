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
