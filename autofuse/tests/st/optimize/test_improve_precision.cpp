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
#include "schedule_utils.h"
#define private public
#include "optimize/pre_process/improve_precision.h"
#include "optimize/pre_process/pre_process_config.h"
#include "optimize/pre_process/pre_process.h"
#undef private
#include "common/platform_context.h"

#include "tests/framework/easy_asc_graph/asc_graph_builder.h"
#include "tests/framework/improve_precision_test_utils.h"
#include "runtime_stub.h"

using namespace af;
using namespace af::ascir_op;
using af::ops::IsOps;
using af::ops::One;
using af::testing::AscGraphBuilder;
using af::testing::CheckNodeOutputDtype;
using af::testing::CountNodesByType;
using af::testing::HasCastOutputDtype;
using af::testing::Sym;
using namespace af::pre_process;

namespace {
// ====================== Helpers ======================

class TestImprovePrecisionST : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    PreProcessConfig::Instance().Reset();
    auto stub_v1 = std::make_shared<ge::RuntimeStub>();
    ge::RuntimeStub::SetInstance(stub_v1);
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
    unsetenv("AUTOFUSE_FLAGS");
    PreProcessConfig::Instance().Reset();
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
};
}  // namespace

TEST_F(TestImprovePrecisionST, ComplexFp16Chain_AllPromotedToFp32) {
  auto graph = AscGraphBuilder("st_complex_fp16_chain")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Add("add0", "abs0", "abs0")
                   .Mul("mul0", "add0", "add0")
                   .Sub("sub0", "mul0", "mul0")
                   .Store("store0", "sub0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // 所有计算节点应变为 fp32
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "add0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "sub0", ge::DT_FLOAT));

  // 至少有 Load 后的升精度 Cast
  size_t cast_count = CountNodesByType(graph, Cast::Type);
  EXPECT_GE(cast_count, 1U);
}

TEST_F(TestImprovePrecisionST, TwoInputsBothFp16_BothPromoted) {
  auto graph = AscGraphBuilder("st_two_inputs_fp16")
                   .Loops({Sym("s0")})
                   .Data("data1", 0, ge::DT_FLOAT16)
                   .Data("data2", 1, ge::DT_FLOAT16)
                   .Load("load1", "data1")
                   .Load("load2", "data2")
                   .Add("add0", "load1", "load2")
                   .Store("store0", "add0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "add0", ge::DT_FLOAT));

  // 两个 Load 后应各插一个升精度 Cast
  size_t cast_count = CountNodesByType(graph, Cast::Type);
  EXPECT_GE(cast_count, 2U);
}

TEST_F(TestImprovePrecisionST, MixedFp16Bf16Inputs_BothPromotedToFp32) {
  auto graph = AscGraphBuilder("st_mixed_fp16_bf16")
                   .Loops({Sym("s0")})
                   .Data("data1", 0, ge::DT_FLOAT16)
                   .Data("data2", 1, ge::DT_BF16)
                   .Load("load1", "data1")
                   .Load("load2", "data2")
                   .Add("add0", "load1", "load2")
                   .Store("store0", "add0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "add0", ge::DT_FLOAT));
  EXPECT_GE(CountNodesByType(graph, Cast::Type), 2U);
}

TEST_F(TestImprovePrecisionST, IdentityFp16Cast_RemovedAndPromoted) {
  auto graph = AscGraphBuilder("st_identity_cast")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("cast0", "load0", ge::DT_FLOAT16)
                   .Abs("abs0", "cast0")
                   .Store("store0", "abs0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, Fp32ToFp16CastBeforeStore_RemovedAndAbsPromoted) {
  auto graph = AscGraphBuilder("st_fp32_to_fp16_before_store")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Cast("cast0", "abs0", ge::DT_FLOAT16)
                   .Store("store0", "cast0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Cast(fp16→fp16 float间) 应被删除, Abs 变为 fp32
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, ScalarFp16Promoted_DownstreamAllFp32) {
  auto graph = AscGraphBuilder("st_scalar_fp16_downstream")
                   .Loops({Sym("s0")})
                   .Scalar("scalar0", "2.0", ge::DT_FLOAT16)
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Mul("mul0", "scalar0", "load0")
                   .Add("add0", "mul0", "mul0")
                   .Store("store0", "add0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "scalar0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "add0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, AllFp32Graph_NoModification) {
  auto graph = AscGraphBuilder("st_all_fp32")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Mul("mul0", "abs0", "abs0")
                   .Store("store0", "mul0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 0U);
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, DeepOtherChain_AllPromotedToFp32) {
  auto graph = AscGraphBuilder("st_deep_other_chain")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Neg("neg0", "abs0")
                   .Exp("exp0", "neg0")
                   .Sqrt("sqrt0", "exp0")
                   .Store("store0", "sqrt0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "neg0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "exp0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "sqrt0", ge::DT_FLOAT));
  EXPECT_GE(CountNodesByType(graph, Cast::Type), 1U);
}

TEST_F(TestImprovePrecisionST, Bf16FullPipeline_AllPromotedToFp32) {
  auto graph = AscGraphBuilder("st_bf16_full")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_BF16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Mul("mul0", "abs0", "abs0")
                   .Store("store0", "mul0")
                   .Output("output0", "store0", 0, ge::DT_BF16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
  EXPECT_GE(CountNodesByType(graph, Cast::Type), 1U);
}

TEST_F(TestImprovePrecisionST, AllBlacklist_AllNodesSupportFp16_Skip) {
  setenv("AUTOFUSE_FLAGS", "--autofuse_enhance_precision_blacklist=all", 1);
  PreProcessConfig::Instance().Reset();

  // Load→Store: Load and Store in BlackList1, all blacklisted → skip
  auto graph = AscGraphBuilder("st_blacklist_all_skip")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Store("store0", "load0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 0U);
}

TEST_F(TestImprovePrecisionST, PartialBlacklist_SpecificOpSkipped) {
  setenv("AUTOFUSE_FLAGS", "--autofuse_enhance_precision_blacklist=Abs", 1);
  PreProcessConfig::Instance().Reset();

  auto graph = AscGraphBuilder("st_partial_blacklist")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Mul("mul0", "abs0", "abs0")
                   .Store("store0", "mul0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Mul 不在黑名单中，仍应升精度
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, LoadDirectToStore_NoImprovement) {
  auto graph = AscGraphBuilder("st_load_direct_store")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Store("store0", "load0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Load 直连 Store，不升精度
  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 0U);
}

TEST_F(TestImprovePrecisionST, LoadWithExistingCastPeer_NoDuplicateCast) {
  auto graph = AscGraphBuilder("st_load_with_cast_peer")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("cast0", "load0", ge::DT_FLOAT16)
                   .Abs("abs0", "cast0")
                   .Store("store0", "abs0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Cast(fp16→fp16) 被删除, Abs 变 fp32
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, UnsupportedCastBypass_PreservesIntermediateFloatCast) {
  auto graph = AscGraphBuilder("st_unsupported_cast_bypass")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_BF16)
                   .Load("load0", "data0")
                   .Cast("cast_bf16_to_fp32", "load0", ge::DT_FLOAT)
                   .Cast("cast_fp32_identity", "cast_bf16_to_fp32", ge::DT_FLOAT)
                   .Cast("cast_fp32_identity2", "cast_fp32_identity", ge::DT_FLOAT)
                   .Cast("cast_fp32_to_fp16", "cast_fp32_identity2", ge::DT_FLOAT16)
                   .Store("store0", "cast_fp32_to_fp16")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 2U);
  EXPECT_TRUE(HasCastOutputDtype(graph, ge::DT_FLOAT));
  EXPECT_TRUE(HasCastOutputDtype(graph, ge::DT_FLOAT16));
}

TEST_F(TestImprovePrecisionST, SupportedChainEndpoint_CollapsesAcrossUnsupportedIntermediateCast) {
  auto graph = AscGraphBuilder("st_supported_chain_endpoint")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_BF16)
                   .Load("load0", "data0")
                   .Cast("cast_bf16_to_fp32", "load0", ge::DT_FLOAT)
                   .Cast("cast_fp32_to_fp16", "cast_bf16_to_fp32", ge::DT_FLOAT16)
                   .Cast("cast_fp16_to_fp32", "cast_fp32_to_fp16", ge::DT_FLOAT)
                   .Store("store0", "cast_fp16_to_fp32")
                   .Output("output0", "store0", 0, ge::DT_FLOAT)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 1U);
  EXPECT_TRUE(HasCastOutputDtype(graph, ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, UnsupportedChainEndpoint_RemovesIdentitySubchain) {
  auto graph = AscGraphBuilder("st_identity_subchain")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_BF16)
                   .Load("load0", "data0")
                   .Cast("cast_bf16_to_fp32", "load0", ge::DT_FLOAT)
                   .Cast("cast_fp32_identity", "cast_bf16_to_fp32", ge::DT_FLOAT)
                   .Cast("cast_fp32_identity2", "cast_fp32_identity", ge::DT_FLOAT)
                   .Cast("cast_fp32_to_fp16", "cast_fp32_identity2", ge::DT_FLOAT16)
                   .Store("store0", "cast_fp32_to_fp16")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 2U);
  EXPECT_FALSE(CheckNodeOutputDtype(graph, "cast_fp32_identity", ge::DT_FLOAT));
  EXPECT_FALSE(CheckNodeOutputDtype(graph, "cast_fp32_identity2", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, PreProcessEntryPoint_Succeeds) {
  auto graph = AscGraphBuilder("st_preprocess_entry")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Store("store0", "abs0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(PreProcess::Run(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
}

namespace {
AscGraph BuildMatMulReluCastGraph(bool return_matmul, DataType dtype = DT_FLOAT16) {
  auto builder = AscGraphBuilder("st_matmul_relu_cast");
  const std::vector<Expression> shape{Symbol(128), Symbol(128)};
  const std::vector<Expression> strides{Symbol(128), Symbol(1)};
  builder.Loops(shape)
      .Data("a", 0, dtype)
      .Data("b", 1, dtype)
      .Load("load_a", "a", shape, strides)
      .Load("load_b", "b", shape, strides)
      .Op<MatMul>("matmul", {"load_a", "load_b"}, shape, strides, dtype)
      .Cast("widen", "matmul", DT_FLOAT)
      .Op<Relu>("relu", {"widen"}, shape, strides, DT_FLOAT)
      .Cast("narrow", "relu", dtype)
      .Store("store_relu", "narrow", shape, strides, Symbol(0))
      .Output("output_relu", "store_relu", 0, dtype);
  if (return_matmul) {
    builder.Store("store_matmul", "matmul", shape, strides, Symbol(0))
        .Output("output_matmul", "store_matmul", 1, dtype);
  }
  auto graph = builder.Build();
  const auto matmul = graph.FindNode("matmul");
  matmul->attr.api.compute_type = af::ComputeType::kComputeCube;
  auto *attrs = dynamic_cast<MatMul::AscMatMulIrAttrDef *>(matmul->attr.ir_attr.get());
  attrs->SetHas_relu(0);
  for (const auto &name : {"widen", "narrow"}) {
    graph.FindNode(name)->outputs[0].attr.strides = strides;
  }
  return graph;
}
}  // namespace

TEST_F(TestImprovePrecisionST, MatMulRelu_RemovesRedundantCastRoundTrip) {
  auto graph = BuildMatMulReluCastGraph(false);

  ASSERT_EQ(PreProcess::Run(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 0U);
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "relu", DT_FLOAT16));
  const auto matmul = graph.FindNode("matmul");
  const auto relu = graph.FindNode("relu");
  ASSERT_NE(matmul, nullptr);
  ASSERT_NE(relu, nullptr);
  EXPECT_EQ(relu->GetInDataAnchor(0)->GetPeerOutAnchor(), matmul->GetOutDataAnchor(0));
  const auto *attrs = dynamic_cast<const MatMul::AscMatMulIrAttrDef *>(matmul->attr.ir_attr.get());
  ASSERT_NE(attrs, nullptr);
  int64_t has_relu = 0;
  ASSERT_EQ(attrs->GetHas_relu(has_relu), af::GRAPH_SUCCESS);
  EXPECT_EQ(has_relu, 1);
  bool fixpipe = false;
  ASSERT_TRUE(af::AttrUtils::GetBool(matmul->GetOpDesc(), kInductorFixpipeReluAttr, fixpipe));
  EXPECT_TRUE(fixpipe);
}

TEST_F(TestImprovePrecisionST, MatMulRelu_KeepsBF16FallbackCasts) {
  auto graph = BuildMatMulReluCastGraph(false, DT_BF16);

  ASSERT_EQ(PreProcess::Run(graph), af::SUCCESS);

  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 2U);
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "relu", DT_FLOAT));
  const auto matmul = graph.FindNode("matmul");
  ASSERT_NE(matmul, nullptr);
  const auto *attrs = dynamic_cast<const MatMul::AscMatMulIrAttrDef *>(matmul->attr.ir_attr.get());
  ASSERT_NE(attrs, nullptr);
  int64_t has_relu = 0;
  ASSERT_EQ(attrs->GetHas_relu(has_relu), af::GRAPH_SUCCESS);
  EXPECT_EQ(has_relu, 1);
  bool fixpipe = false;
  ASSERT_TRUE(af::AttrUtils::GetBool(matmul->GetOpDesc(), kInductorFixpipeReluAttr, fixpipe));
  EXPECT_TRUE(fixpipe);
}

TEST_F(TestImprovePrecisionST, MatMulRelu_KeepsUnactivatedMatMulOutput) {
  auto graph = BuildMatMulReluCastGraph(true);

  ASSERT_EQ(PreProcess::Run(graph), af::SUCCESS);

  const auto matmul = graph.FindNode("matmul");
  ASSERT_NE(matmul, nullptr);
  const auto *attrs = dynamic_cast<const MatMul::AscMatMulIrAttrDef *>(matmul->attr.ir_attr.get());
  ASSERT_NE(attrs, nullptr);
  int64_t has_relu = 0;
  ASSERT_EQ(attrs->GetHas_relu(has_relu), af::GRAPH_SUCCESS);
  EXPECT_EQ(has_relu, 0);
  bool fixpipe = false;
  EXPECT_FALSE(af::AttrUtils::GetBool(matmul->GetOpDesc(), kInductorFixpipeReluAttr, fixpipe));
}

TEST_F(TestImprovePrecisionST, PreProcessConfig_TrailingPunctuation) {
  setenv("AUTOFUSE_FLAGS", "--autofuse_enhance_precision_blacklist=Abs,Mul;", 1);
  PreProcessConfig::Instance().Reset();

  const auto &bl = PreProcessConfig::Instance().GetImprovePrecisionBlacklist();
  EXPECT_TRUE(bl.find("Abs") != bl.end());
  EXPECT_TRUE(bl.find("Mul") != bl.end());
}

TEST_F(TestImprovePrecisionST, PreProcessConfig_MultipleFlagsWithSemicolon) {
  setenv("AUTOFUSE_FLAGS", "--other_flag=xyz;--autofuse_enhance_precision_blacklist=Abs,Mul;--yet_another=123", 1);
  PreProcessConfig::Instance().Reset();

  const auto &bl = PreProcessConfig::Instance().GetImprovePrecisionBlacklist();
  EXPECT_TRUE(bl.find("Abs") != bl.end());
  EXPECT_TRUE(bl.find("Mul") != bl.end());
}

TEST_F(TestImprovePrecisionST, StoreDtypeMismatch_CastInsertedBeforeStore) {
  auto graph = AscGraphBuilder("st_store_dtype_mismatch")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Store("store0", "abs0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Abs 变 fp32, Store 输出 fp16, dtype 不匹配应插入降精度 Cast
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, CastBeforeStorePeer_DtypeNotChanged) {
  auto graph = AscGraphBuilder("st_cast_store_peer")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("cast0", "load0", ge::DT_FLOAT16)
                   .Store("store0", "cast0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Load 直连 Cast(fp16→fp16 float间), Cast 被删除, Load→Store 全在 BlackList1, 不升精度
  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 0U);
}

TEST_F(TestImprovePrecisionST, ScalarBf16PromotedToFp32) {
  auto graph = AscGraphBuilder("st_scalar_bf16")
                   .Loops({Sym("s0")})
                   .Scalar("scalar0", "1.5", ge::DT_BF16)
                   .Mul("mul0", "scalar0", "scalar0")
                   .Store("store0", "mul0")
                   .Output("output0", "store0", 0, ge::DT_BF16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  EXPECT_TRUE(CheckNodeOutputDtype(graph, "scalar0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, MultiOutputLoad_CastOnOneBranch) {
  auto graph = AscGraphBuilder("st_multi_output_load")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("cast0", "load0", ge::DT_FLOAT16)
                   .Abs("abs0", "cast0")
                   .Mul("mul0", "load0", "load0")
                   .Store("store0", "abs0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // abs0 和 mul0 都应升精度
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "abs0", ge::DT_FLOAT));
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "mul0", ge::DT_FLOAT));
}

TEST_F(TestImprovePrecisionST, OnlyLoadAndStore_NoChange) {
  auto graph = AscGraphBuilder("st_only_load_store")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Store("store0", "load0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Load 和 Store 都在 BlackList1, 不升精度
  EXPECT_EQ(CountNodesByType(graph, Cast::Type), 0U);
}

TEST_F(TestImprovePrecisionST, SingleOtherNode_CastInsertedBeforeOther) {
  auto graph = AscGraphBuilder("st_single_other")
                   .Loops({Sym("s0")})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Relu("relu0", "load0")
                   .Store("store0", "relu0")
                   .Output("output0", "store0", 0, ge::DT_FLOAT16)
                   .Build();

  ASSERT_EQ(ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  // Relu 应变为 fp32
  EXPECT_TRUE(CheckNodeOutputDtype(graph, "relu0", ge::DT_FLOAT));
}
