/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "vf_loop.h"
#include "micro_api_call.h"
using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;
namespace {
class TracingMicroApiCall final : public MicroApiCall {
 public:
  TracingMicroApiCall(const std::string &name, int64_t input, int64_t output) : MicroApiCall(name) {
    unit = af::ComputeUnit::kUnitVector;
    AddInput(input);
    AddOutput(output);
  }

  Status Generate(const TensorManager &, const TPipe &, CallParam &param, std::string &result) override {
    result = "trace_" + GetMicroApiName() + "_" + std::to_string(GetOutputTensorIdByIndex(0)) + "(" + param.offset +
             ", " + param.p_reg + ");\n";
    return af::SUCCESS;
  }
};

void InitCvRowInvariantLayout(af::AscGraph &graph, TPipe &tpipe, af::AxisId m_axis, af::AxisId n_axis) {
  tpipe.cv_fusion_type = ::ascir::CubeTemplateType::kUBFuse;
  tpipe.cv_output_broadcast = true;
  tpipe.cv_n_batch = true;
  tpipe.cv_m_axis = m_axis;
  tpipe.cv_n_axis = n_axis;
  tpipe.cube_output_tensor_id = 0;
  std::string half_name = "half";
  for (int64_t id : {0, 1}) {
    auto tensor = graph.FindNode("x")->outputs[0];
    tensor.attr.dtype = af::DT_FLOAT16;
    tensor.attr.mem.tensor_id = id;
    tensor.attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    tensor.attr.mem.position = af::Position::kPositionVecIn;
    tensor.attr.vectorized_strides = {af::Symbol(id == 0 ? 16 : 256), id == 0 ? Zero : One};
    codegen::Tensor ub(tensor, half_name, "local_" + std::to_string(id));
    ub.alloc_type = af::AllocType::kAllocTypeBuffer;
    ub.buf_id = id;
    ub.axis = {m_axis, n_axis};
    ub.axis_size = {af::Symbol(17), id == 0 ? One : af::Symbol(256)};
    ASSERT_EQ(tpipe.AddTensor(ub), af::SUCCESS);
  }
}

}  // namespace

TEST(VFLoopTest, CvUbFuseHoistsOnlySingleDefinitionRowInvariants) {
  for (const bool clobber_input : {false, true}) {
    SCOPED_TRACE(clobber_input);
    af::AscGraph graph("cv_row_invariants");
    const auto m = graph.CreateAxis("m", af::Symbol(17));
    const auto n = graph.CreateAxis("n", af::Symbol(256));
    Data data("x", graph);
    Tiler tiler;
    ASSERT_EQ(tiler.AddAxis(m), af::SUCCESS);
    ASSERT_EQ(tiler.AddAxis(n), af::SUCCESS);
    TPipe tpipe("tpipe", tiler);
    ASSERT_NO_FATAL_FAILURE(InitCvRowInvariantLayout(graph, tpipe, m.id, n.id));
    TensorManager tensor_manager;
    std::string half_name = "half";
    for (int64_t id : {10, 12}) {
      auto tensor = graph.FindNode("x")->outputs[0];
      tensor.attr.mem.tensor_id = id;
      tensor.attr.dtype = af::DT_FLOAT16;
      ASSERT_EQ(tensor_manager.AddTensor(MicroApiTensor(tensor, half_name)), af::SUCCESS);
    }
    VFLoop loop(af::kIdNone);
    loop.SetMaxDtypeSize("half");
    loop.AddCall(new TracingMicroApiCall("Load", 0, 10));
    auto *child = new VFLoop(af::kIdNone);
    child->SetMaxDtypeSize("half");
    child->AddCall(new TracingMicroApiCall("Abs", 10, 11));
    child->AddCall(new TracingMicroApiCall("Load", 1, 12));
    loop.AddLoop(child);
    loop.AddCall(new TracingMicroApiCall("Sub", 11, 13));
    if (clobber_input) {
      loop.AddCall(new TracingMicroApiCall("Clobber", 13, 10));
    }
    std::string result;
    std::string loop_size;
    ASSERT_EQ(loop.GenerateCvUbFuse(tpipe, tensor_manager, result, loop_size), af::SUCCESS);
    const auto inner_loop = result.find("for (uint16_t cv_n");
    ASSERT_NE(inner_loop, std::string::npos);
    for (const auto *call : {"trace_Load_10", "trace_Abs_11", "trace_Load_12", "trace_Sub_13"}) {
      ASSERT_NE(result.find(call), std::string::npos);
    }
    EXPECT_EQ(result.find("trace_Load_10") < inner_loop, !clobber_input);
    EXPECT_EQ(result.find("trace_Abs_11") < inner_loop, !clobber_input);
    EXPECT_GT(result.find("trace_Load_12"), inner_loop);
    EXPECT_GT(result.find("trace_Sub_13"), inner_loop);
    EXPECT_EQ(result.find("cv_invariant_mask") != std::string::npos, !clobber_input);
    loop.Destruct();
  }
}
