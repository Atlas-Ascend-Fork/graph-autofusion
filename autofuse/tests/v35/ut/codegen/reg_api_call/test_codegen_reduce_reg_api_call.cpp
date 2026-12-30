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
#include <algorithm>
#include <memory>
#include "ascir_ops.h"
#include "v35/ascir/ascir_codegen_v2.h"
#include "codegen_kernel.h"
#include "utils/api_call_factory.h"
#include "../reg_api_call/reg_reduce_api_call.h"

#include "runtime_stub.h"
#include "platform_context.h"
#include "common_utils.h"

using namespace af::ops;
using namespace codegen;
using namespace af::ascir_op;
using namespace testing;

class RegReduceApicallTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v2 = std::make_shared<ge::RuntimeStubV2Common>();
    ge::RuntimeStub::SetInstance(stub_v2);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }
};

TEST_F(RegReduceApicallTest, RegReduceApi_Test_001) {
  std::string api_name = "ReduceMax";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Max reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  vector<af::Expression> vectorized_stride_x{One, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id};
  tensory.attr.repeats = {z0.size, One, One};
  tensory.attr.strides = {One, Zero, Zero};
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Max";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
  const auto api_param = CodegenApiParam::GetNodeApiParam(reduce_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_EQ(api_param->semantic_feature, "AR/NoReuseSrc/MultiRound");
  EXPECT_NE(result.find("first_actual"), std::string::npos);
  EXPECT_NE(result.find("tmp_reduce_shape"), std::string::npos);
  EXPECT_NE(result.find("ReduceInit<"), std::string::npos) << result;
  EXPECT_NE(result.find("AscendC::PipeBarrier<PIPE_V>()"), std::string::npos) << result;
  EXPECT_NE(result.find("ReduceMaxExtend<"), std::string::npos) << result;
  EXPECT_NE(result.find("AscendC::Pattern::Reduce::AR"), std::string::npos);
  EXPECT_EQ(result.find("AscirNodeParams"), std::string::npos);
}

namespace {
void TestBoolLogicalReduceUsesUint8ExecutionView(const std::string &api_name, bool multi_reduce = false) {
  const bool is_any = api_name == "ReduceAny";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  auto reduce = is_any ? std::unique_ptr<af::Operator>(std::make_unique<af::ascir_op::Any>("reduce"))
                       : std::make_unique<af::ascir_op::All>("reduce");
  auto reduce_node = graph.AddNode(*reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  tensorx.attr.dtype = af::DT_BOOL;
  tensorx.attr.vectorized_strides = {One, One};

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id};
  tensory.attr.repeats =
      multi_reduce ? std::vector<af::Expression>{One, One, One} : std::vector<af::Expression>{z0.size, One, One};
  if (multi_reduce) {
    tensory.attr.strides = {s0.expr, Zero, Zero};
  } else {
    tensory.attr.strides = {One, Zero, Zero};
  }
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  tensory.attr.dtype = af::DT_BOOL;
  tensory.attr.vectorized_strides = {One, Zero};

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  Tensor tensor1(tensorx, dtype_name);
  Tensor output_tensor(tensory, dtype_name);
  inputs.push_back(std::ref(tensor1));
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor;
  codegen::ApiTensor y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = is_any ? "Max" : "Min";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  ASSERT_EQ(call.Generate(tpipe, current_axis, result), af::SUCCESS) << result;

  const auto api_param = CodegenApiParam::GetNodeApiParam(reduce_node);
  ASSERT_NE(api_param, nullptr);
  ASSERT_EQ(api_param->template_params.size(), 3U);
  const auto block_start = std::find(api_param->api_pre_process.begin(), api_param->api_pre_process.end(), "{\n");
  ASSERT_NE(block_start, api_param->api_pre_process.end());
  const auto input_view = std::find_if(block_start, api_param->api_pre_process.end(), [](const std::string &line) {
    return line.find("_exec = ") != std::string::npos;
  });
  ASSERT_NE(input_view, api_param->api_pre_process.end());
  EXPECT_EQ(std::count_if(input_view, api_param->api_pre_process.end(),
                          [](const std::string &line) { return line.find("_exec = ") != std::string::npos; }),
            2);
  EXPECT_EQ(api_param->template_params[0], "uint8_t");
  EXPECT_NE(result.find(".template ReinterpretCast<uint8_t>()"), std::string::npos) << result;
  EXPECT_NE(result.find("ReduceInit<uint8_t, " + std::to_string(is_any ? 4 : 5)), std::string::npos) << result;
  EXPECT_NE(result.find(api_name + "Extend<uint8_t"), std::string::npos) << result;
  EXPECT_EQ(result.find(api_name + "Extend<bool"), std::string::npos) << result;
}
}  // namespace

TEST_F(RegReduceApicallTest, RegReduceApi_BoolAnyUsesUint8ExecutionView) {
  TestBoolLogicalReduceUsesUint8ExecutionView("ReduceAny");
}

TEST_F(RegReduceApicallTest, RegReduceApi_BoolAllUsesUint8ExecutionView) {
  TestBoolLogicalReduceUsesUint8ExecutionView("ReduceAll");
}

TEST_F(RegReduceApicallTest, RegReduceApi_BoolAnyMultiReduceUsesUint8ExecutionView) {
  TestBoolLogicalReduceUsesUint8ExecutionView("ReduceAny", true);
}

TEST_F(RegReduceApicallTest, RegReduceApi_AnyDirectIntegerDtypes) {
  const std::vector<std::pair<ge::DataType, std::string>> cases = {
      {ge::DT_INT8, "int8_t"}, {ge::DT_INT16, "int16_t"}, {ge::DT_INT32, "int32_t"}, {ge::DT_INT64, "int64_t"}};
  for (const auto &dtype_case : cases) {
    std::vector<ascir::AxisId> current_axis;
    std::vector<std::reference_wrapper<const Tensor>> inputs;
    std::vector<std::reference_wrapper<const Tensor>> outputs;

    af::SizeVar s0(af::Symbol("s0"));
    af::SizeVar s1(af::Symbol("s1"));
    af::SizeVar s2(af::Symbol("s2"));
    af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
    af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
    af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

    codegen::Tiler tiler;
    tiler.AddSizeVar(af::SizeVar(s0));
    tiler.AddSizeVar(af::SizeVar(s1));
    tiler.AddSizeVar(af::SizeVar(s2));
    tiler.AddAxis(z0);
    tiler.AddAxis(z1);
    tiler.AddAxis(z2);
    current_axis.push_back(z1.id);

    codegen::TPipe tpipe("tpipe", tiler);
    af::AscGraph graph("test");
    af::ascir_op::Data x("x", graph);
    af::ascir_op::Data y("y", graph);
    auto reduce = std::make_unique<af::ascir_op::Any>("reduce");
    auto reduce_node = graph.AddNode(*reduce);

    auto nodex = graph.FindNode("x");
    af::AscTensor tensorx = nodex->outputs[0];
    auto nodey = graph.FindNode("y");
    af::AscTensor tensory = nodey->outputs[0];

    tensorx.attr.axis = {z0.id, z1.id, z2.id};
    tensorx.attr.vectorized_axis = {z0.id, z2.id};
    tensorx.attr.repeats = {z0.size, z1.size, z2.size};
    tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
    tensorx.attr.mem.tensor_id = 1;
    tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    tensorx.attr.mem.position = af::Position::kPositionVecIn;
    tensorx.attr.opt.merge_scope = af::kIdNone;
    tensorx.attr.buf.id = 2;
    tensorx.attr.dtype = dtype_case.first;
    tensorx.attr.vectorized_strides = {One, One};

    tensory.attr.axis = {z0.id, z1.id, z2.id};
    tensory.attr.vectorized_axis = {z0.id, z2.id};
    tensory.attr.repeats = {z0.size, One, One};
    tensory.attr.strides = {One, Zero, Zero};
    tensory.attr.mem.tensor_id = 3;
    tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    tensory.attr.mem.position = af::Position::kPositionVecOut;
    tensory.attr.opt.merge_scope = af::kIdNone;
    tensory.attr.buf.id = 4;
    tensory.attr.dtype = dtype_case.first;
    tensory.attr.vectorized_strides = {One, Zero};

    std::string dtype_name;
    Tensor::DtypeName(tensory.attr.dtype, dtype_name);
    Tensor tensor1(tensorx, dtype_name);
    Tensor output_tensor(tensory, dtype_name);
    inputs.push_back(std::ref(tensor1));
    outputs.push_back(std::ref(output_tensor));

    codegen::ApiTensor x_tensor;
    codegen::ApiTensor y_tensor;
    x_tensor.id = tensorx.attr.mem.tensor_id;
    y_tensor.id = tensory.attr.mem.tensor_id;
    y_tensor.reuse_id = tensory.attr.mem.reuse_id;

    codegen::RegReduceApiCall call("ReduceAny");
    call.unit = af::ComputeUnit::kUnitVector;
    call.type = "Max";
    call.node = reduce_node;
    call.node_name = reduce_node->GetName();
    y_tensor.write = &call;
    call.inputs.push_back(&x_tensor);
    call.outputs.push_back(y_tensor);

    EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
    EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

    std::string result;
    call.tmp_buf_id[-1] = 0;
    call.tmp_buf_id[0] = 1;
    ASSERT_EQ(call.Generate(tpipe, current_axis, result), af::SUCCESS) << result;
    const auto api_param = CodegenApiParam::GetNodeApiParam(reduce_node);
    ASSERT_NE(api_param, nullptr);
    ASSERT_EQ(api_param->template_params.size(), 3U);
    EXPECT_EQ(api_param->template_params[0], dtype_case.second);
    EXPECT_NE(result.find("ReduceAnyExtend<" + dtype_case.second), std::string::npos) << result;
    EXPECT_EQ(result.find("LocalTensor<uint8_t>"), std::string::npos) << result;
  }
}

TEST_F(RegReduceApicallTest, RegReduceApi_AllDirectIntegerDtypes) {
  const std::vector<std::pair<ge::DataType, std::string>> cases = {
      {ge::DT_INT8, "int8_t"}, {ge::DT_INT16, "int16_t"}, {ge::DT_INT32, "int32_t"}, {ge::DT_INT64, "int64_t"}};
  for (const auto &dtype_case : cases) {
    std::vector<ascir::AxisId> current_axis;
    std::vector<std::reference_wrapper<const Tensor>> inputs;
    std::vector<std::reference_wrapper<const Tensor>> outputs;

    af::SizeVar s0(af::Symbol("s0"));
    af::SizeVar s1(af::Symbol("s1"));
    af::SizeVar s2(af::Symbol("s2"));
    af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
    af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
    af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

    codegen::Tiler tiler;
    tiler.AddSizeVar(af::SizeVar(s0));
    tiler.AddSizeVar(af::SizeVar(s1));
    tiler.AddSizeVar(af::SizeVar(s2));
    tiler.AddAxis(z0);
    tiler.AddAxis(z1);
    tiler.AddAxis(z2);
    current_axis.push_back(z1.id);

    codegen::TPipe tpipe("tpipe", tiler);
    af::AscGraph graph("test");
    af::ascir_op::Data x("x", graph);
    af::ascir_op::Data y("y", graph);
    auto reduce = std::make_unique<af::ascir_op::All>("reduce");
    auto reduce_node = graph.AddNode(*reduce);

    auto nodex = graph.FindNode("x");
    af::AscTensor tensorx = nodex->outputs[0];
    auto nodey = graph.FindNode("y");
    af::AscTensor tensory = nodey->outputs[0];

    tensorx.attr.axis = {z0.id, z1.id, z2.id};
    tensorx.attr.vectorized_axis = {z0.id, z2.id};
    tensorx.attr.repeats = {z0.size, z1.size, z2.size};
    tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
    tensorx.attr.mem.tensor_id = 1;
    tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    tensorx.attr.mem.position = af::Position::kPositionVecIn;
    tensorx.attr.opt.merge_scope = af::kIdNone;
    tensorx.attr.buf.id = 2;
    tensorx.attr.dtype = dtype_case.first;
    tensorx.attr.vectorized_strides = {One, One};

    tensory.attr.axis = {z0.id, z1.id, z2.id};
    tensory.attr.vectorized_axis = {z0.id, z2.id};
    tensory.attr.repeats = {z0.size, One, One};
    tensory.attr.strides = {One, Zero, Zero};
    tensory.attr.mem.tensor_id = 3;
    tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    tensory.attr.mem.position = af::Position::kPositionVecOut;
    tensory.attr.opt.merge_scope = af::kIdNone;
    tensory.attr.buf.id = 4;
    tensory.attr.dtype = dtype_case.first;
    tensory.attr.vectorized_strides = {One, Zero};

    std::string dtype_name;
    Tensor::DtypeName(tensory.attr.dtype, dtype_name);
    Tensor tensor1(tensorx, dtype_name);
    Tensor output_tensor(tensory, dtype_name);
    inputs.push_back(std::ref(tensor1));
    outputs.push_back(std::ref(output_tensor));

    codegen::ApiTensor x_tensor;
    codegen::ApiTensor y_tensor;
    x_tensor.id = tensorx.attr.mem.tensor_id;
    y_tensor.id = tensory.attr.mem.tensor_id;
    y_tensor.reuse_id = tensory.attr.mem.reuse_id;

    codegen::RegReduceApiCall call("ReduceAll");
    call.unit = af::ComputeUnit::kUnitVector;
    call.type = "Min";
    call.node = reduce_node;
    call.node_name = reduce_node->GetName();
    y_tensor.write = &call;
    call.inputs.push_back(&x_tensor);
    call.outputs.push_back(y_tensor);

    EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
    EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

    std::string result;
    call.tmp_buf_id[-1] = 0;
    call.tmp_buf_id[0] = 1;
    ASSERT_EQ(call.Generate(tpipe, current_axis, result), af::SUCCESS) << result;
    const auto api_param = CodegenApiParam::GetNodeApiParam(reduce_node);
    ASSERT_NE(api_param, nullptr);
    ASSERT_EQ(api_param->template_params.size(), 3U);
    EXPECT_EQ(api_param->template_params[0], dtype_case.second);
    EXPECT_NE(result.find("ReduceAllExtend<" + dtype_case.second), std::string::npos) << result;
    EXPECT_EQ(result.find("LocalTensor<uint8_t>"), std::string::npos) << result;
  }
}

TEST_F(RegReduceApicallTest, RegReduceApi_Test_002) {
  std::string api_name = "ReduceMax";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileInner, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Max reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  vector<af::Expression> vectorized_stride_x{One, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id};
  tensory.attr.repeats = {z0.size, One, One};
  tensory.attr.strides = {One, Zero, Zero};
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Max";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApi_Test_003) {
  std::string api_name = "ReduceMax";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));
  af::SizeVar s3(af::Symbol("s3"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};
  af::Axis z3{.id = 3, .name = "z3", .type = af::Axis::Type::kAxisTypeOriginal, .size = s3.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddSizeVar(af::SizeVar(s3));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Max reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id, z3.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id, z3.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size, z3.size};
  tensorx.attr.strides = {z1.size * z2.size * z3.size, z2.size * z3.size, z3.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  vector<af::Expression> vectorized_stride_x{One, One, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id, z3.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id, z3.id};
  tensory.attr.repeats = {z0.size, One, One, One};
  tensory.attr.strides = {One, Zero, Zero, Zero};
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  vector<af::Expression> vectorized_stride_y{One, Zero, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Max";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApi_Test_004) {
  std::string api_name = "ReduceMax";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeBlockInner, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Max reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  vector<af::Expression> vectorized_stride_x{One, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id};
  tensory.attr.repeats = {z0.size, One, One};
  tensory.attr.strides = {One, Zero, Zero};
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Max";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApicallTest_Int32_Inner) {
  std::string api_name = "ReduceSum";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeBlockInner, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Sum reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  tensorx.attr.dtype = af::DT_INT32;
  vector<af::Expression> vectorized_stride_x{One, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id};
  tensory.attr.repeats = {z0.size, One, One};
  tensory.attr.strides = {One, Zero, Zero};
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  tensory.attr.dtype = af::DT_INT32;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Sum";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApicallTest_Int32_Outer) {
  std::string api_name = "ReduceSum";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Sum reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z0.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  tensorx.attr.dtype = af::DT_INT32;
  vector<af::Expression> vectorized_stride_x{One, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z0.id, z2.id};
  tensory.attr.repeats = {z0.size, One, One};
  tensory.attr.strides = {One, Zero, Zero};
  tensory.attr.mem.tensor_id = 3;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  tensory.attr.dtype = af::DT_INT32;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Sum";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApicallTest_ReduceMean_NoNeed_MultiReduce_Int32) {
  std::string api_name = "ReduceMean";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeOriginal, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z0.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Sum reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z1.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  tensorx.attr.dtype = af::DT_INT32;
  vector<af::Expression> vectorized_stride_x{z2.size, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z1.id, z2.id};
  tensory.attr.repeats = {z0.size, z1.size, One};
  tensory.attr.strides = {z1.size, One, Zero};
  tensory.attr.mem.tensor_id = 2;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  tensory.attr.dtype = af::DT_INT32;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Mean";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApicallTest_ReduceMean_NoNeed_MultiReduce_Float) {
  std::string api_name = "ReduceMean";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));

  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeOriginal, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z0.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("test");
  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  af::ascir_op::Sum reduce("reduce");
  graph.AddNode(reduce);

  auto nodex = graph.FindNode("x");
  af::AscTensor tensorx = nodex->outputs[0];
  auto nodey = graph.FindNode("y");
  af::AscTensor tensory = nodey->outputs[0];
  auto reduce_node = graph.FindNode("reduce");

  tensorx.attr.axis = {z0.id, z1.id, z2.id};
  tensorx.attr.vectorized_axis = {z1.id, z2.id};
  tensorx.attr.repeats = {z0.size, z1.size, z2.size};
  tensorx.attr.strides = {z1.size * z2.size, z2.size, One};
  tensorx.attr.mem.tensor_id = 1;
  tensorx.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensorx.attr.mem.position = af::Position::kPositionVecIn;
  tensorx.attr.opt.merge_scope = af::kIdNone;
  tensorx.attr.buf.id = 2;
  tensorx.attr.dtype = af::DT_FLOAT;
  vector<af::Expression> vectorized_stride_x{z2.size, One};
  tensorx.attr.vectorized_strides = vectorized_stride_x;

  tensory.attr.axis = {z0.id, z1.id, z2.id};
  tensory.attr.vectorized_axis = {z1.id, z2.id};
  tensory.attr.repeats = {z0.size, z1.size, One};
  tensory.attr.strides = {z1.size, One, Zero};
  tensory.attr.mem.tensor_id = 2;
  tensory.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensory.attr.mem.position = af::Position::kPositionVecOut;
  tensory.attr.opt.merge_scope = af::kIdNone;
  tensory.attr.buf.id = 4;
  tensory.attr.dtype = af::DT_FLOAT;
  vector<af::Expression> vectorized_stride_y{One, Zero};
  tensory.attr.vectorized_strides = vectorized_stride_y;

  std::string dtype_name;
  Tensor::DtypeName(tensory.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensorx, dtype_name);
  tensor1.is_constant = true;
  Tensor tensor2(tensorx, dtype_name);
  tensor2.is_constant = true;
  Tensor tensor3(tensorx, dtype_name);
  tensor3.is_constant = true;
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));
  inputs.push_back(std::ref(tensor3));

  // Setup outputs
  Tensor output_tensor(tensory, dtype_name);
  ;
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor, y_tensor;
  x_tensor.id = tensorx.attr.mem.tensor_id;
  y_tensor.id = tensory.attr.mem.tensor_id;
  y_tensor.reuse_id = tensory.attr.mem.reuse_id;

  codegen::RegReduceApiCall call(api_name);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Mean";
  call.node = reduce_node;
  call.node_name = reduce_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  EXPECT_EQ(tpipe.AddTensor(tensor1), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  Status status = call.Generate(tpipe, current_axis, result);
  // Check the result
  EXPECT_EQ(status, af::SUCCESS);
}

TEST_F(RegReduceApicallTest, RegReduceApicallTest_ParseAttr) {
  af::AscGraph graph("test");
  af::Expression One = af::Symbol(1);
  af::Expression Zero = af::Symbol(0);
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Max max0("max0");
  Store store("store");
  Output y("y");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = af::DT_FLOAT;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  max0.x = load1.y;
  max0.attr.sched.axis = {z0.id, z1.id, z2.id};
  max0.attr.sched.loop_axis = {z0.id};
  max0.y.dtype = af::DT_FLOAT;
  *max0.y.axis = {z0.id, z1.id, z2.id};
  *max0.y.repeats = {s0, s1, One};
  *max0.y.strides = {s2, One, Zero};
  *max0.y.vectorized_axis = {z1.id, z2.id};

  store.x = max0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = af::DT_FLOAT;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = af::DT_FLOAT;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  std::string api_name = "Max";
  RegReduceApiCall call(api_name);
  auto node_max = graph.FindNode("max0");
  EXPECT_EQ(call.CallParseAttr(node_max), af::SUCCESS);
}

TEST_F(RegReduceApicallTest, ParseAttrMarksInputMutationOnlyForSourceReuse) {
  af::Expression One = af::Symbol(1);
  af::Expression Zero = af::Symbol(0);
  auto build_and_check = [&](bool is_ar, bool exclusive_source) -> bool {
    af::AscGraph graph("reduce_input_mutation");
    af::ascir_op::Data x("x", graph);
    x.y.dtype = af::DT_FLOAT;
    if (!exclusive_source) {
      af::ascir_op::Abs abs("abs");
      abs.x = x.y;
      abs.y.dtype = af::DT_FLOAT;
    }
    af::ascir_op::Sum sum("sum");
    sum.x = x.y;
    sum.y.dtype = af::DT_FLOAT;
    auto sum_node = graph.FindNode("sum");
    graph.FindNode("x")->outputs[0].attr.vectorized_strides = {One};
    sum_node->outputs[0].attr.vectorized_strides = {is_ar ? Zero : One};
    RegReduceApiCall call("ReduceSum");
    EXPECT_EQ(call.CallParseAttr(sum_node), af::SUCCESS);
    return call.MutatesInputInPlace();
  };
  // AR 的 ReduceInit 只写 padding，不复用 source 时不覆盖有效数据。
  EXPECT_FALSE(build_and_check(true, false));
  // 独占 source 时 is_reuse_source=true，Reduce 会原地复用输入 buffer。
  EXPECT_TRUE(build_and_check(true, true));
  EXPECT_TRUE(build_and_check(false, true));
  // RA 且不复用 source 时不改写输入有效数据。
  EXPECT_FALSE(build_and_check(false, false));
}

TEST_F(RegReduceApicallTest, ReduceSumInt8AndInt16DoNotRequireCast) {
  for (const auto dtype : {af::DT_INT8, af::DT_INT16}) {
    SCOPED_TRACE(::testing::Message() << "dtype=" << static_cast<int32_t>(dtype));
    af::AscGraph graph("reduce_sum_integer_dtype");

    af::ascir_op::Data data("data", graph);
    data.y.dtype = dtype;

    af::ascir_op::Sum sum("sum");
    sum.x = data.y;
    sum.y.dtype = dtype;

    auto sum_node = graph.FindNode("sum");
    ASSERT_NE(sum_node, nullptr);
    auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(sum_node->GetType());
    ASSERT_NE(codegen_impl, nullptr);

    const auto [input_dtypes, output_dtypes] = codegen_impl->GetConversionDtype(*sum_node);
    ASSERT_EQ(input_dtypes.size(), 1U);
    ASSERT_EQ(output_dtypes.size(), 1U);
    EXPECT_EQ(input_dtypes[0], dtype);
    EXPECT_EQ(output_dtypes[0], dtype);
  }
}

TEST_F(RegReduceApicallTest, ReduceProdIntegerDtypeConversions) {
  const std::vector<std::pair<af::DataType, af::DataType>> dtype_cases = {{af::DT_INT8, af::DT_INT16},
                                                                          {af::DT_INT16, af::DT_INT16},
                                                                          {af::DT_INT32, af::DT_INT32},
                                                                          {af::DT_INT64, af::DT_INT64},
                                                                          {af::DT_FLOAT, af::DT_FLOAT}};

  for (const auto &[dtype, exec_dtype] : dtype_cases) {
    SCOPED_TRACE(::testing::Message() << "dtype=" << static_cast<int32_t>(dtype));
    af::AscGraph graph("reduce_prod_integer_dtype");

    af::ascir_op::Data data("data", graph);
    data.y.dtype = dtype;

    af::ascir_op::Prod prod("prod");
    prod.x = data.y;
    prod.y.dtype = dtype;

    auto prod_node = graph.FindNode("prod");
    ASSERT_NE(prod_node, nullptr);
    auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(prod_node->GetType());
    ASSERT_NE(codegen_impl, nullptr);

    const auto [input_dtypes, output_dtypes] = codegen_impl->GetConversionDtype(*prod_node);
    auto *codegen_impl_v2 = dynamic_cast<af::ascir::AscIrCodegenV2 *>(codegen_impl.get());
    ASSERT_NE(codegen_impl_v2, nullptr);
    const auto output_cast_paths = codegen_impl_v2->GetOutputConversionPath(*prod_node);
    ASSERT_EQ(input_dtypes.size(), 1U);
    ASSERT_EQ(output_dtypes.size(), 1U);
    EXPECT_EQ(input_dtypes[0], exec_dtype);
    EXPECT_EQ(output_dtypes[0], exec_dtype);
    if (dtype == af::DT_INT8) {
      ASSERT_EQ(output_cast_paths.size(), 1U);
      ASSERT_EQ(output_cast_paths[0], (std::vector<af::DataType>({af::DT_UINT8, af::DT_INT8})));
    } else {
      EXPECT_TRUE(output_cast_paths.empty());
    }
  }
}

TEST_F(RegReduceApicallTest, ProdInt8EpilogueMulRecognizesTruncationCastChain) {
  af::AscGraph graph("prod_int8_mul_cast_chain");

  af::ascir_op::Data data("data", graph);
  data.y.dtype = af::DT_INT8;
  af::ascir_op::Cast cast_to_int16("cast_to_int16");
  cast_to_int16.x = data.y;
  cast_to_int16.y.dtype = af::DT_INT16;

  af::ascir_op::Prod prod("prod");
  prod.x = cast_to_int16.y;
  prod.y.dtype = af::DT_INT16;

  af::ascir_op::Cast cast_to_uint8("cast_to_uint8");
  cast_to_uint8.x = prod.y;
  cast_to_uint8.y.dtype = af::DT_UINT8;
  af::ascir_op::Cast cast_to_int8("cast_to_int8");
  cast_to_int8.x = cast_to_uint8.y;
  cast_to_int8.y.dtype = af::DT_INT8;

  af::ascir_op::Data other("other", graph);
  other.y.dtype = af::DT_INT8;
  af::ascir_op::Mul mul("mul");
  mul.x1 = cast_to_int8.y;
  mul.x2 = other.y;
  mul.y.dtype = af::DT_INT8;

  auto mul_node = graph.FindNode("mul");
  ASSERT_NE(mul_node, nullptr);
  auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(mul_node->GetType());
  ASSERT_NE(codegen_impl, nullptr);
  auto *codegen_impl_v2 = dynamic_cast<af::ascir::AscIrCodegenV2 *>(codegen_impl.get());
  ASSERT_NE(codegen_impl_v2, nullptr);
  const auto output_cast_paths = codegen_impl_v2->GetOutputConversionPath(*mul_node);
  ASSERT_EQ(output_cast_paths.size(), 1U);
  ASSERT_EQ(output_cast_paths[0], (std::vector<af::DataType>({af::DT_UINT8, af::DT_INT8})));
}

TEST_F(RegReduceApicallTest, ReduceProdUsesReuseSourceWhenSourceIsExclusive) {
  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));
  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("reduce_prod_no_reuse_source");

  af::ascir_op::Data x("x", graph);
  x.y.dtype = af::DT_INT16;

  af::ascir_op::Prod prod("prod");
  prod.x = x.y;
  prod.y.dtype = af::DT_INT16;

  auto prod_node = graph.FindNode("prod");
  ASSERT_NE(prod_node, nullptr);

  auto node_x = graph.FindNode("x");
  af::AscTensor tensor_x = node_x->outputs[0];
  tensor_x.attr.axis = {z0.id, z1.id, z2.id};
  tensor_x.attr.vectorized_axis = {z0.id, z2.id};
  tensor_x.attr.repeats = {z0.size, z1.size, z2.size};
  tensor_x.attr.strides = {z1.size * z2.size, z2.size, One};
  tensor_x.attr.mem.tensor_id = 1;
  tensor_x.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensor_x.attr.mem.position = af::Position::kPositionVecIn;
  tensor_x.attr.opt.merge_scope = af::kIdNone;
  tensor_x.attr.buf.id = 2;
  tensor_x.attr.dtype = af::DT_INT16;
  tensor_x.attr.vectorized_strides = {One, One};

  af::AscTensor tensor_y = prod_node->outputs[0];
  tensor_y.attr.axis = {z0.id, z1.id, z2.id};
  tensor_y.attr.vectorized_axis = {z0.id, z2.id};
  tensor_y.attr.repeats = {z0.size, One, One};
  tensor_y.attr.strides = {One, Zero, Zero};
  tensor_y.attr.mem.tensor_id = 3;
  tensor_y.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensor_y.attr.mem.position = af::Position::kPositionVecOut;
  tensor_y.attr.opt.merge_scope = af::kIdNone;
  tensor_y.attr.buf.id = 4;
  tensor_y.attr.dtype = af::DT_INT16;
  tensor_y.attr.vectorized_strides = {One, Zero};

  RegReduceApiCall call("ReduceProd");
  std::string dtype_name;
  Tensor::DtypeName(tensor_y.attr.dtype, dtype_name);
  Tensor input_tensor(tensor_x, dtype_name);
  Tensor output_tensor(tensor_y, dtype_name);
  inputs.push_back(std::ref(input_tensor));
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor;
  codegen::ApiTensor y_tensor;
  x_tensor.id = tensor_x.attr.mem.tensor_id;
  y_tensor.id = tensor_y.attr.mem.tensor_id;
  y_tensor.reuse_id = tensor_y.attr.mem.reuse_id;

  EXPECT_EQ(tpipe.AddTensor(input_tensor), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  ASSERT_EQ(call.CallParseAttr(prod_node), af::SUCCESS);
  EXPECT_TRUE(call.MutatesInputInPlace());
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Prod";
  call.node = prod_node;
  call.node_name = prod_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  ASSERT_EQ(call.Generate(tpipe, current_axis, result), af::SUCCESS) << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(prod_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_EQ(api_param->semantic_feature, "AR/ReuseSrc/MultiRound");
}

namespace {

// fp32 RA 多轮 Sum（Kahan 补偿累加）用例的分段搭建上下文：TPipe 持有 Tiler 引用、
// graph 节点与 Data/Sum 算子对象须存活到 Generate 完成，统一由本上下文持有
struct ReduceKahanTestEnv {
  af::Axis z0;
  af::Axis z1;
  af::Axis z2;
  std::vector<ascir::AxisId> current_axis;
  codegen::Tiler tiler;
  std::unique_ptr<codegen::TPipe> tpipe;
  std::unique_ptr<af::AscGraph> graph;
  std::unique_ptr<af::ascir_op::Data> x;
  std::unique_ptr<af::ascir_op::Sum> sum;
  af::AscNodePtr sum_node;
  af::AscNodePtr node_x;
};

// 搭建 fp32 RA 多轮 Sum 图：z1(tile 外轴)为多轮循环轴，x 沿首个向量化轴 z0 被减（RA）
static void BuildReduceKahanGraph(ReduceKahanTestEnv &env) {
  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));
  env.z0 = {.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  env.z1 = {.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  env.z2 = {.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};
  env.tiler.AddSizeVar(af::SizeVar(s0));
  env.tiler.AddSizeVar(af::SizeVar(s1));
  env.tiler.AddSizeVar(af::SizeVar(s2));
  env.tiler.AddAxis(env.z0);
  env.tiler.AddAxis(env.z1);
  env.tiler.AddAxis(env.z2);
  env.current_axis.push_back(env.z1.id);
  env.tpipe = std::make_unique<codegen::TPipe>("tpipe", env.tiler);
  env.graph = std::make_unique<af::AscGraph>("reduce_sum_fp32_kahan");
  env.x = std::make_unique<af::ascir_op::Data>("x", *env.graph);
  env.x->y.dtype = af::DT_FLOAT;
  env.sum = std::make_unique<af::ascir_op::Sum>("sum");
  env.sum->x = env.x->y;
  env.sum->y.dtype = af::DT_FLOAT;
  env.sum_node = env.graph->FindNode("sum");
  ASSERT_NE(env.sum_node, nullptr);
  env.node_x = env.graph->FindNode("x");
}

// 设置 x/y 张量布局：y 仅沿 z2 保留（repeats/z2 stride），被减轴 z0 与多轮循环轴 z1 的
// stride 置 Zero 标记——IsNeedMultiReduceInCodegen 以 y 在循环轴上 stride==0 判定 MultiRound，
// 与 AR 用例（ReduceProd）中 repeat-1 轴置 Zero 的口径一致
static void SetReduceKahanTensorLayout(ReduceKahanTestEnv &env) {
  af::AscTensor tensor_x = env.node_x->outputs[0];
  tensor_x.attr.axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_x.attr.vectorized_axis = {env.z0.id, env.z2.id};
  tensor_x.attr.repeats = {env.z0.size, env.z1.size, env.z2.size};
  tensor_x.attr.strides = {env.z1.size * env.z2.size, env.z2.size, One};
  tensor_x.attr.mem.tensor_id = 1;
  tensor_x.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensor_x.attr.mem.position = af::Position::kPositionVecIn;
  tensor_x.attr.opt.merge_scope = af::kIdNone;
  tensor_x.attr.buf.id = 2;
  tensor_x.attr.dtype = af::DT_FLOAT;
  tensor_x.attr.vectorized_strides = {One, One};

  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_y.attr.vectorized_axis = {env.z0.id, env.z2.id};
  tensor_y.attr.repeats = {One, One, env.z2.size};
  tensor_y.attr.strides = {Zero, Zero, One};
  tensor_y.attr.mem.tensor_id = 3;
  tensor_y.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensor_y.attr.mem.position = af::Position::kPositionVecOut;
  tensor_y.attr.opt.merge_scope = af::kIdNone;
  tensor_y.attr.buf.id = 4;
  tensor_y.attr.dtype = af::DT_FLOAT;
  // RA：y 尾 vectorized 轴 stride 非 0（保留），首轴为被减轴
  tensor_y.attr.vectorized_strides = {af::Symbol(0), One};
}

// 接线 RegReduceApiCall 并发射 kernel 源文本（attr 经 AscTensor 引用写入节点，此处重新取视图）
static void EmitReduceKahanSum(const ReduceKahanTestEnv &env, std::string &result,
                               const std::string &api_name = "ReduceSum") {
  af::AscTensor tensor_x = env.node_x->outputs[0];
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  std::string dtype_name;
  Tensor::DtypeName(tensor_y.attr.dtype, dtype_name);
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  Tensor input_tensor(tensor_x, dtype_name);
  Tensor output_tensor(tensor_y, dtype_name);
  ASSERT_EQ(output_tensor.Init(), af::SUCCESS);
  inputs.push_back(std::ref(input_tensor));
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor;
  codegen::ApiTensor y_tensor;
  x_tensor.id = tensor_x.attr.mem.tensor_id;
  y_tensor.id = tensor_y.attr.mem.tensor_id;
  y_tensor.reuse_id = tensor_y.attr.mem.reuse_id;

  EXPECT_EQ(env.tpipe->AddTensor(input_tensor), 0);
  EXPECT_EQ(env.tpipe->AddTensor(output_tensor), 0);

  RegReduceApiCall call(api_name);
  ASSERT_EQ(call.CallParseAttr(env.sum_node), af::SUCCESS);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = api_name == "ReduceMean" ? "Mean" : "Sum";
  call.node = env.sum_node;
  call.node_name = env.sum_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  ASSERT_EQ(call.Generate(*env.tpipe, env.current_axis, result), af::SUCCESS) << result;
}
}  // namespace

// 汇总某个 api_param 的全部输入参数偏移表达式（用于差分比对）
static std::string CollectInputParamOffsets(const codegen::CodegenApiParamPtr &api_param) {
  std::string joined;
  for (const auto &param : api_param->input_params) {
    joined += param.offset.DebugStr();
    joined += ";";
  }
  return joined;
}

// padded 输入行距契约：消费方必须尊重声明行距，
// reduce 输入 x 的向量视图行距（vectorized_strides 首元素）为显式 padding 时，
// TensorVectorizedOffset 必须按【声明的 padded 行距】计算 tile 输入偏移——差分断言：
// 紧凑行距与 padded 行距生成的输入偏移必须不同（若相同 = codegen 忽略声明行距，回退紧凑假设）。
TEST_F(RegReduceApicallTest, ReduceSumPaddedInputUsesDeclaredRowStride) {
  std::string baseline_offsets;
  {
    ReduceKahanTestEnv env;
    BuildReduceKahanGraph(env);
    SetReduceKahanTensorLayout(env);
    // 循环轴改用 x 的首个向量化轴 z0（被减轴）：tile 输入偏移才会消费 x 的声明行距
    env.current_axis = {env.z0.id};
    std::string result;
    EmitReduceKahanSum(env, result);
    const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
    ASSERT_NE(api_param, nullptr);
    baseline_offsets = CollectInputParamOffsets(api_param);
  }

  std::string padded_offsets;
  {
    ReduceKahanTestEnv env;
    BuildReduceKahanGraph(env);
    SetReduceKahanTensorLayout(env);
    env.current_axis = {env.z0.id};
    // x 首个向量化轴 stride 显式 padding：2×列宽对齐值，不可被静态判定为紧凑
    af::AscTensor tensor_x = env.node_x->outputs[0];
    const auto padded_row = af::sym::Mul(af::sym::Align(env.z2.size, 8), af::Symbol(2));
    tensor_x.attr.vectorized_strides[0] = padded_row;
    std::string result;
    EmitReduceKahanSum(env, result);
    const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
    ASSERT_NE(api_param, nullptr);
    padded_offsets = CollectInputParamOffsets(api_param);
  }

  EXPECT_NE(padded_offsets, baseline_offsets)
      << "reduce input tile offset must respond to declared (padded) row stride; identical offsets "
         "indicate codegen ignores declared vectorized_strides (compact-layout assumption bug)";
}

TEST_F(RegReduceApicallTest, ReduceSumArLoopAxisOnlyReducesCurrentRow) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);

  // AR：z0 是保留的 A 轴且已由当前循环逐行遍历，z2 是归约轴。
  env.sum_node->attr.sched.loop_axis = env.z0.id;
  env.current_axis = {env.z0.id};
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.repeats = {env.z0.size, One, One};
  tensor_y.attr.strides = {One, Zero, Zero};
  tensor_y.attr.vectorized_strides = {One, Zero};

  std::string result;
  EmitReduceKahanSum(env, result);

  // 单次归约使用剔除循环轴后的 reduce_a_actual；ReduceInit 仍用完整 first_actual 初始化所有行。
  EXPECT_NE(result.find("uint32_t first_actual = 1 * z0_actual_size;"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t reduce_a_actual = static_cast<uint32_t>(first_actual / z0_actual_size);"),
            std::string::npos)
      << result;
  EXPECT_NE(result.find(", first_actual, last, last_actual,"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t tmp_reduce_shape[] = {reduce_a_actual, last};"), std::string::npos) << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_NE(CollectInputParamOffsets(api_param).find("z0"), std::string::npos);
}

TEST_F(RegReduceApicallTest, ReduceSumArMiddleLoopAxisExcludedFromFirstGroup) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);

  // z0、z1 都是 first 组中的 A 轴，z2 是归约轴；外层循环遍历中间的 z1。
  env.sum_node->attr.sched.loop_axis = env.z1.id;
  env.current_axis = {env.z1.id};
  af::AscTensor tensor_x = env.node_x->outputs[0];
  tensor_x.attr.vectorized_axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_x.attr.vectorized_strides = {One, One, One};
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.vectorized_axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_y.attr.repeats = {env.z0.size, env.z1.size, One};
  tensor_y.attr.strides = {One, One, Zero};
  tensor_y.attr.vectorized_strides = {One, One, Zero};

  std::string result;
  EmitReduceKahanSum(env, result);

  // first_actual 保留完整 tile，reduce_a_actual 只剔除循环轴 z1；输入偏移仍保留 z1。
  EXPECT_NE(result.find("uint32_t first_actual = 1 * z0_actual_size * z1_actual_size;"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t reduce_a_actual = static_cast<uint32_t>(first_actual / z1_actual_size);"),
            std::string::npos)
      << result;
  EXPECT_NE(result.find("uint32_t tmp_reduce_shape[] = {reduce_a_actual, last};"), std::string::npos) << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_NE(CollectInputParamOffsets(api_param).find("z1"), std::string::npos);
}

TEST_F(RegReduceApicallTest, ReduceSumArSkipsSizeOneAxisBeforeLoopAxis) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);

  // z0 在输入和输出上的 stride 都为 0，应被视为长度为 1 的退化轴并跳过；
  // 后续 z1 仍属于 first 组，作为循环轴需要从单次 Reduce shape 中剔除。
  env.sum_node->attr.sched.loop_axis = env.z1.id;
  env.current_axis = {env.z1.id};
  af::AscTensor tensor_x = env.node_x->outputs[0];
  tensor_x.attr.vectorized_axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_x.attr.repeats = {One, env.z1.size, env.z2.size};
  tensor_x.attr.vectorized_strides = {Zero, One, One};
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.vectorized_axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_y.attr.repeats = {One, env.z1.size, One};
  tensor_y.attr.strides = {Zero, One, Zero};
  tensor_y.attr.vectorized_strides = {Zero, One, Zero};

  std::string result;
  EmitReduceKahanSum(env, result);

  EXPECT_NE(result.find("uint32_t first_actual = 1 * z1_actual_size;"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t reduce_a_actual = static_cast<uint32_t>(first_actual / z1_actual_size);"),
            std::string::npos)
      << result;
  EXPECT_NE(result.find("uint32_t tmp_reduce_shape[] = {reduce_a_actual, last};"), std::string::npos) << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_EQ(api_param->semantic_feature, "AR/ReuseSrc");
  EXPECT_NE(CollectInputParamOffsets(api_param).find("z1"), std::string::npos);
}

TEST_F(RegReduceApicallTest, ReduceSumArLoopAxisOutsideFirstGroupKeepsFullShape) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);

  // z0 是 first 组，z1 从输出 stride 变化处开始属于 last 组；循环 z1 时不能剔除它。
  env.sum_node->attr.sched.loop_axis = env.z1.id;
  env.current_axis = {env.z1.id};
  af::AscTensor tensor_x = env.node_x->outputs[0];
  tensor_x.attr.vectorized_axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_x.attr.vectorized_strides = {One, One, One};
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.vectorized_axis = {env.z0.id, env.z1.id, env.z2.id};
  tensor_y.attr.repeats = {env.z0.size, env.z1.size, One};
  tensor_y.attr.strides = {Zero, One, Zero};
  tensor_y.attr.vectorized_strides = {Zero, One, Zero};

  std::string result;
  EmitReduceKahanSum(env, result);

  EXPECT_EQ(result.find("reduce_a_actual"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t tmp_reduce_shape[] = {first_actual, last};"), std::string::npos) << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_NE(CollectInputParamOffsets(api_param).find("z1"), std::string::npos);
}

TEST_F(RegReduceApicallTest, ReduceRaLoopAxisDoesNotExcludeLoopAxis) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);

  // 保留 y 的尾轴 stride，使当前路径为 RA；RA 不使用 AR 循环轴剔除逻辑。
  env.sum_node->attr.sched.loop_axis = env.z0.id;
  env.current_axis = {env.z0.id};
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.repeats = {One, One, env.z2.size};
  tensor_y.attr.strides = {Zero, Zero, One};
  tensor_y.attr.vectorized_strides = {Zero, One};

  std::string result;
  EmitReduceKahanSum(env, result);

  EXPECT_EQ(result.find("reduce_a_actual"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t tmp_reduce_shape[] = {first_actual, last};"), std::string::npos) << result;
}

TEST_F(RegReduceApicallTest, ReduceMeanArLoopAxisUsesReducedShapeAndPostProcess) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);

  env.sum_node->attr.sched.loop_axis = env.z0.id;
  env.current_axis = {env.z0.id};
  af::AscTensor tensor_y = env.sum_node->outputs[0];
  tensor_y.attr.repeats = {env.z0.size, One, One};
  tensor_y.attr.strides = {One, Zero, Zero};
  tensor_y.attr.vectorized_strides = {One, Zero};

  std::string result;
  EmitReduceKahanSum(env, result, "ReduceMean");

  // shape 和 Mean 后处理使用 reduce_a_actual；ReduceInit 保留完整 first_actual 来初始化所有行。
  EXPECT_NE(result.find("uint32_t first_actual = 1 * z0_actual_size;"), std::string::npos) << result;
  EXPECT_NE(result.find(", first_actual, last, last_actual,"), std::string::npos) << result;
  const auto reduced_dim = result.find("reduce_dim_a = reduce_a_actual;");
  ASSERT_NE(reduced_dim, std::string::npos) << result;
  EXPECT_EQ(result.find("reduce_dim_a = first_actual;"), std::string::npos)
      << "Mean should use the per-loop reduction size directly";
  EXPECT_NE(result.find("SizeAlign(reduce_dim_a"), std::string::npos) << result;
  EXPECT_NE(result.find("uint32_t tmp_reduce_shape[] = {reduce_a_actual, last};"), std::string::npos) << result;
}

TEST_F(RegReduceApicallTest, ReduceSumMultiRoundMergesPartialSumsByBinaryAccumulate) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);
  env.graph->CreateAxis(env.z0.name, env.z0.size);
  env.graph->CreateAxis(env.z1.name, env.z1.size);
  env.graph->CreateAxis(env.z2.name, env.z2.size);
  env.sum_node->attr.sched.loop_axis = env.z1.id;

  std::string result;
  EmitReduceKahanSum(env, result);

  EXPECT_EQ(std::count(result.begin(), result.end(), '{'), std::count(result.begin(), result.end(), '}')) << result;
  EXPECT_NE(result.find("uint32_t bin_acc_id = 0;"), std::string::npos) << result;
  const auto slot_size_begin = result.find("uint32_t slot_size = KernelUtils::SizeAlign(KernelUtils::BlkAlign<float>(");
  ASSERT_NE(slot_size_begin, std::string::npos) << result;
  const auto slot_size_line = result.substr(slot_size_begin, result.find('\n', slot_size_begin) - slot_size_begin);
  EXPECT_EQ(slot_size_line.find("actual"), std::string::npos) << slot_size_line;
  EXPECT_NE(result.find("uint32_t temp_size = KernelUtils::SizeAlign("), std::string::npos) << result;
  EXPECT_NE(result.find("ReduceSumExtend<float, AscendC::Pattern::Reduce::RA, true>(tmp_reduce[slot_size * "
                        "bin_acc_id], "),
            std::string::npos)
      << result;
  EXPECT_NE(result.find("AscendC::Add(tmp_reduce[slot_size * bin_acc_id], tmp_reduce[slot_size * bin_acc_id], "
                        "tmp_reduce[slot_size * bin_slot], temp_size);"),
            std::string::npos)
      << result;
  EXPECT_EQ(result.find("DataCopyExtend(tmp_reduce["), std::string::npos) << result;
  EXPECT_NE(result.find("for (uint32_t bin_slot = bin_acc_id + 1; bin_slot < bin_slot_count; ++bin_slot)"),
            std::string::npos)
      << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_EQ(api_param->semantic_feature, "RA/ReuseSrc/MultiRound/BinaryAccum");
}

TEST_F(RegReduceApicallTest, ReduceSumMultiRoundKeepsSerialMergeWhenLoopAxisDiffers) {
  ReduceKahanTestEnv env;
  BuildReduceKahanGraph(env);
  SetReduceKahanTensorLayout(env);
  env.sum_node->attr.sched.loop_axis = env.z0.id;

  std::string result;
  EmitReduceKahanSum(env, result);

  EXPECT_EQ(result.find("bin_acc_id"), std::string::npos) << result;
  EXPECT_NE(result.find("AscendC::Add("), std::string::npos) << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(env.sum_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_EQ(api_param->semantic_feature, "RA/ReuseSrc/MultiRound");
}

TEST_F(RegReduceApicallTest, ReduceProdMultiRoundMergesPartialResultsByBinaryAccumulate) {
  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;

  af::SizeVar s0(af::Symbol("s0"));
  af::SizeVar s1(af::Symbol("s1"));
  af::SizeVar s2(af::Symbol("s2"));
  af::Axis z0{.id = 0, .name = "z0", .type = af::Axis::Type::kAxisTypeTileInner, .size = s0.expr};
  af::Axis z1{.id = 1, .name = "z1", .type = af::Axis::Type::kAxisTypeTileOuter, .size = s1.expr};
  af::Axis z2{.id = 2, .name = "z2", .type = af::Axis::Type::kAxisTypeTileInner, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  current_axis.push_back(z1.id);

  codegen::TPipe tpipe("tpipe", tiler);
  af::AscGraph graph("reduce_prod_binary_accum");
  graph.CreateAxis(z0.name, z0.size);
  graph.CreateAxis(z1.name, z1.size);
  graph.CreateAxis(z2.name, z2.size);

  af::ascir_op::Data x("x", graph);
  x.y.dtype = af::DT_FLOAT;

  af::ascir_op::Prod prod("prod");
  prod.x = x.y;
  prod.y.dtype = af::DT_FLOAT;

  auto prod_node = graph.FindNode("prod");
  ASSERT_NE(prod_node, nullptr);
  prod_node->attr.sched.loop_axis = z1.id;

  auto node_x = graph.FindNode("x");
  af::AscTensor tensor_x = node_x->outputs[0];
  tensor_x.attr.axis = {z0.id, z1.id, z2.id};
  tensor_x.attr.vectorized_axis = {z0.id, z2.id};
  tensor_x.attr.repeats = {z0.size, z1.size, z2.size};
  tensor_x.attr.strides = {z1.size * z2.size, z2.size, One};
  tensor_x.attr.mem.tensor_id = 1;
  tensor_x.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensor_x.attr.mem.position = af::Position::kPositionVecIn;
  tensor_x.attr.opt.merge_scope = af::kIdNone;
  tensor_x.attr.buf.id = 2;
  tensor_x.attr.dtype = af::DT_FLOAT;
  tensor_x.attr.vectorized_strides = {One, One};

  af::AscTensor tensor_y = prod_node->outputs[0];
  tensor_y.attr.axis = {z0.id, z1.id, z2.id};
  tensor_y.attr.vectorized_axis = {z0.id, z2.id};
  tensor_y.attr.repeats = {z0.size, One, One};
  tensor_y.attr.strides = {One, Zero, Zero};
  tensor_y.attr.mem.tensor_id = 3;
  tensor_y.attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  tensor_y.attr.mem.position = af::Position::kPositionVecOut;
  tensor_y.attr.opt.merge_scope = af::kIdNone;
  tensor_y.attr.buf.id = 4;
  tensor_y.attr.dtype = af::DT_FLOAT;
  tensor_y.attr.vectorized_strides = {One, Zero};

  RegReduceApiCall call("ReduceProd");
  std::string dtype_name;
  Tensor::DtypeName(tensor_y.attr.dtype, dtype_name);
  Tensor input_tensor(tensor_x, dtype_name);
  Tensor output_tensor(tensor_y, dtype_name);
  ASSERT_EQ(output_tensor.Init(), af::SUCCESS);
  inputs.push_back(std::ref(input_tensor));
  outputs.push_back(std::ref(output_tensor));

  codegen::ApiTensor x_tensor;
  codegen::ApiTensor y_tensor;
  x_tensor.id = tensor_x.attr.mem.tensor_id;
  y_tensor.id = tensor_y.attr.mem.tensor_id;
  y_tensor.reuse_id = tensor_y.attr.mem.reuse_id;

  EXPECT_EQ(tpipe.AddTensor(input_tensor), 0);
  EXPECT_EQ(tpipe.AddTensor(output_tensor), 0);

  ASSERT_EQ(call.CallParseAttr(prod_node), af::SUCCESS);
  call.unit = af::ComputeUnit::kUnitVector;
  call.type = "Prod";
  call.node = prod_node;
  call.node_name = prod_node->GetName();
  y_tensor.write = &call;
  call.inputs.push_back(&x_tensor);
  call.outputs.push_back(y_tensor);

  std::string result;
  call.tmp_buf_id[-1] = 0;
  call.tmp_buf_id[0] = 1;
  ASSERT_EQ(call.Generate(tpipe, current_axis, result), af::SUCCESS) << result;
  EXPECT_EQ(std::count(result.begin(), result.end(), '{'), std::count(result.begin(), result.end(), '}')) << result;
  EXPECT_NE(result.find("ReduceProdExtend<float, AscendC::Pattern::Reduce::AR, true>(tmp_reduce[slot_size * "
                        "bin_acc_id], "),
            std::string::npos)
      << result;
  EXPECT_NE(result.find("AscendC::Mul(tmp_reduce[slot_size * bin_acc_id], tmp_reduce[slot_size * bin_acc_id], "
                        "tmp_reduce[slot_size * bin_slot], temp_size);"),
            std::string::npos)
      << result;
  const auto api_param = CodegenApiParam::GetNodeApiParam(prod_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_EQ(api_param->semantic_feature, "AR/ReuseSrc/MultiRound/BinaryAccum");
}
