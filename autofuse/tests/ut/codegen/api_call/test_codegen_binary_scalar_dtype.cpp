/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <string>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "codegen_api_param/codegen_api_param.h"
#include "common/platform_context.h"
#include "common_utils.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "elewise/binary_api_call.h"

using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

namespace {
// 用例结束后恢复原平台，避免影响同进程的其它用例
class PlatformGuard {
 public:
  explicit PlatformGuard(const std::string &platform) {
    (void)ge::PlatformContext::GetInstance().GetCurrentPlatformString(origin_platform_);
    ge::PlatformContext::GetInstance().SetPlatform(platform);
  }
  ~PlatformGuard() {
    ge::PlatformContext::GetInstance().SetPlatform(origin_platform_);
  }

 private:
  std::string origin_platform_;
};

enum class BinaryInputForm {
  kTensorScalar = 0,
  kTensorTensor = 1,
  kScalarScalar = 2,
};

// 按输入形式（张量+标量 / 张量+张量 / 标量+标量）连接二元算子的两个输入
template <typename OpT, typename TensorPortT, typename ScalarPortT>
void SetBinaryInputs(OpT &binary_op, const TensorPortT &tensor_input, const ScalarPortT &scalar_input,
                     BinaryInputForm form) {
  if (form == BinaryInputForm::kTensorTensor) {
    binary_op.x1 = tensor_input;
    binary_op.x2 = tensor_input;
  } else if (form == BinaryInputForm::kScalarScalar) {
    binary_op.x1 = scalar_input;
    binary_op.x2 = scalar_input;
  } else {
    binary_op.x1 = tensor_input;
    binary_op.x2 = scalar_input;
  }
}

// Load 节点：由 MTE2 搬入队列 1，输出按 {z0, z1} 展开
void SetLoadNodeAttrs(const af::AscNodePtr &load, ge::DataType dtype, af::AxisId z0_id, af::AxisId z1_id) {
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0_id;
  load->outputs[0].attr.vectorized_axis = {z0_id, z1_id};
  load->outputs[0].attr.dtype = dtype;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

// 常量标量节点：只带 dtype，不分配内存
void SetConstantNodeAttrs(const af::AscNodePtr &constant_node, ge::DataType dtype) {
  constant_node->outputs[0].attr.dtype = dtype;
  constant_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeInvalid;
  constant_node->outputs[0].attr.mem.tensor_id = 1;
  constant_node->outputs[0].attr.mem.position = af::Position::kPositionInvalid;
}

// 二元算子节点：向量计算单元，输出到队列 2，repeats 为 {8, 32}
void SetBinaryNodeAttrs(const af::AscNodePtr &binary_node, ge::DataType dtype, af::AxisId z0_id, af::AxisId z1_id) {
  binary_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  binary_node->attr.sched.axis = {z0_id, z1_id};
  binary_node->outputs[0].attr.axis = {z0_id, z1_id};
  binary_node->outputs[0].attr.repeats = {af::Symbol(8L), af::Symbol(32L)};
  binary_node->outputs[0].attr.strides = {af::Symbol(32L), One};
  binary_node->outputs[0].attr.dtype = dtype;
  binary_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  binary_node->outputs[0].attr.mem.tensor_id = 2;
  binary_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  binary_node->outputs[0].attr.que.id = 2;
  binary_node->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

// 构建 Data -> Load -> 二元算子（节点名 node_name），并把轴和规模变量登记到 tiler；输出 repeats 为 {8, 32}
template <typename OpT>
af::AscNodePtr BuildBinaryGraph(af::AscGraph &graph, OpT &binary_op, const char *node_name, ge::DataType dtype,
                                BinaryInputForm form, codegen::Tiler &tiler) {
  const auto s0 = graph.CreateSizeVar("s0");
  const auto s1 = graph.CreateSizeVar("s1");
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  Scalar constant_op("constant");
  constant_op.ir_attr.SetValue("1");
  graph.AddNode(load_op);
  graph.AddNode(binary_op);
  graph.AddNode(constant_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  SetBinaryInputs(binary_op, load_op.y, constant_op.y, form);

  SetLoadNodeAttrs(graph.FindNode("load"), dtype, z0.id, z1.id);
  SetConstantNodeAttrs(graph.FindNode("constant"), dtype);
  const auto binary_node = graph.FindNode(node_name);
  SetBinaryNodeAttrs(binary_node, dtype, z0.id, z1.id);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  return binary_node;
}

// 取当前平台上该节点类型登记的代码生成实现（用例用 PlatformGuard 在 v1 的 2201 与 v2 的 3510 之间切换）
const auto GetNodeCodegenImpl(const af::AscNode &node) {
  return ascgen_utils::GetAscIrCodegenImpl(node.GetType());
}

int64_t GetTmpBufBytes(const std::vector<std::unique_ptr<af::TmpBufDesc>> &tmp_bufs) {
  int64_t bytes = -1L;
  if (tmp_bufs.size() == 1UL && tmp_bufs[0] != nullptr) {
    (void)tmp_bufs[0]->size.GetConstValue(bytes);
  }
  return bytes;
}

// 构建“张量 + 标量”的 Add 图，为节点创建 BinaryApiCall 并生成调用语句；
// tmp_buf_bytes 大于 0 时为节点登记一块 API 级临时缓冲；cv_ub_fuse 为真时按 CV UBFuse 场景生成；
// semantic_feature 带出节点记录的 API 实现特征
std::string GenerateScalarAddApiCallText(ge::DataType dtype, int64_t tmp_buf_bytes, std::string &semantic_feature,
                                         bool cv_ub_fuse = false) {
  af::AscGraph graph("tensor_scalar_add_codegen");
  af::ascir_op::Add add_op("add");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  const auto add_node = BuildBinaryGraph(graph, add_op, "add", dtype, BinaryInputForm::kTensorScalar, tiler);
  if (tmp_buf_bytes > 0L) {
    add_node->attr.tmp_buffers = {{{af::Symbol(tmp_buf_bytes), -1}, af::MemAttr(), 0}};
  }
  tpipe.AddTensor(graph.FindNode("load")->outputs[0]);
  tpipe.AddTensor(add_node->outputs[0]);
  tpipe.AddTensor("1", graph.FindNode("constant")->outputs[0], "const_y");
  if (cv_ub_fuse) {
    tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
  }

  codegen::ApiTensor x1;
  codegen::ApiTensor x2;
  x1.id = graph.FindNode("load")->outputs[0].attr.mem.tensor_id;
  x2.id = graph.FindNode("constant")->outputs[0].attr.mem.tensor_id;

  codegen::BinaryApiCall call("Add");
  EXPECT_EQ(call.Init(add_node), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, std::vector<af::AxisId>{}, result), 0);
  const auto api_param = codegen::CodegenApiParam::TryGetNodeApiParam(add_node);
  EXPECT_NE(api_param, nullptr);
  if (api_param != nullptr) {
    semantic_feature = api_param->semantic_feature;
  }
  return result;
}
}  // namespace

// v2 芯片上，标量版二元接口（Adds/Maxs/Mins）不支持 uint16、uint32；
// 张量与标量运算改走张量版接口，并申请一块与输出等长的临时缓冲
TEST(ScalarBinaryApiDtypeTest, V2ImplRejectsScalarApiForUint16AndUint32) {
  const PlatformGuard platform_guard("3510");
  for (const auto dtype : {ge::DataType::DT_UINT16, ge::DataType::DT_UINT32}) {
    af::AscGraph graph("tensor_scalar_add");
    af::ascir_op::Add add_op("add");
    codegen::Tiler tiler;
    const auto add_node = BuildBinaryGraph(graph, add_op, "add", dtype, BinaryInputForm::kTensorScalar, tiler);
    const auto add_impl = GetNodeCodegenImpl(*add_node);
    ASSERT_NE(add_impl, nullptr);
    EXPECT_FALSE(add_impl->IsScalarInputDtypeSupported(*add_node));
    const auto tmp_bufs = add_impl->CalcTmpBufSize(*add_node);
    ASSERT_EQ(tmp_bufs.size(), 1UL);
    EXPECT_EQ(GetTmpBufBytes(tmp_bufs), 256L * static_cast<int64_t>(ge::GetSizeByDataType(dtype)));
    EXPECT_EQ(tmp_bufs[0]->life_time_axis_id, -1L);
  }
}

// 标量版接口支持的 dtype 保持原有生成方式，不申请临时缓冲
TEST(ScalarBinaryApiDtypeTest, V2ImplKeepsScalarApiForSupportedDtypes) {
  const PlatformGuard platform_guard("3510");
  for (const auto dtype : {ge::DataType::DT_INT8, ge::DataType::DT_UINT8, ge::DataType::DT_FLOAT16,
                           ge::DataType::DT_BF16, ge::DataType::DT_FLOAT, ge::DataType::DT_INT16,
                           ge::DataType::DT_INT32, ge::DataType::DT_INT64, ge::DataType::DT_UINT64}) {
    af::AscGraph graph("tensor_scalar_add");
    af::ascir_op::Add add_op("add");
    codegen::Tiler tiler;
    const auto add_node = BuildBinaryGraph(graph, add_op, "add", dtype, BinaryInputForm::kTensorScalar, tiler);
    const auto add_impl = GetNodeCodegenImpl(*add_node);
    ASSERT_NE(add_impl, nullptr);
    EXPECT_TRUE(add_impl->IsScalarInputDtypeSupported(*add_node));
    EXPECT_TRUE(add_impl->CalcTmpBufSize(*add_node).empty());
  }
}

// Max/Min 的标量版接口与 Adds 有相同的 dtype 限制
TEST(ScalarBinaryApiDtypeTest, V2MaximumAndMinimumRejectScalarApiForUint16) {
  const PlatformGuard platform_guard("3510");
  af::AscGraph max_graph("tensor_scalar_max");
  af::ascir_op::Maximum max_op("max");
  codegen::Tiler max_tiler;
  const auto max_node =
      BuildBinaryGraph(max_graph, max_op, "max", ge::DataType::DT_UINT16, BinaryInputForm::kTensorScalar, max_tiler);
  const auto max_impl = GetNodeCodegenImpl(*max_node);
  ASSERT_NE(max_impl, nullptr);
  EXPECT_FALSE(max_impl->IsScalarInputDtypeSupported(*max_node));
  EXPECT_EQ(GetTmpBufBytes(max_impl->CalcTmpBufSize(*max_node)), 512L);

  af::AscGraph min_graph("tensor_scalar_min");
  af::ascir_op::Minimum min_op("min");
  codegen::Tiler min_tiler;
  const auto min_node =
      BuildBinaryGraph(min_graph, min_op, "min", ge::DataType::DT_UINT16, BinaryInputForm::kTensorScalar, min_tiler);
  const auto min_impl = GetNodeCodegenImpl(*min_node);
  ASSERT_NE(min_impl, nullptr);
  EXPECT_FALSE(min_impl->IsScalarInputDtypeSupported(*min_node));
  EXPECT_EQ(GetTmpBufBytes(min_impl->CalcTmpBufSize(*min_node)), 512L);
}

// 两个输入都是张量、或都是标量时，不生成标量版接口调用，不需要临时缓冲
TEST(ScalarBinaryApiDtypeTest, V2ImplNeedsNoTmpBufUnlessExactlyOneScalarInput) {
  const PlatformGuard platform_guard("3510");
  for (const auto form : {BinaryInputForm::kTensorTensor, BinaryInputForm::kScalarScalar}) {
    af::AscGraph graph("add_no_tensor_scalar");
    af::ascir_op::Add add_op("add");
    codegen::Tiler tiler;
    const auto add_node = BuildBinaryGraph(graph, add_op, "add", ge::DataType::DT_UINT16, form, tiler);
    const auto add_impl = GetNodeCodegenImpl(*add_node);
    ASSERT_NE(add_impl, nullptr);
    EXPECT_TRUE(add_impl->CalcTmpBufSize(*add_node).empty());
  }
}

// v1 芯片的实现对标量版接口的 dtype 不做限制
TEST(ScalarBinaryApiDtypeTest, V1ImplKeepsScalarApiForUint16) {
  const PlatformGuard platform_guard("2201");
  af::AscGraph graph("tensor_scalar_add_v1");
  af::ascir_op::Add add_op("add");
  codegen::Tiler tiler;
  const auto add_node =
      BuildBinaryGraph(graph, add_op, "add", ge::DataType::DT_UINT16, BinaryInputForm::kTensorScalar, tiler);
  const auto impl = ascgen_utils::GetAscIrCodegenImpl(add_node->GetType());
  ASSERT_NE(impl, nullptr);
  EXPECT_TRUE(impl->IsScalarInputDtypeSupported(*add_node));
  EXPECT_TRUE(impl->CalcTmpBufSize(*add_node).empty());
}

// v2 芯片上 uint16 的“张量 + 标量”：先 Duplicate 标量，再调用张量版 Add，不再生成 Adds；
// 节点的 API 实现特征记为 ScalarExpand
TEST(ScalarBinaryApiDtypeTest, CodegenExpandsScalarBeforeTensorApiOnV2Platform) {
  const PlatformGuard platform_guard("3510");
  std::string semantic_feature;
  EXPECT_EQ(GenerateScalarAddApiCallText(ge::DataType::DT_UINT16, 512L, semantic_feature),
            std::string{"AscendC::Duplicate(tmp_buf_0.template ReinterpretCast<uint16_t>(), (uint16_t)1, "
                        "local_2_actual_size);\n"
                        "Add(local_2[0], local_0[0], tmp_buf_0.template ReinterpretCast<uint16_t>(), "
                        "local_2_actual_size);\n"});
  EXPECT_EQ(semantic_feature, std::string{ascgen_utils::template_semantic::kScalarExpand});
}

// 回归：v2 芯片上受支持 dtype 的生成文本与修改前一致，不附加 API 实现特征
TEST(ScalarBinaryApiDtypeTest, CodegenKeepsScalarApiTextOnV2Platform) {
  const PlatformGuard platform_guard("3510");
  std::string semantic_feature;
  EXPECT_EQ(GenerateScalarAddApiCallText(ge::DataType::DT_FLOAT16, 0L, semantic_feature),
            std::string{"Adds(local_2[0], local_0[0], (half)1, local_0_actual_size);\n"});
  EXPECT_TRUE(semantic_feature.empty());
}

// CV UBFuse 下输出的 actual_size 是按块对齐的物理长度，标量只展开一行（curAivN 个元素），
// 再按物理行距逐行调用张量版接口，避免按 y.actual_size 展开时写越界
TEST(ScalarBinaryApiDtypeTest, CodegenExpandsScalarPerRowInCvUbFuse) {
  const PlatformGuard platform_guard("3510");
  std::string semantic_feature;
  const std::string text = GenerateScalarAddApiCallText(ge::DataType::DT_UINT16, 512L, semantic_feature, true);
  EXPECT_NE(text.find("AscendC::Duplicate(tmp_buf_0.template ReinterpretCast<uint16_t>(), (uint16_t)1, "
                      "ConvertToUint32(curAivN));"),
            std::string::npos);
  EXPECT_NE(text.find("for (uint32_t cv_row = 0; cv_row < ConvertToUint32(curAivM); cv_row++) {"), std::string::npos);
  EXPECT_NE(text.find("ConvertToUint32(curAivN));\n}\n"), std::string::npos);
  EXPECT_EQ(text.find("local_2_actual_size);"), std::string::npos);
  EXPECT_EQ(semantic_feature, std::string{ascgen_utils::template_semantic::kScalarExpand});
}

// 回归：v1 芯片对标量版接口的 dtype 不做限制，uint16 仍生成 Adds，不附加 API 实现特征
TEST(ScalarBinaryApiDtypeTest, CodegenKeepsScalarApiTextOnV1Platform) {
  const PlatformGuard platform_guard("2201");
  std::string semantic_feature;
  EXPECT_EQ(GenerateScalarAddApiCallText(ge::DataType::DT_UINT16, 0L, semantic_feature),
            std::string{"Adds(local_2[0], local_0[0], (uint16_t)1, local_0_actual_size);\n"});
  EXPECT_TRUE(semantic_feature.empty());
}
