/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include <memory>
#include <string>
#include <vector>

#include <runtime_stub.h>

#include "../../common/att/soc_perf_test_config.h"
#include "../../v35/ut/optimize/runtime_stub.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen.h"
#include "common/platform_context.h"
#include "fusion/autofuse_attrs.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "optimize.h"

using namespace af::ops;
using namespace af::ascir_op;

namespace {

class PlatformContextReset {
 public:
  ~PlatformContextReset() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

// kFusedAscBackend 管线的宿主图包装（同 fused_group 用例）：Data 输入 + AscBackend 节点 + Output，
// 子图经 AutoFuseAttrs::SetAscGraph 挂载。
class AscBackendGraph {
 public:
  AscBackendGraph(const char *graph_name, const std::vector<af::DataType> &input_dtypes,
                  const std::vector<af::DataType> &output_dtypes)
      : fused_graph_(graph_name), input_dtypes_(input_dtypes), output_dtypes_(output_dtypes) {
    for (size_t index = 0UL; index < input_dtypes_.size(); ++index) {
      const std::string name = "input" + std::to_string(index);
      af::ascir_op::Data input(name.c_str(), fused_graph_);
      input.ir_attr.SetIndex(static_cast<int32_t>(index));
      input.y.dtype = input_dtypes_[index];
    }
    compute_graph_ = af::AscGraphUtils::GetComputeGraph(fused_graph_);
    if (compute_graph_ == nullptr) {
      return;
    }
    auto backend_desc = std::make_shared<af::OpDesc>("asc_backend", "AscBackend");
    for (const auto dtype : input_dtypes_) {
      af::GeTensorDesc desc;
      desc.SetDataType(dtype);
      backend_desc->AddInputDesc(desc);
    }
    for (const auto dtype : output_dtypes_) {
      af::GeTensorDesc desc;
      desc.SetDataType(dtype);
      backend_desc->AddOutputDesc(desc);
    }
    backend_ = compute_graph_->AddNode(backend_desc);
  }

  af::ComputeGraphPtr Finalize(const std::shared_ptr<af::AscGraph> &sub_graph) {
    if (compute_graph_ == nullptr || backend_ == nullptr) {
      return nullptr;
    }
    const auto attrs = backend_->GetOpDesc()->GetOrCreateAttrsGroup<af::AutoFuseAttrs>();
    if (attrs == nullptr) {
      return nullptr;
    }
    attrs->SetAscGraph(sub_graph);
    bool ok = true;
    for (size_t index = 0UL; index < input_dtypes_.size(); ++index) {
      const std::string name = "input" + std::to_string(index);
      const auto input = fused_graph_.FindNode(name.c_str());
      ok = ok && input != nullptr &&
           af::GraphUtils::AddEdge(input->GetOutDataAnchor(0),
                                   backend_->GetInDataAnchor(static_cast<int32_t>(index))) == ge::GRAPH_SUCCESS;
    }
    for (size_t index = 0UL; index < output_dtypes_.size(); ++index) {
      const std::string name = "output" + std::to_string(index);
      af::ascir_op::Output output(name.c_str());
      output.ir_attr.SetIndex(static_cast<int32_t>(index));
      const auto output_node = compute_graph_->AddNode(af::OpDescUtils::GetOpDescFromOperator(output));
      ok = ok && output_node != nullptr &&
           af::GraphUtils::AddEdge(backend_->GetOutDataAnchor(static_cast<int32_t>(index)),
                                   output_node->GetInDataAnchor(0)) == ge::GRAPH_SUCCESS;
    }
    return ok && compute_graph_->TopologicalSorting() == ge::GRAPH_SUCCESS ? compute_graph_ : nullptr;
  }

 private:
  af::AscGraph fused_graph_;
  af::ComputeGraphPtr compute_graph_;
  af::NodePtr backend_;
  std::vector<af::DataType> input_dtypes_;
  std::vector<af::DataType> output_dtypes_;
};

// 统一设置节点的 schedule 轴与输出视图（axis / repeats / strides / dtype）。
template <typename OpT>
void SetView(OpT &op, const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
             const std::vector<af::Expression> &strides, af::DataType dtype) {
  op.attr.sched.axis = axes;
  op.y.dtype = dtype;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

// embedding-bag 子图的形状与视图：表 [rows,payload] f32 行主、索引 [batch,tail] i32、IL axis=0 输出
// [batch,payload,tail]、尾轴 Sum 直出（归约后视图 [batch,payload]）。
struct BagGraphShape {
  af::Expression rows;
  af::Expression payload;
  af::Expression batch;
  af::Expression tail;
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> output;
  std::vector<af::Expression> output_strides;
  std::vector<af::Expression> reduced;
  std::vector<af::Expression> reduced_strides;
};

BagGraphShape CreateBagGraphShape(af::AscGraph &graph) {
  BagGraphShape shape;
  shape.rows = graph.CreateSizeVar(11734L);
  shape.payload = af::Expression(af::Symbol(128));
  shape.batch = graph.CreateSizeVar(128L);
  shape.tail = graph.CreateSizeVar(50L);
  shape.axes = {graph.CreateAxis("a0", shape.batch).id, graph.CreateAxis("a1", shape.payload).id,
                graph.CreateAxis("a2", shape.tail).id};
  shape.output = {shape.batch, shape.payload, shape.tail};
  shape.output_strides = {shape.payload * shape.tail, shape.tail, One};
  shape.reduced = {shape.batch, shape.payload, One};
  shape.reduced_strides = {shape.payload, One, Zero};
  return shape;
}

// 数据与 IL：表/索引 Load 视图按 IL 输出轴投影——表的 gather 轴 repeat 为表行数、行 stride=payload、
// payload stride=1、尾轴 stride=0（行主表沿尾轴广播）；索引各维 repeat 等于 IL 输出、payload 维
// stride=0（索引沿 payload 广播）。
void AddBagIndirectLoad(af::AscGraph &graph, const BagGraphShape &shape, const bool negative_index_support = false,
                        const char *node_name = "indirect_load") {
  Data x("x", graph);
  x.ir_attr.SetIndex(0);
  SetView(x, {shape.axes[0], shape.axes[1]}, {shape.rows, shape.payload}, {shape.payload, One}, ge::DT_FLOAT);

  Load x_load("x_load");
  graph.AddNode(x_load);
  x_load.x = x.y;
  SetView(x_load, shape.axes, {shape.rows, shape.payload, shape.tail}, {shape.payload, One, Zero}, ge::DT_FLOAT);

  Data idx("idx", graph);
  idx.ir_attr.SetIndex(1);
  SetView(idx, {shape.axes[0], shape.axes[2]}, {shape.batch, shape.tail}, {shape.tail, One}, ge::DT_INT32);

  Load idx_load("idx_load");
  graph.AddNode(idx_load);
  idx_load.x = idx.y;
  SetView(idx_load, shape.axes, shape.output, {shape.tail, Zero, One}, ge::DT_INT32);

  IndirectLoad indirect_load(node_name);
  graph.AddNode(indirect_load);
  indirect_load.x1 = x_load.y;
  indirect_load.x2 = idx_load.y;
  indirect_load.ir_attr.SetAxis(0);
  if (negative_index_support) {
    indirect_load.ir_attr.SetNegative_index_support(true);
  }
  SetView(indirect_load, shape.axes, shape.output, shape.output_strides, ge::DT_FLOAT);
}

// 归约输出尾：value →（可选 Abs）→ 尾轴 Sum → Store → Output。
void AddBagReduceTail(af::AscGraph &graph, const BagGraphShape &shape, const af::AscOpOutput &value,
                      const bool with_abs) {
  Abs abs("abs");
  if (with_abs) {
    graph.AddNode(abs);
    abs.x = value;
    SetView(abs, shape.axes, shape.output, shape.output_strides, ge::DT_FLOAT);
  }

  Sum sum("sum");
  graph.AddNode(sum);
  sum.x = with_abs ? abs.y : value;
  SetView(sum, shape.axes, shape.reduced, shape.reduced_strides, ge::DT_FLOAT);
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;

  Store store("store");
  graph.AddNode(store);
  store.x = sum.y;
  SetView(store, shape.axes, shape.reduced, shape.reduced_strides, ge::DT_FLOAT);

  Output output_node("output");
  graph.AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT;
}

// with_abs：IL 与 Sum 间插入非直接消费者（Abs），形态判定不命中，SIMT 候选保持默认实现。
std::shared_ptr<af::AscGraph> BuildEmbeddingBagReduceGraph(const bool with_abs = false,
                                                           const bool negative_index_support = false,
                                                           const char *node_name = "indirect_load") {
  auto graph = std::make_shared<af::AscGraph>("embedding_bag_codegen_ut_graph");
  const auto shape = CreateBagGraphShape(*graph);
  AddBagIndirectLoad(*graph, shape, negative_index_support, node_name);
  af::Operator indirect_load_op = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode(node_name));
  AddBagReduceTail(*graph, shape, af::AscOpOutput(&indirect_load_op, 0U), with_abs);
  return graph;
}

// 生产同款管线：Optimizer::Optimize（候选生成 → 调度 → 内存计划）→ Codegen::Generate。
void GenerateEmbeddingBagKernel(const std::shared_ptr<af::AscGraph> &sub_graph, std::string &kernel) {
  AscBackendGraph backend("embedding_bag_codegen_ut_host", {ge::DT_FLOAT, ge::DT_INT32}, {ge::DT_FLOAT});
  const auto graph = backend.Finalize(sub_graph);
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  kernel = result.kernel;
}

}  // namespace

// embedding-bag 规约直出的 codegen 级端到端：SIMT 候选由形态判定标记 kEmbeddingBagReduce，IL 段
// 发射整行搬运 kernel（IndirectLoadSimtEmbeddingBagRows，每 lane 一次 128 位读）、块内组循环与
// 尾轴 RA 规约，Reduce 段按同一实现特化为 local target 到输出 buffer 的整段搬运。
TEST(IndirectLoadEmbeddingBagCodegenTest, GeneratesBagRowsKernelThroughFullPipeline) {
  // 环境与同目标内既有 Codegen 用例一致：V2 运行时替身 + ATT 测试 SoC perf 目标
  // （Codegen::Generate 入口校验 SoC performance target）。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::RuntimeStub::SetInstance(std::make_shared<af::RuntimeStubV2>());
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);

  std::string kernel;
  GenerateEmbeddingBagKernel(BuildEmbeddingBagReduceGraph(), kernel);

  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimtEmbeddingBagRows<"), std::string::npos);
  EXPECT_NE(kernel.find("bag_first_group"), std::string::npos);
  EXPECT_NE(kernel.find("AscendC::Pattern::Reduce::RA"), std::string::npos);
  EXPECT_NE(kernel.find("bag_cp_aligned"), std::string::npos);
  EXPECT_NE(kernel.find("AscendC::DataCopy("), std::string::npos);
  // 行窗口与索引预处理槽共用同一个 API 级 tmp，行搬运形态不发射索引预处理；行搬运段只在
  // 单套 body 的分支里发射，而 Reduce 侧仅凭实现标记做整段搬运，因此也不发射双发 body。
  EXPECT_EQ(kernel.find("pp_val["), std::string::npos) << "index prepass must not be emitted for the row copy form";
  EXPECT_EQ(kernel.find("_u32("), std::string::npos) << "dual-offset body must not be emitted for the row copy form";
  EXPECT_EQ(kernel.find("_u64("), std::string::npos) << "dual-offset body must not be emitted for the row copy form";
}

// 节点开启负索引支持时，整行搬运调用切换为带回绕的入口（与通用 SIMT 调用读取同一属性）：
// 行号先在有符号域加表行数再转无符号，Context 携带 input_axis_size。
TEST(IndirectLoadEmbeddingBagCodegenTest, NegativeIndexSupportEmitsWrappingRowsKernel) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::RuntimeStub::SetInstance(std::make_shared<af::RuntimeStubV2>());
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);

  std::string kernel;
  GenerateEmbeddingBagKernel(BuildEmbeddingBagReduceGraph(false, true), kernel);

  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimtEmbeddingBagRowsNegative<"), std::string::npos);
  EXPECT_EQ(kernel.find("AscendC::IndirectLoadSimtEmbeddingBagRows<"), std::string::npos)
      << "plain rows kernel must not be emitted when negative index support is on";
  EXPECT_NE(kernel.find("IndirectLoadSimtNormalizeNegativeIndex"), std::string::npos);
}

// Reduce 侧的搬运长度必须与 IL 侧行搬运发射同源：搬运循环的上界是 kernel 中已声明的“块内输出
// 对数”变量（IndirectLoad 节点改名时同样成立），不能是与张量无关的写死符号。
TEST(IndirectLoadEmbeddingBagCodegenTest, ReduceCopyCountRefersToDeclaredTilePairVariable) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::RuntimeStub::SetInstance(std::make_shared<af::RuntimeStubV2>());
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);

  std::string kernel;
  GenerateEmbeddingBagKernel(BuildEmbeddingBagReduceGraph(false, false, "embedding_lookup"), kernel);

  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimtEmbeddingBagRows<"), std::string::npos);
  const size_t bound = kernel.find("bag_cp_i < ");
  ASSERT_NE(bound, std::string::npos) << "reduce copy loop must be emitted";
  const size_t bound_end = kernel.find(';', bound);
  ASSERT_NE(bound_end, std::string::npos);
  const std::string count_var =
      kernel.substr(bound + std::string("bag_cp_i < ").size(), bound_end - bound - std::string("bag_cp_i < ").size());
  EXPECT_FALSE(count_var.empty());
  EXPECT_NE(kernel.find("int64_t " + count_var + " = "), std::string::npos)
      << "copy count must refer to the declared tile pair count variable, got: " << count_var;
}

// IL 与 Sum 间存在非直接消费者（Abs）时形态判定不命中：管线照常成功，但不发射 bag 整行搬运
// kernel 与 Reduce 侧搬运段（SIMT 候选保持默认 post-Reduce 实现）。
TEST(IndirectLoadEmbeddingBagCodegenTest, NonDirectConsumerKeepsGenericPostReduceEmission) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::RuntimeStub::SetInstance(std::make_shared<af::RuntimeStubV2>());
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);

  std::string kernel;
  GenerateEmbeddingBagKernel(BuildEmbeddingBagReduceGraph(true), kernel);

  EXPECT_EQ(kernel.find("AscendC::IndirectLoadSimtEmbeddingBagRows<"), std::string::npos);
  EXPECT_EQ(kernel.find("bag_cp_aligned"), std::string::npos);
}
