/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// embedding 片段的 IndirectLoad 输出视图首轴尺寸为 1、stride 为 0
// （torchair 产物 [1, 64]/[0, 1]），行主序不连续，调度期无法合并到模板 outer 轴。boundary=输出 rank
// 的形态下 outer 逐元素枚举输出而调用实参仍取整行宽（驻留与写出越出 tile）；index 张量把 tile 内轴
// 带入向量化视图后，该轴的 loop_size 还会在同一作用域被定义两次（设备侧 redefinition）。不连续视图
// 回退合成单轴形态；连续视图维持整输出 outer 形态。
// 连续视图下 index 非标量广播（多行 embedding 的 [rows, width]/[1, 0] 广播视图、稠密 index）时，
// index 边界 Load 停留在原轴空间 [a0, a1]：GM 偏移取逐元素坐标 (int64_t)a0 而长度取整条 gather 轴，
// 第 a0 行加载 index[a0..a0+rows) 越出 index workspace，且 index[a0] 落在 local[0] 而调用侧读
// local[a0]——同样回退合成单轴形态（单次调用、index 自偏移 0 整体驻留）。
#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ascir_ops.h"
#include "codegen.h"
#include "codegen_kernel.h"
#include "common/platform_context.h"
#include "fusion/autofuse_attrs.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "indirect_load_utils.h"
#include "optimize.h"
#include "platform_context.h"

using namespace af::ops;
using namespace af::ascir_op;

namespace {
class PlatformContextReset {
 public:
  ~PlatformContextReset() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

void SetPlatform() {
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
}

// kFusedAscBackend 管线的宿主图包装（同 test_codegen_indirect_load_boundary_fusion）：
// Data 输入 + AscBackend 节点 + Output，子图经 AutoFuseAttrs::SetAscGraph 挂载。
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

template <typename OpT>
void SetView(OpT &op, const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
             const std::vector<af::Expression> &strides) {
  op.attr.sched.axis = axes;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

// embedding 片段的输出链：IL(axis=0，行数上界取表行数) → Store → Output，视图沿输出轴 [out0, out1]。
// 节点在算子存活的作用域内接线。
void AddEmbeddingGatherChain(af::AscGraph &graph, const af::Expression &table_rows, const af::AscOpOutput &table,
                             const af::AscOpOutput &index, const std::vector<af::AxisId> &out_axes,
                             const std::vector<af::Expression> &out_repeats,
                             const std::vector<af::Expression> &out_strides) {
  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  graph.AddNode(indirect_load);
  indirect_load.x1 = table;
  indirect_load.x2 = index;
  indirect_load.ir_attr.SetAxis(0L);
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(table_rows);
  indirect_load.y.dtype = ge::DT_FLOAT;
  SetView(indirect_load, out_axes, out_repeats, out_strides);

  af::ascir_op::Store store("store");
  graph.AddNode(store);
  store.x = indirect_load.y;
  store.y.dtype = ge::DT_FLOAT;
  SetView(store, out_axes, out_repeats, out_strides);

  af::ascir_op::Output output_node("output");
  graph.AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT;
}

// index 张量经 Load → Broadcast 成 [a0, a1] 视图，形态由 index_kind 给出：
// - kSingleRow：rows=1，Load {One, One}/{Zero, Zero}，Broadcast 输出 strides {Zero, One}
//   （torchair 单行 embedding 产物；逻辑视图归一为全 0 标量广播）。
// - kMultiRow：rows=128，Load {rows, One}/{One, Zero}，Broadcast 输出 strides {One, Zero}
//   （index[k] 沿 a1 广播，ETA 网络 autofused_embedding 的 SK 段形态）。
enum class EmbeddingIndexKind { kSingleRow, kMultiRow };

// embedding 单 gather 片段：表 f32[98, 64]、index i64[rows] 经 Load → Broadcast 成 [a0, a1] 视图
// （a0=rows，a1=64）。IL 输出与 Store 视图 [rows, 64]，a0 的 stride 由参数给出：rows=1 时 Zero 为
// torchair 实际产物（首轴尺寸 1、stride 0，不连续），64 为等价的连续视图。
std::shared_ptr<af::AscGraph> BuildEmbeddingGraph(const af::Expression &out_stride0,
                                                  EmbeddingIndexKind index_kind = EmbeddingIndexKind::kSingleRow) {
  auto graph = std::make_shared<af::AscGraph>("sk_axis0_view_codegen_ut_graph");
  const af::Expression table_rows = graph->CreateSizeVar(98L);
  const af::Expression rows = graph->CreateSizeVar(index_kind == EmbeddingIndexKind::kSingleRow ? 1L : 128L);
  const af::Expression width = graph->CreateSizeVar(64L);
  const auto table_axis0 = graph->CreateAxis("table0", table_rows);
  const auto table_axis1 = graph->CreateAxis("table1", width);
  const auto out_axis0 = graph->CreateAxis("out0", rows);
  const auto out_axis1 = graph->CreateAxis("out1", width);
  const std::vector<af::AxisId> table_axes = {table_axis0.id, table_axis1.id};
  const std::vector<af::AxisId> out_axes = {out_axis0.id, out_axis1.id};
  const std::vector<af::Expression> table_repeats = {table_rows, width};
  const std::vector<af::Expression> table_strides = {width, af::ops::One};
  const std::vector<af::Expression> out_repeats = {rows, width};
  const std::vector<af::Expression> out_strides = {out_stride0, af::ops::One};
  std::vector<af::Expression> index_load_repeats = {af::ops::One, af::ops::One};
  std::vector<af::Expression> index_load_strides = {af::ops::Zero, af::ops::Zero};
  std::vector<af::Expression> index_broadcast_strides = {af::ops::Zero, af::ops::One};
  if (index_kind == EmbeddingIndexKind::kMultiRow) {
    index_load_repeats = {rows, af::ops::One};
    index_load_strides = {af::ops::One, af::ops::Zero};
    index_broadcast_strides = {af::ops::One, af::ops::Zero};
  }

  af::ascir_op::Data table("table", *graph);
  table.ir_attr.SetIndex(0);
  table.y.dtype = ge::DT_FLOAT;
  SetView(table, table_axes, table_repeats, table_strides);
  af::ascir_op::Load table_load("table_load");
  graph->AddNode(table_load);
  table_load.x = table.y;
  table_load.y.dtype = ge::DT_FLOAT;
  SetView(table_load, table_axes, table_repeats, table_strides);

  af::ascir_op::Data index("index", *graph);
  index.ir_attr.SetIndex(1);
  index.y.dtype = ge::DT_INT64;
  SetView(index, out_axes, index_load_repeats, index_load_strides);
  af::ascir_op::Load index_load("index_load");
  graph->AddNode(index_load);
  index_load.x = index.y;
  index_load.y.dtype = ge::DT_INT64;
  SetView(index_load, out_axes, index_load_repeats, index_load_strides);
  af::ascir_op::Broadcast index_broadcast("index_broadcast");
  graph->AddNode(index_broadcast);
  index_broadcast.x = index_load.y;
  index_broadcast.y.dtype = ge::DT_INT64;
  SetView(index_broadcast, out_axes, out_repeats, index_broadcast_strides);

  AddEmbeddingGatherChain(*graph, table_rows, table_load.y, index_broadcast.y, out_axes, out_repeats, out_strides);
  return graph;
}

std::string GenerateKernel(const af::ComputeGraphPtr &graph) {
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  EXPECT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  return result.kernel;
}

size_t CountOccurrences(const std::string &text, const std::string &pattern) {
  size_t count = 0U;
  for (auto pos = text.find(pattern); pos != std::string::npos; pos = text.find(pattern, pos + pattern.size())) {
    ++count;
  }
  return count;
}

// 含 marker 的设备函数全文（自函数签名至函数体收尾的右花括号）。
std::string FunctionContaining(const std::string &kernel, const char *marker) {
  const auto marker_pos = kernel.find(marker);
  if (marker_pos == std::string::npos) {
    return "";
  }
  const auto begin = kernel.rfind("inline __aicore__ void ", marker_pos);
  const auto end = kernel.find("\n}\n", marker_pos);
  if (begin == std::string::npos || end == std::string::npos) {
    return "";
  }
  return kernel.substr(begin, end + 2U - begin);
}

// 设备函数内被带类型声明（int64_t <axis>_loop_size = ...）超过一次的 loop_size 变量。
std::vector<std::string> FindRedefinedLoopSizes(const std::string &function) {
  const std::string declare = "int64_t ";
  const std::string suffix = "_loop_size = ";
  std::map<std::string, size_t> counts;
  size_t line_begin = 0U;
  while (line_begin < function.size()) {
    const auto line_end = function.find('\n', line_begin);
    const auto line =
        function.substr(line_begin, line_end == std::string::npos ? std::string::npos : line_end - line_begin);
    const auto declare_pos = line.find(declare);
    const auto suffix_pos = line.find(suffix);
    if (declare_pos != std::string::npos && suffix_pos > declare_pos) {
      const auto name = line.substr(declare_pos + declare.size(), suffix_pos - declare_pos - declare.size());
      if (!name.empty() && name.find(' ') == std::string::npos) {
        ++counts[name];
      }
    }
    if (line_end == std::string::npos) {
      break;
    }
    line_begin = line_end + 1U;
  }
  std::vector<std::string> redefined;
  for (const auto &entry : counts) {
    if (entry.second > 1UL) {
      redefined.emplace_back(entry.first);
    }
  }
  return redefined;
}

struct TileInnerLoopAxes {
  af::AxisId block_outer;
  af::AxisId block_inner;
  af::AxisId tile_inner;
};

// 轴派生关系 outer → T/t → Tb/TB（与 SK/SIMD 模板一致）及 index 张量；vectorize_tile_inner 为真时
// index 张量把 tile 内轴列为向量化轴。
TileInnerLoopAxes AddTileInnerLoopAxesAndIndex(af::AscGraph &graph, const bool vectorize_tile_inner) {
  const auto &origin = graph.CreateAxis("za0", af::Symbol(16));
  const auto &outer =
      graph.CreateAxis("il_outer", ascir::Axis::Type::kAxisTypeMerged, af::Symbol(16), {origin.id}, af::kIdNone);
  const auto &tile_outer =
      graph.CreateAxis("il_outerT", ascir::Axis::Type::kAxisTypeTileOuter, af::Symbol(4), {outer.id}, af::kIdNone);
  const auto &tile_inner =
      graph.CreateAxis("il_outert", ascir::Axis::Type::kAxisTypeTileInner, af::Symbol(4), {outer.id}, tile_outer.id);
  graph.FindAxis(tile_outer.id)->split_pair_other_id = tile_inner.id;
  const auto &block_outer = graph.CreateAxis("il_outerTB", ascir::Axis::Type::kAxisTypeBlockOuter, af::Symbol(4),
                                             {tile_outer.id}, af::kIdNone);
  const auto &block_inner = graph.CreateAxis("il_outerTb", ascir::Axis::Type::kAxisTypeBlockInner, af::Symbol(2),
                                             {tile_outer.id}, block_outer.id);
  graph.FindAxis(block_outer.id)->split_pair_other_id = block_inner.id;

  af::ascir_op::Data index("index", graph);
  index.ir_attr.SetIndex(0);
  index.y.dtype = ge::DT_INT64;
  SetView(index, {block_inner.id, tile_outer.id, tile_inner.id}, {af::ops::One, af::ops::One, af::ops::One},
          {af::ops::Zero, af::ops::Zero, af::ops::One});
  if (vectorize_tile_inner) {
    const auto index_node = graph.FindNode("index");
    index_node->outputs[0].attr.vectorized_axis = {tile_inner.id};
    index_node->outputs[0].attr.vectorized_strides = {af::ops::One};
  }
  return {block_outer.id, block_inner.id, tile_inner.id};
}

// 循环树 BlockOuter → BlockInner → TileInner(含 IndirectLoad 调用) 的发射文本。
std::string GenerateTileInnerLoopCode(const bool vectorize_tile_inner) {
  af::AscGraph graph("il_tile_inner_loop_dedup_ut_graph");
  const auto axes = AddTileInnerLoopAxesAndIndex(graph, vectorize_tile_inner);

  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  const auto il_node = graph.AddNode(indirect_load);

  codegen::Tiler tiler;
  for (const auto &axis : graph.GetAllAxis()) {
    EXPECT_EQ(tiler.AddAxis(*graph.FindAxis(axis->id)), af::SUCCESS);
  }
  codegen::TPipe tpipe("tpipe", tiler);
  EXPECT_EQ(tpipe.AddTensor(graph.FindNode("index")->outputs[0]), af::SUCCESS);

  // 仅用于 FindIndirectLoadOpCall 识别：unit 置 kUnitNone，循环体不发射调用文本。
  auto *call = new codegen::ApiCall("IndirectLoad");
  call->node = il_node;
  call->axis = af::kIdNone;
  call->depth = 0;
  call->unit = af::ComputeUnit::kUnitNone;

  codegen::Loop outer_loop(axes.block_outer);
  codegen::Loop inner_loop(axes.block_inner);
  codegen::Loop tile_loop(axes.tile_inner);
  outer_loop.AddLoop(&inner_loop);
  inner_loop.AddLoop(&tile_loop);
  tile_loop.AddCall(call);

  std::string result;
  EXPECT_EQ(outer_loop.Generate(tiler, tpipe, result), af::SUCCESS);
  delete call;
  return result;
}
}  // namespace

// 不连续输出视图（全管线）：修复前 SK 候选的 `int64_t indirect_load_outert_loop_size` 在同一作用域
// 被定义两次，且 outer 逐元素枚举输出（调用输出偏移含 a1）而调用/写出仍取整行宽。修复后回退
// 合成单轴形态：单次调用覆盖整行、输出偏移为 0。
TEST(IndirectLoadCodegenSkAxis0ViewTest, NonContinuousOutputViewFallsBackToSyntheticOuter) {
  PlatformContextReset platform_reset;
  SetPlatform();
  AscBackendGraph backend("sk_axis0_view_ut_host", {ge::DT_FLOAT, ge::DT_INT64}, {ge::DT_FLOAT});
  const auto graph = backend.Finalize(BuildEmbeddingGraph(af::ops::Zero));
  ASSERT_NE(graph, nullptr);
  const std::string kernel = GenerateKernel(graph);
  const std::string sk_kernel = FunctionContaining(kernel, "// IndirectLoad SK");
  ASSERT_FALSE(sk_kernel.empty()) << kernel;
  EXPECT_TRUE(FindRedefinedLoopSizes(sk_kernel).empty()) << sk_kernel;
  EXPECT_NE(sk_kernel.find("indirect_load_single_outer_axis_size = 1;"), std::string::npos) << sk_kernel;
  EXPECT_EQ(sk_kernel.find("indirect_load_outert"), std::string::npos) << sk_kernel;
  const auto call_begin = sk_kernel.find("AscendC::IndirectLoadSk<");
  ASSERT_NE(call_begin, std::string::npos) << sk_kernel;
  const auto call_end = sk_kernel.find(");", call_begin);
  ASSERT_NE(call_end, std::string::npos) << sk_kernel;
  // 逐元素形态的输出偏移为 `0 + (int64_t)a1 + 0`；合成单轴形态不含子轴变量。
  EXPECT_EQ(sk_kernel.substr(call_begin, call_end - call_begin).find("a1"), std::string::npos) << sk_kernel;
  // [负索引支持] negative_index_support=true：SK facade 第 5 模板实参发射 true，回绕由模板内完成。
  EXPECT_NE(sk_kernel.substr(call_begin, call_end - call_begin).find(", true>"), std::string::npos) << sk_kernel;
}

// 连续输出视图 + 标量广播 index（全管线）：维持整输出 outer 形态，且无重复定义。
TEST(IndirectLoadCodegenSkAxis0ViewTest, ContinuousOutputViewKeepsWholeOutputOuter) {
  PlatformContextReset platform_reset;
  SetPlatform();
  AscBackendGraph backend("sk_axis0_view_ut_host_continuous", {ge::DT_FLOAT, ge::DT_INT64}, {ge::DT_FLOAT});
  // 连续视图：首轴 stride = repeats[a1] * strides[a1] = 64。
  const auto graph = backend.Finalize(BuildEmbeddingGraph(af::Symbol(64)));
  ASSERT_NE(graph, nullptr);
  const std::string kernel = GenerateKernel(graph);
  const std::string sk_kernel = FunctionContaining(kernel, "// IndirectLoad SK");
  ASSERT_FALSE(sk_kernel.empty()) << kernel;
  EXPECT_TRUE(FindRedefinedLoopSizes(sk_kernel).empty()) << sk_kernel;
  EXPECT_NE(sk_kernel.find("indirect_load_outert_axis_size"), std::string::npos) << sk_kernel;
  EXPECT_EQ(sk_kernel.find("indirect_load_single_outer"), std::string::npos) << sk_kernel;
}

// 连续输出视图 + 多行 index（全管线，ETA 网络 autofused_embedding 的 SK 段形态）：修复前 outer 逐
// 元素枚举输出，index 边界 Load 停留在原轴空间——GM 偏移取逐元素坐标 `(int64_t)out0`、长度却取
// 整条 gather 轴 128，第 out0 行加载 index[out0..out0+128) 越出 index workspace，且 index[out0] 落
// 在 local[0] 而调用侧按 axis_coord 读 local[out0]（上板 VEC 访 UB 越界，errcode 341）。修复后回退
// 合成单轴形态：index 自偏移 0 整体驻留，单次 IndirectLoadSk 调用覆盖整输出，不含子轴变量。
TEST(IndirectLoadCodegenSkAxis0ViewTest, ContinuousOutputViewWithMultiRowIndexFallsBackToSyntheticOuter) {
  PlatformContextReset platform_reset;
  SetPlatform();
  AscBackendGraph backend("sk_axis0_multirow_ut_host", {ge::DT_FLOAT, ge::DT_INT64}, {ge::DT_FLOAT});
  // 连续视图：首轴 stride = repeats[a1] * strides[a1] = 64。
  const auto graph = backend.Finalize(BuildEmbeddingGraph(af::Symbol(64), EmbeddingIndexKind::kMultiRow));
  ASSERT_NE(graph, nullptr);
  const std::string kernel = GenerateKernel(graph);
  const std::string sk_kernel = FunctionContaining(kernel, "// IndirectLoad SK");
  ASSERT_FALSE(sk_kernel.empty()) << kernel;
  EXPECT_TRUE(FindRedefinedLoopSizes(sk_kernel).empty()) << sk_kernel;
  EXPECT_NE(sk_kernel.find("indirect_load_single_outer_axis_size = 1;"), std::string::npos) << sk_kernel;
  EXPECT_EQ(sk_kernel.find("indirect_load_outert"), std::string::npos) << sk_kernel;
  // index 边界 Load：整条 gather 轴（rows=128）自偏移 0 驻留，不随子轴坐标滑动。
  const auto index_load_begin = sk_kernel.find("DataCopyPadExtend<int64_t");
  ASSERT_NE(index_load_begin, std::string::npos) << sk_kernel;
  const auto index_load_end = sk_kernel.find(';', index_load_begin);
  ASSERT_NE(index_load_end, std::string::npos) << sk_kernel;
  const std::string index_load = sk_kernel.substr(index_load_begin, index_load_end - index_load_begin);
  EXPECT_NE(index_load.find("indirect_load_single_outert"), std::string::npos) << index_load;
  EXPECT_EQ(index_load.find("(int64_t)out0"), std::string::npos) << index_load;
  EXPECT_NE(index_load.find(", 1, 128, 0, 0)"), std::string::npos) << index_load;
  // 单次调用覆盖整输出：输出偏移不含子轴变量。
  const auto call_begin = sk_kernel.find("AscendC::IndirectLoadSk<");
  ASSERT_NE(call_begin, std::string::npos) << sk_kernel;
  const auto call_end = sk_kernel.find(");", call_begin);
  ASSERT_NE(call_end, std::string::npos) << sk_kernel;
  const std::string call = sk_kernel.substr(call_begin, call_end - call_begin);
  EXPECT_EQ(call.find("out0"), std::string::npos) << call;
  EXPECT_EQ(call.find("out1"), std::string::npos) << call;
}

// 父循环已按张量向量化视图为 tile 内轴发射 actual_size/loop_size 时，
// 含 IndirectLoad 的子循环不再重复发射（两者落在同一作用域）。
TEST(IndirectLoadCodegenSkAxis0ViewTest, TileInnerLoopSizeIsNotRedefinedWhenParentEmitsIt) {
  const std::string code = GenerateTileInnerLoopCode(true);
  EXPECT_EQ(CountOccurrences(code, "int64_t il_outert_loop_size = il_outert_actual_size;"), 1U) << code;
  EXPECT_EQ(CountOccurrences(code,
                             "il_outert_actual_size = il_outerT < il_outerT_axis_size ? il_outert_axis_size : "
                             "il_outert_tail_size;"),
            1U)
      << code;
  const auto emit_pos = code.find("int64_t il_outert_loop_size = il_outert_actual_size;");
  const auto for_pos = code.find("for (int il_outert = 0; il_outert < il_outert_loop_size; il_outert++)");
  ASSERT_NE(emit_pos, std::string::npos) << code;
  ASSERT_NE(for_pos, std::string::npos) << code;
  EXPECT_LT(emit_pos, for_pos) << code;
}

// 对照：张量视图不含 tile 内轴时父循环不发射，仍由子循环发射且仅一次。
TEST(IndirectLoadCodegenSkAxis0ViewTest, TileInnerLoopSizeEmittedOnceWithoutVectorizedView) {
  const std::string code = GenerateTileInnerLoopCode(false);
  EXPECT_EQ(CountOccurrences(code, "int64_t il_outert_loop_size = il_outert_actual_size;"), 1U) << code;
  const auto emit_pos = code.find("int64_t il_outert_loop_size = il_outert_actual_size;");
  const auto for_pos = code.find("for (int il_outert = 0; il_outert < il_outert_loop_size; il_outert++)");
  ASSERT_NE(emit_pos, std::string::npos) << code;
  ASSERT_NE(for_pos, std::string::npos) << code;
  EXPECT_LT(emit_pos, for_pos) << code;
}
