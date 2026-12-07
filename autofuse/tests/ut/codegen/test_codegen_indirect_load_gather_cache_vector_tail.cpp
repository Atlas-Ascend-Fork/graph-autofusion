/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 轴局部取表缓存的向量尾链（全管线）：按位置查表的 RoPE 形态：取表结果只随 gather 轴
// 及其后各维变化（10×64=640 个值），输出链是稠密输入、轴局部长度与取表值的逐点乘加。
// 调度后走纯 SIMT 候选，代码生成把取表折叠为「一次填充 UB 缓存 + 按 tile 的向量乘加」；
// 本核范围未按 tile 对齐、输出链含类型转换、输入带常量偏移或输出视图不连续时，保持主线的
// 逐元素形态。
#include <gtest/gtest.h>

#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "ascir_ops.h"
#include "codegen.h"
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

// 统一设置节点的 schedule 轴与输出视图（axis / repeats / strides）。
template <typename OpT>
void SetView(OpT &op, af::DataType dtype, const std::vector<af::AxisId> &axes,
             const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &strides) {
  op.y.dtype = dtype;
  op.attr.sched.axis = axes;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

struct RopeViews {
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> sizes;
  std::vector<af::Expression> strides;
};

// 节点创建辅助：节点对象登记进图后保持存活到建图结束（其输出句柄在后续连接期间被引用）。
class RopeGraphBuilder {
 public:
  explicit RopeGraphBuilder(af::AscGraph &graph) : graph_(graph) {}

  // GM 读取节点：Data（index 为 kernel 入参序号）+ Load，返回读取结果。
  af::AscOpOutput AddGmLoad(const char *name, int32_t index, af::DataType dtype, const RopeViews &view,
                            int64_t offset = 0) {
    // Data 的构造函数已把节点登记进图，这里只保持其存活。
    auto data = std::make_shared<Data>(name, graph_);
    data->ir_attr.SetIndex(index);
    SetView(*data, dtype, view.axes, view.sizes, view.strides);
    alive_.emplace_back(data);
    auto &load = Keep(std::make_shared<Load>((std::string(name) + "_load").c_str()));
    load.ir_attr.SetOffset(af::Symbol(offset));
    load.x = data->y;
    SetView(load, dtype, view.axes, view.sizes, view.strides);
    return load.y;
  }

  // 广播节点链：逐级把源视图扩展到输出视图。
  af::AscOpOutput AddBroadcasts(const char *name, const af::AscOpOutput &source, af::DataType dtype,
                                const std::vector<RopeViews> &views) {
    const af::AscOpOutput *current = &source;
    for (size_t i = 0UL; i < views.size(); ++i) {
      auto &broadcast = Keep(std::make_shared<Broadcast>((std::string(name) + std::to_string(i)).c_str()));
      broadcast.x = *current;
      SetView(broadcast, dtype, views[i].axes, views[i].sizes, views[i].strides);
      current = &broadcast.y;
    }
    return *current;
  }

  af::AscOpOutput AddCast(const char *name, const af::AscOpOutput &source, af::DataType dtype, const RopeViews &view) {
    auto &cast = Keep(std::make_shared<Cast>(name));
    cast.x = source;
    SetView(cast, dtype, view.axes, view.sizes, view.strides);
    return cast.y;
  }

  // 登记未入图的节点并保持其存活。
  template <typename OpT>
  OpT &Keep(const std::shared_ptr<OpT> &op) {
    graph_.AddNode(*op);
    alive_.emplace_back(op);
    return *op;
  }

 private:
  af::AscGraph &graph_;
  std::vector<std::shared_ptr<void>> alive_;
};

// RoPE 形态的轴与各输入视图。输出 [256,32,10,64]；A 以 [256,10,32,64] 读取后转置到输出视图；
// 查表轴为第 2 轴（j）；取表源 [2048,64]；weight [10,64]。
struct RopeShape {
  RopeShape(af::AscGraph &graph)
      : b(af::Symbol(256L)),
        h(af::Symbol(32L)),
        j(af::Symbol(10L)),
        d(af::Symbol(64L)),
        rows(af::Symbol(2048L)),
        a0(graph.CreateAxis("a0", b).id),
        a2(graph.CreateAxis("a2", h).id),
        a1(graph.CreateAxis("a1", j).id),
        a3(graph.CreateAxis("a3", d).id),
        axes({a0, a2, a1, a3}),
        out({axes, {b, h, j, d}, {h * j * d, j * d, d, one}}),
        a_src({{a0, a1, a2, a3}, {b, j, h, d}, {h * j * d, h * d, d, one}}),
        idx_src({axes, {one, one, j, one}, {zero, zero, one, zero}}),
        idx_b1({axes, {b, one, j, one}, {j, zero, one, zero}}),
        idx_b2({axes, {b, h, j, one}, {h * j, j, one, zero}}),
        table_src({axes, {one, one, rows, d}, {zero, zero, d, one}}),
        table_b1({axes, {b, one, rows, d}, {rows * d, zero, d, one}}),
        table_b2({axes, {b, h, rows, d}, {h * rows * d, rows * d, d, one}}),
        w_src({axes, {one, one, j, d}, {zero, zero, d, one}}),
        w_b1({axes, {b, one, j, d}, {j * d, zero, d, one}}) {}

  af::Expression b;
  af::Expression h;
  af::Expression j;
  af::Expression d;
  af::Expression rows;
  af::Expression one = af::sym::kSymbolOne;
  af::Expression zero = af::sym::kSymbolZero;
  af::AxisId a0;
  af::AxisId a2;
  af::AxisId a1;
  af::AxisId a3;
  std::vector<af::AxisId> axes;
  RopeViews out;
  RopeViews a_src;
  RopeViews idx_src;
  RopeViews idx_b1;
  RopeViews idx_b2;
  RopeViews table_src;
  RopeViews table_b1;
  RopeViews table_b2;
  RopeViews w_src;
  RopeViews w_b1;
};

// 按位置查表的 RoPE 的四个操作数：转置后的 A、取表值、B、广播后的 weight。
// options.cast_weight 为 true 时 weight 以 float16 读入再转 float32，输出链含类型转换。
// 建图选项：weight 以 float16 读入再转换；输入 B 带常量偏移；输出视图的行之间留间隔。
struct RopeOptions {
  bool cast_weight{false};
  int64_t b_load_offset{0};
  bool strided_store{false};
};

struct RopeOperands {
  af::AscOpOutput value_a;
  af::AscOpOutput gathered;
  af::AscOpOutput value_b;
  af::AscOpOutput weight;
};

RopeOperands AddRopeOperands(RopeGraphBuilder &builder, const RopeShape &shape, const RopeOptions &options) {
  // A：[256,10,32,64] 视图转置为输出视图。
  const af::AscOpOutput load_a = builder.AddGmLoad("load_a", 2, ge::DT_FLOAT, shape.a_src);
  auto &transpose = builder.Keep(std::make_shared<Transpose>("transpose"));
  transpose.x = load_a;
  SetView(transpose, ge::DT_FLOAT, shape.out.axes, shape.out.sizes, shape.out.strides);

  // 下标：int64 [10] 逐级广播到输出视图；取表源 [2048,64] 广播到输出视图。
  const af::AscOpOutput load_index = builder.AddGmLoad("load_index", 1, ge::DT_INT64, shape.idx_src);
  const af::AscOpOutput index =
      builder.AddBroadcasts("bcast_index", load_index, ge::DT_INT64, {shape.idx_b1, shape.idx_b2, shape.out});
  const af::AscOpOutput load_table = builder.AddGmLoad("load_table", 0, ge::DT_FLOAT, shape.table_src);
  const af::AscOpOutput table =
      builder.AddBroadcasts("bcast_table", load_table, ge::DT_FLOAT, {shape.table_b1, shape.table_b2});
  auto &indirect_load = builder.Keep(std::make_shared<IndirectLoad>("indirect_load"));
  indirect_load.x1 = table;
  indirect_load.x2 = index;
  indirect_load.ir_attr.SetAxis(2L);
  SetView(indirect_load, ge::DT_FLOAT, shape.out.axes, shape.out.sizes, shape.out.strides);

  // weight：[10,64] 广播到输出视图；B 本身就是输出布局。
  const af::AscOpOutput load_weight =
      builder.AddGmLoad("load_weight", 4, options.cast_weight ? ge::DT_FLOAT16 : ge::DT_FLOAT, shape.w_src);
  const af::AscOpOutput cast_weight_value =
      options.cast_weight ? builder.AddCast("cast_weight", load_weight, ge::DT_FLOAT, shape.w_src) : load_weight;
  const af::AscOpOutput weight =
      builder.AddBroadcasts("bcast_weight", cast_weight_value, ge::DT_FLOAT, {shape.w_b1, shape.out});
  const af::AscOpOutput load_b = builder.AddGmLoad("load_b", 3, ge::DT_FLOAT, shape.out, options.b_load_offset);
  return RopeOperands{transpose.y, indirect_load.y, load_b, weight};
}

// out = A * table[pos[j], d] + B * weight[j, d]，结果写回输出视图。
std::shared_ptr<af::AscGraph> BuildRopeGraph(const RopeOptions &options) {
  auto graph = std::make_shared<af::AscGraph>("gather_cache_vector_tail_ut_graph");
  RopeGraphBuilder builder(*graph);
  const RopeShape shape(*graph);
  // 图级调度轴：[b, h, j, d]。A 的读取顺序与之不同，由转置节点衔接。
  const auto compute_graph = af::AscGraphUtils::GetComputeGraph(*graph);
  if (compute_graph != nullptr) {
    const auto graph_attr = compute_graph->GetOrCreateAttrsGroup<af::AscGraphAttr>();
    if (graph_attr != nullptr) {
      graph_attr->sched.axis = shape.axes;
    }
  }
  const RopeOperands operands = AddRopeOperands(builder, shape, options);
  Mul mul0("mul0");
  graph->AddNode(mul0);
  mul0.x1 = operands.value_a;
  mul0.x2 = operands.gathered;
  SetView(mul0, ge::DT_FLOAT, shape.out.axes, shape.out.sizes, shape.out.strides);
  Mul mul1("mul1");
  graph->AddNode(mul1);
  mul1.x1 = operands.value_b;
  mul1.x2 = operands.weight;
  SetView(mul1, ge::DT_FLOAT, shape.out.axes, shape.out.sizes, shape.out.strides);
  Add add("add");
  graph->AddNode(add);
  add.x1 = mul0.y;
  add.x2 = mul1.y;
  SetView(add, ge::DT_FLOAT, shape.out.axes, shape.out.sizes, shape.out.strides);
  Store store("store");
  graph->AddNode(store);
  store.x = add.y;
  RopeViews store_view = shape.out;
  if (options.strided_store) {
    const af::Expression two = af::Symbol(2L);
    store_view.strides = {shape.out.strides[0] * two, shape.out.strides[1] * two, shape.out.strides[2],
                          shape.out.strides[3]};
  }
  SetView(store, ge::DT_FLOAT, store_view.axes, store_view.sizes, store_view.strides);
  Output output("output");
  graph->AddNode(output);
  output.ir_attr.SetIndex(0);
  output.x = store.y;
  output.y.dtype = ge::DT_FLOAT;
  return graph;
}

std::string CodegenRopeKernel(const RopeOptions &options) {
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const af::DataType weight_dtype = options.cast_weight ? ge::DT_FLOAT16 : ge::DT_FLOAT;
  AscBackendGraph backend("gather_cache_vector_tail_ut_host",
                          {ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, ge::DT_FLOAT, weight_dtype}, {ge::DT_FLOAT});
  const auto graph = backend.Finalize(BuildRopeGraph(options));
  EXPECT_NE(graph, nullptr);
  if (graph == nullptr) {
    return "";
  }
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  EXPECT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  return result.kernel;
}

}  // namespace

// 取表值可缓存、输出链为逐点乘加：发射「填充 UB 缓存 + 按 tile 的向量乘加」，主线的逐元素
// 形态只保留为运行期回退分支。
TEST(IndirectLoadCodegenGatherCacheVectorTailTest, EmitsVectorTailForAxisLocalGatherPointwiseChain) {
  PlatformContextReset platform_reset;
  const std::string kernel = CodegenRopeKernel(RopeOptions{});
  ASSERT_FALSE(kernel.empty());
  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimtFillGatherCache<"), std::string::npos)
      << "axis-local gather must fill the UB cache once.";
  EXPECT_NE(kernel.find("vt_tiles"), std::string::npos) << "the pointwise chain must be emitted per tile.";
  EXPECT_NE(kernel.find("Mul(vt_t0, vt_d0, vt_g, vt_count);"), std::string::npos);
  EXPECT_NE(kernel.find("Mul(vt_t1, vt_d1, vt_l0, vt_count);"), std::string::npos);
  EXPECT_NE(kernel.find("Add(vt_o, vt_t0, vt_t1, vt_count);"), std::string::npos);
  EXPECT_NE(kernel.find("Copy(vt_l0[vt_r * vt_span], vt_l0_row, vt_span);"), std::string::npos);
  // 本核范围未按 tile 对齐时回退主线的逐元素形态。
  const auto fill = kernel.find("AscendC::IndirectLoadSimtFillGatherCache<");
  const auto scalar = kernel.find("AscendC::IndirectLoadSimt<");
  EXPECT_NE(scalar, std::string::npos) << "the scalar form must remain as the fallback.";
  EXPECT_LT(fill, scalar);
  EXPECT_LT(kernel.find("vt_tiles"), scalar) << "the scalar form is the fallback of the tile loop.";
}

// kernel 入口对大输入关闭 L2 缓存的做法保持不变；向量分支内对整块搬运的输入恢复 L2 缓存，
// 否则向量搬运会落到内存。
TEST(IndirectLoadCodegenGatherCacheVectorTailTest, RestoresL2CacheInsideVectorBranch) {
  PlatformContextReset platform_reset;
  const std::string kernel = CodegenRopeKernel(RopeOptions{});
  ASSERT_FALSE(kernel.empty());
  const std::regex dense_copy(R"(DataCopy\(vt_d\d+, (global_\d+)\[vt_base\])");
  std::vector<std::string> dense_inputs;
  for (auto it = std::sregex_iterator(kernel.begin(), kernel.end(), dense_copy); it != std::sregex_iterator(); ++it) {
    dense_inputs.emplace_back((*it)[1].str());
  }
  ASSERT_EQ(dense_inputs.size(), 2UL) << "A and B are copied as dense tiles.";
  const auto branch = kernel.find("AscendC::IndirectLoadSimtFillGatherCache<");
  const auto tiles = kernel.find("vt_tiles");
  ASSERT_NE(branch, std::string::npos);
  ASSERT_NE(tiles, std::string::npos);
  for (const auto &name : dense_inputs) {
    const auto restore = kernel.find(name + ".SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL)");
    EXPECT_NE(restore, std::string::npos) << name << " must re-enable its L2 cache before being copied.";
    EXPECT_GT(restore, branch) << "the L2 cache is restored inside the vector branch only.";
    EXPECT_LT(restore, tiles) << "the L2 cache must be restored before the tile loop.";
  }
}

// 输入带常量偏移：整块搬运无法表达读取位置，保持主线的逐元素形态。
TEST(IndirectLoadCodegenGatherCacheVectorTailTest, KeepsScalarFormWhenInputHasConstantOffset) {
  PlatformContextReset platform_reset;
  const std::string kernel = CodegenRopeKernel(RopeOptions{.b_load_offset = 64});
  ASSERT_FALSE(kernel.empty());
  EXPECT_EQ(kernel.find("vt_tiles"), std::string::npos);
  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimt<"), std::string::npos);
}

// 输出视图不连续：逐元素形态按目标步长逐维写回，整块写回无法表达，保持逐元素形态。
TEST(IndirectLoadCodegenGatherCacheVectorTailTest, KeepsScalarFormWhenStoreTargetIsStrided) {
  PlatformContextReset platform_reset;
  const std::string kernel = CodegenRopeKernel(RopeOptions{.strided_store = true});
  ASSERT_FALSE(kernel.empty());
  EXPECT_EQ(kernel.find("vt_tiles"), std::string::npos);
  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimt<"), std::string::npos);
}

// 输出链含类型转换：不能翻译成向量指令，保持主线的逐元素形态。
TEST(IndirectLoadCodegenGatherCacheVectorTailTest, KeepsScalarFormWhenChainHasCast) {
  PlatformContextReset platform_reset;
  const std::string kernel = CodegenRopeKernel(RopeOptions{.cast_weight = true});
  ASSERT_FALSE(kernel.empty());
  EXPECT_EQ(kernel.find("IndirectLoadSimtFillGatherCache<"), std::string::npos);
  EXPECT_EQ(kernel.find("vt_tiles"), std::string::npos);
  EXPECT_NE(kernel.find("AscendC::IndirectLoadSimt<"), std::string::npos);
}
