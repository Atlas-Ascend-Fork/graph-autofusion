/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>
#include <memory>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_node_param/ascir_node_param.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen/ascendc_api_registry.h"
#include "codegen_kernel.h"
#include "common_utils.h"
#include "codegen_api_param/codegen_api_param.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_lowering_metadata.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_simt_index_prepass.h"
#include "indirect_load/indirect_load_simt_resource_model.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "task_generator/indirect_load/indirect_load_simt_emission.h"
#include "buffer_allocate/buf_que_allocator.h"
#include "platform_context.h"
#include "schedule_utils.h"
#include "runtime_stub.h"
#include "utils/api_call_factory.h"
#include "v35/ascir/generator/v2_ascir_codegen_impl.h"
#include "v35/codegen/reg_api_call/reg_indirect_load_api_call.h"

using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;
using namespace ascgen_utils::indirect_load;

namespace {

TEST(IndirectLoadCodegenImplTest, LoadsApiHeadersInDeclarationOrder) {
  const auto headers = af::ascir::IndirectLoadAscIrCodegenImplV2().LoadApiHeaderFiles(false);
  const std::vector<std::string> expected = {"datacopy_reg_base.h",           "indirect_load_simd_policy_reg_base.h",
                                             "indirect_load_simd_reg_base.h", "indirect_load_sk_reg_base.h",
                                             "indirect_load_simt_reg_base.h", "transpose_reg_base.h"};
  EXPECT_EQ(headers, expected);
}

// The affine fast path of BuildIndirectLoadSimdStridedOffsets builds the
// offsets table row by row with VEC ops (Cast/Muls/Adds). When the row pitch
// (slice_count * 4B) is not 32B-aligned, odd rows stay 16B-aligned only and
// the kernel hits a vector core exception (errcode 340, rand_fuzz_0251:
// index_select(dim=3) with 12 broadcast indices). The inlined simd reg_base
// content must keep the alignment guard and fall back to the scalar path.
TEST(IndirectLoadCodegenImplTest, StridedOffsetsAffineFastPathKeepsUbAlignmentGuard) {
  const auto &content = AscendCApiRegistry::GetInstance().GetFileContent("indirect_load_simd_reg_base.h");
  ASSERT_NE(content.find("BuildIndirectLoadSimdStridedOffsets"), std::string::npos);
  EXPECT_NE(content.find("IndirectLoadSimdStridedVecAligned"), std::string::npos);
  // Row pitch guard: slice_count must be a multiple of 32B / sizeof(int32_t).
  EXPECT_NE(content.find("dst_align_elems"), std::string::npos);
  // Source guard: index outer strides must be multiples of 32B / sizeof(Index).
  EXPECT_NE(content.find("src_align_elems"), std::string::npos);
}

struct ILTestGraph {
  af::AscGraph graph;
  af::Expression s0;
  af::Expression s1;
  af::Expression s2;
  af::Expression s3;
  af::Axis z0;
  af::Axis z1;
  af::Axis z2;
  af::Axis z3;
  // BuildSimdGraph 分裂出的向量化视图轴（z2z3Tb / z2z3t），供 padded 视图设置使用。
  af::AxisId padded_row_axis;
  af::AxisId padded_tail_axis;

  explicit ILTestGraph(const char *name)
      : graph(name),
        s0(graph.CreateSizeVar("s0")),
        s1(graph.CreateSizeVar("s1")),
        s2(graph.CreateSizeVar("s2")),
        s3(graph.CreateSizeVar("s3")),
        z0(graph.CreateAxis("z0", s0)),
        z1(graph.CreateAxis("z1", s1)),
        z2(graph.CreateAxis("z2", s2)),
        z3(graph.CreateAxis("z3", s3)) {}

  ILTestGraph(const char *name, int64_t size0, int64_t size1, int64_t size2, int64_t size3)
      : graph(name),
        s0(af::Symbol(size0)),
        s1(af::Symbol(size1)),
        s2(af::Symbol(size2)),
        s3(af::Symbol(size3)),
        z0(graph.CreateAxis("z0", s0)),
        z1(graph.CreateAxis("z1", s1)),
        z2(graph.CreateAxis("z2", s2)),
        z3(graph.CreateAxis("z3", s3)) {}
};

// ======================== SIMD graph =================// z0, z1: input axes  |  z2, z3: output/index axes
// IndirectLoad axis=1, rank=2

// 变位宽生产者（cast）经通用对齐 pad 后的视图形态：行轴与尾轴共同构成两维向量化
// 视图，行间步长被改写到对齐块宽度（此处用 2 倍逻辑行步长模拟），与逻辑紧凑 strides
// 不一致。
void SetPaddedVectorizedViews(const ILTestGraph &g) {
  const auto il_node = g.graph.FindNode("indirect_load");
  il_node->outputs[0].attr.vectorized_axis = {g.padded_row_axis, g.padded_tail_axis};
  il_node->outputs[0].attr.vectorized_strides = {g.s3 * af::Symbol(2), af::Symbol(3)};
  const auto idx_node = g.graph.FindNode("idx_load");
  idx_node->outputs[0].attr.vectorized_axis = {g.padded_row_axis, g.padded_tail_axis};
  idx_node->outputs[0].attr.vectorized_strides = {g.s3 * af::Symbol(2), af::Symbol(3)};
}

void BuildSimdGraphInputs(ILTestGraph &g, af::DataType input_dtype, Load &x_load, Load &idx_load) {
  const af::Expression One = af::sym::kSymbolOne;

  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = input_dtype;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, g.s3};
  *idx_data.y.strides = {g.s3, One};

  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = input_dtype;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, g.s3};
  *idx_load.y.strides = {g.s3, One};
}

void BuildSimdGraphOps(ILTestGraph &g, af::DataType input_dtype, bool negative_index_support, int64_t axis,
                       const Load &x_load, const Load &idx_load) {
  const af::Expression One = af::sym::kSymbolOne;

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  il.x1 = x_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(axis);
  if (negative_index_support) {
    // [负索引支持] true 发射：CaseTag 尾参与 strided params 回绕尺寸；false/缺省保持现状。
    il.ir_attr.SetNegative_index_support(true);
  }
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  Store store("store");
  g.graph.AddNode(store);
  store.x = il.y;
  store.y.dtype = input_dtype;
  store.attr.sched.axis = {g.z2.id, g.z3.id};
  *store.y.axis = {g.z2.id, g.z3.id};
  *store.y.repeats = {g.s2, g.s3};
  *store.y.strides = {g.s3, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  y_out.x = store.y;
  y_out.y.dtype = input_dtype;
}

void BuildSimdGraphApiAttrs(ILTestGraph &g) {
  // ----- API attrs -----
  for (const char *name : {"x", "idx"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load", "idx_load"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.api.compute_type = af::ComputeType::kComputeLoad;
  il_node->attr.api.type = af::ApiType::kAPITypeCompute;
  il_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;

  auto y_node = g.graph.FindNode("y");
  y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  y_node->attr.api.unit = af::ComputeUnit::kUnitNone;
}

void BuildSimdGraphAxisSplit(ILTestGraph &g, bool padded_views) {
  const af::Expression One = af::sym::kSymbolOne;

  // ----- Axis splitting -----
  auto axes = g.graph.GetAllAxis();
  auto z2_id = axes[2]->id;
  auto z3_id = axes[3]->id;

  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);
  g.padded_row_axis = z2z3Tb->id;
  g.padded_tail_axis = z2z3t->id;

  for (auto n : g.graph.GetAllNodes()) {
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load") continue;
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }

  auto il_node = g.graph.FindNode("indirect_load");
  auto store_node = g.graph.FindNode("store");
  il_node->attr.sched.loop_axis = z2z3Tb->id;
  store_node->attr.sched.loop_axis = z2z3Tb->id;
  if (padded_views) {
    SetPaddedVectorizedViews(g);
  } else {
    il_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
    il_node->outputs[0].attr.vectorized_strides = {One};
  }
  store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  store_node->outputs[0].attr.vectorized_strides = {One};

  il_node->attr.tmp_buffers = {{{af::Symbol(8192), -1}, af::MemAttr(), 0}};
}

void BuildSimdGraphMemAlloc(ILTestGraph &g, af::DataType input_dtype) {
  // ----- Memory allocation -----
  auto x = g.graph.FindNode("x");
  x->outputs[0].attr.mem.tensor_id = 0;
  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  x->outputs[0].attr.mem.position = af::Position::kPositionGM;
  x->outputs[0].attr.que.id = af::kIdNone;

  auto idx = g.graph.FindNode("idx");
  idx->outputs[0].attr.mem.tensor_id = 3;
  idx->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  idx->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  idx->outputs[0].attr.mem.position = af::Position::kPositionGM;
  idx->outputs[0].attr.que.id = af::kIdNone;

  auto x_load_node = g.graph.FindNode("x_load");
  x_load_node->outputs[0].attr.mem.tensor_id = 4;
  x_load_node->outputs[0].attr.mem.reuse_id = 4;
  x_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  x_load_node->outputs[0].attr.que.id = 1;
  x_load_node->outputs[0].attr.que.depth = 2;
  x_load_node->outputs[0].attr.que.buf_num = 2;

  auto idx_load_node = g.graph.FindNode("idx_load");
  idx_load_node->outputs[0].attr.mem.tensor_id = 5;
  idx_load_node->outputs[0].attr.mem.reuse_id = 5;
  idx_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  idx_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  idx_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  idx_load_node->outputs[0].attr.que.id = 2;
  idx_load_node->outputs[0].attr.que.depth = 2;
  idx_load_node->outputs[0].attr.que.buf_num = 2;

  auto il_node = g.graph.FindNode("indirect_load");
  il_node->outputs[0].attr.dtype = input_dtype;
  il_node->outputs[0].attr.mem.tensor_id = 1;
  il_node->outputs[0].attr.mem.reuse_id = 1;
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  il_node->outputs[0].attr.que.id = 0;
  il_node->outputs[0].attr.que.depth = 2;
  il_node->outputs[0].attr.que.buf_num = 2;

  auto store_node = g.graph.FindNode("store");
  store_node->outputs[0].attr.mem.tensor_id = 2;
  store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
  store_node->outputs[0].attr.que.id = af::kIdNone;
}

void BuildSimdGraph(ILTestGraph &g, af::DataType input_dtype = ge::DT_FLOAT16, bool padded_views = false,
                    bool negative_index_support = false, int64_t axis = 1) {
  Load x_load("x_load");
  Load idx_load("idx_load");
  BuildSimdGraphInputs(g, input_dtype, x_load, idx_load);
  BuildSimdGraphOps(g, input_dtype, negative_index_support, axis, x_load, idx_load);
  BuildSimdGraphApiAttrs(g);
  BuildSimdGraphAxisSplit(g, padded_views);
  BuildSimdGraphMemAlloc(g, input_dtype);
}

// ======================== SIMT graph =================// Same output axes z2, z3 as SIMD but annotated as SIMT.
// IndirectLoad output chain ends at Store (for FindSimtOutputStore).

void BuildSimtGraphInputs(ILTestGraph &g, Load &x_load, Load &idx_load, af::DataType input_dtype) {
  const af::Expression One = af::sym::kSymbolOne;

  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = input_dtype;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, g.s3};
  *idx_data.y.strides = {g.s3, One};

  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = input_dtype;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, g.s3};
  *idx_load.y.strides = {g.s3, One};
}

void BuildSimtGraphMainChain(ILTestGraph &g, bool negative_index_support, const Load &x_load, const Load &idx_load,
                             IndirectLoad &il, af::DataType input_dtype) {
  const af::Expression One = af::sym::kSymbolOne;

  g.graph.AddNode(il);
  il.x1 = x_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(1);
  if (negative_index_support) {
    // [负索引支持] true 发射：facade 第 4 模板实参与 Context 回绕尺寸字段；false/缺省保持现状。
    il.ir_attr.SetNegative_index_support(true);
  }
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  Store store("store");
  g.graph.AddNode(store);
  store.x = il.y;
  store.y.dtype = input_dtype;
  store.attr.sched.axis = {g.z2.id, g.z3.id};
  *store.y.axis = {g.z2.id, g.z3.id};
  *store.y.repeats = {g.s2, g.s3};
  *store.y.strides = {g.s3, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  y_out.x = store.y;
  y_out.y.dtype = input_dtype;
}

void BuildSimtGraphOptionalOutputs(ILTestGraph &g, bool add_second_output, bool add_index_store, const IndirectLoad &il,
                                   const Load &idx_load, af::DataType input_dtype) {
  const af::Expression One = af::sym::kSymbolOne;

  Store second_store("second_store");
  Output second_y_out("second_y");
  if (add_second_output) {
    g.graph.AddNode(second_store);
    second_store.x = il.y;
    second_store.y.dtype = input_dtype;
    second_store.attr.sched.axis = {g.z2.id, g.z3.id};
    *second_store.y.axis = {g.z2.id, g.z3.id};
    *second_store.y.repeats = {g.s2, g.s3};
    *second_store.y.strides = {g.s3, One};

    g.graph.AddNode(second_y_out);
    second_y_out.ir_attr.SetIndex(1);
    second_y_out.x = second_store.y;
    second_y_out.y.dtype = input_dtype;
  }

  // [index 链外部 store] index 生产链尾部（idx_load 输出）除喂 IndirectLoad 外的
  // 区域外直连 store：调度侧守卫会将其纳入 SIMT 融合区域，lowering 收为空节点
  // 输出链，codegen 用 Index() 求值器结果注入链值。
  Store index_store("index_store");
  Output index_y_out("index_y");
  if (add_index_store) {
    g.graph.AddNode(index_store);
    index_store.x = idx_load.y;
    index_store.y.dtype = ge::DT_INT32;
    index_store.attr.sched.axis = {g.z2.id, g.z3.id};
    *index_store.y.axis = {g.z2.id, g.z3.id};
    *index_store.y.repeats = {g.s2, g.s3};
    *index_store.y.strides = {g.s3, One};

    g.graph.AddNode(index_y_out);
    index_y_out.ir_attr.SetIndex(2);
    index_y_out.x = index_store.y;
    index_y_out.y.dtype = ge::DT_INT32;
  }
}

void BuildSimtGraphApiAttrs(ILTestGraph &g, bool add_second_output, bool add_index_store) {
  // ----- API attrs -----
  for (const char *name : {"x", "idx"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load", "idx_load"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.api.compute_type = af::ComputeType::kComputeLoad;
  il_node->attr.api.type = af::ApiType::kAPITypeCompute;
  il_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;

  if (add_second_output) {
    auto second_store_node = g.graph.FindNode("second_store");
    second_store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
    second_store_node->attr.api.type = af::ApiType::kAPITypeCompute;
    second_store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }

  if (add_index_store) {
    auto index_store_node = g.graph.FindNode("index_store");
    index_store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
    index_store_node->attr.api.type = af::ApiType::kAPITypeCompute;
    index_store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }

  auto y_node = g.graph.FindNode("y");
  y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  y_node->attr.api.unit = af::ComputeUnit::kUnitNone;
}

void BuildSimtGraphAxisSplit(ILTestGraph &g, bool add_second_output, bool add_index_store) {
  const af::Expression One = af::sym::kSymbolOne;

  // ----- Axis splitting: merge output axes → z2z3 -----
  auto axes = g.graph.GetAllAxis();
  auto z2_id = axes[2]->id;
  auto z3_id = axes[3]->id;

  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);

  for (auto n : g.graph.GetAllNodes()) {
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load") continue;
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }

  auto il_node = g.graph.FindNode("indirect_load");
  auto store_node = g.graph.FindNode("store");
  il_node->attr.sched.loop_axis = z2z3Tb->id;
  il_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  il_node->outputs[0].attr.vectorized_strides = {One};

  store_node->attr.sched.loop_axis = z2z3Tb->id;
  store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  store_node->outputs[0].attr.vectorized_strides = {One};

  if (add_second_output) {
    auto second_store_node = g.graph.FindNode("second_store");
    second_store_node->attr.sched.loop_axis = z2z3Tb->id;
    second_store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
    second_store_node->outputs[0].attr.vectorized_strides = {One};
  }

  if (add_index_store) {
    auto index_store_node = g.graph.FindNode("index_store");
    index_store_node->attr.sched.loop_axis = z2z3Tb->id;
    index_store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
    index_store_node->outputs[0].attr.vectorized_strides = {One};
  }
}

void BuildSimtGraphMemAlloc(ILTestGraph &g, af::DataType input_dtype) {
  // ----- Memory allocation -----
  auto x = g.graph.FindNode("x");
  x->outputs[0].attr.mem.tensor_id = 0;
  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  x->outputs[0].attr.mem.position = af::Position::kPositionGM;
  x->outputs[0].attr.que.id = af::kIdNone;

  auto idx = g.graph.FindNode("idx");
  idx->outputs[0].attr.mem.tensor_id = 3;
  idx->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  idx->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  idx->outputs[0].attr.mem.position = af::Position::kPositionGM;
  idx->outputs[0].attr.que.id = af::kIdNone;

  auto x_load_node = g.graph.FindNode("x_load");
  x_load_node->outputs[0].attr.mem.tensor_id = 4;
  x_load_node->outputs[0].attr.mem.reuse_id = 4;
  x_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  x_load_node->outputs[0].attr.que.id = 1;
  x_load_node->outputs[0].attr.que.depth = 2;
  x_load_node->outputs[0].attr.que.buf_num = 2;

  auto idx_load_node = g.graph.FindNode("idx_load");
  idx_load_node->outputs[0].attr.mem.tensor_id = 5;
  idx_load_node->outputs[0].attr.mem.reuse_id = 5;
  idx_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  idx_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  idx_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  idx_load_node->outputs[0].attr.que.id = 2;
  idx_load_node->outputs[0].attr.que.depth = 2;
  idx_load_node->outputs[0].attr.que.buf_num = 2;

  auto il_node = g.graph.FindNode("indirect_load");
  il_node->outputs[0].attr.dtype = input_dtype;  // needed for SIMT dtype check vs Store
  il_node->outputs[0].attr.mem.tensor_id = 1;
  il_node->outputs[0].attr.mem.reuse_id = 1;
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  il_node->outputs[0].attr.que.id = 0;
  il_node->outputs[0].attr.que.depth = 2;
  il_node->outputs[0].attr.que.buf_num = 2;

  auto store_node = g.graph.FindNode("store");
  store_node->outputs[0].attr.mem.tensor_id = 2;
  store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
  store_node->outputs[0].attr.que.id = af::kIdNone;
}

void BuildSimtGraphMemAllocOptional(ILTestGraph &g, bool add_second_output, bool add_index_store) {
  if (add_second_output) {
    auto second_store_node = g.graph.FindNode("second_store");
    second_store_node->outputs[0].attr.mem.tensor_id = 10;
    second_store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    second_store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    second_store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    second_store_node->outputs[0].attr.que.id = af::kIdNone;
  }

  if (add_index_store) {
    auto index_store_node = g.graph.FindNode("index_store");
    index_store_node->outputs[0].attr.mem.tensor_id = 11;
    index_store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    index_store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    index_store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    index_store_node->outputs[0].attr.que.id = af::kIdNone;
  }
}

void BuildSimtGraph(ILTestGraph &g, bool add_second_output = false, bool add_index_store = false,
                    bool negative_index_support = false, af::DataType input_dtype = ge::DT_FLOAT16) {
  Load x_load("x_load");
  Load idx_load("idx_load");
  IndirectLoad il("indirect_load");
  BuildSimtGraphInputs(g, x_load, idx_load, input_dtype);
  BuildSimtGraphMainChain(g, negative_index_support, x_load, idx_load, il, input_dtype);
  BuildSimtGraphOptionalOutputs(g, add_second_output, add_index_store, il, idx_load, input_dtype);
  BuildSimtGraphApiAttrs(g, add_second_output, add_index_store);
  BuildSimtGraphAxisSplit(g, add_second_output, add_index_store);
  BuildSimtGraphMemAlloc(g, input_dtype);
  BuildSimtGraphMemAllocOptional(g, add_second_output, add_index_store);
}

// ======================== SIMT post-reduce graph =================// IndirectLoad + addend -> inline Add -> fake
// Reduce (compute_type=kComputeReduce) -> Store

void BuildSimtPostReduceGraph(ILTestGraph &g, bool add_parallel_output = false) {
  const af::Expression One = af::sym::kSymbolOne;

  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = ge::DT_FLOAT16;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, g.s3};
  *idx_data.y.strides = {g.s3, One};

  Data addend_data("addend", g.graph);
  addend_data.ir_attr.SetIndex(2);
  addend_data.y.dtype = ge::DT_FLOAT16;
  addend_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *addend_data.y.axis = {g.z2.id, g.z3.id};
  *addend_data.y.repeats = {g.s2, g.s3};
  *addend_data.y.strides = {g.s3, One};

  Load x_load("x_load");
  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = ge::DT_FLOAT16;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  Load idx_load("idx_load");
  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, g.s3};
  *idx_load.y.strides = {g.s3, One};

  Load addend_load("addend_load");
  g.graph.AddNode(addend_load);
  addend_load.x = addend_data.y;
  addend_load.y.dtype = ge::DT_FLOAT16;
  addend_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *addend_load.y.axis = {g.z2.id, g.z3.id};
  *addend_load.y.repeats = {g.s2, g.s3};
  *addend_load.y.strides = {g.s3, One};

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  il.x1 = x_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(1);
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  Add output_transform("output_transform");
  g.graph.AddNode(output_transform);
  output_transform.x1 = il.y;
  output_transform.x2 = addend_load.y;
  output_transform.attr.sched.axis = {g.z2.id, g.z3.id};
  *output_transform.y.axis = {g.z2.id, g.z3.id};
  *output_transform.y.repeats = {g.s2, g.s3};
  *output_transform.y.strides = {g.s3, One};

  // Fake Reduce: Abs with compute_type=kComputeReduce
  Abs reduce("reduce");
  g.graph.AddNode(reduce);
  reduce.x = output_transform.y;
  reduce.attr.sched.axis = {g.z2.id, g.z3.id};
  *reduce.y.axis = {g.z2.id, g.z3.id};
  *reduce.y.repeats = {g.s2, g.s3};
  *reduce.y.strides = {g.s3, One};

  Store store("store");
  g.graph.AddNode(store);
  store.x = reduce.y;
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.sched.axis = {g.z2.id, g.z3.id};
  *store.y.axis = {g.z2.id, g.z3.id};
  *store.y.repeats = {g.s2, g.s3};
  *store.y.strides = {g.s3, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  y_out.x = store.y;
  y_out.y.dtype = ge::DT_FLOAT16;

  Store direct_store("direct_store");
  Output direct_y("direct_y");
  if (add_parallel_output) {
    g.graph.AddNode(direct_store);
    direct_store.x = il.y;
    direct_store.y.dtype = ge::DT_FLOAT16;
    direct_store.attr.sched.axis = {g.z2.id, g.z3.id};
    *direct_store.y.axis = {g.z2.id, g.z3.id};
    *direct_store.y.repeats = {g.s2, g.s3};
    *direct_store.y.strides = {g.s3, One};

    g.graph.AddNode(direct_y);
    direct_y.ir_attr.SetIndex(1);
    direct_y.x = direct_store.y;
    direct_y.y.dtype = ge::DT_FLOAT16;
  }

  // ----- API attrs -----
  for (const char *name : {"x", "idx", "addend"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load", "idx_load", "addend_load"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.api.compute_type = af::ComputeType::kComputeLoad;
  il_node->attr.api.type = af::ApiType::kAPITypeCompute;
  il_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  auto output_transform_node = g.graph.FindNode("output_transform");
  output_transform_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
  output_transform_node->attr.api.type = af::ApiType::kAPITypeCompute;
  output_transform_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  auto reduce_node = g.graph.FindNode("reduce");
  reduce_node->attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce_node->attr.api.type = af::ApiType::kAPITypeCompute;
  reduce_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;

  auto y_node = g.graph.FindNode("y");
  y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  y_node->attr.api.unit = af::ComputeUnit::kUnitNone;

  if (add_parallel_output) {
    auto direct_store_node = g.graph.FindNode("direct_store");
    direct_store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
    direct_store_node->attr.api.type = af::ApiType::kAPITypeCompute;
    direct_store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
    auto direct_y_node = g.graph.FindNode("direct_y");
    direct_y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    direct_y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
    direct_y_node->attr.api.unit = af::ComputeUnit::kUnitNone;
  }

  // ----- Axis splitting -----
  auto axes = g.graph.GetAllAxis();
  auto z2_id = axes[2]->id;
  auto z3_id = axes[3]->id;

  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);

  for (auto n : g.graph.GetAllNodes()) {
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load") continue;
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }
  // Production captures the SIMT lowering metadata before the tiling axis transform, so the
  // GM side load keeps its logical (z2, z3) view there; restore that view after the transform
  // to keep the fixture rank-consistent with the logical view stamped by AnnotateSimtTemplate.
  auto addend_node = g.graph.FindNode("addend_load");
  addend_node->outputs[0].attr.axis = {z2_id, z3_id};
  addend_node->outputs[0].attr.repeats = {g.s2, g.s3};
  addend_node->outputs[0].attr.strides = {g.s3, One};

  il_node->attr.sched.loop_axis = z2z3Tb->id;
  il_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  il_node->outputs[0].attr.vectorized_strides = {One};

  output_transform_node->attr.sched.loop_axis = z2z3Tb->id;
  output_transform_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  output_transform_node->outputs[0].attr.vectorized_strides = {One};

  reduce_node->attr.sched.loop_axis = z2z3Tb->id;
  reduce_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  reduce_node->outputs[0].attr.vectorized_strides = {One};

  store_node->attr.sched.loop_axis = z2z3Tb->id;
  store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  store_node->outputs[0].attr.vectorized_strides = {One};

  if (add_parallel_output) {
    auto direct_store_node = g.graph.FindNode("direct_store");
    direct_store_node->attr.sched.loop_axis = z2z3Tb->id;
    direct_store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
    direct_store_node->outputs[0].attr.vectorized_strides = {One};
  }

  // ----- Memory allocation -----
  auto x = g.graph.FindNode("x");
  x->outputs[0].attr.mem.tensor_id = 0;
  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  x->outputs[0].attr.mem.position = af::Position::kPositionGM;
  x->outputs[0].attr.que.id = af::kIdNone;

  auto idx = g.graph.FindNode("idx");
  idx->outputs[0].attr.mem.tensor_id = 3;
  idx->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  idx->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  idx->outputs[0].attr.mem.position = af::Position::kPositionGM;
  idx->outputs[0].attr.que.id = af::kIdNone;

  auto addend = g.graph.FindNode("addend");
  addend->outputs[0].attr.mem.tensor_id = 6;
  addend->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  addend->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  addend->outputs[0].attr.mem.position = af::Position::kPositionGM;
  addend->outputs[0].attr.que.id = af::kIdNone;

  auto x_load_node = g.graph.FindNode("x_load");
  x_load_node->outputs[0].attr.mem.tensor_id = 7;
  x_load_node->outputs[0].attr.mem.reuse_id = 7;
  x_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  x_load_node->outputs[0].attr.que.id = 3;
  x_load_node->outputs[0].attr.que.depth = 2;
  x_load_node->outputs[0].attr.que.buf_num = 2;

  auto idx_load_node = g.graph.FindNode("idx_load");
  idx_load_node->outputs[0].attr.mem.tensor_id = 8;
  idx_load_node->outputs[0].attr.mem.reuse_id = 8;
  idx_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  idx_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  idx_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  idx_load_node->outputs[0].attr.que.id = 4;
  idx_load_node->outputs[0].attr.que.depth = 2;
  idx_load_node->outputs[0].attr.que.buf_num = 2;

  auto addend_load_node = g.graph.FindNode("addend_load");
  addend_load_node->outputs[0].attr.mem.tensor_id = 9;
  addend_load_node->outputs[0].attr.mem.reuse_id = 9;
  addend_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  addend_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  addend_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  addend_load_node->outputs[0].attr.que.id = 5;
  addend_load_node->outputs[0].attr.que.depth = 2;
  addend_load_node->outputs[0].attr.que.buf_num = 2;

  il_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  il_node->outputs[0].attr.mem.tensor_id = 1;
  il_node->outputs[0].attr.mem.reuse_id = 1;
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  il_node->outputs[0].attr.que.id = 0;
  il_node->outputs[0].attr.que.depth = 2;
  il_node->outputs[0].attr.que.buf_num = 2;

  output_transform_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  output_transform_node->outputs[0].attr.mem.tensor_id = 5;
  output_transform_node->outputs[0].attr.mem.reuse_id = 5;
  output_transform_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  output_transform_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  output_transform_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  output_transform_node->outputs[0].attr.que.id = 2;
  output_transform_node->outputs[0].attr.que.depth = 2;
  output_transform_node->outputs[0].attr.que.buf_num = 2;

  reduce_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  reduce_node->outputs[0].attr.mem.tensor_id = 4;
  reduce_node->outputs[0].attr.mem.reuse_id = 4;
  reduce_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  reduce_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  reduce_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  reduce_node->outputs[0].attr.que.id = 1;
  reduce_node->outputs[0].attr.que.depth = 2;
  reduce_node->outputs[0].attr.que.buf_num = 2;

  store_node->outputs[0].attr.mem.tensor_id = 2;
  store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
  store_node->outputs[0].attr.que.id = af::kIdNone;

  if (add_parallel_output) {
    auto direct_store_node = g.graph.FindNode("direct_store");
    direct_store_node->outputs[0].attr.mem.tensor_id = 10;
    direct_store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    direct_store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    direct_store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    direct_store_node->outputs[0].attr.que.id = af::kIdNone;
  }
}

// ======================== Template annotation =================
void SetRankTwoTemplateLogicalView(af::AscGraph &graph, const af::AscNodePtr &il,
                                   const std::vector<af::AxisPtr> &axes) {
  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {graph.FindAxis(axes[0]->id)->size, graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {graph.FindAxis(axes[2]->id)->size, graph.FindAxis(axes[3]->id)->size};
  view.index.strides = {graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {graph.FindAxis(axes[2]->id)->size, graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {graph.FindAxis(axes[3]->id)->size, One};
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
}

void AnnotateSimdTemplate(af::AscGraph &graph, Implementation implementation = Implementation::kDefault) {
  auto il = graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimd), af::SUCCESS);
  ASSERT_EQ(SetImplementation(il, implementation), af::SUCCESS);

  auto axes = graph.GetAllAxis();
  af::AxisId outer_id = af::kIdNone, inner_id = af::kIdNone, input_inner_id = af::kIdNone;
  for (const auto &axis : axes) {
    if (axis == nullptr) continue;
    if (axis->name == "z2z3TB") outer_id = axis->id;
    if (axis->name == "z2z3t") inner_id = axis->id;
    if (axis->name == "z2z3t") input_inner_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  ASSERT_NE(inner_id, af::kIdNone);

  TemplateAxes t{outer_id, inner_id, input_inner_id};
  ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);

  SetRankTwoTemplateLogicalView(graph, il, axes);
}

void AnnotateSimtTemplate(af::AscGraph &graph, af::DataType input_dtype = ge::DT_FLOAT16) {
  auto il = graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
  ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
  const auto input_load = graph.FindNode("x_load");
  const auto index_load = graph.FindNode("idx_load");
  const auto store = graph.FindNode("store");
  ASSERT_NE(input_load, nullptr);
  ASSERT_NE(index_load, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_EQ(SetTemplateRole(input_load, TemplateRole::kSimtInputBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(index_load, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(store, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  const auto second_store = graph.FindNode("second_store");
  if (second_store != nullptr) {
    ASSERT_EQ(SetTemplateRole(second_store, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }
  const auto index_store = graph.FindNode("index_store");
  if (index_store != nullptr) {
    // 与调度侧 FoldSimtIndexChainExternalStores 的区域标注保持一致。
    ASSERT_EQ(SetTemplateRole(index_store, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }
  const auto direct_store = graph.FindNode("direct_store");
  if (direct_store != nullptr) {
    ASSERT_EQ(SetTemplateRole(direct_store, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }
  const auto addend_load = graph.FindNode("addend_load");
  if (addend_load != nullptr) {
    ASSERT_EQ(SetTemplateRole(addend_load, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }

  // SIMT outer_axis derives from all output axes (z2, z3).
  // Use the merged axis z2z3 which derives from both.
  auto axes = graph.GetAllAxis();
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : axes) {
    if (axis == nullptr) continue;
    if (axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);

  TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
  ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);

  SetRankTwoTemplateLogicalView(graph, il, axes);
}

ApiCall *FindCallByNodeName(const Loop &loop, const std::string &name) {
  for (const auto &body : loop.bodys) {
    if (body.type == LoopType::CALL && body.call != nullptr && body.call->node->GetName() == name) {
      return body.call;
    }
    if (body.type == LoopType::LOOP && body.loop != nullptr) {
      ApiCall *call = FindCallByNodeName(*body.loop, name);
      if (call != nullptr) {
        return call;
      }
    }
  }
  return nullptr;
}

class SimtCodegenContext {
 public:
  SimtCodegenContext() {
    ge::PlatformContext::GetInstance().Reset();
    ge::PlatformContext::GetInstance().SetPlatform("3510");
    ge::RuntimeStub::SetInstance(std::make_shared<ge::RuntimeStubV2Common>());
  }

  ~SimtCodegenContext() {
    ge::RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }
};

class IndirectLoadConstructFromNodesTest : public testing::Test {
 protected:
  SimtCodegenContext context;
};

void SetupTiler(const af::AscGraph &graph, Tiler &tiler) {
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis != nullptr) {
      tiler.AddAxis(*axis);
      tiler.AddSizeVar(af::SizeVar(axis->size));
    }
  }
}

Status ParseGraphAndGenerateLoop(ILTestGraph &g, const std::vector<const char *> &input_names, Kernel &kernel,
                                 std::string &generated, const std::vector<const char *> &output_names = {"y"}) {
  ascir::FusedScheduledResult result;
  for (const char *name : input_names) {
    const auto input = g.graph.FindNode(name);
    GE_ASSERT_NOTNULL(input, "Input node[%s] is missing.", name);
    result.input_nodes.emplace_back(input);
  }
  for (const char *name : output_names) {
    const auto output = g.graph.FindNode(name);
    GE_ASSERT_NOTNULL(output, "Output node[%s] is missing.", name);
    result.output_nodes.emplace_back(output);
  }
  GE_ASSERT_SUCCESS(Kernel::ParseGraph(g.graph, result, kernel));
  return kernel.root_loop.Generate(kernel.tiler, kernel.tpipe, generated);
}

void CheckSimdGenerationResult(af::Status status, const af::AscNodePtr &il_node, af::DataType input_dtype,
                               const std::string &result, bool expect_success) {
  const auto params = ascir_param::GetIndirectLoadNodeParams(il_node);
  ASSERT_NE(params, nullptr);
  if (expect_success) {
    ASSERT_EQ(status, af::SUCCESS);
    ASSERT_EQ(params->calls.size(), 1U);
    const auto &emitted = params->calls.front();
    EXPECT_EQ(emitted.template_id, ascir::TemplateId::kIndirectLoadSimd);
    EXPECT_EQ(emitted.input_dtype, input_dtype);
    EXPECT_TRUE(emitted.writes_ub);
    EXPECT_EQ(emitted.simd.fallback == SimdFallback::kGatherApi,
              result.find("AscendC::IndirectLoadSimdGatherApi<") != std::string::npos);
    ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il_node), af::SUCCESS);
    EXPECT_TRUE(ascir_param::GetIndirectLoadNodeParams(il_node)->calls.empty());
  } else {
    EXPECT_NE(status, af::SUCCESS);
    EXPECT_TRUE(params->calls.empty());
  }
}

}  // namespace

// ==================== Factory =============
TEST(IndirectLoadApiCallTest, FactoryCreatesIndirectLoadRegApiCall) {
  auto *handler = ApiCallFactory::Instance().Create("IndirectLoadRegApiCall", "IndirectLoadRegApiCall");
  ASSERT_NE(handler, nullptr);
  auto *il_handler = dynamic_cast<IndirectLoadRegApiCall *>(handler);
  ASSERT_NE(il_handler, nullptr);
  EXPECT_EQ(il_handler->api_name_, "IndirectLoadRegApiCall");
  delete handler;
}

void EnableBoundsCheck(ILTestGraph &g) {
  const auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  auto *attr = il->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
  ASSERT_NE(attr, nullptr);
  attr->SetNeed_check_bound(true);
}

// ==================== SIMD Init + Generate =============
void GenerateSimdCallFromGraph(ILTestGraph &g, af::DataType input_dtype, Implementation implementation,
                               std::string &result, ge::DataType output_dtype = ge::DT_UNDEFINED,
                               bool expect_success = true, bool padded_views = false, bool delayed_padding = false,
                               bool negative_index_support = false, int64_t axis = 1, bool check_bound = false) {
  BuildSimdGraph(g, input_dtype, padded_views, negative_index_support, axis);
  if (check_bound) {
    ASSERT_NO_FATAL_FAILURE(EnableBoundsCheck(g));
  }
  AnnotateSimdTemplate(g.graph, implementation);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il_node), af::SUCCESS);
  if (output_dtype != ge::DT_UNDEFINED) {
    // Must be set before the output tensor is registered in the TPipe.
    il_node->outputs[0].attr.dtype = output_dtype;
  }
  if (delayed_padding) {
    // 模拟通用对齐发生在 lowering metadata 序列化之后：先用紧凑视图定格 dense
    // fallback，再改写向量化视图引入行间 padding，覆盖 codegen 期兜底降级分支。
    bool metadata_supported = false;
    ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
    ASSERT_TRUE(metadata_supported);
    SetPaddedVectorizedViews(g);
  }
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);
  tpipe.AddTensor(*il_node->outputs()[0]);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);

  // Set up ApiTensors for inputs (outputs already populated by Init)
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::vector<std::reference_wrapper<const Tensor>> input_refs, output_refs;
  for (auto *in : call.inputs) {
    auto *t = tpipe.GetTensor(in->id);
    ASSERT_NE(t, nullptr);
    input_refs.emplace_back(*t);
  }
  for (auto &out : call.outputs) {
    auto *t = tpipe.GetTensor(out.id);
    ASSERT_NE(t, nullptr);
    output_refs.emplace_back(*t);
  }

  std::vector<af::AxisId> current_axis;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr) current_axis.emplace_back(axis->id);
  }

  const auto status = call.Generate(tpipe, current_axis, input_refs, output_refs, result);
  CheckSimdGenerationResult(status, il_node, input_dtype, result, expect_success);
}

void GenerateSimdCall(af::DataType input_dtype, std::string &result) {
  ILTestGraph g("simd_gen");
  GenerateSimdCallFromGraph(g, input_dtype, Implementation::kDefault, result);
}

TEST(IndirectLoadApiCallTest, GenerateSimdProducesIndirectLoadSimdCall) {
  std::string result;
  GenerateSimdCall(ge::DT_FLOAT16, result);
  EXPECT_NE(result.find("// IndirectLoad SIMD"), std::string::npos);
  // 符号 strides 可证连续的动态 shape 视图判 dense，走向量化 RegisterGather
  // facade（此前动态 shape 一律保守判 strided，需要临时 UB 缓冲逐元素组装）。
  EXPECT_NE(result.find("IndirectLoadSimd<half, int32_t, 2, 1>"), std::string::npos);
  EXPECT_EQ(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
  EXPECT_NE(result.find("indirect_load_simd_params{static_cast<uint32_t>("), std::string::npos);
  EXPECT_NE(result.find("), static_cast<uint32_t>("), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimdUint32InputProducesTypedCall) {
  std::string result;
  GenerateSimdCall(ge::DT_UINT32, result);
  EXPECT_NE(result.find("IndirectLoadSimd<uint32_t, int32_t, 2, 1>"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimdDenseSelectsDenseApi) {
  ILTestGraph g("simd_dense", 2, 8, 2, 8);
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result);

  EXPECT_NE(result.find("IndirectLoadSimd<half, int32_t, 2, 1>"), std::string::npos);
  EXPECT_EQ(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_NE(result.find("IndirectLoadSimdFallback>(0), false>"), std::string::npos);
  EXPECT_NE(result.find("IndirectLoadSimdParams<IndirectLoadSimdCase, 2> indirect_load_simd_params"),
            std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimdCheckedCaseRequiresActiveAssertion) {
  for (const bool padded : {false, true}) {
    ILTestGraph g("simd_checked", 2, 8, 2, 8);
    std::string result;
    GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, padded,
                              false, true, 1, true);
    EXPECT_NE(result.find(", true, true>;"), std::string::npos) << result;
    EXPECT_NE(result.find("!defined(ascendc_assert)"), std::string::npos);
  }
}

// [负索引支持] dense 路径开关：NegativeSupport 经 CaseTag 第三模板实参传递，调用形态不变
// （IndirectLoadSimd<half, int32_t, 2, 1> 保持四实参，与 false 共用同一调用点文本）。
TEST(IndirectLoadApiCallTest, GenerateSimdNegativeIndexSupportDenseAppendsCaseTagFlag) {
  ILTestGraph g("simd_negative_dense", 2, 8, 2, 8);
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, false, false,
                            true);

  EXPECT_NE(result.find("IndirectLoadSimdCaseTag<static_cast<AscendC::IndirectLoadSimdFallback>(0), false, true>"),
            std::string::npos);
  EXPECT_NE(result.find("IndirectLoadSimd<half, int32_t, 2, 1>"), std::string::npos);
}

// [负索引支持] strided 回退路径开关：params 聚合尾部追加 gather 轴逻辑 size（回绕尺寸），
// 仅开关开启时发射；关闭时聚合尾部保持 `}`（既有文本不变）。
TEST(IndirectLoadApiCallTest, GenerateSimdNegativeIndexSupportStridedEmitsAxisSize) {
  ILTestGraph g("simd_negative_strided");
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, true, false,
                            true);

  EXPECT_NE(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_NE(result.find("IndirectLoadSimdCaseTag<static_cast<AscendC::IndirectLoadSimdFallback>(2), false, true>"),
            std::string::npos);
  // 尾部回绕尺寸 = 输入张量 gather 轴逻辑 size（本图 axis=1，经 tiling 表成员发射 → t->s1）。
  EXPECT_NE(result.find(", t->s1};"), std::string::npos) << result;
}

// [负索引支持] 显式 false 与属性缺失（建图不设置属性）同路径：GetNegativeIndexSupport
// 兜底 false，CaseTag 不带第三实参、params 聚合不带尾元素，生成文本与基线一致。
TEST(IndirectLoadApiCallTest, GenerateSimdNegativeIndexSupportDisabledKeepsLegacyText) {
  ILTestGraph g("simd_negative_off", 2, 8, 2, 8);
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, false, false,
                            false);

  EXPECT_NE(result.find("IndirectLoadSimdFallback>(0), false>"), std::string::npos);
  EXPECT_EQ(result.find("false, true>"), std::string::npos);
  EXPECT_EQ(result.find(", true>("), std::string::npos);
}

// [负索引支持] axis=-1 归一化沿用现状（Init 侧 axis_ = axis<0 ? axis+rank : axis）：
// 归一化后回绕尺寸取同一 gather 轴（本图 rank=2，-1 → 1 → t->s1），axis=-1 与
// axis=1 的发射文本完全一致。
TEST(IndirectLoadApiCallTest, GenerateSimdNegativeIndexSupportNormalizesNegativeAxis) {
  std::string positive_axis;
  {
    ILTestGraph g("simd_negaxis", 2, 8, 2, 8);
    GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, positive_axis, ge::DT_UNDEFINED, true, false,
                              false, true, 1);
  }
  std::string negative_axis;
  {
    ILTestGraph g("simd_negaxis", 2, 8, 2, 8);
    GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, negative_axis, ge::DT_UNDEFINED, true, false,
                              false, true, -1);
  }

  EXPECT_NE(positive_axis.find("IndirectLoadSimdCaseTag<static_cast<AscendC::IndirectLoadSimdFallback>(0), false, "
                               "true>"),
            std::string::npos);
  EXPECT_EQ(positive_axis, negative_axis) << "axis=-1 must normalize to the same gather axis as axis=1.";
}

TEST(IndirectLoadApiCallTest, GenerateSimdDenseGatherSelectsGatherApi) {
  ILTestGraph g("simd_gather", 2, 8, 2, 8);
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kGatherApi, result);

  EXPECT_NE(result.find("IndirectLoadSimdGatherApi<half, int32_t, 2, 1>"), std::string::npos);
  EXPECT_EQ(result.find("IndirectLoadSimdStrided"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimdPaddedVectorizedViewsDowngradeToStrided) {
  // 变位宽生产者（cast）的通用对齐会在行间引入物理 padding：行轴与尾轴两维向量化视图
  // 的行步长无法静态证明等于逻辑紧凑步长时，dense facade（RegGather）按紧凑布局读索引
  // 会越过真实数据（越界读 UB），必须降级 strided facade，并按物理步长传索引布局。
  ILTestGraph g("simd_padded_views");
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, true);
  EXPECT_NE(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_EQ(result.find("IndirectLoadSimdFallback>(0)"), std::string::npos);
  // 索引窗口步长必须替换为张量物理视图步长（此处逻辑紧凑为 {1, 1}，物理视图后代轴
  // 步长为 3）：strided facade 按真实布局读索引，否则行漂移读进 padding 区。
  EXPECT_NE(result.find("{3, 3}"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimdDelayedPaddingDowngradesAtCodegen) {
  // lowering metadata 序列化时视图仍紧凑（定格 dense fallback），通用对齐在其后改写
  // 向量化视图引入 padding：codegen 期兜底必须降级 strided 并按物理步长寻址。
  ILTestGraph g("simd_delayed_padding");
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, false, true);

  EXPECT_NE(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_EQ(result.find("IndirectLoadSimdFallback>(0)"), std::string::npos);
  EXPECT_NE(result.find("{3, 3}"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, FinalizeSimdMetadataPaddedViewsForcesStrided) {
  // lowering 期判定与 codegen 期兜底同向：输出或索引视图可能带行间 padding 时，
  // fallback 必须在元数据序列化阶段就定格为 strided。
  ILTestGraph g("simd_padded_metadata");
  BuildSimdGraph(g, ge::DT_FLOAT16, true);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_EQ(metadata.simd.fallback, SimdFallback::kStrided);
}

TEST(IndirectLoadApiCallTest, GenerateSimdRejectsInputOutputDtypeMismatch) {
  ILTestGraph g("simd_dtype_mismatch");
  std::string result;
  GenerateSimdCallFromGraph(g, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_FLOAT, false);
}

// ==================== SIMD offsets tmp allocation (CalcTmpBufSize) ====================
// 免分配与 codegen 非 strided 发射配对断言，双向锁定。

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeDenseSimdSkipsOffsetsTmpAndCodegenConsumesNone) {
  // 静态 dense（register-gather facade）：最终形态可证明非 strided，免分配 offsets tmp。
  ILTestGraph g("simd_gate_dense", 2, 8, 2, 8);
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_NE(metadata.simd.fallback, SimdFallback::kStrided);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  EXPECT_TRUE(impl.CalcTmpBufSize(*il_node).empty());
  // 配对一致性：同形态 codegen 发射 dense facade，不引用 API 级 tmp。
  ILTestGraph gen("simd_gate_dense_gen", 2, 8, 2, 8);
  std::string result;
  GenerateSimdCallFromGraph(gen, ge::DT_FLOAT16, Implementation::kDefault, result);
  EXPECT_NE(result.find("IndirectLoadSimd<half, int32_t, 2, 1>"), std::string::npos);
  EXPECT_EQ(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeDenseGatherApiSkipsOffsetsTmp) {
  // gather-api 实现的 dense 形态同样不消费 offsets tmp，门禁口径与 facade 选择解耦。
  ILTestGraph g("simd_gate_gather_api", 2, 8, 2, 8);
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph, Implementation::kGatherApi);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_EQ(metadata.simd.fallback, SimdFallback::kGatherApi);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  EXPECT_TRUE(impl.CalcTmpBufSize(*il_node).empty());
  ILTestGraph gen("simd_gate_gather_api_gen", 2, 8, 2, 8);
  std::string result;
  GenerateSimdCallFromGraph(gen, ge::DT_FLOAT16, Implementation::kGatherApi, result);
  EXPECT_NE(result.find("IndirectLoadSimdGatherApi<half, int32_t, 2, 1>"), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeDynamicDenseSimdSkipsOffsetsTmp) {
  // 动态 shape 符号 strides 可证连续：dense facade 免分配。
  ILTestGraph g("simd_gate_dynamic_dense");
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  EXPECT_TRUE(impl.CalcTmpBufSize(*il_node).empty());
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeStridedFallbackKeepsOffsetsTmp) {
  // metadata fallback=strided：保留 tmp，codegen 发射 strided 并消费。
  ILTestGraph g("simd_gate_strided_meta");
  BuildSimdGraph(g, ge::DT_FLOAT16, true);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_EQ(metadata.simd.fallback, SimdFallback::kStrided);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  const auto bufs = impl.CalcTmpBufSize(*il_node);
  EXPECT_FALSE(bufs.empty());
  ILTestGraph gen("simd_gate_strided_gen");
  std::string result;
  GenerateSimdCallFromGraph(gen, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, true);
  EXPECT_NE(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeDelayedPaddingKeepsOffsetsTmp) {
  // metadata 定格 dense 后对齐才引入 padding：必须按最终视图保留 tmp（盲删回归锚点）。
  ILTestGraph g("simd_gate_delayed_padding");
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_NE(metadata.simd.fallback, SimdFallback::kStrided);
  SetPaddedVectorizedViews(g);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  const auto bufs = impl.CalcTmpBufSize(*il_node);
  EXPECT_FALSE(bufs.empty());
  // 配对一致性：同形态 codegen 兜底降级 strided，消费 tmp_buf。
  ILTestGraph gen("simd_gate_delayed_padding_gen");
  std::string result;
  GenerateSimdCallFromGraph(gen, ge::DT_FLOAT16, Implementation::kDefault, result, ge::DT_UNDEFINED, true, false, true);
  EXPECT_NE(result.find("IndirectLoadSimdStrided"), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeIndexOnlyPaddingKeepsOffsetsTmp) {
  // 索引视图单独被 pad：与输出的判定对称，同样保留 tmp。
  ILTestGraph g("simd_gate_index_padding");
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  const auto idx_node = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_node, nullptr);
  idx_node->outputs[0].attr.vectorized_axis = {g.padded_row_axis, g.padded_tail_axis};
  idx_node->outputs[0].attr.vectorized_strides = {g.s3 * af::Symbol(2), af::Symbol(3)};
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  const auto bufs = impl.CalcTmpBufSize(*il_node);
  EXPECT_FALSE(bufs.empty());
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeMissingMetadataKeepsOffsetsTmp) {
  // lowering metadata 缺失（codegen 期会刷新重算，两期结论可能漂移）：保守保留。
  ILTestGraph g("simd_gate_no_metadata", 2, 8, 2, 8);
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  EXPECT_FALSE(HasLoweringMetadata(il_node));
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  const auto bufs = impl.CalcTmpBufSize(*il_node);
  EXPECT_FALSE(bufs.empty());
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeStaleNonDenseViewKeepsOffsetsTmp) {
  // metadata 过期（view attr 已非 dense）：按当前视图保留。
  ILTestGraph g("simd_gate_stale_view", 2, 8, 2, 8);
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  TemplateLogicalView view;
  ASSERT_EQ(GetTemplateLogicalView(il_node, view), af::SUCCESS);
  view.index.strides = {g.s3 * af::Symbol(2), af::sym::kSymbolOne};
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il_node, view), af::SUCCESS);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  const auto bufs = impl.CalcTmpBufSize(*il_node);
  EXPECT_FALSE(bufs.empty());
}

TEST(IndirectLoadApiCallTest, CalcTmpBufSizeSkTemplateKeepsTmpBeyondGate) {
  // SK 的 tmp 含输入缓存与 offsets，不受本门禁影响。
  ILTestGraph g("sk_gate_keep", 2, 8, 2, 8);
  BuildSimdGraph(g, ge::DT_FLOAT16);
  AnnotateSimdTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il_node, ::ascir::TemplateId::kIndirectLoadSK), af::SUCCESS);
  af::ascir::IndirectLoadAscIrCodegenImplV2 impl;
  const auto bufs = impl.CalcTmpBufSize(*il_node);
  EXPECT_FALSE(bufs.empty());
}

// ==================== SIMT Init + GenerateFuncDefinition ====================

void GenerateSimtFuncDefinitionFromGraph(ILTestGraph &g, std::string &definition) {
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);

  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);

  std::stringstream ss;
  ASSERT_EQ(call.GenerateFuncDefinition(tpipe, tiler, ss), af::SUCCESS);
  definition = ss.str();
}

void GenerateSimtFuncDefinition(ILTestGraph &g, std::string &definition, bool add_second_output = false,
                                bool add_index_store = false, bool negative_index_support = false) {
  SimtCodegenContext context;
  BuildSimtGraph(g, add_second_output, add_index_store, negative_index_support);
  AnnotateSimtTemplate(g.graph);
  GenerateSimtFuncDefinitionFromGraph(g, definition);
}

void GenerateSimtPostReduceFuncDefinitionFromGraph(ILTestGraph &g, std::string &definition) {
  SimtCodegenContext context;
  AnnotateSimtTemplate(g.graph);
  auto output_transform = g.graph.FindNode("output_transform");
  ASSERT_NE(output_transform, nullptr);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);
  GenerateSimtFuncDefinitionFromGraph(g, definition);
}

// ==================== SIMT embedding（rank2/axis0，动态符号步长） =============// 复刻 inductor 动态前端产出的
// embedding 视图：表 [s0, s1] 行主序稠密（步长全符号）， index 沿 lookup 维每行一个值（尾轴零步长保 payload
// 不变性），IL gather 轴 = 0。 FinalizeLoweringMetadata 链判 kEmbedding + 动态 spans 不可证 → kUint64，供双发门控测试。

void BuildSimtEmbeddingGraph(ILTestGraph &g, bool add_second_output = false) {
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::ops::Zero;

  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = ge::DT_FLOAT16;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, One};
  *idx_data.y.strides = {One, Zero};

  Load x_load("x_load");
  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = ge::DT_FLOAT16;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  Load idx_load("idx_load");
  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, One};
  *idx_load.y.strides = {One, Zero};

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  il.x1 = x_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(0);
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  Store store("store");
  g.graph.AddNode(store);
  store.x = il.y;
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.sched.axis = {g.z2.id, g.z3.id};
  *store.y.axis = {g.z2.id, g.z3.id};
  *store.y.repeats = {g.s2, g.s3};
  *store.y.strides = {g.s3, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  y_out.x = store.y;
  y_out.y.dtype = ge::DT_FLOAT16;

  // [双输出链形态] IL 输出扇出到第二条 GM Store 链（对应实跑 dy1_0150 的
  // EMB→matmul + EMB→abs 双链拓扑）。
  Store second_store("second_store");
  Output second_y_out("second_y");
  if (add_second_output) {
    g.graph.AddNode(second_store);
    second_store.x = il.y;
    second_store.y.dtype = ge::DT_FLOAT16;
    second_store.attr.sched.axis = {g.z2.id, g.z3.id};
    *second_store.y.axis = {g.z2.id, g.z3.id};
    *second_store.y.repeats = {g.s2, g.s3};
    *second_store.y.strides = {g.s3, One};

    g.graph.AddNode(second_y_out);
    second_y_out.ir_attr.SetIndex(1);
    second_y_out.x = second_store.y;
    second_y_out.y.dtype = ge::DT_FLOAT16;
  }

  for (const char *name : {"x", "idx"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load", "idx_load"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.api.compute_type = af::ComputeType::kComputeLoad;
  il_node->attr.api.type = af::ApiType::kAPITypeCompute;
  il_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  auto second_store_node = g.graph.FindNode("second_store");
  if (second_store_node != nullptr) {
    second_store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
    second_store_node->attr.api.type = af::ApiType::kAPITypeCompute;
    second_store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto y_node = g.graph.FindNode("y");
  y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  y_node->attr.api.unit = af::ComputeUnit::kUnitNone;

  // 输出轴 merge/split：与 BuildSimtGraph 相同的组织（z2z3 命名被 AnnotateSimtTemplate 依赖）。
  auto z2_id = g.z2.id;
  auto z3_id = g.z3.id;
  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);

  for (auto n : g.graph.GetAllNodes()) {
    // idx_load 与 x_load 同样豁免轴 merge/split：IsIndexPayloadInvariantFromSources 按
    // 源视图轴号（z2/z3）与逻辑 index 视图对轴证明 payload 不变性，轴改写会把视图折叠
    // 为合并轴（z2z3）导致 find 失败 → embedding 分类坍塌为 kGeneric（实跑图的判定
    // 时机在调度期原图上，不受此改写影响）。
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load" || n->GetName() == "idx_load") continue;
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }

  il_node->attr.sched.loop_axis = z2z3Tb->id;
  il_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  il_node->outputs[0].attr.vectorized_strides = {One};
  store_node->attr.sched.loop_axis = z2z3Tb->id;
  store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
  store_node->outputs[0].attr.vectorized_strides = {One};
  if (second_store_node != nullptr) {
    second_store_node->attr.sched.loop_axis = z2z3Tb->id;
    second_store_node->outputs[0].attr.vectorized_axis = {z2z3t->id};
    second_store_node->outputs[0].attr.vectorized_strides = {One};
  }

  auto x = g.graph.FindNode("x");
  x->outputs[0].attr.mem.tensor_id = 0;
  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  x->outputs[0].attr.mem.position = af::Position::kPositionGM;
  x->outputs[0].attr.que.id = af::kIdNone;

  auto idx = g.graph.FindNode("idx");
  idx->outputs[0].attr.mem.tensor_id = 3;
  idx->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  idx->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  idx->outputs[0].attr.mem.position = af::Position::kPositionGM;
  idx->outputs[0].attr.que.id = af::kIdNone;

  auto x_load_node = g.graph.FindNode("x_load");
  x_load_node->outputs[0].attr.mem.tensor_id = 4;
  x_load_node->outputs[0].attr.mem.reuse_id = 4;
  x_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  x_load_node->outputs[0].attr.que.id = 1;
  x_load_node->outputs[0].attr.que.depth = 2;
  x_load_node->outputs[0].attr.que.buf_num = 2;

  auto idx_load_node = g.graph.FindNode("idx_load");
  idx_load_node->outputs[0].attr.mem.tensor_id = 5;
  idx_load_node->outputs[0].attr.mem.reuse_id = 5;
  idx_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  idx_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  idx_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  idx_load_node->outputs[0].attr.que.id = 2;
  idx_load_node->outputs[0].attr.que.depth = 2;
  idx_load_node->outputs[0].attr.que.buf_num = 2;

  il_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  il_node->outputs[0].attr.mem.tensor_id = 1;
  il_node->outputs[0].attr.mem.reuse_id = 1;
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  il_node->outputs[0].attr.que.id = 0;
  il_node->outputs[0].attr.que.depth = 2;
  il_node->outputs[0].attr.que.buf_num = 2;

  store_node->outputs[0].attr.mem.tensor_id = 2;
  store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
  store_node->outputs[0].attr.que.id = af::kIdNone;
  if (second_store_node != nullptr) {
    second_store_node->outputs[0].attr.mem.tensor_id = 12;
    second_store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    second_store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    second_store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    second_store_node->outputs[0].attr.que.id = af::kIdNone;
  }
}

// 与 AnnotateSimtTemplate 同构，但按 embedding 形态（axis=0）stamp 逻辑视图：
// index 视图尾轴零步长（payload 不变性），input 表视图 strides=[s1, 1] 全符号。
void AnnotateSimtEmbeddingTemplate(af::AscGraph &graph) {
  auto il = graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
  ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
  const auto input_load = graph.FindNode("x_load");
  const auto index_load = graph.FindNode("idx_load");
  const auto store = graph.FindNode("store");
  ASSERT_NE(input_load, nullptr);
  ASSERT_NE(index_load, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_EQ(SetTemplateRole(input_load, TemplateRole::kSimtInputBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(index_load, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(store, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  const auto second_store = graph.FindNode("second_store");
  if (second_store != nullptr) {
    ASSERT_EQ(SetTemplateRole(second_store, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }

  auto axes = graph.GetAllAxis();
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : axes) {
    if (axis == nullptr) continue;
    if (axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
  ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);

  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {graph.FindAxis(axes[0]->id)->size, graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {graph.FindAxis(axes[2]->id)->size, graph.FindAxis(axes[3]->id)->size};
  // index 逻辑视图取 dense 全步长形态（{s3, 1}，与 SetTemplateLogicalView 的布局校验
  // 兼容）；payload 不变性（每行一个 index）由 IL 输入边的 idx_load 源视图（尾轴零
  // 步长）经 IsIndexPayloadInvariantFromSources 证明——与动态前端视图的广播链同构。
  view.index.strides = {graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {graph.FindAxis(axes[2]->id)->size, graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {graph.FindAxis(axes[3]->id)->size, One};
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
}

void GenerateSimtEmbeddingFuncDefinition(ILTestGraph &g, std::string &definition) {
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g);
  AnnotateSimtEmbeddingTemplate(g.graph);
  GenerateSimtFuncDefinitionFromGraph(g, definition);
}
void GenerateSimtPostReduceFuncDefinition(ILTestGraph &g, std::string &definition, bool add_parallel_output = false) {
  BuildSimtPostReduceGraph(g, add_parallel_output);
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
}

// [post-Reduce embedding 图] IL(axis=0, embedding) → Add(标量广播 side) → Sum(沿
// gather 轴归约) → store：value tile 形态（has_post_reduce），index 链含 GM Load
// （prepass 天然不 eligible）——覆盖 post-Reduce 放开双发的路径。
af::AscGraph BuildSimtEmbeddingPostReduceGraph(ILTestGraph &g) {
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::ops::Zero;

  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = ge::DT_FLOAT16;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, One};
  *idx_data.y.strides = {One, Zero};

  Load x_load("x_load");
  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = ge::DT_FLOAT16;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  Load idx_load("idx_load");
  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, One};
  *idx_load.y.strides = {One, Zero};

  Data addend_data("addend", g.graph);
  addend_data.ir_attr.SetIndex(2);
  addend_data.y.dtype = ge::DT_FLOAT16;
  addend_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *addend_data.y.axis = {g.z2.id, g.z3.id};
  *addend_data.y.repeats = {g.s2, g.s3};
  *addend_data.y.strides = {g.s3, One};

  Load addend_load("addend_load");
  g.graph.AddNode(addend_load);
  addend_load.x = addend_data.y;
  addend_load.y.dtype = ge::DT_FLOAT16;
  addend_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *addend_load.y.axis = {g.z2.id, g.z3.id};
  *addend_load.y.repeats = {g.s2, g.s3};
  *addend_load.y.strides = {g.s3, One};

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  il.x1 = x_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(0);
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  Add output_transform("output_transform");
  g.graph.AddNode(output_transform);
  output_transform.x1 = il.y;
  output_transform.x2 = addend_load.y;
  output_transform.y.dtype = ge::DT_FLOAT16;
  output_transform.attr.sched.axis = {g.z2.id, g.z3.id};
  *output_transform.y.axis = {g.z2.id, g.z3.id};
  *output_transform.y.repeats = {g.s2, g.s3};
  *output_transform.y.strides = {g.s3, One};

  Sum reduce("reduce");
  g.graph.AddNode(reduce);
  reduce.x = output_transform.y;
  reduce.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce.attr.sched.axis = {g.z2.id, g.z3.id};
  *reduce.y.axis = {g.z2.id, g.z3.id};
  *reduce.y.repeats = {One, g.s3};
  *reduce.y.strides = {Zero, One};

  Store store("store");
  g.graph.AddNode(store);
  store.x = reduce.y;
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.sched.axis = {g.z2.id, g.z3.id};
  *store.y.axis = {g.z2.id, g.z3.id};
  *store.y.repeats = {One, g.s3};
  *store.y.strides = {Zero, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  y_out.x = store.y;
  y_out.y.dtype = ge::DT_FLOAT16;

  for (const char *name : {"x", "idx", "addend"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load", "idx_load", "addend_load"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.api.compute_type = af::ComputeType::kComputeLoad;
  il_node->attr.api.type = af::ApiType::kAPITypeCompute;
  il_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto transform_node = g.graph.FindNode("output_transform");
  transform_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
  transform_node->attr.api.type = af::ApiType::kAPITypeCompute;
  transform_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto reduce_node = g.graph.FindNode("reduce");
  reduce_node->attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce_node->attr.api.type = af::ApiType::kAPITypeCompute;
  reduce_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  auto y_node = g.graph.FindNode("y");
  y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  y_node->attr.api.unit = af::ComputeUnit::kUnitNone;

  auto z2_id = g.z2.id;
  auto z3_id = g.z3.id;
  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);

  for (auto n : g.graph.GetAllNodes()) {
    // idx_load 豁免轴 merge/split（embedding 分类的原始轴号依赖，见单 gather 版根因）。
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load" || n->GetName() == "idx_load") continue;
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }
  // 与 BuildSimtPostReduceGraph 同法：GM 侧载（addend_load）在 metadata 采集后恢复
  // 逻辑 (z2, z3) 视图，保持与 stamp 的逻辑视图 rank 一致。
  auto addend_node = g.graph.FindNode("addend_load");
  addend_node->outputs[0].attr.axis = {z2_id, z3_id};
  addend_node->outputs[0].attr.repeats = {g.s2, g.s3};
  addend_node->outputs[0].attr.strides = {g.s3, One};

  for (const char *name : {"indirect_load", "output_transform", "reduce", "store"}) {
    auto n = g.graph.FindNode(name);
    n->attr.sched.loop_axis = z2z3Tb->id;
    n->outputs[0].attr.vectorized_axis = {z2z3t->id};
    n->outputs[0].attr.vectorized_strides = {One};
  }

  auto set_gm = [](const af::AscNodePtr &node, ascir::TensorId tensor_id) {
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    node->outputs[0].attr.que.id = af::kIdNone;
  };
  auto set_ub_que = [](const af::AscNodePtr &node, ascir::TensorId tensor_id, ascir::TensorId reuse_id,
                       af::Position position, int64_t que_id) {
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.reuse_id = reuse_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    node->outputs[0].attr.mem.position = position;
    node->outputs[0].attr.que.id = que_id;
    node->outputs[0].attr.que.depth = 2;
    node->outputs[0].attr.que.buf_num = 2;
  };
  set_gm(g.graph.FindNode("x"), 0);
  set_gm(g.graph.FindNode("idx"), 3);
  set_gm(g.graph.FindNode("addend"), 8);
  set_gm(g.graph.FindNode("store"), 2);
  set_ub_que(g.graph.FindNode("x_load"), 4, 4, af::Position::kPositionVecIn, 1);
  set_ub_que(g.graph.FindNode("idx_load"), 5, 5, af::Position::kPositionVecIn, 2);
  set_ub_que(g.graph.FindNode("addend_load"), 9, 9, af::Position::kPositionVecIn, 5);
  il_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  il_node->outputs[0].attr.mem.tensor_id = 1;
  il_node->outputs[0].attr.mem.reuse_id = 1;
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  il_node->outputs[0].attr.que.id = 0;
  il_node->outputs[0].attr.que.depth = 2;
  il_node->outputs[0].attr.que.buf_num = 2;
  // [metadata 链依赖] post Reduce 候选以 output_transform（reduce 输入生产者）的输出
  // tensor_id 为 output_result_tensor_id（BuildSimtLoweringMetadata 直读该值），漏设即
  // call.Init 期 "tensor IDs remain unassigned"（对照 BuildSimtPostReduceGraph 的
  // output_transform/reduce 补齐）；reduce 输出同配 UB 队列供 store 链消费。
  transform_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  set_ub_que(transform_node, 6, 6, af::Position::kPositionVecOut, 3);
  reduce_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  set_ub_que(reduce_node, 7, 7, af::Position::kPositionVecOut, 4);
  return g.graph;
}

void AnnotateSimtEmbeddingPostReduceTemplate(af::AscGraph &graph) {
  auto il = graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
  ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(graph.FindNode("x_load"), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(graph.FindNode("idx_load"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(graph.FindNode("addend_load"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(graph.FindNode("output_transform"), TemplateRole::kSimtInlineTransform), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(graph.FindNode("store"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);

  auto axes = graph.GetAllAxis();
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : axes) {
    if (axis == nullptr) continue;
    if (axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
  ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);

  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {graph.FindAxis(axes[0]->id)->size, graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {graph.FindAxis(axes[2]->id)->size, graph.FindAxis(axes[3]->id)->size};
  view.index.strides = {graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {graph.FindAxis(axes[2]->id)->size, graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {graph.FindAxis(axes[3]->id)->size, One};
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
}

TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionSimtProducesBodyStruct) {
  ILTestGraph g("simt_gen");
  std::string def;
  GenerateSimtFuncDefinition(g, def);

  EXPECT_NE(def.find("struct IndirectLoadSimtContext_"), std::string::npos);
  EXPECT_NE(def.find("struct IndirectLoadSimtBody_"), std::string::npos);
  EXPECT_NE(def.find("using Context = IndirectLoadSimtContext_"), std::string::npos);
  EXPECT_NE(def.find("__simt_callee__ __aicore__ inline static"), std::string::npos);
  EXPECT_NE(def.find(" Index(uint64_t output_index, uint64_t index_offset, const Context &context)"),
            std::string::npos);
  EXPECT_NE(def.find(" Outputs("), std::string::npos);
}

TEST(IndirectLoadApiCallTest, SimtOutputIdentityExcludesSplitStore) {
  for (const bool dense : {true, false}) {
    SimtCodegenContext context;
    ILTestGraph g("simt_split_store", 128, 64, 64, 64);
    BuildSimtGraph(g, false, false, false, ge::DT_FLOAT);
    AnnotateSimtTemplate(g.graph, ge::DT_FLOAT);
    const auto store = g.graph.FindNode("store");
    ASSERT_NE(store, nullptr);
    const auto source = g.graph.FindNode("indirect_load");
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(SetTemplateRole(source, TemplateRole::kSimtOp), af::SUCCESS);
    auto &view = store->outputs[0].attr;
    view.repeats = {af::Symbol(4), af::Symbol(2), af::Symbol(512)};
    view.strides = {af::Symbol(dense ? 1024 : 1040), af::Symbol(512), af::ops::One};
    std::string definition;
    GenerateSimtFuncDefinitionFromGraph(g, definition);
    EXPECT_EQ(definition.find("kSimtOutputIdentity = true"), std::string::npos);
  }
}

TEST(IndirectLoadApiCallTest, SimtOutputIdentityRequiresLogicalStoreStridesAndZeroOffset) {
  for (const bool matching_strides : {true, false}) {
    for (const int64_t offset : {0L, 64L}) {
      SimtCodegenContext context;
      ILTestGraph g("simt_logical_store", 128, 64, 64, 64);
      BuildSimtGraph(g, false, false, false, ge::DT_FLOAT);
      AnnotateSimtTemplate(g.graph, ge::DT_FLOAT);
      const auto store = g.graph.FindNode("store");
      ASSERT_NE(store, nullptr);
      store->outputs[0].attr.axis = {g.z2.id, g.z3.id};
      store->outputs[0].attr.repeats = {g.s2, g.s3};
      store->outputs[0].attr.strides = {matching_strides ? g.s3 : g.s3 + af::Symbol(16), af::ops::One};
      ASSERT_EQ(dynamic_cast<Store::AscStoreIrAttrDef &>(*store->attr.ir_attr).SetOffset(af::Symbol(offset)),
                af::SUCCESS);
      std::string definition;
      GenerateSimtFuncDefinitionFromGraph(g, definition);
      EXPECT_EQ(definition.find("kSimtOutputIdentity = true") != std::string::npos, matching_strides && offset == 0L);
    }
  }
}

// [负索引支持] SIMT 开关（Context 定义）：开启时 Context 新增回绕尺寸字段（uint64_t
// input_axis_size，位于 rt_size 区之后），关闭时（显式 false 或属性缺失同路径）字段不发射。
TEST(IndirectLoadApiCallTest, GenerateSimtNegativeIndexSupportEmitsContextField) {
  ILTestGraph g("simt_negative_def");
  std::string def;
  GenerateSimtFuncDefinition(g, def, false, false, true);
  EXPECT_EQ(def.find("kNeedCheckBound"), std::string::npos);

  EXPECT_NE(def.find("uint64_t input_axis_size;"), std::string::npos)
      << "the wrap-around size must be carried by the SIMT Context struct.";
}

TEST(IndirectLoadApiCallTest, GenerateSimtCheckedContextReusesAxisSize) {
  SimtCodegenContext context;
  ILTestGraph g("simt_checked");
  BuildSimtGraph(g, false, false, true);
  ASSERT_NO_FATAL_FAILURE(EnableBoundsCheck(g));
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);
  EXPECT_NE(def.find("kNeedCheckBound = true"), std::string::npos);
  const auto pos = def.find("uint64_t input_axis_size;");
  ASSERT_NE(pos, std::string::npos);
  EXPECT_EQ(def.find("uint64_t input_axis_size;", pos + 1U), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimtNegativeIndexSupportDisabledOmitsContextField) {
  ILTestGraph g("simt_negative_def_off");
  std::string def;
  GenerateSimtFuncDefinition(g, def, false, false, false);
  EXPECT_EQ(def.find("kNeedCheckBound"), std::string::npos);

  EXPECT_EQ(def.find("uint64_t input_axis_size;"), std::string::npos);
}

// [负索引支持] SIMT 开关（调用发射）：facade 第 4 模板实参 true；回绕尺寸以
// static_cast<uint64_t> 进 Context 初始化（gather 轴逻辑 size）。关闭时调用保持三实参。
TEST(IndirectLoadApiCallTest, GenerateSimtNegativeIndexSupportEmitsFacadeFlag) {
  SimtCodegenContext context;
  ILTestGraph g("simt_negative_invoke");
  BuildSimtGraph(g, false, false, true);
  AnnotateSimtTemplate(g.graph);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, result), af::SUCCESS);

  const auto call_begin = result.find("AscendC::IndirectLoadSimt<");
  ASSERT_NE(call_begin, std::string::npos) << result;
  const auto call_end = result.find(">(", call_begin);
  ASSERT_NE(call_end, std::string::npos) << result;
  EXPECT_NE(result.substr(call_begin, call_end - call_begin).find(", true"), std::string::npos)
      << "negative_index_support must reach the SIMT facade as the 4th template argument.";
  // Context 初始化尾部携带回绕尺寸（输入 gather 轴逻辑 size，本图 axis=1 → t->s1）；
  // 字段声明本体由 GenerateFuncDefinition 发射，专测见 EmitsContextField/OmitsContextField。
  EXPECT_NE(result.find("GetPhyAddr(), static_cast<uint64_t>(t->s1)}"), std::string::npos) << result;
}

TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionGuardsContextAcrossVariants) {
  // 同名节点的多个 impl 会拼接到同一源文件；Context 必须独立于 Body 防重，
  // 避免 Body 的 32/64 位双实例各自带 guard 时遗漏共享 Context。后缀（路由/
  // 双发宽度）由 SimtDefinitionSuffix 决定，此处按前缀定位而非钉死完整名。
  const std::string context_prefix = "#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_CONTEXT_DEFINED_";
  for (bool static_shape : {false, true}) {
    ILTestGraph first("simt_variant", 2, 8, 2, 8);
    ILTestGraph second("simt_nddma_variant", 2, 8, 2, 8);
    ILTestGraph dynamic_first("simt_dynamic_variant");
    ILTestGraph dynamic_second("simt_dynamic_nddma_variant");
    std::string first_def;
    std::string second_def;
    GenerateSimtFuncDefinition(static_shape ? first : dynamic_first, first_def);
    GenerateSimtFuncDefinition(static_shape ? second : dynamic_second, second_def);
    for (const auto &definition : {first_def, second_def}) {
      const auto begin = definition.find(context_prefix);
      ASSERT_NE(begin, std::string::npos);
      const auto context_struct = definition.find("\nstruct IndirectLoadSimtContext_", begin);
      ASSERT_NE(context_struct, std::string::npos);
      const auto end = definition.find("};\n#endif\n", context_struct);
      ASSERT_NE(end, std::string::npos);
      // Context 的 guard 先闭合，之后才是独立的 Body guard。
      const auto body_guard = definition.find("#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_BODY_DEFINED_", end);
      ASSERT_NE(body_guard, std::string::npos);
      EXPECT_LT(end, body_guard);
    }
  }
}

TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionSimtEmitsMultiOutputEvaluator) {
  ILTestGraph g("simt_multi_output");
  std::string def;
  GenerateSimtFuncDefinition(g, def, true);

  EXPECT_NE(def.find("struct OutputPack"), std::string::npos);
  EXPECT_NE(def.find("half output0"), std::string::npos);
  EXPECT_NE(def.find("half output1"), std::string::npos);
  EXPECT_NE(def.find("struct OutputTargets"), std::string::npos);
  EXPECT_NE(def.find("__gm__ half *output0"), std::string::npos);
  EXPECT_NE(def.find("__gm__ half *output1"), std::string::npos);
  EXPECT_NE(def.find("outputs.output0 = value"), std::string::npos);
  EXPECT_NE(def.find("outputs.output1 = value"), std::string::npos);
  EXPECT_NE(def.find("targets.output0[output_index] = outputs.output0"), std::string::npos);
  EXPECT_NE(def.find("targets.output1[output_index] = outputs.output1"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionUsesUint32OffsetsForStaticShapes) {
  ILTestGraph g("simt_static_power_of_two", 2, 8, 2, 8);
  std::string def;
  GenerateSimtFuncDefinition(g, def);

  EXPECT_NE(def.find("uint32_t output_index"), std::string::npos);
}

// [kEmbedding 双发] 动态 shape embedding 图（rank2/axis0、步长全符号）：spans 不可
// 静态证明 → offset 宽度 u64；双发门控放开 kEmbedding 行分裂形态后，FuncDefinition
// 应同时发射 _u64/_u32 两套 body，调用点以运行期 guard（各视图元素总数 ≤ INT32_MAX）
// 现场选择。修复前该形态被 SimtSupportsDualOffsetBody 排除（仅 kStrided rank3/axis1），
// 动态 embedding 恒走 u64 寻址（实跑 127µs vs 静态同图 43µs）。
TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionEmbeddingDynamicEmitsDualOffsetBodies) {
  ILTestGraph g("simt_embedding_dynamic");
  std::string def;
  GenerateSimtEmbeddingFuncDefinition(g, def);

  // 动态符号步长 → 基础宽度为 u64。
  ASSERT_NE(def.find("struct IndirectLoadSimtBody_"), std::string::npos);
  // 双发：u64/u32 两套 body 均存在（body 名 = 前缀 + 节点 valid name + 路由后缀 + 宽度后缀）。
  EXPECT_NE(def.find("struct IndirectLoadSimtBody_indirect_load_gm_output_emb_u64"), std::string::npos)
      << "dual emission must define the uint64 body variant.";
  EXPECT_NE(def.find("struct IndirectLoadSimtBody_indirect_load_gm_output_emb_u32"), std::string::npos)
      << "dual emission must define the uint32 body variant.";
}

void GenerateSimtEmbeddingInvocationWithGrouping(int64_t group_elements, std::string &result,
                                                 ascir_param::IndirectLoadCall &emitted) {
  ILTestGraph g("simt_embedding_dynamic_group");
  BuildSimtEmbeddingGraph(g);
  AnnotateSimtEmbeddingTemplate(g.graph);

  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il_node), af::SUCCESS);
  TemplateAxes axes;
  ASSERT_EQ(GetTemplateAxes(il_node, axes), af::SUCCESS);
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis->type == af::Axis::kAxisTypeTileInner) {
      axes.tile_inner_axis = axis->id;
      axes.tile_outer_axis = axis->split_pair_other_id;
    }
  }
  ASSERT_NE(axes.tile_inner_axis, af::kIdNone);
  axes.tile_group_elements = group_elements;
  ASSERT_EQ(SetTemplateAxes(il_node, axes), af::SUCCESS);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, result), af::SUCCESS);
  const auto params = ascir_param::GetIndirectLoadNodeParams(il_node);
  ASSERT_NE(params, nullptr);
  ASSERT_EQ(params->calls.size(), 1U);
  emitted = params->calls.front();
}

// [kEmbedding 调用点·动态 shape 分组] tiling 按整行分组计数（如 8 行 = 1024 个元素）时，调用点用
// 「块号 × 组大小」得到元素范围，块边界即行边界；未分组时仍按行数均分。
TEST(IndirectLoadApiCallTest, GenerateSimtEmbeddingInvocationMapsGroupedBlockToWholeRows) {
  for (const int64_t group_elements : {0L, 1024L}) {
    std::string result;
    ascir_param::IndirectLoadCall emitted;
    ASSERT_NO_FATAL_FAILURE(GenerateSimtEmbeddingInvocationWithGrouping(group_elements, result, emitted));
    EXPECT_EQ(emitted.tile_group_elements, group_elements);
    EXPECT_EQ(emitted.size_kind, group_elements > 0L ? ascir_param::IndirectLoadCall::SizeKind::kGroupedElements
                                                     : ascir_param::IndirectLoadCall::SizeKind::kEmbeddingRows);
    EXPECT_TRUE(emitted.uses_dual_offset);
    EXPECT_FALSE(emitted.writes_ub);
    if (group_elements > 0L) {
      EXPECT_NE(result.find("Tb_loop_size) * 1024ULL;"), std::string::npos);
      EXPECT_NE(result.find("simt_element_offset = static_cast<uint64_t>(block_dim_offset) * 1024ULL;"),
                std::string::npos);
      EXPECT_EQ(result.find("embedding_rows_per_block"), std::string::npos);
    } else {
      EXPECT_NE(result.find("embedding_rows_per_block = ("), std::string::npos);
      EXPECT_NE(result.find("embedding_actual_rows = embedding_row_offset <"), std::string::npos);
      EXPECT_EQ(result.find("simt_tile"), std::string::npos);
    }
  }
}

// [kEmbedding 双发·调用点] GenerateSimtInvocation 侧运行期 guard 与两套 Case 实例：
// use_u32 判定 + _u32/_u64 两个 IndirectLoadSimt 实例分支。
TEST(IndirectLoadApiCallTest, GenerateSimtEmbeddingInvocationSelectsOffsetWidthAtRuntime) {
  ILTestGraph g("simt_embedding_dynamic_invoke");
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g);
  AnnotateSimtEmbeddingTemplate(g.graph);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);
  // [语义断言兜底] 产物文本断言依赖发射格式（微调即红），此处以 metadata 语义为锚：
  // 双发的前提是 policy==kEmbedding（P1/P2b 门控），分类回退时语义锚先于文本断言失败，
  // 避免格式微调掩盖分类回退。
  {
    ascgen_utils::indirect_load::IndirectLoadLoweringMetadata semantic_meta;
    ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il_node, semantic_meta), af::SUCCESS);
    ASSERT_EQ(semantic_meta.simt.policy.policy, ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding)
        << "dual emission presupposes the kEmbedding policy; a regression here means the classification "
           "collapsed and the text assertions below would be stale.";
  }
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);

  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, result), af::SUCCESS);
  // [P0 回归护栏] guard 声明恰好一次（双份 emit 曾致设备侧 redefinition）；声明行
  // 括号配平且无悬空 " && "（截断偏移多删一位会砍掉闭合括号——f25468ca 实跑设备侧
  // 编译失败根因，find 存在性断言拦不住）。
  {
    const std::string decl = "indirect_load_simt_use_u32 = ";
    const size_t count = std::count(result.begin(), result.end(), '\n') >= 0 ? [&] {
      size_t n = 0UL;
      for (size_t pos = result.find(decl); pos != std::string::npos; pos = result.find(decl, pos + decl.size())) {
        ++n;
      }
      return n;
    }()
                                                                             : 0UL;
    ASSERT_EQ(count, 1UL) << "the guard declaration must be emitted exactly once (duplicate emission broke "
                             "device-side compilation).";
    const auto line_begin = result.find(decl);
    const auto line_end = result.find(';', line_begin);
    ASSERT_NE(line_end, std::string::npos);
    const std::string expr = result.substr(line_begin, line_end - line_begin);
    EXPECT_EQ(std::count(expr.begin(), expr.end(), '('), std::count(expr.begin(), expr.end(), ')'))
        << "the guard expression must be paren-balanced (substr offset regression).";
    EXPECT_NE(expr.compare(expr.size() - 4U, 4U, " && "), 0) << "the guard must not end with a dangling && separator.";
  }
  EXPECT_NE(result.find("indirect_load_simt_use_u32"), std::string::npos)
      << "dynamic embedding must pick the offset width at runtime.";
  EXPECT_NE(result.find("IndirectLoadSimtBody_indirect_load_gm_output_emb_u32"), std::string::npos)
      << "the u32 instance must be instantiated at the call site.";
  EXPECT_NE(result.find("IndirectLoadSimtBody_indirect_load_gm_output_emb_u64"), std::string::npos)
      << "the u64 fallback instance must be instantiated at the call site.";
  EXPECT_NE(result.find("<= 0x7FFFFFFFULL"), std::string::npos)
      << "the runtime guard must bound every view by INT32_MAX.";
  // [P3-c 首答生效语义] Generate 已按本图判双发并落缓存；此后入参翻转（prepass_active
  // =true 的底层判定本会翻转为不双发）仍须返回缓存首答——定义/调用侧物理一致的关键
  // 就是首答生效，防"定义一套、调用另一套"的产物不自洽回归。第二次调用同时走到
  // P3-b 漂移分支（GELOGW 属预期日志噪音，非失败）。
  EXPECT_TRUE(call.DecideDualOffsetBody(false));
  EXPECT_TRUE(call.DecideDualOffsetBody(true));
}

// [kEmbedding 双发·静态不双发] 静态 shape（常量求值直接判 u32）不产生双发：静态路径
// 保持单 body，无 use_u32 运行期判定（双发对静态是冗余同类型副本 + 恒真判定）。
TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionEmbeddingStaticKeepsSingleBody) {
  ILTestGraph g("simt_embedding_static", 4, 8, 2, 8);
  std::string def;
  GenerateSimtEmbeddingFuncDefinition(g, def);

  EXPECT_NE(def.find("struct IndirectLoadSimtBody_indirect_load_gm_output_emb"), std::string::npos)
      << "static shapes must keep the single GM-output body.";
  EXPECT_EQ(def.find("IndirectLoadSimtBody_indirect_load_gm_output_emb_u32"), std::string::npos)
      << "static shapes must not emit a dual body.";
  EXPECT_EQ(def.find("use_u32"), std::string::npos) << "static shapes must not emit a runtime width switch.";
}

// [P2b·双输出链双发] IL 输出扇出到两条 GM Store 链（对应实跑 dy1_0150 的
// EMB→matmul + EMB→abs 双链）。真上界 guard 已逐链核 target 视图跨度 + base offset，
// 双链与单链同法判定——多链形态的偏移域安全性由 guard 保证，不再限制单输出链。
TEST(IndirectLoadApiCallTest, GenerateSimtEmbeddingDualOutputChainsStillDualEmits) {
  ILTestGraph g("simt_embedding_dual_output");
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g, /*add_second_output=*/true);
  AnnotateSimtEmbeddingTemplate(g.graph);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);
  {
    ascgen_utils::indirect_load::IndirectLoadLoweringMetadata semantic_meta;
    ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il_node, semantic_meta), af::SUCCESS);
    ASSERT_EQ(semantic_meta.simt.policy.policy, ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding)
        << "dual chains must not affect the kEmbedding classification.";
  }
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);

  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, result), af::SUCCESS);
  // [P0 回归护栏·双链版] 声明恰好一次、括号配平、无悬空 &&。
  {
    const std::string decl = "indirect_load_simt_use_u32 = ";
    size_t count = 0UL;
    for (size_t pos = result.find(decl); pos != std::string::npos; pos = result.find(decl, pos + decl.size())) {
      ++count;
    }
    ASSERT_EQ(count, 1UL) << "the guard declaration must appear exactly once for dual chains.";
    const auto line_begin = result.find(decl);
    const auto line_end = result.find(';', line_begin);
    ASSERT_NE(line_end, std::string::npos);
    const std::string expr = result.substr(line_begin, line_end - line_begin);
    EXPECT_EQ(std::count(expr.begin(), expr.end(), '('), std::count(expr.begin(), expr.end(), ')'))
        << "the dual-chain guard expression must be paren-balanced.";
    EXPECT_NE(expr.compare(expr.size() - 4U, 4U, " && "), 0)
        << "the dual-chain guard must not end with a dangling && separator.";
    // [P2b 逐链计项] 每链上界项是纯符号跨度（target_sizes/strides 的 tiler 表达式），
    // 不引用 global_* 运行期名，与目标发射无顺序依赖（原"目标先于 guard"顺序断言
    // 前提错误：guard 先发是设计使然）。双链时应为 3 视图 + 2 GM 链 = 5 个
    // "<= 0x7FFFFFFFULL" 上界项；某链未被 guard 计入即回退 4 项。
    size_t bound_terms = 0UL;
    for (size_t pos = expr.find("<= 0x7FFFFFFFULL"); pos != std::string::npos;
         pos = expr.find("<= 0x7FFFFFFFULL", pos + 1UL)) {
      ++bound_terms;
    }
    EXPECT_EQ(bound_terms, 5UL) << "guard must bound 3 views plus both GM chain spans (P2b per-chain terms).";
  }
  EXPECT_NE(result.find("indirect_load_simt_use_u32"), std::string::npos)
      << "dual output chains must still dual emit (the per-chain span guard decides at runtime).";
  EXPECT_NE(result.find("IndirectLoadSimtBody_indirect_load_gm_output_g2_emb_u32"), std::string::npos)
      << "the u32 instance must exist for dual-chain embedding.";
  // 两条 GM 链均须接线发射（tensor_id 2 与 12 的目标存在性；guard 逐链计项见上）。
  EXPECT_NE(result.find("global_2"), std::string::npos) << "the first GM chain must stay wired.";
  EXPECT_NE(result.find("global_12"), std::string::npos) << "the second GM chain must stay wired.";
}

// [post-Reduce 放开] IL(axis=0, embedding) → Add(广播 addend) → Sum(跨 gather 轴归
// 约) → store 的动态图（has_post_reduce、index 链含 GM Load → prepass 天然不
// eligible）：post-reduce 候选的 output_offset 是 value tensor 全局偏移，guard 的
// output span 即 value tensor 偏移域，u32 截断安全——不再整体排除 post-reduce，
// 按 !prepass 放开双发。走定义路径（与既有 post-Reduce 用例同法——调用点路径在 UT
// 无 Loop 机制配套的 tpipe tensor 注册）：定义/调用共用 DecideDualOffsetBody 唯一
// 入口，双套 body 定义即证明门控未回退到整体排除 post-reduce。
TEST(IndirectLoadApiCallTest, GenerateSimtEmbeddingPostReduceStillDualEmits) {
  ILTestGraph g("simt_embedding_post_reduce_dynamic");
  SimtCodegenContext context;
  BuildSimtEmbeddingPostReduceGraph(g);
  AnnotateSimtEmbeddingPostReduceTemplate(g.graph);

  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  // [语义锚] 文本断言依赖发射格式（微调即红），先钉 metadata 语义：post-reduce 未使
  // kEmbedding 分类回退，且图确实按 post-reduce 候选降级（否则"放开"无从验证）。
  {
    auto il_node = g.graph.FindNode("indirect_load");
    ASSERT_NE(il_node, nullptr);
    ascgen_utils::indirect_load::IndirectLoadLoweringMetadata semantic_meta;
    ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il_node, semantic_meta), af::SUCCESS);
    ASSERT_EQ(semantic_meta.simt.policy.policy, ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding)
        << "post-reduce must not affect the kEmbedding classification.";
    ASSERT_TRUE(semantic_meta.simt.has_post_reduce) << "the graph must lower as a post-reduce candidate.";
  }
  EXPECT_NE(def.find("struct IndirectLoadSimtBody_indirect_load_post_reduce_emb_u64"), std::string::npos)
      << "post-reduce candidates must keep the uint64 body.";
  EXPECT_NE(def.find("struct IndirectLoadSimtBody_indirect_load_post_reduce_emb_u32"), std::string::npos)
      << "post-reduce candidates must dual emit (exclusion narrowed to prepass-active only).";
}

// [真偏移上界·padded 覆盖] padded 行距输入（[ks3,160] 物理行距 256，行尾 96 空位）：
// 元素总数不再等于偏移上界（max_offset ≈ 1.6×总数），旧版 guard（元素总数）在该形态
// 下不安全、靠 kDense 前置整体拒绝；真上界 guard（物理跨度）对 padded 同样严格成立，
// 门控随之放开——双发照常发射，运行期按真实跨度判定。此用例锁住"覆盖全开"不被回退。
TEST(IndirectLoadApiCallTest, GenerateSimtEmbeddingPaddedInputStillDualEmits) {
  ILTestGraph g("simt_embedding_padded");
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g);
  // 表视图改 padded 行距：逻辑每行 s1 个元素，物理行距 256（含尾空位）。
  const af::Expression PaddedRowStride = af::Symbol(256L);
  for (const char *name : {"x", "x_load"}) {
    auto n = g.graph.FindNode(name);
    ASSERT_NE(n, nullptr);
    n->outputs[0].attr.strides = {PaddedRowStride, af::sym::kSymbolOne};
  }
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  il_node->inputs[0].attr.strides = {PaddedRowStride, af::sym::kSymbolOne};
  AnnotateSimtEmbeddingTemplate(g.graph);
  // Annotate 会按轴尺寸 stamp dense 逻辑视图（行距 = s1）——padded 形态需在其后
  // 重 stamp input 视图（物理行距 256），metadata 链（call.Init → Finalize 重新分
  // 类）与 guard 均消费 logical view。
  {
    ascgen_utils::indirect_load::TemplateLogicalView padded_view;
    ASSERT_EQ(ascgen_utils::indirect_load::GetTemplateLogicalView(il_node, padded_view), af::SUCCESS);
    padded_view.input.strides = {PaddedRowStride, af::sym::kSymbolOne};
    ASSERT_EQ(ascgen_utils::indirect_load::ClassifyIndirectLoadLayout(padded_view.input, padded_view.input),
              af::SUCCESS);
    ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateLogicalView(il_node, padded_view), af::SUCCESS);
  }

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il_node), af::SUCCESS);
  {
    ascgen_utils::indirect_load::IndirectLoadLoweringMetadata padded_meta;
    ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il_node, padded_meta), af::SUCCESS);
    ASSERT_EQ(padded_meta.simt.policy.policy, ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding)
        << "padded row stride must still classify as kEmbedding (payload suffix contiguous, positive stride).";
  }
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, result), af::SUCCESS);
  EXPECT_NE(result.find("indirect_load_simt_use_u32"), std::string::npos)
      << "padded input must still dual emit (the true-span guard decides at runtime).";
  EXPECT_NE(result.find("IndirectLoadSimtBody_indirect_load_gm_output_emb_u32"), std::string::npos)
      << "the u32 instance must exist for padded inputs.";
  // guard 表达式含物理行距因子：跨度 = (s0−1)×256 + (s1−1)×1 —— 256 字面量出现即证
  // 上界按 stride 计算（元素总数版本的乘积中不出现 256）。
  EXPECT_NE(result.find("256"), std::string::npos)
      << "the guard must compute the physical span with the padded row stride.";
}

// [Bug A] index 生产链尾部的区域外直连 store 收为空节点输出链，链值由 Index()
// 求值器结果注入；gather 值链仍走 "value" 种子。
TEST(IndirectLoadApiCallTest, GenerateSimtFuncDefinitionEmitsIndexChainStore) {
  ILTestGraph g("simt_index_store");
  std::string def;
  GenerateSimtFuncDefinition(g, def, false, true);

  EXPECT_NE(def.find("struct OutputPack"), std::string::npos);
  EXPECT_NE(def.find("half output0"), std::string::npos);
  EXPECT_NE(def.find("int32_t output1"), std::string::npos);
  EXPECT_NE(def.find("struct OutputTargets"), std::string::npos);
  EXPECT_NE(def.find("__gm__ half *output0"), std::string::npos);
  EXPECT_NE(def.find("__gm__ int32_t *output1"), std::string::npos);
  EXPECT_NE(def.find("outputs.output0 = value"), std::string::npos);
  EXPECT_NE(def.find("outputs.output1 = Index(output_index, index_offset, context);"), std::string::npos);
  EXPECT_NE(def.find("targets.output0[output_index] = outputs.output0"), std::string::npos);
  EXPECT_NE(def.find("targets.output1[output_index] = outputs.output1"), std::string::npos);
}

// [Bug B] index load 物理视图与输出逻辑视图 dense 等价时保持线性偏移快路径。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadKeepsLinearOffsetForDenseEquivalentView) {
  ILTestGraph g("simt_dense_index_offset", 2, 8, 2, 8);
  std::string def;
  GenerateSimtFuncDefinition(g, def);

  EXPECT_NE(def.find("context.gm_5[index_offset]"), std::string::npos);
  EXPECT_EQ(def.find("index_coord_0"), std::string::npos);
}

// [Bug B] index load 物理视图非 dense 等价（行 stride 放大 2 倍的列切片形态）时，
// 线性偏移会丢行 stride，必须走坐标折叠重建。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadFoldsNonDenseEquivalentView) {
  SimtCodegenContext context;
  ILTestGraph g("simt_strided_index_offset", 2, 8, 2, 8);
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.repeats = {g.s2, g.s3};
  idx_load->outputs[0].attr.strides = {g.s3 * af::Symbol(2), af::Symbol(3)};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("index_coord_0"), std::string::npos);
  EXPECT_NE(def.find("context.gm_5[index_coord_0"), std::string::npos);
  EXPECT_EQ(def.find("context.gm_5[index_offset]"), std::string::npos);
}

// [Bug B 门控] 逻辑 index 视图与 load 物理步长一致（kStrided policy 已把 index 物理
// 步长嵌入 index_offset）时，即使视图对输出非 dense 等价，也必须保持线性偏移快路径
// （再做坐标折叠会双重乘 stride）。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadKeepsLinearOffsetWhenPolicyEmbedsStrides) {
  SimtCodegenContext context;
  ILTestGraph g("simt_strided_index_policy_match", 2, 8, 2, 8);
  BuildSimtGraph(g);
  const af::Expression row_stride = g.s3 * af::Symbol(2);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.repeats = {g.s2, g.s3};
  idx_load->outputs[0].attr.strides = {row_stride, af::sym::kSymbolOne};
  AnnotateSimtTemplate(g.graph);
  const auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  TemplateLogicalView view;
  ASSERT_EQ(GetTemplateLogicalView(il, view), af::SUCCESS);
  view.index.strides = {row_stride, af::sym::kSymbolOne};
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("context.gm_5[index_offset]"), std::string::npos);
  EXPECT_EQ(def.find("index_coord_0"), std::string::npos);
}

// [Bug B 端到端] 调度器把 strided index load 的视图 split 到模板轴空间后（rank 高于
// 逻辑输出、含退化轴与切分残轴，如 [128]/[39] 被改写为 [128/Tb, Tb, 1]/[39*Tb, 39, 39]），
// 坐标折叠路径必须先做符号化扁平化（去退化轴 + 相邻轴合并）再重建坐标。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadFoldsSplitStridedView) {
  SimtCodegenContext context;
  ILTestGraph g("simt_split_strided_index_offset", 2, 8, 2, 8);
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  // 模拟调度器 split 改写后的 rank-4 strided 视图：有效轴 [s2, s3]（行 stride 16），
  // 尾部带 size==1 的切分残轴。扁平化应还原为 {s2, s3}/{16, 1} 后走坐标折叠。
  idx_load->outputs[0].attr.repeats = {g.s2, af::Symbol(4), af::Symbol(2), af::ops::One};
  idx_load->outputs[0].attr.strides = {g.s3 * af::Symbol(2), af::Symbol(2), af::sym::kSymbolOne, af::sym::kSymbolOne};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("index_coord_0"), std::string::npos);
  EXPECT_NE(def.find("context.gm_5[index_coord_0"), std::string::npos);
  EXPECT_EQ(def.find("context.gm_5[index_offset]"), std::string::npos);
}

// [符号稠密尾段] 动态 shape 图的 index 源 Load 经调度 split 改写为 [1,1,s3]/[0,0,1]
// （前导零贡献 + 符号尾段，稠密维对齐输出尾维 z3）：取模经 rt_size_N 字段 + magic
// 乘移展开，且除法在宽类型上求值后截断回 offset_type（UintDiv 无混参，P1）。
// [R5 收紧] 断言 magic 与宽类型被积元出现在同一表达式（UintDiv 三实参同型的直接
// 证据）；[R1 结构性结论] Tier 尺寸相等使"符号尾段 ⟹ 输出符号维 ⟹ 档位恒 64"，
// 32 位档（静态 shape）下尾段必为常量、走字面量取模不出现 UintDiv（见
// ConstDenseTail 用例的 npos 断言）——"32 位 + 符号尾段混参"场景被结构性排除，
// wide_type 包裹为纵深防御（覆盖双实例等旁路）。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadSymbolicDenseTailUsesRuntimeModulo) {
  SimtCodegenContext context;
  ILTestGraph g("simt_symbolic_dense_tail");
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.axis = {g.z2.id, g.z2.id, g.z3.id};
  idx_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, af::sym::kSymbolOne, g.s3};
  idx_load->outputs[0].attr.strides = {af::Symbol(0), af::Symbol(0), af::sym::kSymbolOne};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("Simt::UintDiv(static_cast<uint64_t>(output_index), context.rt_div_magic_0"), std::string::npos);
  EXPECT_NE(def.find("static_cast<uint64_t>(output_index)"), std::string::npos);
  EXPECT_EQ(def.find("index_coord_0"), std::string::npos);
}

// [常量尾段回归·兼 32 位档锁] 静态 shape 的 [1,1,8]/[0,0,1]（softmax load4 形态，
// 稠密维对齐输出尾维 z3、尺寸相等）：tier 校验放行，字面量取模路径行为不变；且
// 静态 shape → offset 档位为 uint32——UintDiv 全程不出现，即 32 位档无任何运行期
// 除法（P1 混参场景在该档位不可达的直接锁定）。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadConstDenseTailKeepsLiteralModulo) {
  SimtCodegenContext context;
  ILTestGraph g("simt_const_dense_tail", 2, 8, 2, 8);
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.axis = {g.z2.id, g.z2.id, g.z3.id};
  idx_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, af::sym::kSymbolOne, g.s3};
  idx_load->outputs[0].attr.strides = {af::Symbol(0), af::Symbol(0), af::sym::kSymbolOne};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("% 8"), std::string::npos);
  EXPECT_EQ(def.find("UintDiv"), std::string::npos);
}

// [尾侧单例·轴对齐分解] [1,s3,1]/[0,1,5]（尾侧真实 size-1 维、stride!=0，物理存在
// 但坐标恒 0）：单例维不贡献地址且位置不限，稠密维 z3 经输出 stride 反解坐标——
// 不再触发 rank mismatch 断言（P3 精确分类的落地）。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadTrailingSingletonAxesAligned) {
  SimtCodegenContext context;
  ILTestGraph g("simt_trailing_singleton");
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.axis = {g.z2.id, g.z3.id, g.z0.id};
  idx_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, g.s3, af::sym::kSymbolOne};
  idx_load->outputs[0].attr.strides = {af::Symbol(0), af::sym::kSymbolOne, af::Symbol(5)};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("index_coord_0"), std::string::npos);
  EXPECT_NE(def.find("context.gm_5[index_coord_0"), std::string::npos);
}

// [稠密维在前导轴·不被取模窃占] [1,s2,1]/[0,s3,0]（稠密维 z2=输出 dim0、stride 为行
// 宽 s3 非 1）：简单取模被结构性拒绝（unit-stride + 尾侧块 + tier 校验三重门，否则
// % s2 静默错址——P2），轴对齐分解按输出 stride 反解（output_index / s3 取 s2 坐标
// 后乘行宽）。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadLeadingDenseNotStolenByModulo) {
  SimtCodegenContext context;
  ILTestGraph g("simt_leading_dense");
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.axis = {g.z0.id, g.z2.id, g.z3.id};
  idx_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, g.s2, af::sym::kSymbolOne};
  idx_load->outputs[0].attr.strides = {af::Symbol(0), g.s3, af::Symbol(0)};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("index_coord_0"), std::string::npos);
  EXPECT_NE(def.find("context.gm_5[index_coord_0"), std::string::npos);
  EXPECT_EQ(def.find("index_offset]"), std::string::npos);
}

// [双稠密维 + 尾侧退化维·dense 等价快路径] [s2,s3,1]/[s3,1,0]：尾维 size==1 且
// stride==0 为退化维，IsDenseEquivalentView 丢弃后 total s2*s3 == 输出 total——
// dense 等价成立，地址 = i*s3 + j = output_index，线性 index_offset 是正确快路径
// （与 GenerateSimtIndexLoadKeepsLinearOffsetForDenseEquivalentView 同机制），不进
// 轴对齐分解。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadTwoDenseDimsTrailingDegenerateKeepsLinearOffset) {
  SimtCodegenContext context;
  ILTestGraph g("simt_two_dense_trailing_degenerate");
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.axis = {g.z2.id, g.z3.id, g.z0.id};
  idx_load->outputs[0].attr.repeats = {g.s2, g.s3, af::sym::kSymbolOne};
  idx_load->outputs[0].attr.strides = {g.s3, af::sym::kSymbolOne, af::Symbol(0)};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("context.gm_5[index_offset]"), std::string::npos);
  EXPECT_EQ(def.find("index_coord_0"), std::string::npos);
}

// [rank 相等·前导零贡献] [1,s3]/[1,1]（rank 2==2，前导 size==1 维、无零 stride——
// 含零 stride 的 [0,1] 形态会被 ApplySimtIndexPhysicalStrides 嵌入物理步长走 kStrided
// 线性快路径，见 KeepsLinearOffsetWhenPolicyEmbedsStrides）：不进 rank 失配分支，
// 坐标循环原生跳过零贡献维并按输出 stride 反解——锁定该形态经坐标循环正确处理。
TEST(IndirectLoadApiCallTest, GenerateSimtIndexLoadRankEqualLeadingBroadcastUsesCoordinateLoop) {
  SimtCodegenContext context;
  ILTestGraph g("simt_rank_equal_leading_bcast");
  BuildSimtGraph(g);
  const auto idx_load = g.graph.FindNode("idx_load");
  ASSERT_NE(idx_load, nullptr);
  idx_load->outputs[0].attr.axis = {g.z2.id, g.z3.id};
  idx_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, g.s3};
  idx_load->outputs[0].attr.strides = {af::sym::kSymbolOne, af::sym::kSymbolOne};
  AnnotateSimtTemplate(g.graph);
  std::string def;
  GenerateSimtFuncDefinitionFromGraph(g, def);

  EXPECT_NE(def.find("index_coord_0"), std::string::npos);
  EXPECT_NE(def.find("context.gm_5[index_coord_0"), std::string::npos);
  EXPECT_EQ(def.find("context.gm_5[index_offset]"), std::string::npos);
}

void InsertSimtIdentityBroadcast(ILTestGraph &g, const char *name, const char *producer_name, const char *consumer_name,
                                 int32_t input_index, ascir::TensorId tensor_id) {
  const auto producer = g.graph.FindNode(producer_name);
  const auto consumer = g.graph.FindNode(consumer_name);
  ASSERT_NE(producer, nullptr);
  ASSERT_NE(consumer, nullptr);
  Broadcast broadcast(name);
  g.graph.AddNode(broadcast);
  const auto node = g.graph.FindNode(name);
  ASSERT_NE(node, nullptr);
  node->attr.sched.axis = producer->attr.sched.axis;
  node->attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  node->outputs[0].attr.dtype = producer->outputs[0].attr.dtype;
  node->outputs[0].attr.axis = producer->outputs[0].attr.axis;
  node->outputs[0].attr.repeats = producer->outputs[0].attr.repeats;
  node->outputs[0].attr.strides = producer->outputs[0].attr.strides;
  node->outputs[0].attr.mem.tensor_id = tensor_id;
  ASSERT_EQ(SetTemplateRole(node, TemplateRole::kSimtInlineTransform), af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::ReplaceEdgeSrc(producer->GetOutDataAnchor(0), consumer->GetInDataAnchor(input_index),
                                           node->GetOutDataAnchor(0)),
            af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(producer->GetOutDataAnchor(0), node->GetInDataAnchor(0)), af::SUCCESS);
  ASSERT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
}

TEST_F(IndirectLoadConstructFromNodesTest, OmitsIdentityScalarTemporaries) {
  ILTestGraph g("simt_identity_chain", 2, 8, 2, 8);
  BuildSimtGraph(g);
  ASSERT_NO_FATAL_FAILURE(InsertSimtIdentityBroadcast(g, "identity0", "indirect_load", "store", 0, 20));
  ASSERT_NO_FATAL_FAILURE(InsertSimtIdentityBroadcast(g, "identity1", "identity0", "store", 0, 21));
  AnnotateSimtTemplate(g.graph);
  std::string definition;
  GenerateSimtFuncDefinitionFromGraph(g, definition);
  EXPECT_EQ(definition.find("v_20 ="), std::string::npos);
  EXPECT_EQ(definition.find("v_21 ="), std::string::npos);
  EXPECT_NE(definition.find("outputs.output0 = value;"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, KeepsGmLoadMaterializedThroughIdentityBroadcast) {
  ILTestGraph g("simt_identity_gm_load");
  BuildSimtPostReduceGraph(g);
  ASSERT_NO_FATAL_FAILURE(InsertSimtIdentityBroadcast(g, "load_identity", "addend_load", "output_transform", 1, 50));
  std::string definition;
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
  const auto load = definition.find("context.gm_9[");
  ASSERT_NE(load, std::string::npos);
  EXPECT_EQ(definition.find("context.gm_9[", load + 1), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, InlinesCompileTimeScalarWithoutTemporary) {
  ILTestGraph g("simt_inline_scalar");
  BuildSimtPostReduceGraph(g);
  Scalar scalar("constant_bias", g.graph);
  scalar.ir_attr.SetValue("2.5");
  scalar.y.dtype = af::DT_FLOAT16;
  const auto scalar_node = g.graph.FindNode("constant_bias");
  const auto load = g.graph.FindNode("addend_load");
  const auto add = g.graph.FindNode("output_transform");
  ASSERT_NE(scalar_node, nullptr);
  ASSERT_NE(load, nullptr);
  ASSERT_NE(add, nullptr);
  scalar_node->outputs[0].attr.mem.tensor_id = 40;
  ASSERT_EQ(af::GraphUtils::ReplaceEdgeSrc(load->GetOutDataAnchor(0), add->GetInDataAnchor(1),
                                           scalar_node->GetOutDataAnchor(0)),
            af::SUCCESS);
  ASSERT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
  std::string definition;
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
  EXPECT_EQ(definition.find("v_40 ="), std::string::npos);
  EXPECT_NE(definition.find("static_cast<half>(2.5"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimtOutputMapsBroadcastLoadToColumn) {
  ILTestGraph g("simt_post_broadcast_offset", 2, 8, 2, 8);
  BuildSimtPostReduceGraph(g);
  // Reuse the side-input fixture with a direct Store, matching the position-bias output chain.
  const auto reduce = g.graph.FindNode("reduce");
  ASSERT_NE(reduce, nullptr);
  ASSERT_EQ(af::GraphUtils::IsolateNodeOneIO(reduce), af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::RemoveNodeWithoutRelink(af::AscGraphUtils::GetComputeGraph(g.graph), reduce), af::SUCCESS);
  const auto addend_load = g.graph.FindNode("addend_load");
  ASSERT_NE(addend_load, nullptr);
  addend_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, g.s3};
  addend_load->outputs[0].attr.strides = {af::sym::kSymbolZero, af::sym::kSymbolOne};

  std::string definition;
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
  EXPECT_NE(definition.find("context.gm_9[index_coord_0]"), std::string::npos);
  // [SIMT 分解共享] 广播侧载维与 gather 轴尺寸对齐时复用 Address 已算的轴坐标
  // （coord_axis == output_index % 8，数值等价），消除独立 magic mod。
  EXPECT_NE(definition.find("index_coord_0 = coord_axis;"), std::string::npos);
  EXPECT_EQ(definition.find("output_index % 8"), std::string::npos);
  EXPECT_EQ(definition.find("context.gm_9[output_index]"), std::string::npos);
  EXPECT_EQ(definition.find("context.gm_9[index_offset]"), std::string::npos);
}

// A post-Reduce SIMT region still addresses every GM side load with the full logical
// output_index, so a broadcast side-input view must keep its coordinate folding there.
// 输出链的旁路 Load 经 Transpose 进入逐元素运算（前端 Load→Transpose→Broadcast→Mul 的形态）。
// addend 的物理布局按 [z3, z2] 行主序存放；with_broadcast 时 z2 维为单例（零步长）。
void SetSimtTransposedSideLoadView(ILTestGraph &g, bool with_broadcast) {
  const auto producer = g.graph.FindNode("addend_load");
  ASSERT_NE(producer, nullptr);
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::sym::kSymbolZero;
  producer->outputs[0].attr.axis = {g.z3.id, g.z2.id};
  producer->outputs[0].attr.repeats = {g.s3, with_broadcast ? One : g.s2};
  producer->outputs[0].attr.strides = {with_broadcast ? One : g.s2, with_broadcast ? Zero : One};
}

// 在旁路 Load 之后插入轴重排节点：Transpose 把 Load 值直通到输出轴序 [z2, z3]（with_broadcast 时 z2 维
// 仍为单例），Broadcast 把它对齐到输出形状 [s2, s3]。
af::AscNodePtr AddSimtSideLoadRelayoutNode(ILTestGraph &g, bool is_transpose, bool with_broadcast,
                                           ascir::TensorId tensor_id) {
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::sym::kSymbolZero;
  const char *name = is_transpose ? "addend_transpose" : "addend_broadcast";
  if (is_transpose) {
    Transpose transpose(name);
    g.graph.AddNode(transpose);
  } else {
    Broadcast broadcast(name);
    g.graph.AddNode(broadcast);
  }
  const auto node = g.graph.FindNode(name);
  EXPECT_NE(node, nullptr);
  if (node == nullptr) {
    return node;
  }
  node->attr.sched.axis = {g.z2.id, g.z3.id};
  node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  node->outputs[0].attr.axis = {g.z2.id, g.z3.id};
  node->outputs[0].attr.repeats = {with_broadcast && is_transpose ? One : g.s2, g.s3};
  node->outputs[0].attr.strides = {is_transpose && with_broadcast ? Zero : g.s3, One};
  node->outputs[0].attr.mem.tensor_id = tensor_id;
  EXPECT_EQ(SetTemplateRole(node, TemplateRole::kSimtInlineTransform), af::SUCCESS);
  return node;
}

void InsertSimtTransposedSideLoad(ILTestGraph &g, bool with_broadcast, ascir::TensorId transpose_id,
                                  ascir::TensorId broadcast_id) {
  ASSERT_NO_FATAL_FAILURE(SetSimtTransposedSideLoadView(g, with_broadcast));
  const auto producer = g.graph.FindNode("addend_load");
  const auto consumer = g.graph.FindNode("output_transform");
  ASSERT_NE(producer, nullptr);
  ASSERT_NE(consumer, nullptr);
  af::AscNodePtr last = AddSimtSideLoadRelayoutNode(g, true, with_broadcast, transpose_id);
  ASSERT_NE(last, nullptr);
  ASSERT_EQ(af::GraphUtils::AddEdge(producer->GetOutDataAnchor(0), last->GetInDataAnchor(0)), af::SUCCESS);
  if (with_broadcast) {
    const auto broadcast = AddSimtSideLoadRelayoutNode(g, false, with_broadcast, broadcast_id);
    ASSERT_NE(broadcast, nullptr);
    ASSERT_EQ(af::GraphUtils::AddEdge(last->GetOutDataAnchor(0), broadcast->GetInDataAnchor(0)), af::SUCCESS);
    last = broadcast;
  }
  ASSERT_EQ(af::GraphUtils::ReplaceEdgeSrc(producer->GetOutDataAnchor(0), consumer->GetInDataAnchor(1),
                                           last->GetOutDataAnchor(0)),
            af::SUCCESS);
  ASSERT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
}

// dense 等价判定：轴集合相同（或轴序不同）时看轴序，轴集合不同（合轴/拆轴后）时只比较元素总数。
TEST(IndirectLoadApiCallTest, IsDenseEquivalentViewRejectsSameAxesInDifferentOrder) {
  const af::Expression One = af::sym::kSymbolOne;
  LogicalTensorView output;
  output.axis_ids = {11, 12, 13};
  output.sizes = {af::Symbol(2), af::Symbol(8), af::Symbol(4)};
  output.strides = {af::Symbol(32), af::Symbol(4), One};

  LogicalTensorView same_order = output;
  EXPECT_TRUE(IsDenseEquivalentView(same_order, output));

  LogicalTensorView transposed;
  transposed.axis_ids = {12, 11, 13};
  transposed.sizes = {af::Symbol(8), af::Symbol(2), af::Symbol(4)};
  transposed.strides = {af::Symbol(8), af::Symbol(4), One};
  EXPECT_FALSE(IsDenseEquivalentView(transposed, output));

  // 轴集合不同（如调度期合轴）时不比较轴序，沿用元素总数判定。
  LogicalTensorView merged;
  merged.axis_ids = {21, 13};
  merged.sizes = {af::Symbol(16), af::Symbol(4)};
  merged.strides = {af::Symbol(4), One};
  EXPECT_TRUE(IsDenseEquivalentView(merged, output));
}

// 转置视图自身稠密且元素总数与输出相同：不能按 dense 等价直接用 output_index 寻址，
// 坐标须按轴 id 对齐（z2 取 Load 的第 1 维、z3 取第 0 维）。
TEST(IndirectLoadApiCallTest, GenerateSimtSideLoadThroughTransposeAlignsCoordinatesByAxis) {
  ILTestGraph g("simt_side_load_transpose", 2, 8, 2, 8);
  BuildSimtPostReduceGraph(g);
  ASSERT_NO_FATAL_FAILURE(InsertSimtTransposedSideLoad(g, false, 30, 31));
  std::string definition;
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
  EXPECT_EQ(definition.find("context.gm_9[output_index]"), std::string::npos);
  // z2 维步长为 1，z3 维步长为 [z3, z2] 行主序的行宽 s2 = 2。
  EXPECT_NE(definition.find("context.gm_9[index_coord_0 + index_coord_1 * 2]"), std::string::npos);
  // z3 是 gather 轴且与输出同宽，复用 Policy 分解出的轴坐标。
  EXPECT_NE(definition.find("index_coord_1 = coord_axis;"), std::string::npos);
}

// 转置视图的 z2 维为单例（经 Broadcast 对齐）：只有 z3 维参与寻址。
TEST(IndirectLoadApiCallTest, GenerateSimtTransposedSideLoadWithSingletonAxisUsesGatherAxisCoordinate) {
  ILTestGraph g("simt_side_load_transpose_singleton", 2, 8, 2, 8);
  BuildSimtPostReduceGraph(g);
  ASSERT_NO_FATAL_FAILURE(InsertSimtTransposedSideLoad(g, true, 30, 31));
  std::string definition;
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
  EXPECT_NE(definition.find("context.gm_9[index_coord_0]"), std::string::npos);
  // 按位置错配时会把 z3 维（尺寸 8）配到输出首轴的步长上，退化成除模坐标。
  EXPECT_NE(definition.find("index_coord_0 = coord_axis;"), std::string::npos);
  EXPECT_EQ(definition.find("index_coord_0 = static_cast<"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimtPostReduceMapsBroadcastLoadToColumn) {
  ILTestGraph g("simt_post_reduce_broadcast_offset", 2, 8, 2, 8);
  BuildSimtPostReduceGraph(g);
  const auto addend_load = g.graph.FindNode("addend_load");
  ASSERT_NE(addend_load, nullptr);
  addend_load->outputs[0].attr.repeats = {af::sym::kSymbolOne, g.s3};
  addend_load->outputs[0].attr.strides = {af::sym::kSymbolZero, af::sym::kSymbolOne};

  std::string definition;
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
  EXPECT_NE(definition.find("context.gm_9[index_coord_0]"), std::string::npos);
  // [SIMT 分解共享] 广播侧载维与 gather 轴尺寸对齐时复用 Address 已算的轴坐标
  // （coord_axis == output_index % 8，数值等价），消除独立 magic mod。
  EXPECT_NE(definition.find("index_coord_0 = coord_axis;"), std::string::npos);
  EXPECT_EQ(definition.find("output_index % 8"), std::string::npos);
  EXPECT_EQ(definition.find("context.gm_9[output_index]"), std::string::npos);
  EXPECT_EQ(definition.find("context.gm_9[index_offset]"), std::string::npos);
}

void GenerateSimtBroadcastPairDefinition(int32_t second_extent, std::string &definition) {
  SimtCodegenContext context;
  ILTestGraph g("simt_broadcast_pair", 2, 8, 2, 8);
  BuildSimtPostReduceGraph(g);
  const auto reduce = g.graph.FindNode("reduce");
  ASSERT_NE(reduce, nullptr);
  ASSERT_EQ(af::GraphUtils::IsolateNodeOneIO(reduce), af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::RemoveNodeWithoutRelink(af::AscGraphUtils::GetComputeGraph(g.graph), reduce), af::SUCCESS);
  const auto first_load = g.graph.FindNode("addend_load");
  ASSERT_NE(first_load, nullptr);
  first_load->outputs[0].attr.repeats = {af::ops::One, g.s3};
  first_load->outputs[0].attr.strides = {af::ops::Zero, af::ops::One};

  Data extra("extra", g.graph);
  extra.ir_attr.SetIndex(3);
  extra.y.dtype = af::DT_FLOAT16;
  g.graph.FindNode("extra")->outputs[0].attr.mem.tensor_id = 41;
  Load second_load("second_bias_load");
  g.graph.AddNode(second_load);
  second_load.x = extra.y;
  second_load.y.dtype = af::DT_FLOAT16;
  second_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *second_load.y.axis = {g.z2.id, g.z3.id};
  *second_load.y.repeats = {af::ops::One, af::Symbol(second_extent)};
  *second_load.y.strides = {af::ops::Zero, af::ops::One};
  const auto second_node = g.graph.FindNode("second_bias_load");
  ASSERT_NE(second_node, nullptr);
  second_node->outputs[0].attr.mem.tensor_id = 51;
  ASSERT_EQ(SetTemplateRole(second_node, TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);

  Add add("add_second_bias");
  g.graph.AddNode(add);
  const auto add_node = g.graph.FindNode("add_second_bias");
  const auto first_add = g.graph.FindNode("output_transform");
  const auto store = g.graph.FindNode("store");
  ASSERT_NE(add_node, nullptr);
  ASSERT_NE(first_add, nullptr);
  ASSERT_NE(store, nullptr);
  add.y.dtype = af::DT_FLOAT16;
  add.attr.sched.axis = first_add->attr.sched.axis;
  *add.y.axis = first_add->outputs[0].attr.axis;
  *add.y.repeats = first_add->outputs[0].attr.repeats;
  *add.y.strides = first_add->outputs[0].attr.strides;
  add_node->outputs[0].attr.mem.tensor_id = 52;
  ASSERT_EQ(SetTemplateRole(add_node, TemplateRole::kSimtInlineTransform), af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::ReplaceEdgeSrc(first_add->GetOutDataAnchor(0), store->GetInDataAnchor(0),
                                           add_node->GetOutDataAnchor(0)),
            af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(first_add->GetOutDataAnchor(0), add_node->GetInDataAnchor(0)), af::SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(second_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(1)), af::SUCCESS);
  ASSERT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
  GenerateSimtPostReduceFuncDefinitionFromGraph(g, definition);
}

TEST(IndirectLoadApiCallTest, ReusesBroadcastCoordinatesAcrossLoads) {
  std::string definition;
  GenerateSimtBroadcastPairDefinition(8, definition);
  EXPECT_NE(definition.find("context.gm_9[index_coord_0]"), std::string::npos);
  EXPECT_NE(definition.find("context.gm_51[index_coord_0]"), std::string::npos);
  // [SIMT 分解共享] 尺寸对齐的两个广播侧载复用同一 coord_axis 坐标变量，
  // 逐元素 magic mod 站点数为零（旧版为一次共享 mod）。
  EXPECT_NE(definition.find("index_coord_0 = coord_axis;"), std::string::npos);
  EXPECT_EQ(definition.find("output_index % 8"), std::string::npos);
  EXPECT_EQ(definition.find("index_coord_1"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, KeepsDistinctPhysicalExtentsInBroadcastCoordinates) {
  std::string definition;
  GenerateSimtBroadcastPairDefinition(4, definition);
  // [SIMT 分解共享] 与 gather 轴对齐（extent 8）的侧载走 coord_axis；物理 extent
  // 不同（4）的侧载保留独立 mod 站点，两者不得混用坐标。
  EXPECT_NE(definition.find("index_coord_0 = coord_axis;"), std::string::npos);
  EXPECT_NE(definition.find("% static_cast<uint64_t>(4)"), std::string::npos);
  EXPECT_EQ(definition.find("output_index % 8"), std::string::npos);
  EXPECT_NE(definition.find("context.gm_9[index_coord_0]"), std::string::npos);
  EXPECT_NE(definition.find("context.gm_51[index_coord_1]"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimtPostReduceKeepsParallelStoreChain) {
  ILTestGraph g("simt_post_parallel_output");
  std::string definition;
  GenerateSimtPostReduceFuncDefinition(g, definition, true);

  EXPECT_NE(definition.find("struct OutputPack"), std::string::npos);
  EXPECT_NE(definition.find("outputs.output0 ="), std::string::npos);
  EXPECT_NE(definition.find("outputs.output1 ="), std::string::npos);
  EXPECT_NE(definition.find("__gm__ half *output"), std::string::npos);
  EXPECT_NE(definition.find("__ubuf__ half *output"), std::string::npos);
  EXPECT_NE(definition.find("[output_index] = outputs.output"), std::string::npos);
  // [后置 Reduce 行对齐写回加速] 动态行宽不再直译为软件除模：商经 Context 预算的
  // magic/shift 乘移除法（local_target_div_N）求出，索引按「商 * 行距 + 余数」展开。
  EXPECT_NE(definition.find("targets.output1[local_target_div_0 * KernelUtils::SizeAlign("), std::string::npos);
  EXPECT_NE(definition.find("KernelUtils::SizeAlign"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GeneratesPostReduceStoreRowAlignViaRuntimeMagicDiv) {
  // [后置 Reduce 行对齐写回加速] 动态 shape（符号行宽）下逐元素
  // (local_index / inner) * SizeAlign(inner, 8) + local_index % inner 直译是软件除模
  // （AIV 无硬件除法器），与融合算子规模无关地拖慢 Store（同图定/动态实测 49us/68us）。
  // 行尾补齐量 pad 由 Context 初始化处预算一次，对齐判定由调用点完成；非对齐形态才走
  // magic/shift 乘移除法，取余展开为 local_index - 商 * inner。
  ILTestGraph g("simt_post_reduce_magic_div");
  std::string definition;
  GenerateSimtPostReduceFuncDefinition(g, definition);

  // 定义段：Context 尾部追加行宽 magic/shift 字段（64 位 body 与 32 位 body 各一套，
  // 聚合初始化零值兜底）与行尾补齐量 pad。
  EXPECT_NE(definition.find("uint64_t output_inner_div_magic;"), std::string::npos);
  EXPECT_NE(definition.find("uint64_t output_inner_div_shift;"), std::string::npos);
  EXPECT_NE(definition.find("uint64_t output_inner_div_magic32;"), std::string::npos);
  EXPECT_NE(definition.find("uint64_t output_inner_div_shift32;"), std::string::npos);
  EXPECT_NE(definition.find("uint64_t output_inner_pad;"), std::string::npos);
  // 定义段：对齐判定以模板布尔参数下发到 body（调用点选择实例），body 内零逐元素分支。
  EXPECT_NE(definition.find("template <bool kAlignedLocalRow>"), std::string::npos);
  EXPECT_NE(definition.find("if constexpr (kAlignedLocalRow) {"), std::string::npos);
  EXPECT_NE(definition.find("targets.output0[local_index] = outputs.output0;"), std::string::npos);
  // 定义段：非对齐形态不再直译运行期除模；商经魔法乘移只求一次（取余复用商变量）。
  EXPECT_EQ(definition.find("local_index % (static_cast<uint32_t>(context.output_inner_size))"), std::string::npos);
  EXPECT_EQ(definition.find("local_index % (static_cast<uint64_t>(context.output_inner_size))"), std::string::npos);
  EXPECT_NE(definition.find("Simt::UintDiv("), std::string::npos);
  EXPECT_NE(definition.find("local_target_div_0 * KernelUtils::SizeAlign("), std::string::npos);
}

// ==================== SIMT post-reduce Init =============
// ======================== SIMT index 闭包预计算 =================
TEST(IndirectLoadApiCallTest, BuildSimtIndexPrepassPlanAcceptsArangeChain) {
  ILTestGraph g("prepass_arange", 4, 8, 2, 16);
  BuildSimtPostReduceGraph(g);

  // 用“尾轴 ramp Arange + 常量”加法链替换 GM 装载的 index 输入。
  Arange col("prepass_col");
  col.ir_attr.SetBase(af::Symbol(0));
  col.ir_attr.SetStep(af::Symbol(1));
  col.attr.sched.axis = {g.z2.id, g.z3.id};
  col.y.dtype = af::DT_INT64;
  *col.y.axis = {g.z2.id, g.z3.id};
  *col.y.repeats = {af::Symbol(1), g.s3};
  *col.y.strides = {af::sym::kSymbolZero, af::sym::kSymbolOne};
  ASSERT_NE(g.graph.AddNode(col), nullptr);

  Scalar offset("prepass_offset", g.graph);
  offset.ir_attr.SetValue("16");
  offset.y.dtype = af::DT_INT64;
  auto offset_node = g.graph.FindNode("prepass_offset");
  ASSERT_NE(offset_node, nullptr);

  Add idx_add("prepass_index_add");
  g.graph.AddNode(idx_add);
  idx_add.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_add.y.axis = {g.z2.id, g.z3.id};
  *idx_add.y.repeats = {g.s2, g.s3};
  *idx_add.y.strides = {g.s3, af::sym::kSymbolOne};
  idx_add.x1 = col.y;
  idx_add.x2 = offset.y;
  auto add_node = g.graph.FindNode("prepass_index_add");
  ASSERT_NE(add_node, nullptr);

  auto il = g.graph.FindNode("indirect_load");
  auto idx_load = g.graph.FindNode("idx_load");
  auto x_load = g.graph.FindNode("x_load");
  ASSERT_NE(il, nullptr);
  ASSERT_NE(idx_load, nullptr);
  ASSERT_NE(x_load, nullptr);
  // 索引表复用 value tensor 存储：值 dtype 至少 4B（fp16 图需提升为 fp32）。
  x_load->outputs[0].attr.dtype = af::DT_FLOAT;
  ASSERT_EQ(af::GraphUtils::ReplaceEdgeSrc(idx_load->GetOutDataAnchor(0), il->GetInDataAnchor(1),
                                           add_node->GetOutDataAnchor(0)),
            af::SUCCESS);
  ASSERT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
  AnnotateSimtTemplate(g.graph);

  SimtIndexPrepassPlan plan;
  ASSERT_EQ(BuildSimtIndexPrepassPlan(*il, plan), af::SUCCESS);
  EXPECT_TRUE(plan.eligible);
  EXPECT_GE(plan.four_byte_slot_count, 1UL);
  EXPECT_LE(plan.four_byte_slot_count, 6UL);
  EXPECT_EQ(plan.mask_slot_count, 0UL);
  EXPECT_LT(plan.result_slot, plan.four_byte_slot_count);
}

TEST(IndirectLoadApiCallTest, BuildSimtIndexPrepassPlanRejectsLoadedIndex) {
  ILTestGraph g("prepass_load", 4, 8, 2, 16);
  BuildSimtPostReduceGraph(g);
  AnnotateSimtTemplate(g.graph);

  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  SimtIndexPrepassPlan plan;
  ASSERT_EQ(BuildSimtIndexPrepassPlan(*il, plan), af::SUCCESS);
  // index 直接来自 GM 装载（数据依赖闭包）：不可预计算，必须回退逐元素路径。
  EXPECT_FALSE(plan.eligible);
}

// [漂移防护] 调度期 stash 与 codegen 期重建各算一次 scratch 需求，两份图副本之间
// 图可能被改写：预留必须覆盖重建需求（等价或更小均可），出现缺口或不可判定时
// 一律拒绝，回退逐元素路径。
TEST(IndirectLoadApiCallTest, SimtIndexPrepassPlanFitsTmpDemandGuardsDrift) {
  SimtIndexPrepassPlan plan;
  plan.eligible = true;
  plan.four_byte_slot_count = 4UL;
  plan.mask_slot_count = 1UL;
  plan.inner_size = af::Symbol(2048);
  const SimtIndexPrepassTmpDemand reserved{true, CalcSimtIndexPrepassTmpBytes(plan)};
  // 一致（无漂移）：允许。
  EXPECT_TRUE(SimtIndexPrepassPlanFitsTmpDemand(plan, reserved));
  // 漂移使链变复杂（调度期少 stash 一个槽）：重建需求超出预留，必须拒绝。
  SimtIndexPrepassPlan drifted = plan;
  drifted.four_byte_slot_count = plan.four_byte_slot_count + 1UL;
  EXPECT_FALSE(SimtIndexPrepassPlanFitsTmpDemand(drifted, reserved));
  // 漂移使链变简单（预留覆盖重建）：安全，允许。
  SimtIndexPrepassPlan simplified = plan;
  simplified.four_byte_slot_count = plan.four_byte_slot_count - 1UL;
  EXPECT_TRUE(SimtIndexPrepassPlanFitsTmpDemand(simplified, reserved));
  // 调度期未 stash 需求（attr 缺失）：回退。
  EXPECT_FALSE(SimtIndexPrepassPlanFitsTmpDemand(plan, SimtIndexPrepassTmpDemand{}));
  // 重建 plan 本身不可行：回退。
  plan.eligible = false;
  EXPECT_FALSE(SimtIndexPrepassPlanFitsTmpDemand(plan, reserved));
}

// 构造 index 链可预计算（尾轴 ramp Arange + 常量加法链）的 SIMT post-reduce 图：
// BuildSimtIndexPrepassPlan 在该图上 eligible，是列分块 stash 判定用例的公共前置。
void BuildSimtPrepassEligibleGraph(ILTestGraph &g) {
  BuildSimtPostReduceGraph(g);

  Arange col("prepass_col");
  col.ir_attr.SetBase(af::Symbol(0));
  col.ir_attr.SetStep(af::Symbol(1));
  col.attr.sched.axis = {g.z2.id, g.z3.id};
  col.y.dtype = af::DT_INT64;
  *col.y.axis = {g.z2.id, g.z3.id};
  *col.y.repeats = {af::Symbol(1), g.s3};
  *col.y.strides = {af::sym::kSymbolZero, af::sym::kSymbolOne};
  ASSERT_NE(g.graph.AddNode(col), nullptr);

  Scalar offset("prepass_offset", g.graph);
  offset.ir_attr.SetValue("16");
  offset.y.dtype = af::DT_INT64;
  ASSERT_NE(g.graph.FindNode("prepass_offset"), nullptr);

  Add idx_add("prepass_index_add");
  g.graph.AddNode(idx_add);
  idx_add.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_add.y.axis = {g.z2.id, g.z3.id};
  *idx_add.y.repeats = {g.s2, g.s3};
  *idx_add.y.strides = {g.s3, af::sym::kSymbolOne};
  idx_add.x1 = col.y;
  idx_add.x2 = offset.y;
  auto add_node = g.graph.FindNode("prepass_index_add");
  ASSERT_NE(add_node, nullptr);
  // index 链计算节点按生产侧 AnnotateSimtTemplateRoles 对 index_region 的标注补角色
  // （非 Load/Store 一律 kSimtInlineTransform），否则 FinalizeLoweringMetadata 的
  // ValidateSimtLoweringNode 报 no scalar evaluator role；Arange/Scalar 天然豁免。
  ASSERT_EQ(SetTemplateRole(add_node, TemplateRole::kSimtInlineTransform), af::SUCCESS);

  auto il = g.graph.FindNode("indirect_load");
  auto idx_load = g.graph.FindNode("idx_load");
  auto x_load = g.graph.FindNode("x_load");
  ASSERT_NE(il, nullptr);
  ASSERT_NE(idx_load, nullptr);
  ASSERT_NE(x_load, nullptr);
  // 索引表复用 value tensor 存储：值 dtype 至少 4B（fp16 图需提升为 fp32）。
  x_load->outputs[0].attr.dtype = af::DT_FLOAT;
  ASSERT_EQ(af::GraphUtils::ReplaceEdgeSrc(idx_load->GetOutDataAnchor(0), il->GetInDataAnchor(1),
                                           add_node->GetOutDataAnchor(0)),
            af::SUCCESS);
  ASSERT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
  AnnotateSimtTemplate(g.graph);
  // post-Reduce 输入链生产节点补 scalar evaluator 角色（与 InitSimtPostReduceSucceeds
  // 的既有补法一致）：FinalizeLoweringMetadata 的 ClassifySimtLoweringNodes 校验
  // post-Reduce 生产链闭包内的计算节点，生产侧由 AnnotateSimtTemplateRoles 标注。
  const auto output_transform = g.graph.FindNode("output_transform");
  ASSERT_NE(output_transform, nullptr);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);
}

// [列分块 × prepass scratch] 边界化列分块把执行行宽切成 col（< 逻辑尾轴 inner）时，
// prepass 的整行对齐前置（CanUseSimtIndexPrepass 按 plan.inner_size 判定 row_aligned）
// 静态不可证，codegen 期必回退 Index() 标量折叠：FinalizeLoweringMetadata 不 stash
// scratch demand——-1 tmp 缺失使发射侧 find(-1L) 即拒（tmp 缺失为安全方向）。
TEST(IndirectLoadApiCallTest, FinalizeLoweringMetadataSkipsPrepassDemandOnShrunkColumnTile) {
  ILTestGraph g("prepass_coltile_shrunk", 4, 8, 2, 16);
  BuildSimtPrepassEligibleGraph(g);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);

  // 前置自检：index 链本身可预计算（否则“未 stash”无法归因于列分块判定）。
  SimtIndexPrepassPlan plan;
  ASSERT_EQ(BuildSimtIndexPrepassPlan(*il, plan), af::SUCCESS);
  ASSERT_TRUE(plan.eligible);

  // 列分块切小（col=4 < 逻辑尾轴 inner=16）：不 stash（tmp 缺失为安全方向）。
  ASSERT_TRUE(af::AttrUtils::SetInt(il->GetOpDesc(), "af.internal.indirect_load.column_tile_inner", 4));
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
  EXPECT_TRUE(metadata_supported);
  const auto demand = GetSimtIndexPrepassTmpDemand(*il);
  EXPECT_FALSE(demand.eligible);
}

// 列块未切小（col == inner）：整行对齐仍可成立，保持 stash。
TEST(IndirectLoadApiCallTest, FinalizeLoweringMetadataStashesPrepassDemandOnUnshrunkColumnTile) {
  ILTestGraph g("prepass_coltile_unshrunk", 4, 8, 2, 16);
  BuildSimtPrepassEligibleGraph(g);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);

  ASSERT_TRUE(af::AttrUtils::SetInt(il->GetOpDesc(), "af.internal.indirect_load.column_tile_inner", 16));
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
  EXPECT_TRUE(metadata_supported);
  const auto demand = GetSimtIndexPrepassTmpDemand(*il);
  EXPECT_TRUE(demand.eligible);
}

// 未标记列分块（普通 SIMT / 整行形态）：stash 行为与修复前一致。
TEST(IndirectLoadApiCallTest, FinalizeLoweringMetadataStashesPrepassDemandWithoutColumnTile) {
  ILTestGraph g("prepass_coltile_absent", 4, 8, 2, 16);
  BuildSimtPrepassEligibleGraph(g);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);

  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
  EXPECT_TRUE(metadata_supported);
  const auto demand = GetSimtIndexPrepassTmpDemand(*il);
  EXPECT_TRUE(demand.eligible);
}

// [span 坐标系] 列分块标记不得改写 policy span：span 必须与 kernel 侧 Index()/
// output_offset 的全局输出坐标分解同构（gather 轴公式值）。span 换用 tile 内列块值
// 时，GetAddress 的 outer = y / output_axis_span 得出非零组号，input_base =
// outer × input_axis_span 越过输入张量边界（aivec 334，rand_fuzz 0002 实测）。
TEST(IndirectLoadApiCallTest, FinalizeLoweringMetadataKeepsGlobalPolicySpansOnColumnTile) {
  ILTestGraph g("policy_coltile_global_span", 4, 8, 2, 16);
  BuildSimtPrepassEligibleGraph(g);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);

  IndirectLoadLoweringMetadata plain;
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  ASSERT_EQ(GetLoweringMetadata(il, plain), af::SUCCESS);
  ASSERT_NE(plain.simt.policy.inner_span, 0ULL);

  // 列分块切小（col=4 < 逻辑尾轴 16）：span 与无列分块逐字段一致（全局语义）。
  ASSERT_TRUE(af::AttrUtils::SetInt(il->GetOpDesc(), "af.internal.indirect_load.column_tile_inner", 4));
  ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
  EXPECT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata tiled;
  ASSERT_EQ(GetLoweringMetadata(il, tiled), af::SUCCESS);
  EXPECT_EQ(tiled.simt.policy.inner_span, plain.simt.policy.inner_span);
  EXPECT_EQ(tiled.simt.policy.output_axis_span, plain.simt.policy.output_axis_span);
  EXPECT_EQ(tiled.simt.policy.input_axis_stride, plain.simt.policy.input_axis_stride);
  EXPECT_EQ(tiled.simt.policy.input_axis_span, plain.simt.policy.input_axis_span);
  // 全局公式值（axis=1 尾轴：inner=1、output_axis_span=16、input_axis_span=8）。
  EXPECT_EQ(tiled.simt.policy.inner_span, 1ULL);
  EXPECT_EQ(tiled.simt.policy.output_axis_span, 16ULL);
  EXPECT_EQ(tiled.simt.policy.input_axis_stride, 1ULL);
  EXPECT_EQ(tiled.simt.policy.input_axis_span, 8ULL);
}

TEST(IndirectLoadApiCallTest, InitSimtPostReduceSucceeds) {
  ILTestGraph g("simt_post");
  BuildSimtPostReduceGraph(g);
  AnnotateSimtTemplate(g.graph);

  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  auto output_transform = g.graph.FindNode("output_transform");
  ASSERT_NE(output_transform, nullptr);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  auto status = call.Init(il_node);
  EXPECT_EQ(status, af::SUCCESS);
}

TEST(IndirectLoadApiCallTest, InitSimtGroupMemberLocalTargetWithoutPostReduceSucceeds) {
  // 组员形态回归：无 post-Reduce + value 直写 UB 局部目标（local target 不伴随 post-Reduce）。
  // ResolveSimtMetadata 的旧双向等价断言（has_post_reduce_ == (local_target_count == 1)）会使
  // 组员（含 fused primary）在 ApiCall::Init 的 ParseAttr 阶段失败——Init 先于 Generate 的
  // 成员跳过执行。断言已与 schedule 侧 ValidateSimtOutputPlan 对齐为单向蕴含。
  ILTestGraph g("simt_group_member");
  BuildSimtPostReduceGraph(g);
  AnnotateSimtTemplate(g.graph);

  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  ASSERT_EQ(SetSimtGroupMember(il_node), af::SUCCESS);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_FALSE(metadata.simt.has_post_reduce);
  ASSERT_EQ(metadata.simt.output_chains.size(), 1UL);
  EXPECT_TRUE(metadata.simt.output_chains[0].local_target);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  EXPECT_EQ(call.Init(il_node), af::SUCCESS);
}

// ======================== SIMT fused group graph（多 gather L2 寄存器归并）=================// 两路
// IndirectLoad（组员形态：value 写 UB 局部目标）→ merge Add → Store → Output。 镜像调度侧 PlanSimtFusedEmission 的 L2
// 标注产物：primary 携带 fused 标记与归并信息， 归并树标 kSimtInlineTransform，Store 标
// kSimtDirectGmBoundary（evaluator 归并结果经 OutputTargets 直写其 GM 目标，跳过独立发射）。

void BuildSimtFusedGroupGraph(ILTestGraph &g, bool shared_reduce_terminal = false) {
  const af::Expression One = af::sym::kSymbolOne;

  Data x0_data("x0", g.graph);
  x0_data.ir_attr.SetIndex(0);
  x0_data.y.dtype = ge::DT_FLOAT16;
  x0_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x0_data.y.axis = {g.z0.id, g.z1.id};
  *x0_data.y.repeats = {g.s0, g.s1};
  *x0_data.y.strides = {g.s1, One};

  Data x1_data("x1", g.graph);
  x1_data.ir_attr.SetIndex(1);
  x1_data.y.dtype = ge::DT_FLOAT16;
  x1_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x1_data.y.axis = {g.z0.id, g.z1.id};
  *x1_data.y.repeats = {g.s0, g.s1};
  *x1_data.y.strides = {g.s1, One};

  Data idx0_data("idx0", g.graph);
  idx0_data.ir_attr.SetIndex(2);
  idx0_data.y.dtype = ge::DT_INT32;
  idx0_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx0_data.y.axis = {g.z2.id, g.z3.id};
  *idx0_data.y.repeats = {g.s2, g.s3};
  *idx0_data.y.strides = {g.s3, One};

  Data idx1_data("idx1", g.graph);
  idx1_data.ir_attr.SetIndex(3);
  idx1_data.y.dtype = ge::DT_INT32;
  idx1_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx1_data.y.axis = {g.z2.id, g.z3.id};
  *idx1_data.y.repeats = {g.s2, g.s3};
  *idx1_data.y.strides = {g.s3, One};

  Load x_load0("x_load0");
  g.graph.AddNode(x_load0);
  x_load0.x = x0_data.y;
  x_load0.y.dtype = ge::DT_FLOAT16;
  x_load0.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load0.y.axis = {g.z0.id, g.z1.id};
  *x_load0.y.repeats = {g.s0, g.s1};
  *x_load0.y.strides = {g.s1, One};

  Load x_load1("x_load1");
  g.graph.AddNode(x_load1);
  x_load1.x = x1_data.y;
  x_load1.y.dtype = ge::DT_FLOAT16;
  x_load1.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load1.y.axis = {g.z0.id, g.z1.id};
  *x_load1.y.repeats = {g.s0, g.s1};
  *x_load1.y.strides = {g.s1, One};

  Load idx_load0("idx_load0");
  g.graph.AddNode(idx_load0);
  idx_load0.x = idx0_data.y;
  idx_load0.y.dtype = ge::DT_INT32;
  idx_load0.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load0.y.axis = {g.z2.id, g.z3.id};
  *idx_load0.y.repeats = {g.s2, g.s3};
  *idx_load0.y.strides = {g.s3, One};

  Load idx_load1("idx_load1");
  g.graph.AddNode(idx_load1);
  idx_load1.x = idx1_data.y;
  idx_load1.y.dtype = ge::DT_INT32;
  idx_load1.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load1.y.axis = {g.z2.id, g.z3.id};
  *idx_load1.y.repeats = {g.s2, g.s3};
  *idx_load1.y.strides = {g.s3, One};

  IndirectLoad il0("indirect_load0");
  g.graph.AddNode(il0);
  il0.x1 = x_load0.y;
  il0.x2 = idx_load0.y;
  il0.ir_attr.SetAxis(1);
  il0.attr.sched.axis = {g.z2.id, g.z3.id};
  *il0.y.axis = {g.z2.id, g.z3.id};
  *il0.y.repeats = {g.s2, g.s3};
  *il0.y.strides = {g.s3, One};

  IndirectLoad il1("indirect_load1");
  g.graph.AddNode(il1);
  il1.x1 = x_load1.y;
  il1.x2 = idx_load1.y;
  il1.ir_attr.SetAxis(1);
  il1.attr.sched.axis = {g.z2.id, g.z3.id};
  *il1.y.axis = {g.z2.id, g.z3.id};
  *il1.y.repeats = {g.s2, g.s3};
  *il1.y.strides = {g.s3, One};

  Add merge_add("merge_add");
  g.graph.AddNode(merge_add);
  merge_add.x1 = il0.y;
  merge_add.x2 = il1.y;
  merge_add.y.dtype = ge::DT_FLOAT16;
  merge_add.attr.sched.axis = {g.z2.id, g.z3.id};
  *merge_add.y.axis = {g.z2.id, g.z3.id};
  *merge_add.y.repeats = {g.s2, g.s3};
  *merge_add.y.strides = {g.s3, One};

  if (shared_reduce_terminal) {
    // 共享 Reduce 终端（形态 2）：fake Reduce（Abs + kComputeReduce，同
    // BuildSimtPostReduceGraph 先例）——post-Reduce 使 primary 行为复位、不可提升，
    // fused 调用经循环体路径发射。
    Abs reduce_sum("reduce_sum");
    g.graph.AddNode(reduce_sum);
    reduce_sum.x = merge_add.y;
    reduce_sum.y.dtype = ge::DT_FLOAT16;
    reduce_sum.attr.sched.axis = {g.z2.id, g.z3.id};
    *reduce_sum.y.axis = {g.z2.id, g.z3.id};
    *reduce_sum.y.repeats = {g.s2, g.s3};
    *reduce_sum.y.strides = {g.s3, One};

    Output y_out("y");
    g.graph.AddNode(y_out);
    y_out.ir_attr.SetIndex(0);
    y_out.x = reduce_sum.y;
    y_out.y.dtype = ge::DT_FLOAT16;
  } else {
    Store store("store");
    g.graph.AddNode(store);
    store.x = merge_add.y;
    store.y.dtype = ge::DT_FLOAT16;
    store.attr.sched.axis = {g.z2.id, g.z3.id};
    *store.y.axis = {g.z2.id, g.z3.id};
    *store.y.repeats = {g.s2, g.s3};
    *store.y.strides = {g.s3, One};

    Output y_out("y");
    g.graph.AddNode(y_out);
    y_out.ir_attr.SetIndex(0);
    y_out.x = store.y;
    y_out.y.dtype = ge::DT_FLOAT16;
  }

  // ----- API attrs -----
  for (const char *name : {"x0", "x1", "idx0", "idx1", "y"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load0", "x_load1", "idx_load0", "idx_load1"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitVector;
  }
  auto merge_add_node = g.graph.FindNode("merge_add");
  merge_add_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
  merge_add_node->attr.api.type = af::ApiType::kAPITypeCompute;
  merge_add_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  auto store_node = g.graph.FindNode("store");
  if (store_node != nullptr) {
    store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
    store_node->attr.api.type = af::ApiType::kAPITypeCompute;
    store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  } else {
    auto reduce_node = g.graph.FindNode("reduce_sum");
    reduce_node->attr.api.compute_type = af::ComputeType::kComputeReduce;
    reduce_node->attr.api.type = af::ApiType::kAPITypeCompute;
    reduce_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  }

  // ----- Axis splitting: merge output axes → z2z3 -----
  auto axes = g.graph.GetAllAxis();
  auto z2_id = axes[2]->id;
  auto z3_id = axes[3]->id;

  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);

  for (auto n : g.graph.GetAllNodes()) {
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load0" || n->GetName() == "x_load1") continue;
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }

  const char *terminal_name = shared_reduce_terminal ? "reduce_sum" : "store";
  for (const char *name : {"indirect_load0", "indirect_load1", "merge_add", terminal_name}) {
    auto n = g.graph.FindNode(name);
    n->attr.sched.loop_axis = z2z3Tb->id;
    n->outputs[0].attr.vectorized_axis = {z2z3t->id};
    n->outputs[0].attr.vectorized_strides = {One};
  }

  // ----- Memory allocation -----
  auto set_gm = [](const af::AscNodePtr &node, ascir::TensorId tensor_id) {
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    node->outputs[0].attr.que.id = af::kIdNone;
  };
  auto set_ub_que = [](const af::AscNodePtr &node, ascir::TensorId tensor_id, ascir::TensorId reuse_id,
                       af::Position position, int64_t que_id) {
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.reuse_id = reuse_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    node->outputs[0].attr.mem.position = position;
    node->outputs[0].attr.que.id = que_id;
    node->outputs[0].attr.que.depth = 2;
    node->outputs[0].attr.que.buf_num = 2;
  };
  set_gm(g.graph.FindNode("x0"), 0);
  set_gm(g.graph.FindNode("x1"), 6);
  set_gm(g.graph.FindNode("idx0"), 3);
  set_gm(g.graph.FindNode("idx1"), 7);
  if (shared_reduce_terminal) {
    set_ub_que(g.graph.FindNode("reduce_sum"), 12, 12, af::Position::kPositionVecOut, 7);
    g.graph.FindNode("reduce_sum")->outputs[0].attr.dtype = ge::DT_FLOAT16;
  } else {
    set_gm(g.graph.FindNode("store"), 2);
  }
  set_ub_que(g.graph.FindNode("x_load0"), 4, 4, af::Position::kPositionVecIn, 1);
  set_ub_que(g.graph.FindNode("idx_load0"), 5, 5, af::Position::kPositionVecIn, 2);
  set_ub_que(g.graph.FindNode("x_load1"), 9, 9, af::Position::kPositionVecIn, 4);
  set_ub_que(g.graph.FindNode("idx_load1"), 10, 10, af::Position::kPositionVecIn, 5);
  set_ub_que(g.graph.FindNode("indirect_load0"), 1, 1, af::Position::kPositionVecOut, 0);
  set_ub_que(g.graph.FindNode("indirect_load1"), 8, 8, af::Position::kPositionVecOut, 3);
  set_ub_que(g.graph.FindNode("merge_add"), 11, 11, af::Position::kPositionVecOut, 6);
  g.graph.FindNode("indirect_load0")->outputs[0].attr.dtype = ge::DT_FLOAT16;
  g.graph.FindNode("indirect_load1")->outputs[0].attr.dtype = ge::DT_FLOAT16;
}

// [fused 双发·embedding 组图] 双 gather embedding（rank2/axis0、步长全符号、idx 尾轴零
// 步长源视图）+ Add 归并 + 单 Store（L2）。与 BuildSimtFusedGroupGraph 的差异：gather 轴
// 0（payload 后缀存在）、idx 源视图尾轴零步长（payload 不变性从 idx_load 源视图证明）、
// idx_load 豁免轴 merge/split（embedding 分类的原始轴号依赖，见单 gather 版根因注释）。
void BuildSimtFusedEmbeddingGraph(ILTestGraph &g) {
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::ops::Zero;

  for (size_t m = 0UL; m < 2UL; ++m) {
    const std::string suffix = std::to_string(m);
    Data x_data(("x" + suffix).c_str(), g.graph);
    x_data.ir_attr.SetIndex(static_cast<int32_t>(m));
    x_data.y.dtype = ge::DT_FLOAT16;
    x_data.attr.sched.axis = {g.z0.id, g.z1.id};
    *x_data.y.axis = {g.z0.id, g.z1.id};
    *x_data.y.repeats = {g.s0, g.s1};
    *x_data.y.strides = {g.s1, One};

    Data idx_data(("idx" + suffix).c_str(), g.graph);
    idx_data.ir_attr.SetIndex(static_cast<int32_t>(2 + m));
    idx_data.y.dtype = ge::DT_INT32;
    idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
    *idx_data.y.axis = {g.z2.id, g.z3.id};
    *idx_data.y.repeats = {g.s2, One};
    *idx_data.y.strides = {One, Zero};

    Load x_load(("x_load" + suffix).c_str());
    g.graph.AddNode(x_load);
    x_load.x = x_data.y;
    x_load.y.dtype = ge::DT_FLOAT16;
    x_load.attr.sched.axis = {g.z0.id, g.z1.id};
    *x_load.y.axis = {g.z0.id, g.z1.id};
    *x_load.y.repeats = {g.s0, g.s1};
    *x_load.y.strides = {g.s1, One};

    Load idx_load(("idx_load" + suffix).c_str());
    g.graph.AddNode(idx_load);
    idx_load.x = idx_data.y;
    idx_load.y.dtype = ge::DT_INT32;
    idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
    *idx_load.y.axis = {g.z2.id, g.z3.id};
    *idx_load.y.repeats = {g.s2, One};
    *idx_load.y.strides = {One, Zero};

    IndirectLoad il(("indirect_load" + suffix).c_str());
    g.graph.AddNode(il);
    il.x1 = x_load.y;
    il.x2 = idx_load.y;
    il.ir_attr.SetAxis(0);
    il.attr.sched.axis = {g.z2.id, g.z3.id};
    *il.y.axis = {g.z2.id, g.z3.id};
    *il.y.repeats = {g.s2, g.s3};
    *il.y.strides = {g.s3, One};
  }

  Add merge_add("merge_add");
  g.graph.AddNode(merge_add);
  // 跨节点接线用 OpDescUtils/CreateOperatorFromNode + AscOpOutput（与 GenerateSimtFused
  // 分支的既有模式一致）；outputs()[0] 返回 AscNodeOutput 不能直接赋给 AscOpInput。
  {
    af::Operator il0_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("indirect_load0"));
    merge_add.x1 = af::AscOpOutput(&il0_op, 0U);
  }
  {
    af::Operator il1_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("indirect_load1"));
    merge_add.x2 = af::AscOpOutput(&il1_op, 0U);
  }
  merge_add.y.dtype = ge::DT_FLOAT16;
  merge_add.attr.sched.axis = {g.z2.id, g.z3.id};
  *merge_add.y.axis = {g.z2.id, g.z3.id};
  *merge_add.y.repeats = {g.s2, g.s3};
  *merge_add.y.strides = {g.s3, One};

  Store store("store");
  g.graph.AddNode(store);
  store.x = merge_add.y;
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.sched.axis = {g.z2.id, g.z3.id};
  *store.y.axis = {g.z2.id, g.z3.id};
  *store.y.repeats = {g.s2, g.s3};
  *store.y.strides = {g.s3, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  y_out.x = store.y;
  y_out.y.dtype = ge::DT_FLOAT16;

  for (const char *name : {"x0", "x1", "idx0", "idx1", "y"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load0", "x_load1", "idx_load0", "idx_load1"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitVector;
  }
  auto merge_add_node = g.graph.FindNode("merge_add");
  merge_add_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
  merge_add_node->attr.api.type = af::ApiType::kAPITypeCompute;
  merge_add_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE2;

  auto z2_id = g.z2.id;
  auto z3_id = g.z3.id;
  auto z2z3 = g.graph.MergeAxis({z2_id, z3_id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);

  for (auto n : g.graph.GetAllNodes()) {
    // idx_load 豁免轴 merge/split：embedding 分类（IsIndexPayloadInvariantFromSources）
    // 按源视图原始轴号（z2/z3）对轴证明 payload 不变性，折叠后 find 失败分类坍塌为
    // kGeneric（单 gather 版根因，与本图同因）；x_load 豁免与其同源。
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load0" || n->GetName() == "x_load1" ||
        n->GetName() == "idx_load0" || n->GetName() == "idx_load1") {
      continue;
    }
    g.graph.ApplyMerge(n, z2z3->id);
    g.graph.ApplySplit(n, z2z3T->id, z2z3t->id);
    g.graph.ApplySplit(n, z2z3TB->id, z2z3Tb->id);
    g.graph.ApplyReorder(n, {z2z3TB->id, z2z3Tb->id, z2z3t->id});
  }

  for (const char *name : {"indirect_load0", "indirect_load1", "merge_add", "store"}) {
    auto n = g.graph.FindNode(name);
    n->attr.sched.loop_axis = z2z3Tb->id;
    n->outputs[0].attr.vectorized_axis = {z2z3t->id};
    n->outputs[0].attr.vectorized_strides = {One};
  }

  auto set_gm = [](const af::AscNodePtr &node, ascir::TensorId tensor_id) {
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
    node->outputs[0].attr.mem.position = af::Position::kPositionGM;
    node->outputs[0].attr.que.id = af::kIdNone;
  };
  auto set_ub_que = [](const af::AscNodePtr &node, ascir::TensorId tensor_id, ascir::TensorId reuse_id,
                       af::Position position, int64_t que_id) {
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.reuse_id = reuse_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    node->outputs[0].attr.mem.position = position;
    node->outputs[0].attr.que.id = que_id;
    node->outputs[0].attr.que.depth = 2;
    node->outputs[0].attr.que.buf_num = 2;
  };
  set_gm(g.graph.FindNode("x0"), 0);
  set_gm(g.graph.FindNode("x1"), 6);
  set_gm(g.graph.FindNode("idx0"), 3);
  set_gm(g.graph.FindNode("idx1"), 7);
  set_gm(g.graph.FindNode("store"), 2);
  set_ub_que(g.graph.FindNode("x_load0"), 4, 4, af::Position::kPositionVecIn, 1);
  set_ub_que(g.graph.FindNode("idx_load0"), 5, 5, af::Position::kPositionVecIn, 2);
  set_ub_que(g.graph.FindNode("x_load1"), 9, 9, af::Position::kPositionVecIn, 4);
  set_ub_que(g.graph.FindNode("idx_load1"), 10, 10, af::Position::kPositionVecIn, 5);
  set_ub_que(g.graph.FindNode("indirect_load0"), 1, 1, af::Position::kPositionVecOut, 0);
  set_ub_que(g.graph.FindNode("indirect_load1"), 8, 8, af::Position::kPositionVecOut, 3);
  set_ub_que(g.graph.FindNode("merge_add"), 11, 11, af::Position::kPositionVecOut, 6);
  g.graph.FindNode("indirect_load0")->outputs[0].attr.dtype = ge::DT_FLOAT16;
  g.graph.FindNode("indirect_load1")->outputs[0].attr.dtype = ge::DT_FLOAT16;
}

// 融合组 merge 信息落定：调度侧在成员 lowering 元数据终态后总会补 policy UB 预留
// （UpdateSimtFusedPolicyUbReserve），codegen 的 policy TBuf 契约以它兜底——夹具同法。
af::Status SetFusedMergeInfoWithPolicyReserve(const ILTestGraph &g, const af::AscNodePtr &primary,
                                              const SimtFusedMergeInfo &merge_info) {
  if (SetSimtFusedMergeInfo(primary, merge_info) != af::SUCCESS) {
    return af::FAILED;
  }
  return ascgen_utils::indirect_load::UpdateSimtFusedPolicyUbReserve(g.graph, primary);
}

// L2 寄存器归并形态的融合组 merge 信息（归并树 merge_add + Store 终端 store）连同 policy UB 预留。
af::Status SetL2FusedMergeInfo(const ILTestGraph &g, const af::AscNodePtr &primary) {
  SimtFusedMergeInfo merge_info;
  merge_info.register_merge = true;
  merge_info.merge_node_names = {"merge_add"};
  merge_info.merge_store_names = {"store"};
  return SetFusedMergeInfoWithPolicyReserve(g, primary, merge_info);
}

// [UB 中转] 融合组发射特征：policy 在前导段落 TBuf（向量侧、每 kernel 一次），FusedCtx 只携带
// __ubuf__ 指针，FusedEval 带提升字段参数。MakePolicy 不得出现在 FusedEval 体内（每元素重算
// magic/shift 是 354 的根因）。本文件的小形态组按栈帧阈值判为不开 volatile（生成文本与引入阈值前
// 相同，见 SimtFusedNeedVolatilePolicy）。
void ExpectFusedUbTransitEmission(const std::string &generated, const std::string &preamble) {
  EXPECT_NE(preamble.find("AscendC::TBuf<AscendC::TPosition::VECCALC> fused_pol_tbuf"), std::string::npos);
  EXPECT_NE(preamble.find("::MakePolicy({"), std::string::npos);
  EXPECT_NE(preamble.find("AscendC::Internal::IndirectLoadSimtStorePolicyUb("), std::string::npos);
  EXPECT_NE(generated.find("// simt fused policy volatile: 0"), std::string::npos)
      << "small fused groups stay below the SIMT stack budget and must not pay the volatile re-read.";
  EXPECT_NE(generated.find("__ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase0>::Policy "
                           "*policy0;"),
            std::string::npos);
  EXPECT_EQ(generated.find("::Policy policy0;"), std::string::npos) << "policy must not be passed by value";
  EXPECT_NE(generated.find("fctx.policy0 = (__ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase0>"
                           "::Policy *)fused_pol_ub"),
            std::string::npos);
  EXPECT_NE(generated.find("h.input_axis_stride0 = context.policy0->input_axis_stride;"), std::string::npos);
  EXPECT_NE(generated.find("OutputPack FusedEval(OffsetType output_index, const FusedCtx& context, "
                           "const HoistedPolicy &hoisted)"),
            std::string::npos);
  // 分层共享：层1 坐标分解 + 层3 input_base——递归族走 Coords 入口、structured 三档走 OuterInner 入口，
  // 按成员策略二选一；整链 GetAddressUb 不得再出现。
  const auto has = [&generated](const char *text) { return generated.find(text) != std::string::npos; };
  const bool recursive_staged = has("IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)") &&
                                has("IndirectLoadSimtInputBaseFromCoordsUb(context.policy0, coords0)");
  const bool structured_staged = has("IndirectLoadSimtDecomposeOuterInnerUb(context.policy0, output_index)") &&
                                 has("IndirectLoadSimtInputBaseFromOuterInnerUb(context.policy0, coords0)");
  EXPECT_TRUE(recursive_staged || structured_staged) << "fused group must decode through the staged entries";
  EXPECT_FALSE(has("IndirectLoadSimtGetAddressUb(context.policy"));
  const auto fused_eval_pos = generated.find("OutputPack FusedEval(OffsetType output_index, const FusedCtx& context");
  ASSERT_NE(fused_eval_pos, std::string::npos);
  const auto eval_body_end = generated.find("__simt_callee__ __aicore__ inline static void Store");
  ASSERT_NE(eval_body_end, std::string::npos);
  EXPECT_EQ(generated.substr(fused_eval_pos, eval_body_end - fused_eval_pos).find("MakePolicy"), std::string::npos)
      << "MakePolicy must NOT appear inside FusedEval body (per-element magic computation is the 354 root cause)";
}

// embedding 形态的 fused 组标注：per-member 逻辑视图（index dense 全步长——payload
// 不变性从 idx_load 源视图尾轴零步长证明，与单 gather AnnotateSimtEmbeddingTemplate
// 同口径）、L2 角色与 merge_info（register_merge + 单 store）。
void AnnotateSimtFusedEmbeddingTemplate(ILTestGraph &g) {
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  const auto axes = g.graph.GetAllAxis();
  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {g.graph.FindAxis(axes[0]->id)->size, g.graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {g.graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.index.strides = {g.graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {g.graph.FindAxis(axes[3]->id)->size, One};

  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto il = g.graph.FindNode(name);
    ASSERT_NE(il, nullptr);
    ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
    ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
    TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
    ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);
    ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
    ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
    ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(std::string(name).replace(0, 13, "x_load").c_str()),
                              TemplateRole::kSimtInputBoundary),
              af::SUCCESS);
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(std::string(name).replace(0, 13, "idx_load").c_str()),
                              TemplateRole::kSimtDirectGmBoundary),
              af::SUCCESS);
    ASSERT_EQ(SetSimtGroupMember(il), af::SUCCESS);
    bool metadata_supported = false;
    ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
    ASSERT_TRUE(metadata_supported);
    ascgen_utils::indirect_load::IndirectLoadLoweringMetadata metadata;
    ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il, metadata), af::SUCCESS);
    ASSERT_EQ(metadata.simt.policy.policy, ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding)
        << "fused member must classify as kEmbedding for the dual-emission gate.";
  }
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("merge_add"), TemplateRole::kSimtInlineTransform), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("store"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  auto primary = g.graph.FindNode("indirect_load0");
  ASSERT_EQ(SetSimtFusedPrimary(primary, {"indirect_load0", "indirect_load1"}), af::SUCCESS);
  ASSERT_EQ(SetL2FusedMergeInfo(g, primary), af::SUCCESS);
}

void AnnotateSimtFusedGroupTemplate(ILTestGraph &g) {
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  const auto axes = g.graph.GetAllAxis();
  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {g.graph.FindAxis(axes[0]->id)->size, g.graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {g.graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.index.strides = {g.graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {g.graph.FindAxis(axes[3]->id)->size, One};

  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto il = g.graph.FindNode(name);
    ASSERT_NE(il, nullptr);
    ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
    ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
    TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
    ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);
    ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
    ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
    ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
  }
  // L2 角色标注（镜像调度侧 PlanSimtFusedEmission/ApplyGraphPassGroup 的产物）。
  for (const char *name : {"x_load0", "x_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  }
  for (const char *name : {"idx_load0", "idx_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("merge_add"), TemplateRole::kSimtInlineTransform), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("store"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  // 组员标记 + 成员形态 lowering 元数据（value 写 UB 局部目标）。
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto il = g.graph.FindNode(name);
    ASSERT_EQ(SetSimtGroupMember(il), af::SUCCESS);
    bool metadata_supported = false;
    ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
    ASSERT_TRUE(metadata_supported);
  }
  // fused 发射标记 + L2 归并信息（primary 携带全组成员名、归并树与 Store 终端名）。
  auto primary = g.graph.FindNode("indirect_load0");
  ASSERT_EQ(SetSimtFusedPrimary(primary, {"indirect_load0", "indirect_load1"}), af::SUCCESS);
  ASSERT_EQ(SetL2FusedMergeInfo(g, primary), af::SUCCESS);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtFusedRegisterMergeWithDirectGmStore) {
  ILTestGraph g("simt_fused_group");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedGroupTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  // 直写补全稠密目标视图（真实流程由 op-desc 先行填充）：register_merge 分支对目标
  // 视图元数据非空/等长有显式断言；稠密视图经目标寻址退化为 output_index，产物不变。
  store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  store_node->outputs[0].attr.strides = {g.s3, One};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  // fused 发射按 tensor id 取各成员 input 指针与 value/UB 目标，逐个注册。
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  const auto il1 = g.graph.FindNode("indirect_load1");
  ASSERT_NE(il1, nullptr);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il0), af::SUCCESS);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il1), af::SUCCESS);
  std::string preamble;
  ASSERT_EQ(call.GenerateHoistedPreamble(tpipe, {outer_tb}, preamble), af::SUCCESS);
  const auto owner = ascir_param::GetIndirectLoadNodeParams(il0);
  const auto member = ascir_param::GetIndirectLoadNodeParams(il1);
  ASSERT_NE(owner, nullptr);
  ASSERT_NE(member, nullptr);
  EXPECT_TRUE(owner->calls.empty());
  EXPECT_TRUE(member->owner.empty());

  std::string generated;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);
  ASSERT_EQ(owner->calls.size(), 1U);
  const auto thread_cap = owner->calls.front().max_thread_tier;
  ASSERT_GT(thread_cap, 0U);
  EXPECT_NE(generated.find("kMaxThreadTier = " + std::to_string(thread_cap) + "U"), std::string::npos);
  EXPECT_EQ(owner->calls.front().fused_members.size(), 2U);
  EXPECT_FALSE(owner->calls.front().writes_ub);
  EXPECT_EQ(member->owner, "indirect_load0");
  EXPECT_TRUE(member->calls.empty());

  // L2 融合发射头：单 evaluator（seq-V1）+ 寄存器归并。
  EXPECT_NE(generated.find("// IndirectLoad SIMT Fused (seq-V1: single evaluator, serial loads, 2 paths, register "
                           "merge)"),
            std::string::npos);
  // FusedCtx：N 路 input 指针 + policy 的 __ubuf__ 指针（policy 数据落 TBuf）。
  EXPECT_NE(generated.find("struct FusedCtx"), std::string::npos);
  EXPECT_NE(generated.find("__gm__ half *in0;"), std::string::npos);
  EXPECT_NE(generated.find("__gm__ half *in1;"), std::string::npos);
  // Store 终端经 OutputTargets 直写 GM（merge_store_names → out0；Store 自身跳过独立发射）。
  EXPECT_NE(generated.find("struct OutputTargets { __gm__ half *out0; };"), std::string::npos);
  // [UB 中转] policy 落 TBuf、ctx 携带 __ubuf__ 指针、FusedEval 带提升字段；MakePolicy 只在前导段。
  ExpectFusedUbTransitEmission(generated, preamble);
  // 逐成员 index 链求值 + 整链解码寻址 + GM load（关键寻址表达式）。
  EXPECT_NE(generated.find("value0 = context.in0[input_offset0];"), std::string::npos);
  EXPECT_NE(generated.find("value1 = context.in1[input_offset"), std::string::npos);
  // L2 寄存器归并：merge_add 以 value0/value1 为种子折叠，结果写 OutputPack 并直写 GM。
  EXPECT_NE(generated.find("out.out0 = "), std::string::npos);
  EXPECT_NE(generated.find("t.out0[output_index] = o.out0;"), std::string::npos);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx"), std::string::npos);
}

// [fused 双发] 动态 shape embedding 组（rank2/axis0、步长全符号、L2 寄存器归并单链）：
// fused 全链路原先恒 u64（all_offset_uint32 对动态恒 false），且 FusedEval 每元素经
// policy.GetAddress 的 u64 算术滞留热循环、线程档被 64 位门槛封顶 1024。双发后：
// FusedCase/Ctx/Body 按宽度成套发射（u64/u32），运行期 guard（逐成员 input/index +
// 共享 output 的元素总数 ≤ INT32_MAX）现场选宽，u32 变体恢复 2048 线程档。
// [strided GM 目标寻址] cat 等非连续输出视图（目标行距 != 逻辑稠密行距，repeats 与逻辑
// 尺寸一致）的 register_merge 融合发射：Store 不再按 flat output_index 连续写，而是经
// BuildSimtStoreTargetOffsetExpr 按目标 strides/offset 坐标分解寻址——修复行号漂移。
TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtFusedRegisterMergeWithStridedGmStore) {
  ILTestGraph g("simt_fused_group_strided");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedGroupTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  // cat 等非连续输出：目标行距 = 2×逻辑稠密行距，repeats 与逻辑 sizes 保持一致
  // （节点 wrapper 的输出视图在 AddNode 时快照，需在此直接补全目标视图元数据）。
  store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  store_node->outputs[0].attr.strides = {g.s3 + g.s3, One};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string generated;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);

  // 融合发射仍走 register_merge（FusedBody/直写 GM 目标）。
  EXPECT_NE(generated.find("struct OutputTargets { __gm__ half *out0; };"), std::string::npos);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx"), std::string::npos);
  // flat 连续写不再出现——非连续目标丢失行距的旧行为已消除。
  EXPECT_EQ(generated.find("t.out0[output_index] = o.out0;"), std::string::npos);
  // Store 按目标 strides 坐标分解寻址：外轴坐标 × 目标行距 + 尾轴坐标——乘积形式
  // 证明行距因子确实参与寻址（非坐标裸加）。
  EXPECT_NE(generated.find("t.out0[store_coord_0 * "), std::string::npos);
  EXPECT_NE(generated.find("store_coord_1"), std::string::npos);
  EXPECT_EQ(generated.find("t.out0[output_index] = o.out0;"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtFusedEmbeddingDualOffsetBodies) {
  ILTestGraph g("simt_fused_embedding_dynamic");
  BuildSimtFusedEmbeddingGraph(g);
  AnnotateSimtFusedEmbeddingTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto dual_store_node = g.graph.FindNode("store");
  ASSERT_NE(dual_store_node, nullptr);
  // [strided GM 目标寻址] 节点 wrapper 的输出视图在 AddNode 时快照，fixture 的端口
  // 写不达快照——直写补全稠密目标视图（repeats/strides）：register_merge 分支对目标
  // 视图元数据非空/等长有显式断言（真实流程该视图由 op-desc 先行填充，非空），缺字段
  // 会在构建处显性失败。
  dual_store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  dual_store_node->outputs[0].attr.strides = {g.s3, One};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string generated;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);

  // [P0 回归护栏·L2 版] 声明恰好一次、括号配平、无双 &&/悬空 &&——历史 P0：归并链
  // 循环头缀 && 与成员循环尾缀 && 叠加产生 " && && "，且链项与 output 项间缺运算符
  // ")( "；find 存在性断言拦不住。
  {
    const std::string decl = "indirect_load_simt_fused_use_u32 = ";
    size_t count = 0UL;
    for (size_t pos = generated.find(decl); pos != std::string::npos; pos = generated.find(decl, pos + decl.size())) {
      ++count;
    }
    ASSERT_EQ(count, 1UL) << "the fused guard declaration must be emitted exactly once.";
    const auto line_begin = generated.find(decl);
    const auto line_end = generated.find(';', line_begin);
    ASSERT_NE(line_end, std::string::npos);
    const std::string expr = generated.substr(line_begin, line_end - line_begin);
    EXPECT_EQ(std::count(expr.begin(), expr.end(), '('), std::count(expr.begin(), expr.end(), ')'))
        << "the fused guard expression must be paren-balanced.";
    EXPECT_EQ(generated.find("&& &&"), std::string::npos)
        << "the fused guard must not contain duplicated && separators.";
    EXPECT_NE(expr.compare(expr.size() - 4U, 4U, " && "), 0)
        << "the fused guard must not end with a dangling && separator.";
  }

  // 双发：u64/u32 两套 FusedBody/FusedCtx 均存在。
  EXPECT_NE(generated.find("struct FusedBody_u64 {"), std::string::npos)
      << "dual emission must define the uint64 fused body.";
  EXPECT_NE(generated.find("struct FusedBody_u32 {"), std::string::npos)
      << "dual emission must define the uint32 fused body.";
  EXPECT_NE(generated.find("FusedCtx_u32 fctx_u32 = {"), std::string::npos)
      << "the uint32 fused context must be initialized.";
  // 运行期 guard：逐成员视图 + 共享输出的元素总数 ≤ INT32_MAX。
  EXPECT_NE(generated.find("indirect_load_simt_fused_use_u32"), std::string::npos)
      << "fused offset width must be picked at runtime.";
  EXPECT_NE(generated.find("<= 0x7FFFFFFFULL"), std::string::npos)
      << "the runtime guard must bound every view by INT32_MAX.";
  // 调用点两套实例。
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody_u32>(ftgt_u32, fctx_u32"), std::string::npos);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody_u64>(ftgt_u64, fctx_u64"), std::string::npos);
  // [P2c 口径] 线程档：u64 变体的 1024 封顶与 u32 变体取 min(调度档, 原值)。当前
  // demand 模型下 IL 融合组结构项 ≥ 33 ⟹ 调度档 ≤ 512 < 1024，两分支恒等（无实际
  // 约束，防御语义）——不断言具体档位，仅断言两套 body 均发射合法枚举。
  const auto u32_body_pos = generated.find("struct FusedBody_u32 {");
  const auto u32_tier_pos = generated.find("kMaxThreadTier = ", u32_body_pos);
  ASSERT_NE(u32_tier_pos, std::string::npos);
  const auto u64_body_pos = generated.find("struct FusedBody_u64 {");
  ASSERT_NE(u64_body_pos, std::string::npos);
  const auto u64_tier_pos = generated.find("kMaxThreadTier = ", u64_body_pos);
  ASSERT_NE(u64_tier_pos, std::string::npos);
}

// [strided GM 目标寻址×fused 双发] 动态 embedding 组（kEmbedding rank2/axis0、步长全
// 符号）+ register_merge + 非连续输出目标的组合：双发门控只看成员策略/视图，store 目标
// 布局不影响变体发射——u64 与 u32 两套 FusedBody 的 Store 均须按目标 strides 坐标分解
// 寻址（行距乘积形式），flat 连续写在任何变体中都不得出现。
TEST_F(IndirectLoadConstructFromNodesTest, SimtFusedDualOffsetKeepsStridedStoreInBothVariants) {
  ILTestGraph g("simt_fused_embedding_dynamic_strided");
  BuildSimtFusedEmbeddingGraph(g);
  AnnotateSimtFusedEmbeddingTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  // 目标行距 = 2×逻辑稠密行距，repeats 与逻辑 sizes 保持一致（节点 wrapper 的输出视图
  // 在 AddNode 时快照，需在此直接补全目标视图元数据）。
  store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  store_node->outputs[0].attr.strides = {g.s3 + g.s3, One};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string generated;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);

  // 双发基线：u64/u32 两套 body 均发射（strided 目标不改变双发门控）。
  const auto u64_body_pos = generated.find("struct FusedBody_u64 {");
  ASSERT_NE(u64_body_pos, std::string::npos) << "dual emission must define the uint64 fused body.";
  const auto u32_body_pos = generated.find("struct FusedBody_u32 {");
  ASSERT_NE(u32_body_pos, std::string::npos) << "dual emission must define the uint32 fused body.";
  ASSERT_LT(u64_body_pos, u32_body_pos);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody_u32>(ftgt_u32, fctx_u32"), std::string::npos);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody_u64>(ftgt_u64, fctx_u64"), std::string::npos);
  // flat 连续写在两套变体中都不出现。
  EXPECT_EQ(generated.find("t.out0[output_index] = o.out0;"), std::string::npos);
  // u64 变体 Store：坐标 × 目标行距 + 尾轴坐标（乘积形式证明行距因子参与寻址）。
  const auto u64_store_pos = generated.find("t.out0[store_coord_0 * ", u64_body_pos);
  ASSERT_NE(u64_store_pos, std::string::npos) << "u64 variant store must address by target strides.";
  EXPECT_LT(u64_store_pos, u32_body_pos);
  const auto u64_inner_pos = generated.find("store_coord_1", u64_store_pos);
  ASSERT_NE(u64_inner_pos, std::string::npos);
  EXPECT_LT(u64_inner_pos, u32_body_pos);
  // u32 变体 Store：同构坐标分解（变体宽度独立 cast，store_coord 命名不跨变体冲突）。
  const auto u32_store_pos = generated.find("t.out0[store_coord_0 * ", u32_body_pos);
  ASSERT_NE(u32_store_pos, std::string::npos) << "u32 variant store must address by target strides.";
  EXPECT_NE(generated.find("store_coord_1", u32_store_pos), std::string::npos);
  // u32 变体 Store 坐标分解：被积元按 wide_type 提升，UintDiv 三实参同型——裸 output_index 为
  // uint32，与 uint64 magic/shift 混参则生成 kernel 编译失败（deduced conflicting types）。
  const std::string u32_store_body = generated.substr(u32_body_pos);
  EXPECT_NE(u32_store_body.find("Simt::UintDiv(static_cast<uint64_t>(output_index), context.rt_div_magic_"),
            std::string::npos)
      << "u32 variant must promote the dividend before UintDiv.";
  EXPECT_EQ(u32_store_body.find("Simt::UintDiv(output_index,"), std::string::npos)
      << "u32 variant must not feed the raw uint32 output_index into the uint64 magic/shift fields.";
}

// [strided GM 目标寻址·检视意见] register_merge 的 Store 目标视图元数据缺失/秩不一致
// 时 Generate 显式失败（构建处断言）：BuildSimtStoreTargetOffsetExpr 对空/失配视图会
// 静默回退 flat output_index——对 strided 目标即修复前的错位形态；跨度 guard 按
// target_sizes.size() 索引 target_strides，失配是 host 侧越界。真实流程该视图由
// op-desc 先行填充（非空），缺失即上游异常——显性暴露而非静默错算。
TEST_F(IndirectLoadConstructFromNodesTest, SimtFusedRegisterMergeRejectsMissingStoreTargetMetadata) {
  ILTestGraph g("simt_fused_group_missing_store_meta");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedGroupTemplate(g);
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  store_node->outputs[0].attr.repeats = {};
  store_node->outputs[0].attr.strides = {};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }
  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);

  std::string generated;
  EXPECT_NE(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS)
      << "missing store target metadata must fail explicitly, not silently fall back to flat addressing.";
}

// [strided GM 目标寻址·检视意见] target_strides 与 target_sizes 不等长（秩不一致）：
// 跨度 guard 按 sizes.size() 索引 strides 是 host 侧越界——构建处断言拒绝。
TEST_F(IndirectLoadConstructFromNodesTest, SimtFusedRegisterMergeRejectsRankInconsistentStoreTargetMetadata) {
  ILTestGraph g("simt_fused_group_rank_inconsistent_store_meta");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedGroupTemplate(g);
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  store_node->outputs[0].attr.strides = {g.s3};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }
  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);

  std::string generated;
  EXPECT_NE(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS)
      << "rank-inconsistent store target metadata must fail explicitly instead of indexing out of bounds.";
}

// [fused 双发·非 eligible 回归] 既有 axis=1 尾轴 gather 组图（kStrided/kRecursive 成员）
// 不满足 embedding 门控：维持单宽度 FusedBody（无后缀、无 use_u32）——非 eligible 形态
// 的产物与历史一致，防止双发改动越界影响已验证路径。
TEST_F(IndirectLoadConstructFromNodesTest, SimtFusedNonEmbeddingKeepsSingleOffsetBody) {
  ILTestGraph g("simt_fused_group_single");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedGroupTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  // 直写补全稠密目标视图（真实流程由 op-desc 先行填充）：register_merge 分支对目标
  // 视图元数据非空/等长有显式断言；稠密视图经目标寻址退化为 output_index，产物不变。
  store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  store_node->outputs[0].attr.strides = {g.s3, One};

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }

  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string generated;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);
  EXPECT_EQ(generated.find("FusedBody_u32"), std::string::npos) << "non-embedding fused groups must not dual emit.";
  EXPECT_EQ(generated.find("indirect_load_simt_fused_use_u32"), std::string::npos)
      << "non-embedding fused groups must keep the single-width call.";
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx"), std::string::npos);
}

// L3（UB 归并）标注：register_merge=false 时归并链作为扇出分支向量代码（无核内归并树
// 与 Store 终端名，PlanSimtFusedEmission 判非寄存器归并即提前返回），成员 value 写各自
// UB 局部目标。成员侧标注（index 链 GM 直读 + input 边界 + 组员标记 + lowering 元数据）
// 与 L2 一致（组员元数据只含本路 index 链，与归并档位无关）。
void AnnotateSimtFusedUbMergeGroupTemplate(ILTestGraph &g) {
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  const auto axes = g.graph.GetAllAxis();
  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {g.graph.FindAxis(axes[0]->id)->size, g.graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {g.graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.index.strides = {g.graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {g.graph.FindAxis(axes[3]->id)->size, One};

  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto il = g.graph.FindNode(name);
    ASSERT_NE(il, nullptr);
    ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
    ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
    TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
    ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);
    ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
    ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
    ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
  }
  for (const char *name : {"x_load0", "x_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  }
  for (const char *name : {"idx_load0", "idx_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    auto il = g.graph.FindNode(name);
    ASSERT_EQ(SetSimtGroupMember(il), af::SUCCESS);
    bool metadata_supported = false;
    ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
    ASSERT_TRUE(metadata_supported);
  }
  auto primary = g.graph.FindNode("indirect_load0");
  ASSERT_EQ(SetSimtFusedPrimary(primary, {"indirect_load0", "indirect_load1"}), af::SUCCESS);
  SimtFusedMergeInfo merge_info;
  merge_info.member_count = 2U;
  ASSERT_EQ(SetFusedMergeInfoWithPolicyReserve(g, primary, merge_info), af::SUCCESS);
}

class IndirectLoadSimtFusedUbMergeTest : public IndirectLoadConstructFromNodesTest {
 protected:
  // 生成 L3 融合发射并返回 Store 静态方法体区段（Store 签名至 Phase 4 的 ftgt 初始化之间，
  // 该区段内不得出现 tiling 数据指针引用——t 在静态方法作用域不可见）。
  std::string GenerateUbMergeStoreSection(ILTestGraph &g, std::string &generated,
                                          const std::function<void(ILTestGraph &)> &before_add_tensor = {}) {
    AnnotateSimtFusedUbMergeGroupTemplate(g);
    auto il0 = g.graph.FindNode("indirect_load0");
    EXPECT_NE(il0, nullptr);
    Tiler tiler;
    SetupTiler(g.graph, tiler);
    TPipe tpipe("tpipe", tiler);
    tpipe.CollectQues(g.graph);
    // 视图注入放在 Init 之前：value tensor 的视图由模板 logical view stamp 而来，
    // 仅改节点 attr 不足以影响 helper（见 padded 输入用例的重 stamp 说明）。
    if (before_add_tensor) {
      before_add_tensor(g);
    }

    IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
    EXPECT_EQ(call.Init(il0), af::SUCCESS);
    ApiTensor x1, x2;
    x1.id = il0->inputs[0].attr.mem.tensor_id;
    x2.id = il0->inputs[1].attr.mem.tensor_id;
    call.inputs.push_back(&x1);
    call.inputs.push_back(&x2);
    for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
      const auto node = g.graph.FindNode(name);
      EXPECT_NE(node, nullptr);
      tpipe.AddTensor(*node->outputs()[0]);
    }

    ascir::AxisId outer_tb = af::kIdNone;
    for (const auto &axis : g.graph.GetAllAxis()) {
      if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
    }
    EXPECT_NE(outer_tb, af::kIdNone);
    EXPECT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);

    const auto store_pos = generated.find("__simt_callee__ __aicore__ inline static void Store");
    const auto ftgt_pos = generated.find("FusedBody::OutputTargets ftgt = {");
    EXPECT_NE(store_pos, std::string::npos);
    EXPECT_NE(ftgt_pos, std::string::npos);
    EXPECT_LT(store_pos, ftgt_pos);
    // 空区段守卫：任一未命中（或逆序）时返回空串——本 helper 非 void（ASSERT_* 的
    // return; 不可编译），调用方 ASSERT_FALSE(empty()) 干净失败；避免 substr 抛
    // out_of_range（store_pos 为 npos）或按溢出 count 截获错误区段（ftgt_pos 为 npos）。
    if (store_pos == std::string::npos || ftgt_pos == std::string::npos || store_pos >= ftgt_pos) {
      return {};
    }
    return generated.substr(store_pos, ftgt_pos - store_pos);
  }
};

TEST_F(IndirectLoadSimtFusedUbMergeTest, GeneratesUbMergeStoreRowWidthViaContextRuntimeSize) {
  // 动态 shape（s0~s3 符号尺寸）：Store 行宽（output inner size）为运行期符号尺寸
  // （t->sN，tiling 数据指针 t 在 FusedBody 静态方法作用域不可见），必须经 FusedCtx 的
  // rt_size_N 字段传入，否则设备侧编译报 t 未声明（与单 gather 动态 shape 同根因）。
  ILTestGraph g("simt_fused_ub_merge_dynamic");
  BuildSimtFusedGroupGraph(g);
  std::string generated;
  const std::string store_section = GenerateUbMergeStoreSection(g, generated);
  ASSERT_FALSE(store_section.empty());

  // L3 融合发射头：单 evaluator（seq-V1）+ UB 归并。
  EXPECT_NE(generated.find("// IndirectLoad SIMT Fused (seq-V1: single evaluator, serial loads, 2 paths, UB merge)"),
            std::string::npos);
  // L3 OutputTargets：成员 value 的 UB 局部目标；FusedEval 仅逐成员取值（无核内归并树）。
  EXPECT_NE(generated.find("struct OutputTargets { __ubuf__ half *val0; __ubuf__ half *val1; };"), std::string::npos);
  EXPECT_NE(generated.find("out.v0 = value0;"), std::string::npos);
  EXPECT_NE(generated.find("out.v1 = value1;"), std::string::npos);
  EXPECT_EQ(generated.find("out.out0 = "), std::string::npos);
  // 无 post-Reduce 的 L3 成员（value 视图紧凑，row stride == inner）：Store 行距退化
  // 为 local_index，不为运行期行宽生成除模/magic（对齐公式仅 post-Reduce 形态使用）。
  EXPECT_EQ(generated.find("uint64_t rt_size_"), std::string::npos);
  EXPECT_EQ(generated.find("IndirectLoadGetUintDivMagicAndShift"), std::string::npos);
  // Store 行距按成员 value 视图生成：紧凑视图退化为 local_index，不再固定 SizeAlign。
  EXPECT_NE(store_section.find("t.val0[local_index] = o.v0;"), std::string::npos);
  EXPECT_NE(store_section.find("t.val1[local_index] = o.v1;"), std::string::npos);
  EXPECT_EQ(store_section.find("KernelUtils::SizeAlign("), std::string::npos);
  EXPECT_EQ(store_section.find("t->"), std::string::npos);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx"), std::string::npos);
}

TEST_F(IndirectLoadSimtFusedUbMergeTest, GeneratesUbMergeStoreRowWidthViaContextRuntimeSizeWithSharedReduce) {
  // 共享 Reduce 终端（形态 2）+ 动态 shape：成员 value 由 Reduce 按
  // SizeAlign(inner, 32B/dtype) 行消费，Store 必须回退旧对齐公式，运行期行宽经
  // FusedCtx 的 rt_size_N 传入（除模走 magic/shift），与 index prepass 表行宽一致。
  ILTestGraph g("simt_fused_ub_merge_dynamic_reduce");
  BuildSimtFusedGroupGraph(g, true);
  std::string generated;
  const std::string store_section = GenerateUbMergeStoreSection(g, generated);
  ASSERT_FALSE(store_section.empty());

  EXPECT_NE(generated.find("uint64_t rt_size_"), std::string::npos);
  EXPECT_NE(generated.find("uint64_t rt_div_magic_"), std::string::npos);
  EXPECT_NE(generated.find("IndirectLoadGetUintDivMagicAndShift"), std::string::npos);
  EXPECT_NE(store_section.find("local_index / ("), std::string::npos);
  EXPECT_NE(store_section.find("KernelUtils::SizeAlign("), std::string::npos);
  // FusedBody 静态方法作用域内不得直接引用 tiling 数据指针。
  EXPECT_EQ(store_section.find("t->"), std::string::npos);
}

TEST_F(IndirectLoadSimtFusedUbMergeTest, KeepsUbMergeStoreRowWidthConstInlineForStaticShape) {
  // 静态 shape：Store 行宽为编译期常量直接内联（uint32/uint64 偏移仅差 static_cast 包装），
  // 注册表为空——不新增 FusedCtx 运行期尺寸字段，与既有静态路径产物一致。
  ILTestGraph g("simt_fused_ub_merge_static", 8L, 64L, 4L, 16L);
  BuildSimtFusedGroupGraph(g);
  std::string generated;
  const std::string store_section = GenerateUbMergeStoreSection(g, generated);
  ASSERT_FALSE(store_section.empty());

  EXPECT_NE(generated.find("// IndirectLoad SIMT Fused (seq-V1: single evaluator, serial loads, 2 paths, UB merge)"),
            std::string::npos);
  // 静态 shape 且成员 value 视图紧凑（inner=16，row stride == inner）：写回索引退化为
  // local_index，不产生除模/对齐补齐；注册表为空。
  EXPECT_NE(store_section.find("t.val0[local_index] = o.v0;"), std::string::npos);
  EXPECT_NE(store_section.find("t.val1[local_index] = o.v1;"), std::string::npos);
  EXPECT_EQ(store_section.find("KernelUtils::SizeAlign("), std::string::npos);
  EXPECT_EQ(store_section.find("context.rt_size_"), std::string::npos);
  EXPECT_EQ(store_section.find("t->"), std::string::npos);
  EXPECT_EQ(generated.find("uint64_t rt_size_"), std::string::npos);
  EXPECT_EQ(generated.find("static_cast<uint64_t>(t->"), std::string::npos);
}

// [fused 双发·L3 UB 归并·对齐行局部目标] embedding 组（kEmbedding rank2/axis0）动态形态同时
// 发射 u64/u32 两套 FusedBody；成员 value 写 UB 局部目标，目标视图为对齐行（行距 32 ≠ 符号
// inner）时写回索引走乘移除法分支。FusedCtx 的 rt_div magic/shift 字段恒为 uint64，而 u32
// 变体的 local_index 为 uint32：Simt::UintDiv 为单模板参数 T UintDiv(T, T, T)，被积元须按
// wide_type 契约提升为 uint64 求值后截断回 offset_type（与 Load 侧同法），否则生成 kernel
// 编译失败（deduced conflicting types for parameter 'T'）。单 gather 边界化形态被
// SimtSupportsDualOffsetBody 排除双发，不覆盖该路径，须以 fused 组变体验证。
// [分层共享·层键] 生成 2 成员融合组（L2 寄存器归并、Store 直写 GM）的内核文本，供层键用例复用。
af::Status GenerateSimtFusedPairKernel(ILTestGraph &g, std::string &generated) {
  const auto il0 = g.graph.FindNode("indirect_load0");
  if (il0 == nullptr) {
    return af::FAILED;
  }
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  if (call.Init(il0) != af::SUCCESS) {
    return af::FAILED;
  }
  ApiTensor x1;
  ApiTensor x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    if (node == nullptr) {
      return af::FAILED;
    }
    tpipe.AddTensor(*node->outputs()[0]);
  }
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") {
      return call.Generate(tpipe, {axis->id}, generated);
    }
  }
  return af::FAILED;
}

// [分层共享·层键] 把融合组成员改成"稠密 index + 动态跨度"的 structured 形态：表首维与输出首维同符号，index /
// 输出的内维取 inner；节点的物理视图与模板视图一起换（index Load 的物理视图是列分块的三维视图
// [行 × 列 / (Tb × t), Tb, t]，首维随行内总长换）。
void MakeSimtFusedMemberStructured(ILTestGraph &g, const char *name, const char *index_load_name,
                                   const af::Expression &inner) {
  const af::Expression One = af::sym::kSymbolOne;
  const auto node = g.graph.FindNode(name);
  const auto index_load = g.graph.FindNode(index_load_name);
  ASSERT_NE(node, nullptr);
  ASSERT_NE(index_load, nullptr);
  ASSERT_EQ(index_load->outputs[0].attr.repeats.size(), 3UL);
  const af::Expression tile = index_load->outputs[0].attr.repeats[1] * index_load->outputs[0].attr.repeats[2];
  index_load->outputs[0].attr.repeats[0] = g.s2 * inner / tile;
  node->outputs[0].attr.repeats[1] = inner;
  node->outputs[0].attr.strides[0] = inner;
  TemplateLogicalView view;
  ASSERT_EQ(GetTemplateLogicalView(node, view), af::SUCCESS);
  view.input.sizes[0] = g.s2;
  view.input.strides = {g.s1, One};
  view.index.sizes[1] = inner;
  view.index.strides = {inner, One};
  view.output = view.index;
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(node, view), af::SUCCESS);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
}

// [分层共享·层键] structured 成员的跨度可以是运行期量（元数据里为 0），层1 键以 runtime 参数的 inner / 轴
// 跨度入键：两成员 runtime 跨度不同（成员 1 的内维换成另一符号）时各解各的坐标（coords0 / coords1），不得
// 折成一个层1 组让成员 1 用组首的跨度。调度侧成组会拒绝 output 视图不等价的成员，本用例在 codegen 层
// 直接改写成员视图，锁住键自身不依赖该不变量。
TEST_F(IndirectLoadConstructFromNodesTest, SimtFusedLayerKeysSplitStructuredMembersWithDistinctRuntimeSpans) {
  ILTestGraph g("simt_fused_group_distinct_spans");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedGroupTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  store_node->outputs[0].attr.repeats = {g.s2, g.s3};
  store_node->outputs[0].attr.strides = {g.s3, One};
  const af::Expression inner1 = g.graph.CreateSizeVar("s4");
  (void)g.graph.CreateAxis("z4", inner1);
  MakeSimtFusedMemberStructured(g, "indirect_load0", "idx_load0", g.s3);
  MakeSimtFusedMemberStructured(g, "indirect_load1", "idx_load1", inner1);
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    IndirectLoadLoweringMetadata meta;
    ASSERT_EQ(GetLoweringMetadata(g.graph.FindNode(name), meta), af::SUCCESS);
    // 动态跨度：两个成员都是 kStructuredMagic，元数据里的跨度为 0。
    EXPECT_EQ(meta.simt.policy.policy, SimtAddressPolicy::kStructuredMagic);
    EXPECT_EQ(meta.simt.policy.inner_span, 0ULL);
    EXPECT_EQ(meta.simt.policy.output_axis_span, 0ULL);
  }

  std::string generated;
  ASSERT_EQ(GenerateSimtFusedPairKernel(g, generated), af::SUCCESS);
  const std::string decompose0 = "coords0 = AscendC::Internal::IndirectLoadSimtDecomposeOuterInnerUb(context.policy0";
  const std::string decompose1 = "coords1 = AscendC::Internal::IndirectLoadSimtDecomposeOuterInnerUb(context.policy1";
  EXPECT_NE(generated.find(decompose0), std::string::npos);
  EXPECT_NE(generated.find(decompose1), std::string::npos);
}

// [分层共享·层键] 尺寸表达式含 ", "（多参函数，如 Max）：层键 token 逐个 runtime 参数生成，不再对参数串按
// ", " 回切——回切会把一个实参切成两段、token 数对不上而 codegen 失败（整链回退已删除）。两个成员的
// 表达式相同，仍共享层1。
TEST_F(IndirectLoadConstructFromNodesTest, SimtFusedLayerKeysTolerateCommaInSizeExpression) {
  ILTestGraph g("simt_fused_embedding_comma_size");
  BuildSimtFusedEmbeddingGraph(g);
  // 内维整体换成 Max(s3, 16)：轴尺寸与各节点的物理视图一起换，输出尺寸是 kEmbedding 的 runtime
  // 参数（坐标分解的除数）。
  const af::Expression inner = af::sym::Max(g.s3, af::Symbol(16L));
  g.graph.FindAxis(g.z3.id)->size = inner;
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    for (af::Expression &size : node->outputs[0].attr.repeats) {
      if (size == g.s3) {
        size = inner;
      }
    }
    for (af::Expression &stride : node->outputs[0].attr.strides) {
      if (stride == g.s3) {
        stride = inner;
      }
    }
  }
  AnnotateSimtFusedEmbeddingTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  auto store_node = g.graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  store_node->outputs[0].attr.repeats = {g.s2, inner};
  store_node->outputs[0].attr.strides = {inner, One};

  std::string generated;
  ASSERT_EQ(GenerateSimtFusedPairKernel(g, generated), af::SUCCESS);
  // 带逗号的表达式确实进了内核（层键的 token 路径确实经过了它）：Max(...) 的实参之间是 ", "。
  const size_t max_pos = generated.find("Max(");
  ASSERT_NE(max_pos, std::string::npos);
  const size_t max_end = generated.find(')', max_pos);
  ASSERT_NE(max_end, std::string::npos);
  EXPECT_LT(generated.find(", ", max_pos), max_end);
  const std::string decompose0 = "coords0 = AscendC::Internal::IndirectLoadSimtDecomposeCoordsUb(context.policy0";
  EXPECT_NE(generated.find(decompose0), std::string::npos);
  EXPECT_EQ(generated.find("coords1 ="), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, DynamicAlignedUbTargetU32BodyKeepsUintDivArgsConsistent) {
  ILTestGraph g("simt_fused_embedding_dynamic_ub_merge_aligned");
  BuildSimtFusedEmbeddingGraph(g);
  AnnotateSimtFusedUbMergeGroupTemplate(g);
  const af::Expression One = af::sym::kSymbolOne;
  // 成员 value（UB 目标）视图整体重置为逻辑 rank-2 对齐行视图（行距 32 ≠ 符号 inner s3），
  // 模拟调度对齐推断产物（与单 gather RegisterBoundaryValueTensor 同法）。节点 wrapper 的
  // 输出视图在 AddNode 时快照，须在 Init / AddTensor 之前直接补全。
  for (const char *il_name : {"indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(il_name);
    ASSERT_NE(node, nullptr);
    node->outputs[0].attr.axis = {g.z2.id, g.z3.id};
    node->outputs[0].attr.repeats = {g.s2, g.s3};
    node->outputs[0].attr.strides = {af::Symbol(32L), One};
    node->outputs[0].attr.vectorized_axis = {g.z2.id, g.z3.id};
    node->outputs[0].attr.vectorized_strides = {af::Symbol(32L), One};
  }

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *tensor_name : {"x_load0", "idx_load0", "x_load1", "idx_load1", "indirect_load0", "indirect_load1"}) {
    const auto node = g.graph.FindNode(tensor_name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }
  ascir::AxisId outer_tb = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3Tb") outer_tb = axis->id;
  }
  ASSERT_NE(outer_tb, af::kIdNone);
  std::string generated;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, generated), af::SUCCESS);

  // 双发基线：u64/u32 两套 FusedBody 均发射（L3 UB 归并不改变 fused 双发门控）。
  const auto u64_pos = generated.find("struct FusedBody_u64 {");
  const auto u32_pos = generated.find("struct FusedBody_u32 {");
  ASSERT_NE(u64_pos, std::string::npos) << "dynamic embedding group must emit the uint64 fused body.";
  ASSERT_NE(u32_pos, std::string::npos) << "dynamic embedding group must emit the uint32 fused body (dual gate).";
  ASSERT_LT(u64_pos, u32_pos);
  const std::string u32_body = generated.substr(u32_pos);
  const std::string store_prefix = "t.val0[";
  const auto store_pos = u32_body.find(store_prefix);
  ASSERT_NE(store_pos, std::string::npos) << "u32 variant must write the member value to its UB local target.";
  const auto index_begin = store_pos + store_prefix.size();
  const auto store_end = u32_body.find("] = o.v0;", index_begin);
  ASSERT_NE(store_end, std::string::npos);
  const std::string store_index = u32_body.substr(index_begin, store_end - index_begin);
  EXPECT_NE(store_index.find("UintDiv"), std::string::npos)
      << "aligned-row UB target with symbolic inner must take the magic/shift division branch.";
  EXPECT_EQ(store_index.find("Simt::UintDiv(local_index,"), std::string::npos)
      << "uint32 local_index must not be fed into the uint64 FusedCtx magic/shift fields, store_index: " << store_index;
  // [P3] fused u32 变体配 32 位 magic 对：三实参全 u32 的 32 位乘移（64 位 mulhi 在 AIV 上是
  // 长序列且引发寄存器溢出），不再把被积元提升到 uint64。
  EXPECT_NE(store_index.find("Simt::UintDiv(static_cast<uint32_t>(local_index), context.rt_div_magic32_"),
            std::string::npos)
      << "u32 variant must feed the uint32 dividend into the 32-bit magic pair, store_index: " << store_index;
  EXPECT_EQ(store_index.find("static_cast<uint64_t>(local_index)"), std::string::npos)
      << "u32 variant must not promote the dividend to uint64, store_index: " << store_index;
  EXPECT_NE(generated.find("uint32_t rt_div_magic32_"), std::string::npos)
      << "FusedCtx_u32 must declare the 32-bit magic fields.";
  // 预算须带除零/32 位域保护（<uint32_t> 公式内部有 / divisor，u64 版本为比较/减法实现）：
  // 与 post-Reduce 口径一致——为 0 以 1 代除、≥ 2^32 不预算。FusedCtx 初始化在 use_u32 守卫
  // 之前无条件执行，空张量（rt_size=0）场景下不得在 kernel 入口除 0。
  EXPECT_NE(generated.find("!= 0U ? fctx_u32.rt_size_0 : 1U;"), std::string::npos)
      << "zero runtime size must be substituted by 1 before the 32-bit magic precompute.";
  EXPECT_NE(generated.find("if ((div_size >> 32U) == 0U) {"), std::string::npos)
      << "32-bit magic must only be precomputed when the divisor fits the 32-bit domain.";
  EXPECT_NE(generated.find("IndirectLoadGetUintDivMagicAndShift<uint32_t>(magic32, shift32, static_cast<uint32_t>("
                           "div_size));"),
            std::string::npos)
      << "FusedCtx_u32 must precompute the 32-bit magic with the guarded 32-bit formula.";
  EXPECT_EQ(generated.find("GetUintDivMagicAndShift<uint32_t>(fctx_u32."), std::string::npos)
      << "the unguarded 32-bit magic precompute must be gone.";
  EXPECT_EQ(store_index.rfind("static_cast<uint32_t>(", 0UL), 0UL)
      << "write store_index must be truncated back to the 32-bit offset type.";
  // u64 变体不受影响：仍按 wide_type（空操作）形态使用 64 位 magic 字段，不引用 32 位 magic 对。
  const auto u64_end = generated.find("\n  };\n", u64_pos);
  ASSERT_NE(u64_end, std::string::npos);
  const std::string u64_body = generated.substr(u64_pos, u64_end - u64_pos);
  EXPECT_NE(u64_body.find("Simt::UintDiv(static_cast<uint64_t>(local_index), context.rt_div_magic_"), std::string::npos)
      << "u64 variant must keep the uint64 magic form.";
  EXPECT_EQ(u64_body.find("magic32"), std::string::npos) << "u64 variant must not reference the 32-bit magic pair.";
}

TEST_F(IndirectLoadConstructFromNodesTest, DeclaresSimtFusedUbMergeGroupPerTileInLoopBeforeFusedTargets) {
  // L3（UB 归并）逐 tile 形态回归：无 post-Reduce 的 fused 调用不做提升——成员 value 只驻留
  // 单 tile 的 UB 局部目标，整核 local_index 空间与 tile 目标错位（静默精度错误）；调用按
  // 逐 tile 在 BlockInner 循环体内发射。fused 调用的 ftgt 逐成员引用 UB 局部目标（含 primary
  // 自身——kSimtOp 无 post-Reduce 时 hoist 守卫不声明，由组路径补齐），全组 tensor 声明必须
  // 先于 ftgt 初始化，成员循环体不独立发射（skip）。
  ILTestGraph g("simt_fused_ub_merge_hoist");
  BuildSimtFusedGroupGraph(g);
  AnnotateSimtFusedUbMergeGroupTemplate(g);
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    // kSimtOp 无 post-Reduce：FindIndirectLoadOpCall(require_direct_gm) 可发现 → 触发提升。
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtOp), af::SUCCESS);
  }
  // 生产形态：组员 value UB 局部目标为共享 buffer 型（TensorAlloc 定义 local_N 变量），
  // 提升点 AllocOutputs 即声明发射点。
  auto set_ub_buf = [&g](const char *name, int64_t buf_id) {
    auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    node->outputs[0].attr.mem.position = af::Position::kPositionVecCalc;
    node->outputs[0].attr.que.id = af::kIdNone;
    node->outputs[0].attr.buf.id = buf_id;
    node->outputs[0].attr.opt.merge_scope = af::kIdNone;
  };
  set_ub_buf("indirect_load0", 0);
  set_ub_buf("indirect_load1", 1);

  Kernel kernel("simt_fused_ub_merge_hoist");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x0", "x1", "idx0", "idx1"}, kernel, generated), af::SUCCESS);

  // 逐 tile 形态：fused 调用出现且 BlockInner 循环体保留（不提升，调用在循环体内发射）。
  EXPECT_NE(generated.find("// IndirectLoad SIMT Fused"), std::string::npos);
  EXPECT_NE(generated.find("for (int z2z3Tb"), std::string::npos);
  // L3 ftgt 逐成员引用 UB 局部目标（primary local_1 + 成员 local_8）。
  const auto ftgt_pos = generated.find("FusedBody::OutputTargets ftgt = {");
  ASSERT_NE(ftgt_pos, std::string::npos);
  EXPECT_NE(generated.find("local_1.GetPhyAddr()"), std::string::npos);
  EXPECT_NE(generated.find("local_8.GetPhyAddr()"), std::string::npos);
  // 全组声明（primary 与成员）先于 ftgt 初始化——提升形态下 hoist 守卫不声明 primary，
  // 由组路径补齐（回归：成员/primary 输出 undeclared identifier）。
  const auto primary_decl_pos = generated.find("local_1 =");
  const auto member_decl_pos = generated.find("local_8 =");
  ASSERT_NE(primary_decl_pos, std::string::npos);
  ASSERT_NE(member_decl_pos, std::string::npos);
  EXPECT_LT(primary_decl_pos, ftgt_pos);
  EXPECT_LT(member_decl_pos, ftgt_pos);
  // 成员 ApiCall 置 skip_api_emit（防循环体重复声明）。
  ApiCall *member_call = FindCallByNodeName(kernel.root_loop, "indirect_load1");
  ASSERT_NE(member_call, nullptr);
  EXPECT_TRUE(member_call->skip_api_emit);
}

TEST_F(IndirectLoadConstructFromNodesTest, DeclaresSimtFusedUbMergeGroupInLoopBodyBeforeFusedTargets) {
  // 共享 Reduce 终端的 L3（形态 2）回归：post-Reduce 使 primary 行为复位、不可提升
  // （FindIndirectLoadOpCall 不可发现），fused 调用经循环体路径发射——拓扑序在
  // primary 之后的成员声明此前落在 fused 调用之后（undeclared identifier，末位成员
  // 依赖外层提升点的既有声明）。修复后 primary 发射点为其后的成员统一补声明。
  ILTestGraph g("simt_fused_ub_merge_loop_body");
  BuildSimtFusedGroupGraph(g, true);
  AnnotateSimtFusedUbMergeGroupTemplate(g);
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtOp), af::SUCCESS);
  }
  // 生产形态：组员 value UB 局部目标为共享 buffer 型（TensorAlloc 定义 local_N 变量）。
  auto set_ub_buf = [&g](const char *name, int64_t buf_id) {
    auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    node->outputs[0].attr.mem.position = af::Position::kPositionVecCalc;
    node->outputs[0].attr.que.id = af::kIdNone;
    node->outputs[0].attr.buf.id = buf_id;
    node->outputs[0].attr.opt.merge_scope = af::kIdNone;
  };
  set_ub_buf("indirect_load0", 0);
  set_ub_buf("indirect_load1", 1);

  Kernel kernel("simt_fused_ub_merge_loop_body");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x0", "x1", "idx0", "idx1"}, kernel, generated), af::SUCCESS);

  // 循环体路径：BlockInner for 循环仍在（未提升），fused 调用在循环体内发射。
  EXPECT_NE(generated.find("for (int z2z3Tb"), std::string::npos);
  EXPECT_NE(generated.find("// IndirectLoad SIMT Fused"), std::string::npos);
  const auto ftgt_pos = generated.find("FusedBody::OutputTargets ftgt = {");
  ASSERT_NE(ftgt_pos, std::string::npos);
  EXPECT_NE(generated.find("local_1.GetPhyAddr()"), std::string::npos);
  EXPECT_NE(generated.find("local_8.GetPhyAddr()"), std::string::npos);
  // primary（post-Reduce 行为复位，通用 AllocOutputs 声明）与成员（primary 发射点
  // 统一补声明——回归：末位成员 undeclared identifier）的声明均先于 ftgt。
  const auto primary_decl_pos = generated.find("local_1 =");
  const auto member_decl_pos = generated.find("local_8 =");
  ASSERT_NE(primary_decl_pos, std::string::npos);
  ASSERT_NE(member_decl_pos, std::string::npos);
  EXPECT_LT(primary_decl_pos, ftgt_pos);
  EXPECT_LT(member_decl_pos, ftgt_pos);
  // 位置在后的成员由 primary 发射点补声明并置 skip（防其循环体位置重复声明）。
  ApiCall *member_call = FindCallByNodeName(kernel.root_loop, "indirect_load1");
  ASSERT_NE(member_call, nullptr);
  EXPECT_TRUE(member_call->skip_api_emit);
}

// ======================== SIMT 融合组·primary 先于成员（控制边，per-member）========================
// 调度后节点序里成员可排在 primary 之前，而成员 body 只输出注释、加载全在 primary 的 fused 调用——
// 成员在前即其下游消费者先于加载执行（先读后写）。方案：只给"下游链上有不依赖 primary 的真读者"
// 的成员加 primary→member 控制边。以下用例把拓扑序在后的 indirect_load1 设为唯一 primary，
// indirect_load0 成为"排在 primary 之前的成员"（members 下标 1）。

void BuildMemberBeforePrimaryGraph(ILTestGraph &g) {
  BuildSimtFusedGroupGraph(g, true);
  AnnotateSimtFusedUbMergeGroupTemplate(g);
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtOp), af::SUCCESS);
  }
  auto old_primary = g.graph.FindNode("indirect_load0");
  ASSERT_NE(old_primary, nullptr);
  ASSERT_TRUE(old_primary->GetOpDesc()->SetExtAttr("af.internal.indirect_load.simt_fused_primary", false));
  ASSERT_EQ(SetSimtFusedMemberEmitted(old_primary), af::SUCCESS);
  auto new_primary = g.graph.FindNode("indirect_load1");
  ASSERT_NE(new_primary, nullptr);
  ASSERT_EQ(SetSimtFusedPrimary(new_primary, {"indirect_load1", "indirect_load0"}), af::SUCCESS);
  SimtFusedMergeInfo merge_info;
  merge_info.member_count = 2U;
  ASSERT_EQ(SetFusedMergeInfoWithPolicyReserve(g, new_primary, merge_info), af::SUCCESS);
  auto set_ub_buf = [&g](const char *name, int64_t buf_id) {
    auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    node->outputs[0].attr.mem.position = af::Position::kPositionVecCalc;
    node->outputs[0].attr.que.id = af::kIdNone;
    node->outputs[0].attr.buf.id = buf_id;
    node->outputs[0].attr.opt.merge_scope = af::kIdNone;
  };
  set_ub_buf("indirect_load0", 0);
  set_ub_buf("indirect_load1", 1);
}

// 在 src → dst.in[dst_in_index] 的数据边上插入 unary 算子 op：
//   op.in0 ← src，dst.in[dst_in_index] ← op。kind: "Add"（in1 接 scalar_name）/ "Transpose" / "Broadcast"。
// 接线统一用 GraphUtils::ReplaceEdgeSrc + AddEdge（与本文件既有用例同法），构造完做拓扑排序。
af::AscNodePtr InsertUnaryOnEdge(ILTestGraph &g, const char *src, const char *dst, int64_t dst_in_index,
                                 const char *op_name, const char *kind, const char *scalar_name = nullptr) {
  const auto &src_node = g.graph.FindNode(src);
  const auto &dst_node = g.graph.FindNode(dst);
  EXPECT_NE(src_node, nullptr);
  EXPECT_NE(dst_node, nullptr);
  if (std::string(kind) == "Transpose") {
    Transpose op(op_name);
    g.graph.AddNode(op);
  } else if (std::string(kind) == "Broadcast") {
    Broadcast op(op_name);
    g.graph.AddNode(op);
  } else {
    Add op(op_name);
    g.graph.AddNode(op);
  }
  const auto node = g.graph.FindNode(op_name);
  EXPECT_NE(node, nullptr);
  if (node == nullptr || src_node == nullptr || dst_node == nullptr) {
    return nullptr;
  }
  // op.in0 ← src（先建这条，ReplaceEdgeSrc 只改 dst 那头的源，不给 op 接输入）
  EXPECT_EQ(af::GraphUtils::AddEdge(src_node->GetOutDataAnchor(0), node->GetInDataAnchor(0)), af::SUCCESS);
  if (std::string(kind) == "Add" && scalar_name != nullptr) {
    const auto &scalar_node = g.graph.FindNode(scalar_name);
    EXPECT_NE(scalar_node, nullptr);
    if (scalar_node != nullptr) {
      EXPECT_EQ(af::GraphUtils::AddEdge(scalar_node->GetOutDataAnchor(0), node->GetInDataAnchor(1)), af::SUCCESS);
    }
  }
  // ReplaceEdgeSrc: dst.in[dst_in_index] 从 src 改接 op —— 它会把 op.in0 连到 src.out0
  EXPECT_EQ(af::GraphUtils::ReplaceEdgeSrc(src_node->GetOutDataAnchor(0), dst_node->GetInDataAnchor(dst_in_index),
                                           node->GetOutDataAnchor(0)),
            af::SUCCESS);
  node->attr.sched.axis = src_node->attr.sched.axis;
  node->outputs[0].attr = src_node->outputs[0].attr;
  EXPECT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
  return node;
}

// [primary, member...]，按 SetSimtFusedPrimary 的名表顺序。
std::vector<af::AscNodePtr> GetFusedMembers(const af::AscGraph &graph) {
  std::vector<af::AscNodePtr> members;
  for (const auto &node : graph.GetAllNodes()) {
    if (!af::ops::IsOps<af::ascir_op::IndirectLoad>(node) || !ascgen_utils::indirect_load::IsSimtFusedPrimary(node)) {
      continue;
    }
    members.emplace_back(node);
    for (const auto &name : ascgen_utils::indirect_load::GetSimtFusedMemberNames(node)) {
      if (name == node->GetName()) {
        continue;
      }
      members.emplace_back(std::dynamic_pointer_cast<af::AscNode>(graph.FindNode(name.c_str())));
    }
    break;
  }
  return members;
}

using optimize::indirect_load_detail::AddPrimaryFirstControlEdges;
using optimize::indirect_load_detail::FindMembersNeedingPrimaryFirstEdge;

TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_NoEdge_MemberDirectToMerge) {
  ILTestGraph g("pfe_direct");
  BuildMemberBeforePrimaryGraph(g);
  const auto members = GetFusedMembers(g.graph);
  ASSERT_EQ(members.size(), 2UL);
  // 成员输出直接进归并节点（依赖 primary 和 member 两者）：纯 member 分支为空，不加边。
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  EXPECT_TRUE(risky.empty());
  size_t added = 0UL;
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, risky, added), af::SUCCESS);
  EXPECT_EQ(added, 0UL);
}

TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_ElementwiseOnMemberBranch) {
  ILTestGraph g("pfe_elewise");
  BuildMemberBeforePrimaryGraph(g);
  Scalar scalar_c("scalar_c", g.graph);
  scalar_c.ir_attr.SetValue("1.0");
  scalar_c.y.dtype = af::DT_FLOAT16;
  ASSERT_NE(InsertUnaryOnEdge(g, "indirect_load0", "merge_add", 0, "member_add", "Add", "scalar_c"), nullptr);
  const auto members = GetFusedMembers(g.graph);
  ASSERT_EQ(members.size(), 2UL);
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  // member_add 只依赖成员与常量，不依赖 primary → 真读者，命中成员下标 1。
  ASSERT_EQ(risky.size(), 1UL);
  EXPECT_EQ(risky[0], 1UL);
  EXPECT_EQ(members[1]->GetInControlNodesSize(), 0U);
  size_t added = 0UL;
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, risky, added), af::SUCCESS);
  EXPECT_EQ(added, 1UL);
  EXPECT_EQ(members[1]->GetInControlNodesSize(), 1U);
  ASSERT_EQ(optimize::ScheduleUtils::TopologicalSorting(g.graph), af::SUCCESS);
  // primary 排到成员之前。
  int primary_pos = -1;
  int member_pos = -1;
  int pos = 0;
  for (const auto &node : g.graph.GetAllNodes()) {
    if (node->GetName() == members[0]->GetName()) {
      primary_pos = pos;
    }
    if (node->GetName() == members[1]->GetName()) {
      member_pos = pos;
    }
    ++pos;
  }
  EXPECT_GE(primary_pos, 0);
  EXPECT_GE(member_pos, 0);
  EXPECT_LT(primary_pos, member_pos);
}

TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_TransposeOnMemberBranch) {
  ILTestGraph g("pfe_transpose");
  BuildMemberBeforePrimaryGraph(g);
  ASSERT_NE(InsertUnaryOnEdge(g, "indirect_load0", "merge_add", 0, "member_transpose", "Transpose"), nullptr);
  const auto members = GetFusedMembers(g.graph);
  // Transpose 在 L3 发 ConfusionTranspose，读成员 UB → 真读者。
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  ASSERT_EQ(risky.size(), 1UL);
  EXPECT_EQ(risky[0], 1UL);
}

TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_TensorBroadcastOnMemberBranch) {
  ILTestGraph g("pfe_brc");
  BuildMemberBeforePrimaryGraph(g);
  ASSERT_NE(InsertUnaryOnEdge(g, "indirect_load0", "merge_add", 0, "member_brc", "Broadcast"), nullptr);
  const auto members = GetFusedMembers(g.graph);
  // Broadcast 输入是真张量（成员输出）：走 BroadcastScalar else 分支 GetValue(0)，读 UB → 真读者。
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  ASSERT_EQ(risky.size(), 1UL);
  EXPECT_EQ(risky[0], 1UL);
}

// 环防护：成员沿数据边可达 primary 时跳过加边（否则成环）。构造链式 gather：
// primary(indirect_load1) 的 value 输入改接成员(indirect_load0) 的输出。
TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_CycleGuard_SkipsReachableMember) {
  ILTestGraph g("pfe_cycle");
  BuildMemberBeforePrimaryGraph(g);
  const auto members = GetFusedMembers(g.graph);
  ASSERT_EQ(members.size(), 2UL);
  // primary 的 x1 原接 x_load1；改成接成员输出，使成员 → primary 有数据路径
  const auto &primary = members[0];
  const auto &member = members[1];
  const auto old_src = primary->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNodeBarePtr();
  ASSERT_NE(old_src, nullptr);
  EXPECT_EQ(af::GraphUtils::ReplaceEdgeSrc(old_src->GetOutDataAnchor(0), primary->GetInDataAnchor(0),
                                           member->GetOutDataAnchor(0)),
            af::SUCCESS);
  EXPECT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
  // 成员下游（merge_add、primary）都数据可达 primary：无风险；即便强行传入，环防护也跳过
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  EXPECT_TRUE(risky.empty());
  size_t added = 0UL;
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, {1UL}, added), af::SUCCESS);
  EXPECT_EQ(added, 0UL);
  EXPECT_EQ(member->GetInControlNodesSize(), 0U);
}

// ======================== 定时炸弹回归：控制边能否活过 BufQueAllocator 的优先级排序 ========================
// TopoSortByLoadPriority 末尾是 nodes_.sort(func) 的普通排序：IsLoad 且出度==1 的节点进 priority，
// 排在非 priority 节点之前。primary 出度>1 时不进 priority、成员出度 1 进 priority → 成员被浮到
// primary 之前，加边后的顺序被抹掉。0294 里两路出度都是 1 走 op-id 比较才碰巧没翻。
// 本用例构造 primary 扇出（出度 2），走完整 AllocateWithinGroup 链路断言最终顺序。

// primary(indirect_load1) 的输出再接一个消费者，使出度 = 2
void MakePrimaryFanOut(ILTestGraph &g) {
  // TopoSortByLoadPriority 只认 IsLoad(compute_type==kComputeLoad)。真实流水线由
  // ascgraph_info_complete 填，fixture 须显式设，否则 IL 不进 priority、测不到翻序路径。
  for (const char *name : {"indirect_load0", "indirect_load1"}) {
    g.graph.FindNode(name)->attr.api.compute_type = af::ComputeType::kComputeLoad;
  }
  Abs fanout_abs("fanout_abs");
  g.graph.AddNode(fanout_abs);
  const auto &primary = g.graph.FindNode("indirect_load1");
  ASSERT_NE(primary, nullptr);
  EXPECT_EQ(af::GraphUtils::AddEdge(primary->GetOutDataAnchor(0), g.graph.FindNode("fanout_abs")->GetInDataAnchor(0)),
            af::SUCCESS);
  g.graph.FindNode("fanout_abs")->attr.sched.axis = primary->attr.sched.axis;
  g.graph.FindNode("fanout_abs")->outputs[0].attr = primary->outputs[0].attr;
  EXPECT_EQ(af::AscGraphUtils::GetComputeGraph(g.graph)->TopologicalSorting(), af::SUCCESS);
}

// 方案 B 回归：primary 扇出（出度 2）+ 成员出度 1。TopoSortByLoadPriority 的 func 是普通 sort，
// 修复前成员进 priority、扇出 primary 不进 → 成员浮到 primary 前，控制边被抹掉。方案 B 让
// IsSimtFusedMemberEmitted 的成员不进 priority，顺序保持。
TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_LoadPriorityKeepsFanoutPrimaryFirst) {
  ILTestGraph g("pfe_fanout_probe");
  BuildMemberBeforePrimaryGraph(g);
  Scalar scalar_c("scalar_c", g.graph);
  scalar_c.ir_attr.SetValue("1.0");
  scalar_c.y.dtype = af::DT_FLOAT16;
  ASSERT_NE(InsertUnaryOnEdge(g, "indirect_load0", "merge_add", 0, "member_add", "Add", "scalar_c"), nullptr);
  MakePrimaryFanOut(g);
  EXPECT_EQ(g.graph.FindNode("indirect_load1")->GetOutDataNodesSize(), 2U);
  EXPECT_EQ(g.graph.FindNode("indirect_load0")->GetOutDataNodesSize(), 1U);
  // 先加边把 primary 排到前面
  const auto members = GetFusedMembers(g.graph);
  size_t added = 0UL;
  ASSERT_EQ(AddPrimaryFirstControlEdges(members, {1UL}, added), af::SUCCESS);
  ASSERT_EQ(added, 1UL);
  ASSERT_EQ(optimize::ScheduleUtils::TopologicalSorting(g.graph), af::SUCCESS);
  auto order = [&g](const char *a, const char *b) {
    int pa = -1;
    int pb = -1;
    int pos = 0;
    for (const auto &node : g.graph.GetAllNodes()) {
      if (node->GetName() == a) pa = pos;
      if (node->GetName() == b) pb = pos;
      ++pos;
    }
    return pa < pb;
  };
  EXPECT_TRUE(order("indirect_load1", "indirect_load0")) << "control edge did not move primary first";
  // 方案 B：SIMT 融合组成员不参与 LoadPriority 浮起——控制边给的顺序必须活过这一步。
  // 修复前这里会翻（成员出度 1 进 priority、扇出 primary 不进 → 成员浮到前面）。
  EXPECT_EQ(optimize::BufQueAllocator::TopoSortByLoadPriority(g.graph), af::SUCCESS);
  EXPECT_TRUE(order("indirect_load1", "indirect_load0"))
      << "control edge lost: TopoSortByLoadPriority floated member before fanout primary";
}

TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_SurvivesBufQueLoadPrioritySort) {
  ILTestGraph g("pfe_bufq_fanout");
  BuildMemberBeforePrimaryGraph(g);
  Scalar scalar_c("scalar_c", g.graph);
  scalar_c.ir_attr.SetValue("1.0");
  scalar_c.y.dtype = af::DT_FLOAT16;
  ASSERT_NE(InsertUnaryOnEdge(g, "indirect_load0", "merge_add", 0, "member_add", "Add", "scalar_c"), nullptr);
  MakePrimaryFanOut(g);
  ASSERT_EQ(g.graph.FindNode("indirect_load1")->GetOutDataNodesSize(), 2U);
  ASSERT_EQ(g.graph.FindNode("indirect_load0")->GetOutDataNodesSize(), 1U);
  const auto members = GetFusedMembers(g.graph);
  ASSERT_EQ(members.size(), 2UL);
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  ASSERT_EQ(risky.size(), 1UL);
  size_t added = 0UL;
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, risky, added), af::SUCCESS);
  ASSERT_EQ(added, 1UL);
  ASSERT_EQ(optimize::ScheduleUtils::TopologicalSorting(g.graph), af::SUCCESS);
  auto order = [&g](const char *a, const char *b) {
    int pa = -1;
    int pb = -1;
    int pos = 0;
    for (const auto &node : g.graph.GetAllNodes()) {
      if (node->GetName() == a) pa = pos;
      if (node->GetName() == b) pb = pos;
      ++pos;
    }
    return pa < pb;
  };
  // 拓扑排序后 primary 在前（控制边生效）
  EXPECT_TRUE(order("indirect_load1", "indirect_load0"));
  // 走 BufQueAllocator 的 load-priority 排序——这是 codegen 前的最后一刀
  EXPECT_EQ(optimize::BufQueAllocator::TopoSortByLoadPriority(g.graph), af::SUCCESS);
  // 回归点：控制边必须活过这一步
  EXPECT_TRUE(order("indirect_load1", "indirect_load0"))
      << "control edge lost after TopoSortByLoadPriority: member floated before primary";
}

// ======================== codegen 断言：offset 透传 与 早位声明去重 ========================

// 成员 value 输入的 Load 带非零 offset 时，FusedCtx.in{k} 发射为 ((__gm__ T *)X.GetPhyAddr() + off)——
// 先转元素指针再相加（offset 为线性元素偏移，与单 gather 路径同契约），不得加在字节地址上。
TEST_F(IndirectLoadConstructFromNodesTest, FusedInputOffset_EmittedOnElementPointer) {
  ILTestGraph g("fused_off_nonzero");
  BuildSimtFusedGroupGraph(g, true);
  AnnotateSimtFusedUbMergeGroupTemplate(g);
  // 成员 indirect_load1 的 value 输入是 x_load1；给它一个非零 offset
  auto x_load1 = g.graph.FindNode("x_load1");
  ASSERT_NE(x_load1, nullptr);
  ASSERT_EQ(dynamic_cast<Load::AscLoadIrAttrDef &>(*x_load1->attr.ir_attr).SetOffset(af::Symbol(8580L)), af::SUCCESS);
  Kernel kernel("fused_off_nonzero");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x0", "x1", "idx0", "idx1"}, kernel, generated), af::SUCCESS);
  const auto fctx = generated.find("FusedCtx");
  ASSERT_NE(fctx, std::string::npos);
  // 成员那路：先转元素指针再加 offset（与单 gather GeneratesSimtInputPtrWithViewOffsetFromBoundaryLoad 同形）
  const std::string expect = "(__gm__ half *)global_6.GetPhyAddr() + static_cast<uint64_t>(8580)";
  EXPECT_NE(generated.find(expect, fctx), std::string::npos)
      << "member FusedCtx.in1 must carry element-pointer offset:\n"
      << generated.substr(fctx, 500);
  // 不得出现"先加后转"的字节地址形态
  EXPECT_EQ(generated.find("GetPhyAddr() + static_cast<uint64_t>(8580))", fctx), std::string::npos);
}

// 所有 Load offset 为 0 时，FusedCtx.in{k} 与改动前逐字节一致：(__gm__ half *)X.GetPhyAddr()，无括号包着加法。
TEST_F(IndirectLoadConstructFromNodesTest, FusedInputOffset_ZeroOffsetUnchanged) {
  ILTestGraph g("fused_off_zero");
  BuildSimtFusedGroupGraph(g, true);
  AnnotateSimtFusedUbMergeGroupTemplate(g);
  Kernel kernel("fused_off_zero");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x0", "x1", "idx0", "idx1"}, kernel, generated), af::SUCCESS);
  const auto fctx = generated.find("FusedCtx");
  ASSERT_NE(fctx, std::string::npos);
  // 无 "+ offset" 后缀，无 "(GetPhyAddr() + …)" 字节地址形态
  EXPECT_EQ(generated.find("GetPhyAddr() +", fctx), std::string::npos);
  EXPECT_EQ(generated.find("GetPhyAddr() + static_cast", fctx), std::string::npos);
  EXPECT_NE(generated.find("(__gm__ half *)", fctx), std::string::npos);
}

// 成员排在 primary 之前时的行为契约：成员输出声明只出现一次、且早于 fused 调用。
// 本 fixture 下成员与 primary 同嵌套于子 loop，声明可能由祖先 cross-loop（#2914）或早位自声明
// （本 PR）两条路径之一承担——两者互斥且都保证"一次且早于 fused"，不绑定具体路径。
TEST_F(IndirectLoadConstructFromNodesTest, EarlierMemberOutput_DeclaredOnceBeforeConsumer) {
  ILTestGraph g("earlier_decl");
  BuildMemberBeforePrimaryGraph(g);
  ASSERT_EQ(optimize::ScheduleUtils::TopologicalSorting(g.graph), af::SUCCESS);
  int primary_pos = -1;
  int member_pos = -1;
  int pos = 0;
  for (const auto &node : g.graph.GetAllNodes()) {
    if (node->GetName() == "indirect_load1") primary_pos = pos;
    if (node->GetName() == "indirect_load0") member_pos = pos;
    ++pos;
  }
  ASSERT_LT(member_pos, primary_pos) << "fixture must place member before primary after sorting";
  Kernel kernel("earlier_decl");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x0", "x1", "idx0", "idx1"}, kernel, generated), af::SUCCESS);
  ApiCall *member_call = FindCallByNodeName(kernel.root_loop, "indirect_load0");
  ASSERT_NE(member_call, nullptr);
  const auto *t = kernel.tpipe.GetTensor(member_call->outputs[0].id);
  ASSERT_NE(t, nullptr);
  const std::string size_name = t->actual_size.Str();
  const auto decl_pos = generated.find(size_name + " = ");
  ASSERT_NE(decl_pos, std::string::npos) << size_name;
  EXPECT_EQ(generated.find(size_name + " = ", decl_pos + 1), std::string::npos) << "duplicate declaration";
  const auto fused_pos = generated.find("// IndirectLoad SIMT Fused");
  ASSERT_NE(fused_pos, std::string::npos);
  EXPECT_LT(decl_pos, fused_pos) << "member actual_size must be declared before fused call";
}

// 边界：控制边已存在时跳过（同图重入），不重复加边、不报错。
TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_SkipsWhenEdgeAlreadyExists) {
  ILTestGraph g("pfe_dup_edge");
  BuildMemberBeforePrimaryGraph(g);
  const auto members = GetFusedMembers(g.graph);
  size_t added = 0UL;
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, {1UL}, added), af::SUCCESS);
  ASSERT_EQ(added, 1UL);
  EXPECT_EQ(members[1]->GetInControlNodesSize(), 1U);
  // 第二次：边已存在，跳过，不叠加
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, {1UL}, added), af::SUCCESS);
  EXPECT_EQ(added, 0UL);
  EXPECT_EQ(members[1]->GetInControlNodesSize(), 1U) << "control edge must not be duplicated";
}

// 边界：risky_indices 含 0（primary 自身）或越界下标时跳过；members 为空直接返回。
TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_SkipsInvalidIndices) {
  ILTestGraph g("pfe_bad_idx");
  BuildMemberBeforePrimaryGraph(g);
  const auto members = GetFusedMembers(g.graph);
  size_t added = 0UL;
  // 0（primary 自身）和越界下标 99 都应跳过
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, {0UL, 99UL}, added), af::SUCCESS);
  EXPECT_EQ(added, 0UL);
  EXPECT_EQ(members[1]->GetInControlNodesSize(), 0U);
  // 空成员列表：直接返回 SUCCESS
  EXPECT_EQ(AddPrimaryFirstControlEdges({}, {1UL}, added), af::SUCCESS);
  EXPECT_EQ(added, 0UL);
  // 空 risky 列表
  EXPECT_EQ(AddPrimaryFirstControlEdges(members, {}, added), af::SUCCESS);
  EXPECT_EQ(added, 0UL);
}

// 常量 Scalar 是 side chain 的 producer，不是成员的数据下游：不在候选集里，不影响判定。
TEST_F(IndirectLoadConstructFromNodesTest, PrimaryFirstEdge_ScalarConstantNotInCandidates) {
  ILTestGraph g("pfe_scalar_side");
  BuildMemberBeforePrimaryGraph(g);
  Scalar side("side_const", g.graph);
  side.ir_attr.SetValue("3.0");
  side.y.dtype = af::DT_FLOAT16;
  ASSERT_NE(InsertUnaryOnEdge(g, "indirect_load0", "merge_add", 0, "member_add", "Add", "side_const"), nullptr);
  const auto members = GetFusedMembers(g.graph);
  const auto risky = FindMembersNeedingPrimaryFirstEdge(members);
  // member_add 命中（它读成员 UB）；side_const 不在候选集。命中仍只有成员 1。
  ASSERT_EQ(risky.size(), 1UL);
  EXPECT_EQ(risky[0], 1UL);
}

// L4（V2 逐成员发射）标注：成员携带组员标记与 lowering 元数据，但不设 fused
// primary——各成员走标准单 gather 发射（codegen 完整复用单 gather 机制）。组员形态
// post-Reduce 置空、value 直写 UB 局部目标（输出链为合成 local-target 链）。
void AnnotateSimtGroupMemberTemplate(ILTestGraph &g) {
  af::AxisId outer_id = af::kIdNone;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z3") outer_id = axis->id;
  }
  ASSERT_NE(outer_id, af::kIdNone);
  const auto axes = g.graph.GetAllAxis();
  const af::Expression One = af::sym::kSymbolOne;
  TemplateLogicalView view;
  view.input.axis_ids = {axes[0]->id, axes[1]->id};
  view.input.sizes = {g.graph.FindAxis(axes[0]->id)->size, g.graph.FindAxis(axes[1]->id)->size};
  view.input.strides = {g.graph.FindAxis(axes[1]->id)->size, One};
  view.index.axis_ids = {axes[2]->id, axes[3]->id};
  view.index.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.index.strides = {g.graph.FindAxis(axes[3]->id)->size, One};
  view.output.axis_ids = {axes[2]->id, axes[3]->id};
  view.output.sizes = {g.graph.FindAxis(axes[2]->id)->size, g.graph.FindAxis(axes[3]->id)->size};
  view.output.strides = {g.graph.FindAxis(axes[3]->id)->size, One};

  for (const char *name : {"x_load0", "x_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  }
  for (const char *name : {"idx_load0", "idx_load1"}) {
    ASSERT_EQ(SetTemplateRole(g.graph.FindNode(name), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  }
  auto il = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
  ASSERT_EQ(SetImplementation(il, Implementation::kDefault), af::SUCCESS);
  TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
  ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
  ASSERT_EQ(SetSimtGroupMember(il), af::SUCCESS);
  bool metadata_supported = false;
  ASSERT_EQ(FinalizeLoweringMetadata(il, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
}

ascir::AxisId FindAxisIdByName(const af::AscGraph &graph, const char *name);

// 组员逐成员发射（L4）的 public body 生成：compact / shared-Reduce 两种形态共用同一
// 建图与 tpipe 装配，避免用例间复制粘贴。
void EmitGroupMemberBodies(const char *graph_name, bool shared_reduce_terminal, std::string &definition,
                           std::string &invocation) {
  ILTestGraph g(graph_name);
  BuildSimtFusedGroupGraph(g, shared_reduce_terminal);
  AnnotateSimtGroupMemberTemplate(g);

  auto il0 = g.graph.FindNode("indirect_load0");
  ASSERT_NE(il0, nullptr);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  ASSERT_EQ(call.Init(il0), af::SUCCESS);
  ApiTensor x1, x2;
  x1.id = il0->inputs[0].attr.mem.tensor_id;
  x2.id = il0->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  for (const char *name : {"x_load0", "idx_load0", "indirect_load0"}) {
    const auto node = g.graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    tpipe.AddTensor(*node->outputs()[0]);
  }

  std::stringstream definition_stream;
  ASSERT_EQ(call.GenerateFuncDefinition(tpipe, tiler, definition_stream), af::SUCCESS);
  definition = definition_stream.str();
  const ascir::AxisId outer_tb = FindAxisIdByName(g.graph, "z2z3Tb");
  ASSERT_NE(outer_tb, af::kIdNone);
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, invocation), af::SUCCESS);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesGroupMemberStoreRowWidthViaContextRuntimeSize) {
  // L4 逐成员发射 + 动态 shape（s0~s3 符号尺寸）：组员 value 视图紧凑（row stride ==
  // inner）且无 post-Reduce → Store 行距退化为 local_index，不为运行期行宽生成除模/
  // magic；也不得直接引用 tiling 数据指针 t。
  std::string definition;
  std::string invocation;
  EmitGroupMemberBodies("simt_group_member_dynamic", false, definition, invocation);

  EXPECT_NE(definition.find("targets.output0[local_index]"), std::string::npos);
  EXPECT_EQ(definition.find("local_index / (t->"), std::string::npos);
  EXPECT_EQ(definition.find("local_index / (static_cast<"), std::string::npos);
  EXPECT_EQ(definition.find("output_inner_size"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesGroupMemberAlignedStoreRowWidthViaContextRuntimeSize) {
  // 共享 Reduce 终端（形态 2）+ 动态 shape：组员 value 按 SizeAlign(inner) 对齐行消费，
  // Store 必须回退对齐公式，运行期行宽经 Context 的 rt_size_N 传入（除模走 magic/shift），
  // 与 index prepass 表一致；静态方法体内不得直接引用 t。
  std::string definition;
  std::string invocation;
  EmitGroupMemberBodies("simt_group_member_dynamic_reduce", true, definition, invocation);

  EXPECT_NE(definition.find("local_index / (static_cast<"), std::string::npos);
  EXPECT_NE(definition.find("uint64_t rt_size_"), std::string::npos);
  EXPECT_EQ(definition.find("local_index / (t->"), std::string::npos);
  EXPECT_EQ(definition.find("output_inner_size"), std::string::npos);
  EXPECT_NE(invocation.find("static_cast<uint64_t>(t->"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, ConnectsRedirectedSimtOutputToReduce) {
  ILTestGraph g("simt_post_construct");
  BuildSimtPostReduceGraph(g);
  AnnotateSimtTemplate(g.graph);

  auto x = g.graph.FindNode("x");
  auto idx = g.graph.FindNode("idx");
  auto addend = g.graph.FindNode("addend");
  auto y = g.graph.FindNode("y");
  auto il = g.graph.FindNode("indirect_load");
  auto output_transform = g.graph.FindNode("output_transform");
  ASSERT_NE(x, nullptr);
  ASSERT_NE(idx, nullptr);
  ASSERT_NE(addend, nullptr);
  ASSERT_NE(y, nullptr);
  ASSERT_NE(il, nullptr);
  ASSERT_NE(output_transform, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);

  ascir::FusedScheduledResult result;
  result.input_nodes = {x, idx, addend};
  result.output_nodes = {y};
  Kernel kernel("simt_post_construct");
  ASSERT_EQ(Kernel::ParseGraph(g.graph, result, kernel), af::SUCCESS);

  ApiCall *il_call = FindCallByNodeName(kernel.root_loop, "indirect_load");
  ApiCall *transform_call = FindCallByNodeName(kernel.root_loop, "output_transform");
  ApiCall *reduce_call = FindCallByNodeName(kernel.root_loop, "reduce");
  ASSERT_NE(il_call, nullptr);
  ASSERT_NE(transform_call, nullptr);
  ASSERT_NE(reduce_call, nullptr);
  ASSERT_EQ(il_call->outputs.size(), 1UL);
  ASSERT_EQ(reduce_call->inputs.size(), 1UL);
  const ascir::TensorId redirected_id = output_transform->outputs[0].attr.mem.tensor_id;
  const Tensor *redirected_tensor = kernel.tpipe.GetTensor(redirected_id);
  ASSERT_NE(redirected_tensor, nullptr);
  EXPECT_TRUE(transform_call->skip_api_emit);
  EXPECT_EQ(il_call->outputs[0].id, redirected_id);
  EXPECT_EQ(il_call->outputs[0].reuse_id, redirected_tensor->reuse_id);
  EXPECT_EQ(reduce_call->inputs[0], &il_call->outputs[0]);
}

TEST_F(IndirectLoadConstructFromNodesTest, ConnectsRedirectedSimtPostReduceWithParallelStore) {
  ILTestGraph g("simt_post_parallel_construct");
  BuildSimtPostReduceGraph(g, true);
  AnnotateSimtTemplate(g.graph);

  auto il = g.graph.FindNode("indirect_load");
  auto output_transform = g.graph.FindNode("output_transform");
  ASSERT_NE(il, nullptr);
  ASSERT_NE(output_transform, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);

  ascir::FusedScheduledResult result;
  result.input_nodes = {g.graph.FindNode("x"), g.graph.FindNode("idx"), g.graph.FindNode("addend")};
  result.output_nodes = {g.graph.FindNode("y"), g.graph.FindNode("direct_y")};
  Kernel kernel("simt_post_parallel_construct");
  ASSERT_EQ(Kernel::ParseGraph(g.graph, result, kernel), af::SUCCESS);

  ApiCall *il_call = FindCallByNodeName(kernel.root_loop, "indirect_load");
  ApiCall *transform_call = FindCallByNodeName(kernel.root_loop, "output_transform");
  ApiCall *reduce_call = FindCallByNodeName(kernel.root_loop, "reduce");
  ApiCall *direct_store_call = FindCallByNodeName(kernel.root_loop, "direct_store");
  ASSERT_NE(il_call, nullptr);
  ASSERT_NE(transform_call, nullptr);
  ASSERT_NE(reduce_call, nullptr);
  ASSERT_NE(direct_store_call, nullptr);
  ASSERT_EQ(il_call->outputs.size(), 1UL);
  ASSERT_EQ(reduce_call->inputs.size(), 1UL);
  EXPECT_TRUE(transform_call->skip_api_emit);
  EXPECT_TRUE(direct_store_call->skip_api_emit);
  EXPECT_EQ(il_call->outputs[0].id, output_transform->outputs[0].attr.mem.tensor_id);
  EXPECT_EQ(reduce_call->inputs[0], &il_call->outputs[0]);

  std::string generated;
  ASSERT_EQ(kernel.root_loop.Generate(kernel.tiler, kernel.tpipe, generated), af::SUCCESS);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimt<"), std::string::npos);
  EXPECT_NE(generated.find("global_10.GetPhyAddr()"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, FinalizesSimtMetadataWithRolelessNddmaSideInput) {
  // 回归场景：复合 Norm 普通调度侧输入经 NddmaTemplate::GenNddmaNode 就地转 Nddma
  // （SetType + 吸收 Broadcast 视图）后不携带 SIMT 角色。生产图中 Reduce 直接消费
  // IL，该 Nddma 只出现在含 Reduce 的被丢弃链中，SIMT 元数据后向 walk 必须把
  // Nddma 视为 GM 搬运边界，而不是穿过它走到 Data 图输入端子，触发 "has no
  // input" 断言导致整个 Codegen parse graph failed。
  ILTestGraph g("simt_post_nddma_side");
  BuildSimtPostReduceGraph(g);
  AnnotateSimtTemplate(g.graph);

  auto il = g.graph.FindNode("indirect_load");
  auto output_transform = g.graph.FindNode("output_transform");
  auto reduce = g.graph.FindNode("reduce");
  auto store = g.graph.FindNode("store");
  ASSERT_NE(il, nullptr);
  ASSERT_NE(output_transform, nullptr);
  ASSERT_NE(reduce, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);

  // 重绑为生产拓扑：Reduce 直接消费 IL（post-Reduce 输入生产者即 IL 本身），侧输入
  // 在 post-Reduce 区域汇入（output_transform: reduce + addend），store 消费该汇入结果。
  auto reduce_in = reduce->GetInDataAnchor(0UL);
  auto transform_in = output_transform->GetInDataAnchor(0UL);
  auto store_in = store->GetInDataAnchor(0UL);
  reduce_in->UnlinkAll();
  transform_in->UnlinkAll();
  store_in->UnlinkAll();
  ASSERT_EQ(reduce_in->LinkFrom(il->GetOutDataAnchor(0UL)), af::GRAPH_SUCCESS);
  ASSERT_EQ(transform_in->LinkFrom(reduce->GetOutDataAnchor(0UL)), af::GRAPH_SUCCESS);
  ASSERT_EQ(store_in->LinkFrom(output_transform->GetOutDataAnchor(0UL)), af::GRAPH_SUCCESS);

  // 与生产 NddmaTemplate::GenNddmaNode 的就地转换一致：单引用侧输入 Load 转 Nddma
  // 后不携带 SIMT 角色（普通调度区域节点统一不带角色，避免 no API call found）。
  // AnnotateSimtTemplate 会给侧输入 Load 标 kSimtDirectGmBoundary，需显式还原为
  // 无角色状态，否则 walk 在角色判定处截断，覆盖不到 Nddma 类型边界本身。
  auto side_node = g.graph.FindNode("addend_load");
  ASSERT_NE(side_node, nullptr);
  side_node->GetOpDesc()->SetType("Nddma");
  side_node->attr.type = "Nddma";
  ASSERT_EQ(SetTemplateRole(side_node, TemplateRole::kNone), af::SUCCESS);
  ASSERT_TRUE(af::ops::IsOps<af::ascir_op::Nddma>(side_node));

  bool is_supported = false;
  ASSERT_EQ(ascgen_utils::indirect_load::FinalizeLoweringMetadata(il, is_supported), af::SUCCESS);
  EXPECT_TRUE(is_supported);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimdLoopWithUbLifecycleAndNoLoadStoreSync) {
  ILTestGraph g("simd_tile_inner");
  BuildSimdGraph(g);
  AnnotateSimdTemplate(g.graph);

  Kernel kernel("simd_tile_inner");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  const size_t actual_size = generated.find("z2z3t_actual_size = ");
  const size_t indirect_load = generated.find("// IndirectLoad SIMD");
  ASSERT_NE(actual_size, std::string::npos);
  ASSERT_NE(indirect_load, std::string::npos);
  EXPECT_LT(actual_size, indirect_load);
  EXPECT_NE(generated.find("AllocTensor"), std::string::npos);
  EXPECT_NE(generated.find("EnQue"), std::string::npos);
  EXPECT_NE(generated.find("DeQue"), std::string::npos);
  EXPECT_EQ(generated.find("MTE2_MTE3"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesTileInnerOffsetFromTileOuterNotBlockOffset) {
  // IndirectLoad 固定 tile 的轴结构：merged(outer) → TileSplit[T × t] → BlockSplit 作用在 T 上。
  // TileInner 循环展开 merged 时必须由 TileOuter 与 TileInner 组合（outer = T * t_size + t），
  // 复用 BlockInner 的 block_dim_offset 会丢失 outerTb 维度，导致多行 block 内 data 行地址不推进。
  ILTestGraph g("tile_inner_offset");
  auto z2z3 = g.graph.MergeAxis({g.z2.id, g.z3.id});
  auto [z2z3T, z2z3t] = g.graph.TileSplit(z2z3->id);
  auto [z2z3TB, z2z3Tb] = g.graph.BlockSplit(z2z3T->id);
  (void)z2z3TB;

  Tiler tiler;
  SetupTiler(g.graph, tiler);

  const auto tile_inner_code = tiler.CalcFromAxis(z2z3t->id);
  EXPECT_NE(tile_inner_code.find("z2z3 = z2z3T *"), std::string::npos);
  EXPECT_EQ(tile_inner_code.find("z2z3 = block_dim_offset"), std::string::npos);

  // BlockInner 的来源轴（z2z3T）仍应使用 block_dim_offset 组合。
  const auto block_inner_code = tiler.CalcFromAxis(z2z3Tb->id);
  EXPECT_NE(block_inner_code.find("z2z3T = block_dim_offset + z2z3Tb"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtDirectGmCallOutsideBlockInnerLoop) {
  ILTestGraph g("simt_block_inner");
  BuildSimtGraph(g);
  AnnotateSimtTemplate(g.graph);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);

  Kernel kernel("simt_block_inner");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  const size_t block_offset = generated.find("block_dim_offset");
  const size_t indirect_load = generated.find("// IndirectLoad SIMT");
  ASSERT_NE(block_offset, std::string::npos);
  ASSERT_NE(indirect_load, std::string::npos);
  EXPECT_LT(block_offset, indirect_load);
  EXPECT_EQ(generated.find("for (int z2z3Tb"), std::string::npos);
  EXPECT_EQ(generated.find("AllocTensor"), std::string::npos);
  EXPECT_EQ(generated.find("EnQue"), std::string::npos);
  EXPECT_EQ(generated.find("DeQue"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GroupedDirectGmCallConvertsGroupOffsetsAndClipsTail) {
  for (const int64_t total : {1L, 17L, 32L, 33L, 128L, 129L}) {
    ILTestGraph g("simt_grouped", 1L, total, 1L, total);
    BuildSimtGraph(g);
    AnnotateSimtTemplate(g.graph);
    auto il = g.graph.FindNode("indirect_load");
    ASSERT_NE(il, nullptr);
    ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
    TemplateAxes axes;
    ASSERT_EQ(GetTemplateAxes(il, axes), af::SUCCESS);
    for (const auto &axis : g.graph.GetAllAxis()) {
      if (axis->type == af::Axis::kAxisTypeTileInner) {
        axes.tile_inner_axis = axis->id;
        axes.tile_outer_axis = axis->split_pair_other_id;
      }
    }
    ASSERT_NE(axes.tile_inner_axis, af::kIdNone);
    const int64_t group_size = std::min(32L, total);
    g.graph.FindAxis(axes.tile_inner_axis)->size = af::Symbol(group_size);
    g.graph.FindAxis(axes.tile_outer_axis)->size = af::Symbol((total + group_size - 1L) / group_size);
    ASSERT_EQ(SetTemplateAxes(il, axes), af::SUCCESS);
    Kernel kernel("simt_grouped");
    std::string generated;
    ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
    if (group_size > 1L) {
      EXPECT_NE(generated.find("simt_element_offset = static_cast<uint32_t>(block_dim_offset) * " +
                               std::to_string(group_size) + "ULL"),
                std::string::npos);
      EXPECT_NE(generated.find("simt_actual_elements = simt_element_offset <"), std::string::npos);
      EXPECT_NE(generated.find("static_cast<uint32_t>(simt_actual_elements), simt_element_offset"), std::string::npos);
    } else {
      EXPECT_EQ(generated.find("simt_element_offset"), std::string::npos);
    }
    EXPECT_EQ(generated.find("for (int z2z3Tb"), std::string::npos);
  }
}

// [动态 shape 分组调用点] tile 外层按组计数（内层 1 个元素）时，调用点用「块号 × 组大小」得到元素范围，
// 尾块按运行期总长裁剪；不再走按 block_dim_offset 换算的静态分组形式。
TEST_F(IndirectLoadConstructFromNodesTest, RuntimeGroupedDirectGmCallMapsBlockIndexToElementRange) {
  // 65 组、每块 2 组时最后一块只剩 1 组：块起点必须按固定的每块组数计算。
  for (const int64_t groups : {1L, 2L, 65L}) {
    ILTestGraph g("simt_runtime_grouped", 1L, groups, 1L, groups);
    BuildSimtGraph(g);
    AnnotateSimtTemplate(g.graph);
    auto il = g.graph.FindNode("indirect_load");
    ASSERT_NE(il, nullptr);
    ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
    TemplateAxes axes;
    ASSERT_EQ(GetTemplateAxes(il, axes), af::SUCCESS);
    for (const auto &axis : g.graph.GetAllAxis()) {
      if (axis->type == af::Axis::kAxisTypeTileInner) {
        axes.tile_inner_axis = axis->id;
        axes.tile_outer_axis = axis->split_pair_other_id;
      }
    }
    ASSERT_NE(axes.tile_inner_axis, af::kIdNone);
    g.graph.FindAxis(axes.tile_inner_axis)->size = af::Symbol(1L);
    g.graph.FindAxis(axes.tile_outer_axis)->size = af::Symbol(groups);
    axes.tile_group_elements = 32L;
    ASSERT_EQ(SetTemplateAxes(il, axes), af::SUCCESS);
    Kernel kernel("simt_runtime_grouped");
    std::string generated;
    ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
    EXPECT_NE(generated.find("Tb_loop_size) * 32ULL;"), std::string::npos);
    EXPECT_NE(generated.find("simt_element_offset = static_cast<uint32_t>(block_dim_offset) * 32ULL;"),
              std::string::npos);
    EXPECT_NE(generated.find("simt_actual_elements = simt_element_offset <"), std::string::npos);
    EXPECT_NE(generated.find("static_cast<uint32_t>(simt_actual_elements), simt_element_offset"), std::string::npos);
    EXPECT_EQ(generated.find("simt_block_elements"), std::string::npos);
  }
}

TEST_F(IndirectLoadConstructFromNodesTest, SplitFloat32StoreDoesNotRecordIdentityOutput) {
  // FP32 直接写回仍不能放宽拆轴 Store 的身份输出条件。
  ILTestGraph g("simt_f32_identity");
  BuildSimtGraph(g, false, false, false, ge::DT_FLOAT);
  AnnotateSimtTemplate(g.graph, ge::DT_FLOAT);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il), af::SUCCESS);

  Kernel kernel("simt_f32_identity");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimt<"), std::string::npos);
  const auto params = ascir_param::GetIndirectLoadNodeParams(il);
  ASSERT_NE(params, nullptr);
  ASSERT_EQ(params->calls.size(), 1U);
  const auto &emitted = params->calls.front();
  EXPECT_EQ(emitted.template_id, ascir::TemplateId::kIndirectLoadSimt);
  EXPECT_EQ(emitted.input_dtype, ge::DT_FLOAT);
  EXPECT_FALSE(emitted.is_simt_identity_gather);
  EXPECT_FALSE(emitted.simt_embedding_mte_body_eligible);
  EXPECT_TRUE(emitted.is_simt_linear_gather);
  std::string definition;
  GenerateSimtFuncDefinitionFromGraph(g, definition);
  EXPECT_EQ(emitted.is_simt_identity_gather, definition.find("kSimtOutputIdentity = true") != std::string::npos);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il), af::SUCCESS);
  EXPECT_TRUE(ascir_param::GetIndirectLoadNodeParams(il)->calls.empty());
}

TEST_F(IndirectLoadConstructFromNodesTest, SplitBfloat16StoreDoesNotRecordIdentityOutput) {
  // Lossless casts do not relax the Store stride predicate used by the emitted Body.
  ILTestGraph g("simt_bf16_no_cast");
  BuildSimtGraph(g, false, false, false, ge::DT_BF16);
  AnnotateSimtTemplate(g.graph, ge::DT_BF16);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il), af::SUCCESS);
  Kernel kernel("simt_bf16_no_cast");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  const auto params = ascir_param::GetIndirectLoadNodeParams(il);
  ASSERT_NE(params, nullptr);
  ASSERT_EQ(params->calls.size(), 1U);
  EXPECT_EQ(params->calls.front().input_dtype, ge::DT_BF16);
  EXPECT_FALSE(params->calls.front().is_simt_identity_gather);
  EXPECT_FALSE(params->calls.front().simt_embedding_mte_body_eligible);
  EXPECT_FALSE(params->calls.front().is_simt_linear_gather);
  std::string definition;
  GenerateSimtFuncDefinitionFromGraph(g, definition);
  EXPECT_EQ(params->calls.front().is_simt_identity_gather,
            definition.find("kSimtOutputIdentity = true") != std::string::npos);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il), af::SUCCESS);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtMultiOutputCall) {
  ILTestGraph g("simt_multi_output_call");
  BuildSimtGraph(g, true);
  AnnotateSimtTemplate(g.graph);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il), af::SUCCESS);

  Kernel kernel("simt_multi_output_call");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated, {"y", "second_y"}), af::SUCCESS);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimt<"), std::string::npos);
  EXPECT_NE(generated.find("OutputTargets"), std::string::npos);
  EXPECT_NE(generated.find("global_2.GetPhyAddr()"), std::string::npos);
  EXPECT_NE(generated.find("global_10.GetPhyAddr()"), std::string::npos);
  // Multiple output chains do not emit kSimtOutputIdentity.
  const auto params = ascir_param::GetIndirectLoadNodeParams(il);
  ASSERT_NE(params, nullptr);
  ASSERT_EQ(params->calls.size(), 1U);
  EXPECT_FALSE(params->calls.front().is_simt_identity_gather);
  EXPECT_EQ(params->calls.front().simt_gm_store_count, 0U);
  ASSERT_EQ(ascir_param::ResetIndirectLoadNodeParams(il), af::SUCCESS);
}

// x1 生产链的 direct-GM 边界 Load 携带 ir_attr.offset（index_select(split(x)) 的
// 行窗口基址形态）：边界 Load 被 skips_api_emit 旁路后，offset 必须合成回 gather
// 基址，否则 kernel 取错数据行（Baize 0002 根因）。
TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtInputPtrWithViewOffsetFromBoundaryLoad) {
  ILTestGraph g("simt_input_view_offset");
  BuildSimtGraph(g);
  AnnotateSimtTemplate(g.graph);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  auto x_load = g.graph.FindNode("x_load");
  ASSERT_NE(x_load, nullptr);
  ASSERT_EQ(dynamic_cast<Load::AscLoadIrAttrDef &>(*x_load->attr.ir_attr).SetOffset(af::Symbol(64L)), af::SUCCESS);

  Kernel kernel("simt_input_view_offset");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  EXPECT_NE(generated.find("AscendC::IndirectLoadSimt<"), std::string::npos);
  EXPECT_NE(generated.find(".GetPhyAddr() + static_cast<uint64_t>(64)"), std::string::npos) << generated;
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesStaticPowerOfTwoPolicyWithUint32Offsets) {
  ILTestGraph g("simt_static_power_of_two", 2, 8, 2, 8);
  BuildSimtGraph(g);
  AnnotateSimtTemplate(g.graph);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);

  Kernel kernel("simt_static_power_of_two");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  EXPECT_NE(generated.find("IndirectLoadSimtCase>(0), uint32_t, 2, 1, 1ULL, 8ULL, 1ULL, 8ULL"), std::string::npos);
  EXPECT_NE(generated.find("IndirectLoadSimtParams<IndirectLoadSimtCase> indirect_load_simt_params{}"),
            std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesStaticInnerPolicyForLastAxis) {
  ILTestGraph g("simt_static_inner", 2, 7, 2, 7);
  BuildSimtGraph(g);
  AnnotateSimtTemplate(g.graph);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);

  Kernel kernel("simt_static_inner");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx"}, kernel, generated), af::SUCCESS);
  EXPECT_NE(generated.find("IndirectLoadSimtCase>(1), uint32_t, 2, 1, 1ULL, 7ULL, 1ULL, 7ULL"), std::string::npos);
  EXPECT_NE(generated.find("indirect_load_simt_params{static_cast<uint32_t>(7)}"), std::string::npos);
}

TEST_F(IndirectLoadConstructFromNodesTest, GeneratesSimtPostReduceCallWithUbOutput) {
  ILTestGraph g("simt_post_reduce");
  BuildSimtPostReduceGraph(g);
  AnnotateSimtTemplate(g.graph);
  auto il = g.graph.FindNode("indirect_load");
  auto output_transform = g.graph.FindNode("output_transform");
  ASSERT_NE(il, nullptr);
  ASSERT_NE(output_transform, nullptr);
  ASSERT_EQ(SetTemplateRole(il, TemplateRole::kSimtOp), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(output_transform, TemplateRole::kSimtInlineTransform), af::SUCCESS);

  Kernel kernel("simt_post_reduce");
  std::string generated;
  ASSERT_EQ(ParseGraphAndGenerateLoop(g, {"x", "idx", "addend"}, kernel, generated), af::SUCCESS);
  EXPECT_NE(generated.find("// IndirectLoad SIMT"), std::string::npos);
  EXPECT_NE(generated.find("AllocTensor"), std::string::npos);
  EXPECT_NE(generated.find("static_cast<uint32_t>"), std::string::npos);
  EXPECT_EQ(generated.find("y_ptr"), std::string::npos);
}

// ==================== fused member input tensor resolution =============
void BuildFusedMemberInputGraph(ILTestGraph &g) {
  const af::Expression One = af::sym::kSymbolOne;
  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = ge::DT_FLOAT16;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Load x_load("x_load");
  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = ge::DT_FLOAT16;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, g.s3};
  *idx_data.y.strides = {g.s3, One};

  Load idx_load("idx_load");
  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, g.s3};
  *idx_load.y.strides = {g.s3, One};

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  il.x1 = x_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(1);
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  // direct-GM 输入边界（kSimtInputBoundary 语义）：skips_api_emit、不注册 tpipe、
  // 不生成 api call——fused 路径按视图 id 直查会失败，须经回溯解析。
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("x_load"), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("indirect_load"), TemplateRole::kSimtOp), af::SUCCESS);
  // 显式分配输出 tensor id（未调度图的默认 id 不区分，无法构造"边界视图已分配、
  // GM 源已注册"的调度后状态）；resolver 首次查找读直接生产者（x_load）的输出 id。
  g.graph.FindNode("x")->outputs[0].attr.mem.tensor_id = 0;
  g.graph.FindNode("x_load")->outputs[0].attr.mem.tensor_id = 4;
  g.graph.FindNode("idx")->outputs[0].attr.mem.tensor_id = 3;
  g.graph.FindNode("idx_load")->outputs[0].attr.mem.tensor_id = 5;
  g.graph.FindNode("indirect_load")->outputs[0].attr.mem.tensor_id = 1;
}

TEST(IndirectLoadApiCallTest, ResolveFusedMemberInputTensorWalksSkippedBoundaryToData) {
  ILTestGraph g("fused_member_input_walk");
  BuildFusedMemberInputGraph(g);
  const auto member = g.graph.FindNode("indirect_load");
  const auto data_node = g.graph.FindNode("x");
  const auto load_node = g.graph.FindNode("x_load");
  ASSERT_NE(member, nullptr);
  ASSERT_NE(data_node, nullptr);
  ASSERT_NE(load_node, nullptr);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  // 仅注册 GM 源（Data 输出张量）——模拟 input_nodes 注册路径；边界 Load 不注册。
  tpipe.AddTensor(*data_node->outputs()[0]);

  const auto *resolved = codegen::ResolveFusedMemberInputTensor(tpipe, member);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->id, data_node->outputs()[0]->attr.mem.tensor_id);
}

TEST(IndirectLoadApiCallTest, ResolveFusedMemberInputTensorPrefersRegisteredViewTensor) {
  ILTestGraph g("fused_member_input_direct");
  BuildFusedMemberInputGraph(g);
  const auto member = g.graph.FindNode("indirect_load");
  const auto data_node = g.graph.FindNode("x");
  const auto load_node = g.graph.FindNode("x_load");
  ASSERT_NE(member, nullptr);
  ASSERT_NE(data_node, nullptr);
  ASSERT_NE(load_node, nullptr);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  // 成员 value 输入视图张量已注册（无边界或边界已注册形态）：直接命中，不回溯。
  tpipe.AddTensor(*load_node->outputs()[0]);
  tpipe.AddTensor(*data_node->outputs()[0]);

  const auto *resolved = codegen::ResolveFusedMemberInputTensor(tpipe, member);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->id, load_node->outputs()[0]->attr.mem.tensor_id);
}

TEST(IndirectLoadApiCallTest, ResolveFusedMemberInputTensorFailsLoudlyOnMultiInputValueNode) {
  // 多输入 skips_api_emit 节点（Select/Mul 等）出现在 value 链上：值不再是单一 GM
  // 表，fused 单 GM 值表指针模型不支持——必须返回 nullptr 显式失败，禁止沿 input 0
  // 猜测分支把无关 Data 当值表（静默错码）。
  ILTestGraph g("fused_member_input_multi");
  const af::Expression One = af::sym::kSymbolOne;
  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = ge::DT_FLOAT16;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Load x_load("x_load");
  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = ge::DT_FLOAT16;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, g.s3};
  *idx_data.y.strides = {g.s3, One};

  Load idx_load("idx_load");
  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, g.s3};
  *idx_load.y.strides = {g.s3, One};

  // value 链：IL.x1 ← Select(cond, x_load, x_load)——三输入 skips_api_emit 节点。
  Select value_select("value_select");
  g.graph.AddNode(value_select);
  value_select.x1 = x_load.y;
  value_select.x2 = x_load.y;
  value_select.x3 = x_load.y;
  value_select.y.dtype = ge::DT_FLOAT16;
  value_select.attr.sched.axis = {g.z2.id, g.z3.id};
  *value_select.y.axis = {g.z2.id, g.z3.id};
  *value_select.y.repeats = {g.s2, g.s3};
  *value_select.y.strides = {g.s3, One};

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  il.x1 = value_select.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(1);
  il.attr.sched.axis = {g.z2.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s3};
  *il.y.strides = {g.s3, One};

  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("x_load"), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("value_select"), TemplateRole::kSimtInlineTransform), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("indirect_load"), TemplateRole::kSimtOp), af::SUCCESS);
  // 显式分配输出 tensor id：成员 value 输入视图读直接生产者（value_select）的输出
  // id=7（未注册）；GM 源（x）id=0 已注册——验证多输入节点挡住回溯、不得取到 x。
  g.graph.FindNode("x")->outputs[0].attr.mem.tensor_id = 0;
  g.graph.FindNode("x_load")->outputs[0].attr.mem.tensor_id = 4;
  g.graph.FindNode("value_select")->outputs[0].attr.mem.tensor_id = 7;
  g.graph.FindNode("idx")->outputs[0].attr.mem.tensor_id = 3;
  g.graph.FindNode("idx_load")->outputs[0].attr.mem.tensor_id = 5;

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  // GM 源已注册，但 value 链上的多输入 Select 挡住回溯——不得猜测分支取 Data。
  tpipe.AddTensor(*g.graph.FindNode("x")->outputs()[0]);

  const auto *resolved = codegen::ResolveFusedMemberInputTensor(tpipe, g.graph.FindNode("indirect_load"));
  EXPECT_EQ(resolved, nullptr);
}

// 同名节点 post-reduce 与 GM 输出两路由候选在同源文件共存的守护测试
// （SimtDefinitionSuffix 隔离）。
TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionSameNodeDistinctRoutesCoexist) {
  const std::string guard_prefix = "#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_CONTEXT_DEFINED_";
  ILTestGraph post_reduce_graph("simt_route_post_reduce");
  ILTestGraph gm_output_graph("simt_route_gm_output");
  std::string post_reduce_def;
  std::string gm_output_def;
  GenerateSimtPostReduceFuncDefinition(post_reduce_graph, post_reduce_def);
  GenerateSimtFuncDefinition(gm_output_graph, gm_output_def);

  // 模拟同一源文件：同一 graph node 的 post-reduce 候选先发射、GM 输出候选后发射。
  const std::string source = post_reduce_def + gm_output_def;

  // 两条路由的 Context/Body 定义在拼接后的源文件中同时存活。
  EXPECT_NE(source.find("struct IndirectLoadSimtContext_indirect_load_post_reduce"), std::string::npos);
  EXPECT_NE(source.find("struct IndirectLoadSimtBody_indirect_load_post_reduce"), std::string::npos);
  EXPECT_NE(source.find("struct IndirectLoadSimtContext_indirect_load_gm_output"), std::string::npos);
  EXPECT_NE(source.find("struct IndirectLoadSimtBody_indirect_load_gm_output_rec"), std::string::npos);

  // 两条路由的 Context guard 名互不相同：后缀退化回常量时二者合一，第二条定义被
  // 同名 guard 整体抑制。
  const auto context_guard_of = [&guard_prefix](const std::string &definition) {
    const auto begin = definition.find(guard_prefix);
    EXPECT_NE(begin, std::string::npos);
    const auto token_begin = begin + guard_prefix.size();
    const auto token_end = definition.find('\n', token_begin);
    EXPECT_NE(token_end, std::string::npos);
    return definition.substr(token_begin, token_end - token_begin);
  };
  const std::string post_reduce_guard = context_guard_of(post_reduce_def);
  const std::string gm_output_guard = context_guard_of(gm_output_def);
  EXPECT_NE(post_reduce_guard, gm_output_guard);

  // 各路由 Body 的 using Context 指向各自同名 Context，不被统一或交叉引用。
  EXPECT_NE(post_reduce_def.find("using Context = IndirectLoadSimtContext_indirect_load_post_reduce_rec;"),
            std::string::npos);
  EXPECT_NE(gm_output_def.find("using Context = IndirectLoadSimtContext_indirect_load_gm_output_rec;"),
            std::string::npos);
  EXPECT_EQ(post_reduce_def.find("using Context = IndirectLoadSimtContext_indirect_load_gm_output_rec;"),
            std::string::npos);
  EXPECT_EQ(gm_output_def.find("using Context = IndirectLoadSimtContext_indirect_load_post_reduce_rec;"),
            std::string::npos);

  // Body guard 同样随路由区分，且 Context/Body guard 对齐同一路由名。
  EXPECT_NE(post_reduce_def.find("#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_BODY_DEFINED_indirect_load_post_reduce_rec"),
            std::string::npos);
  EXPECT_NE(gm_output_def.find("#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_BODY_DEFINED_indirect_load_gm_output_rec"),
            std::string::npos);
}

// SIMT body 定义中 OutputTargets 成员的地址空间（__ubuf__ / __gm__），未声明时返回空串。
std::string SimtOutputTargetAddrSpace(const std::string &definition) {
  const auto begin = definition.find("struct OutputTargets {");
  if (begin == std::string::npos) {
    return std::string();
  }
  const auto end = definition.find("};", begin);
  const std::string body = definition.substr(begin, end == std::string::npos ? end : end - begin);
  if (body.find("__ubuf__") != std::string::npos) {
    return "__ubuf__";
  }
  return body.find("__gm__") != std::string::npos ? "__gm__" : "";
}

// SIMT body 定义中全部 include guard 的名字（#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_BODY_DEFINED_<name>）。
std::vector<std::string> SimtBodyGuardNames(const std::string &definition) {
  const std::string prefix = "#ifndef AUTOFUSE_INDIRECT_LOAD_SIMT_BODY_DEFINED_";
  std::vector<std::string> guards;
  for (size_t pos = definition.find(prefix); pos != std::string::npos;
       pos = definition.find(prefix, pos + prefix.size())) {
    const auto token_end = definition.find('\n', pos);
    guards.emplace_back(definition.substr(pos + prefix.size(), token_end - pos - prefix.size()));
  }
  return guards;
}

// kEmbedding 形态的 post-Reduce 候选定义（IL(axis=0) → Add → Sum → store，UB 局部目标 + 归约尾链）。
void GenerateSimtEmbeddingPostReduceFuncDefinition(ILTestGraph &g, std::string &definition) {
  SimtCodegenContext context;
  BuildSimtEmbeddingPostReduceGraph(g);
  AnnotateSimtEmbeddingPostReduceTemplate(g.graph);
  GenerateSimtFuncDefinitionFromGraph(g, definition);
}

// kEmbedding 形态的 UB 局部目标候选定义（边界化：value 直写 UB，无 post-Reduce，归约在别处）。
void GenerateSimtEmbeddingUbTargetFuncDefinition(ILTestGraph &g, std::string &definition) {
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g);
  AnnotateSimtEmbeddingTemplate(g.graph);
  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  il_node->outputs[0].attr.que.id = af::kIdNone;
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtBoundaryFusion(il_node, true), af::SUCCESS);
  bool metadata_supported = false;
  ASSERT_EQ(ascgen_utils::indirect_load::FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  GenerateSimtFuncDefinitionFromGraph(g, definition);
}

// 同名节点三种输出路由候选在同源文件共存的守护测试（kEmbedding 路由）。路由后缀按
// value 落点取值：post-Reduce（UB 局部目标 + 归约尾链）、UB 局部目标（无 post-Reduce，
// 边界化/组成员按 tile 写回）、GM 直写，三者的 Context/OutputTargets/Store 定义互不相同。
// 后缀若按 has_post_reduce_ 二分，UB 局部目标与 GM 直出同名，后者被同名 guard 整体抑制，
// 其调用点以 __gm__ 指针初始化 __ubuf__ 成员（rand_fuzz_0030 设备侧编译失败根因）。
TEST(IndirectLoadApiCallTest, GenerateFuncDefinitionSameNodeDistinctRoutesCoexistEmbedding) {
  ILTestGraph post_reduce_graph("simt_embedding_route_post_reduce");
  ILTestGraph ub_target_graph("simt_embedding_route_ub_target");
  ILTestGraph gm_output_graph("simt_embedding_route_gm_output");
  std::vector<std::pair<std::string, std::string>> routes;  // (路由后缀, 定义文本)
  std::string definition;
  GenerateSimtEmbeddingPostReduceFuncDefinition(post_reduce_graph, definition);
  routes.emplace_back("post_reduce_emb", definition);
  GenerateSimtEmbeddingUbTargetFuncDefinition(ub_target_graph, definition);
  routes.emplace_back("ub_output_emb", definition);
  GenerateSimtEmbeddingFuncDefinition(gm_output_graph, definition);
  routes.emplace_back("gm_output_emb", definition);
  // 模拟同一源文件：三条路由的候选依次发射。
  std::string source;
  std::vector<std::vector<std::string>> guards;
  for (const auto &route : routes) {
    source += route.second;
    EXPECT_NE(route.second.find("struct IndirectLoadSimtContext_indirect_load_" + route.first), std::string::npos);
    EXPECT_NE(route.second.find("struct IndirectLoadSimtBody_indirect_load_" + route.first), std::string::npos);
    guards.emplace_back(SimtBodyGuardNames(route.second));
    EXPECT_FALSE(guards.back().empty());
  }
  // 不再出现无路由后缀的裸名（kEmbedding 豁免已去除）。
  EXPECT_EQ(source.find("struct IndirectLoadSimtContext_indirect_load {"), std::string::npos);
  // value 落点：两条 UB 路由写 __ubuf__ 局部目标，GM 直出写 __gm__。
  EXPECT_EQ(SimtOutputTargetAddrSpace(routes[0UL].second), std::string("__ubuf__"));
  EXPECT_EQ(SimtOutputTargetAddrSpace(routes[1UL].second), std::string("__ubuf__"));
  EXPECT_EQ(SimtOutputTargetAddrSpace(routes[2UL].second), std::string("__gm__"));
  // 每条路由的 body guard 带自己的路由后缀，且任意两条路由的 guard 互不相交。
  for (size_t i = 0UL; i < routes.size(); ++i) {
    for (const auto &guard : guards[i]) {
      EXPECT_EQ(guard.find("indirect_load_" + routes[i].first), 0UL) << guard;
    }
    for (size_t j = i + 1UL; j < routes.size(); ++j) {
      EXPECT_EQ(std::find_first_of(guards[i].begin(), guards[i].end(), guards[j].begin(), guards[j].end()),
                guards[i].end())
          << routes[i].first << " must not share a body guard with " << routes[j].first;
    }
  }
}

// [边界化·语义名采集点] 边界化形态的最终 API feature 必须带 GatherOnly 维度，与全链折叠
// 形态（SIMT/<role>/Offset32）区分实现身份（ATT/TopN/cache 用该名称）。
void ExpectBoundaryFusionSemanticFeature(const af::AscNodePtr &il_node) {
  const auto api_param = codegen::CodegenApiParam::TryGetNodeApiParam(il_node);
  ASSERT_NE(api_param, nullptr);
  EXPECT_NE(api_param->semantic_feature.find("GatherOnly"), std::string::npos)
      << "semantic feature must mark boundary fusion, got: " << api_param->semantic_feature;
  EXPECT_EQ(api_param->semantic_feature.rfind("SIMT/", 0UL), 0UL) << api_param->semantic_feature;
}

// 便捷入口 Generate(tpipe, axis, result) 不经过 BuildApiParam，需先注册 CodegenApiParam，
// 否则 SetSemanticFeature 无写入目标（生产路径由框架统一注册）。
void SeedCodegenApiParam(const af::AscNodePtr &node) {
  auto param = std::make_shared<codegen::CodegenApiParam>();
  param->api_name = "IndirectLoadRegApiCall";
  ASSERT_EQ(codegen::CodegenApiParam::Register(node, param), af::SUCCESS);
}

ascir::AxisId FindAxisIdByName(const af::AscGraph &graph, const char *name) {
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == name) {
      return axis->id;
    }
  }
  return af::kIdNone;
}

// [边界化·调用点] flag 置位驱动的边界化形态（与组员空链同构）：metadata 空链 local target
// （target == value tensor）、Init 通过（local target 不伴随 post-Reduce 的断言）、
// invocation 逐 tile（actual_size = value 向量化元素数、offset = (block_dim_offset + Tb) ×
// tile 元素数；整核 <Tb>_loop_size 实参不出现）、显式 TensorAlloc 跳过（通用 AllocOutputs
// 已声明 value tensor，此处再发即设备侧重定义）。
TEST(IndirectLoadApiCallTest, GenerateSimtBoundaryFusionLocalTargetUsesPerTileFormWithoutExplicitAlloc) {
  ILTestGraph g("simt_boundary_fusion");
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g);
  AnnotateSimtEmbeddingTemplate(g.graph);

  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  // 边界化 value tensor 形态：非租户 TBuf（通用 AllocOutputs 声明，非 Queue 生命周期）。
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  il_node->outputs[0].attr.que.id = af::kIdNone;
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtBoundaryFusion(il_node, true), af::SUCCESS);
  bool metadata_supported = false;
  ASSERT_EQ(ascgen_utils::indirect_load::FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);
  ascgen_utils::indirect_load::IndirectLoadLoweringMetadata metadata;
  ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il_node, metadata), af::SUCCESS);
  EXPECT_FALSE(metadata.simt.has_post_reduce);
  ASSERT_EQ(metadata.simt.output_chains.size(), 1UL);
  EXPECT_TRUE(metadata.simt.output_chains[0].local_target);
  EXPECT_EQ(metadata.simt.output_chains[0].target_tensor_id, metadata.simt.value_tensor_id);
  EXPECT_EQ(metadata.simt.output_result_tensor_id, metadata.simt.value_tensor_id);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  EXPECT_EQ(call.Init(il_node), af::SUCCESS);

  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);
  // value tensor（local target 寻址与元素计数依赖）。
  tpipe.AddTensor(*il_node->outputs()[0]);

  const ascir::AxisId outer_tb = FindAxisIdByName(g.graph, "z2z3Tb");
  ASSERT_NE(outer_tb, af::kIdNone);
  SeedCodegenApiParam(il_node);

  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {outer_tb}, result), af::SUCCESS);
  // local target 为 UB 局部目标（区别于 GM 直写链目标）。
  EXPECT_NE(result.find("(__ubuf__ "), std::string::npos);
  // 逐 tile 形态：整核 <Tb>_loop_size 实参不得出现；offset 为 (block_dim_offset+Tb)×tile。
  EXPECT_EQ(result.find("_loop_size"), std::string::npos)
      << "boundary fusion must use the per-tile form, not the whole-core loop size.";
  EXPECT_NE(result.find(")) * "), std::string::npos)
      << "per-tile offset must be (block_dim_offset + Tb) * tile element count.";
  // 显式 TensorAlloc 跳过：invocation 段不得出现 buffer 定义（TensorAlloc 的
  // ReinterpretCast 赋值文本）——通用 AllocOutputs 已声明 value tensor，重复定义会
  // 在设备侧编译期失败（fuzz 用例 afError 族的回归锚点）。
  EXPECT_EQ(result.find(".template ReinterpretCast<"), std::string::npos)
      << "boundary fusion must skip the explicit TensorAlloc for the value tensor.";
  ExpectBoundaryFusionSemanticFeature(il_node);
}

// 单 gather 边界化写回的两个视图分支：vectorized 对齐（对齐行）/ 非 inner 末轴（拒绝后
// 回退紧凑）。公共装配收敛一处，避免用例复制。
enum class BoundaryRowView { kVectorizedAligned, kNonInnerVectorized, kVectorizedDynamic };

// value tensor 按 lowering metadata 的 target id 注册（与链判据同源，可能与 IL 输出 id
// 不同）。对齐分支：终化已把 value 视图重写为 tile 轴 rank-3（tile 轴尺寸与 metadata
// inner 不可证等，按设计走 packed），模拟调度对齐推断的产物须整体重置为逻辑 rank-2 视
// 图（axis/repeats/strides 三件套同源，末轴尺寸与 metadata inner 为同一表达式），行距
// Align(inner, 16)=32；拒绝分支：vectorized 末轴非 inner，由秩/末轴校验拒绝后回退紧凑。
void RegisterBoundaryValueTensor(ILTestGraph &g, const af::AscNodePtr &il_node, BoundaryRowView view, TPipe &tpipe) {
  ascgen_utils::indirect_load::IndirectLoadLoweringMetadata meta;
  ASSERT_EQ(ascgen_utils::indirect_load::GetLoweringMetadata(il_node, meta), af::SUCCESS);
  ASSERT_FALSE(meta.simt.output_chains.empty());
  il_node->outputs[0].attr.mem.tensor_id = meta.simt.output_chains[0].target_tensor_id;
  if (view == BoundaryRowView::kVectorizedAligned) {
    il_node->outputs[0].attr.axis = {g.z2.id, g.z3.id};
    il_node->outputs[0].attr.repeats = {g.s2, g.s3};
    il_node->outputs[0].attr.strides = {af::Symbol(32L), af::sym::kSymbolOne};
    il_node->outputs[0].attr.vectorized_axis.clear();
    il_node->outputs[0].attr.vectorized_strides.clear();
  } else if (view == BoundaryRowView::kVectorizedDynamic) {
    // 动态行宽：inner 为运行期符号（图用 CreateSizeVar 构造）、行距常量 32（≠inner）→
    // 写回走乘移除法分支（UintDiv + rt_size_N/magic/shift，Context 预算）。
    il_node->outputs[0].attr.axis = {g.z2.id, g.z3.id};
    il_node->outputs[0].attr.repeats = {g.s2, g.s3};
    il_node->outputs[0].attr.strides = {af::Symbol(32L), af::sym::kSymbolOne};
    il_node->outputs[0].attr.vectorized_axis = {g.z2.id, g.z3.id};
    il_node->outputs[0].attr.vectorized_strides = {af::Symbol(32L), af::sym::kSymbolOne};
  } else {
    il_node->outputs[0].attr.strides = {af::Symbol(18L), af::sym::kSymbolOne};
    il_node->outputs[0].attr.vectorized_axis = {g.z2.id};
    il_node->outputs[0].attr.vectorized_strides = {af::Symbol(32L)};
  }
  tpipe.AddTensor(*il_node->outputs()[0]);
}

void EmitBoundaryFusionLocalRowBody(BoundaryRowView view, std::string &definition) {
  // 动态行宽分支用 CreateSizeVar 符号尺寸构图（inner 非编译期常量），其余分支用常量图。
  std::unique_ptr<ILTestGraph> graph_holder(view == BoundaryRowView::kVectorizedDynamic
                                                ? new ILTestGraph("simt_boundary_fusion_local_row_dyn")
                                                : new ILTestGraph("simt_boundary_fusion_local_row", 8L, 64L, 4L, 18L));
  ILTestGraph &g = *graph_holder;
  SimtCodegenContext context;
  BuildSimtEmbeddingGraph(g);
  AnnotateSimtEmbeddingTemplate(g.graph);

  auto il_node = g.graph.FindNode("indirect_load");
  ASSERT_NE(il_node, nullptr);
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecCalc;
  il_node->outputs[0].attr.que.id = af::kIdNone;
  il_node->outputs[0].attr.buf.id = 0;
  il_node->outputs[0].attr.opt.merge_scope = af::kIdNone;
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtBoundaryFusion(il_node, true), af::SUCCESS);
  bool metadata_supported = false;
  ASSERT_EQ(ascgen_utils::indirect_load::FinalizeLoweringMetadata(il_node, metadata_supported), af::SUCCESS);
  ASSERT_TRUE(metadata_supported);

  IndirectLoadRegApiCall call("IndirectLoadRegApiCall");
  EXPECT_EQ(call.Init(il_node), af::SUCCESS);
  Tiler tiler;
  SetupTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  ApiTensor x1, x2;
  x1.id = il_node->inputs[0].attr.mem.tensor_id;
  x2.id = il_node->inputs[1].attr.mem.tensor_id;
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  tpipe.AddTensor(il_node->inputs[0]);
  tpipe.AddTensor(il_node->inputs[1]);
  RegisterBoundaryValueTensor(g, il_node, view, tpipe);

  const ascir::AxisId outer_tb = FindAxisIdByName(g.graph, "z2z3Tb");
  ASSERT_NE(outer_tb, af::kIdNone);
  SeedCodegenApiParam(il_node);
  std::stringstream definition_stream;
  ASSERT_EQ(call.GenerateFuncDefinition(tpipe, tiler, definition_stream), af::SUCCESS);
  definition = definition_stream.str();
}

// [单 gather 边界化·对齐行] 完整视图紧凑、vectorized 视图对齐（行 stride 32）：
// vectorized 优先，写回按 32 行距（local_index / 18 * 32 + local_index % 18）。
// [单 gather 边界化·末轴校验] vectorized 末轴不是 inner：拒绝该视图，回退完整紧凑视图，
// 写回退化为 local_index——不得按非 inner 轴步长错位写回。
// [单 gather 边界化·对齐行] value tensor 按 lowering metadata 的 target id 注册，完整视图
// 行距 32（Align(18,16)）→ 写回必须按 32 行距（local_index / 18 * 32 + local_index % 18）。
TEST(IndirectLoadApiCallTest, GenerateSimtBoundaryFusionUsesAlignedLocalRowWriteback) {
  std::string definition;
  EmitBoundaryFusionLocalRowBody(BoundaryRowView::kVectorizedAligned, definition);
  EXPECT_NE(definition.find("local_index / (18)"), std::string::npos)
      << "aligned local target must divide by the logical inner width";
  EXPECT_NE(definition.find("* (32)"), std::string::npos) << "padded row stride must be used for aligned local target";
  EXPECT_EQ(definition.find("targets.output0[local_index] = outputs.output0;"), std::string::npos);
}

TEST(IndirectLoadApiCallTest, GenerateSimtBoundaryFusionRejectsNonInnerVectorizedAxis) {
  std::string definition;
  EmitBoundaryFusionLocalRowBody(BoundaryRowView::kNonInnerVectorized, definition);
  EXPECT_NE(definition.find("targets.output0[local_index] = outputs.output0;"), std::string::npos)
      << "non-inner vectorized axis must be rejected; compact full view stays packed";
  EXPECT_EQ(definition.find("local_index / ("), std::string::npos);
}

// [单 gather 边界化·动态行宽] inner 为运行期符号、行距常量 32（≠inner）：写回索引的商/模
// 走 UintDiv 乘移序列（rt_size_N 配对 magic/shift，Context 初始化处预算一次），不得直译软
// 件除模（AIV 无硬件除法器，逐元素除模为与图规模无关的固定开销）。
TEST(IndirectLoadApiCallTest, GenerateSimtBoundaryFusionDynamicRowWidthUsesMagicDiv) {
  std::string definition;
  EmitBoundaryFusionLocalRowBody(BoundaryRowView::kVectorizedDynamic, definition);
  EXPECT_NE(definition.find("Simt::UintDiv(static_cast<uint64_t>(local_index), context.rt_div_magic_"),
            std::string::npos)
      << "dynamic row width must use the magic/shift division sequence on the wide-type dividend";
  EXPECT_NE(definition.find("context.rt_size_"), std::string::npos)
      << "dynamic inner width must be carried via the Context runtime size field";
  EXPECT_EQ(definition.find("(local_index / ("), std::string::npos)
      << "dynamic row width must not emit a literal software division";
}
