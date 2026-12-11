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
#include <array>
#include <string>
#include <vector>
#include "ascir_ops.h"
#include "attr_utils.h"
#include "codegen_kernel.h"
#include "elewise/compare_api_call.h"
#include "elewise/where_api_call.h"
#include "graph_pass/compare_select_bit_mask_pass.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

namespace {
constexpr int64_t kCompareId = 0;
constexpr int64_t kSelectId = 1;

// 轴大小：symbolic 为 true 时该轴大小是一个符号变量，否则取 const_value
struct SizeSpec {
  bool symbolic{false};
  int64_t const_value{1};
};

// 向量轴步长：symbol_index 为 -1 表示常量 const_value，否则表示第 symbol_index 个尾部轴符号大小的 mult 倍
struct StrideSpec {
  int64_t const_value{1};
  int32_t symbol_index{-1};
  int64_t mult{1};
};

// where(gt(load_x, 1.0), load_a, load_b)，输入为 float，比较输出为 uint8 条件掩码。
// 各 tensor 的向量轴为 z0 到 z(N-1)，z0 的大小是符号变量，表示行数；尾部各轴的大小与步长由用例指定。
struct BitMaskLayoutCase {
  std::vector<SizeSpec> tail_sizes;
  std::vector<StrideSpec> x_strides;     // 比较输入
  std::vector<StrideSpec> mask_strides;  // 比较输出
  std::vector<StrideSpec> data_strides;  // Select 的两个数据分支与输出
  bool compare_marked{true};
  bool share_mask{false};  // 为 true 时再接入一个以比较输出为条件的 Select 节点
};

af::Expression ToExpression(const StrideSpec &spec, const std::vector<af::Expression> &tail_symbols) {
  if (spec.symbol_index < 0) {
    return af::Expression(af::Symbol(spec.const_value));
  }
  af::Expression expr = tail_symbols.at(static_cast<size_t>(spec.symbol_index));
  for (int64_t i = 1; i < spec.mult; i++) {
    expr = expr + tail_symbols.at(static_cast<size_t>(spec.symbol_index));
  }
  return expr;
}

// 运算对象需要存活到代码生成结束，因此与图、布局信息一起作为上下文成员保存
struct BitMaskCodeContext {
  af::AscGraph graph{"test_graph"};
  af::Expression s0;
  std::vector<af::Expression> tail_symbols;
  std::vector<af::Expression> repeats;
  std::vector<af::Axis> axes;
  std::vector<af::AxisId> axis_ids;
  std::vector<af::Expression> x_strides;
  std::vector<af::Expression> mask_strides;
  std::vector<af::Expression> data_strides;
  Data x_op{"x", graph};
  Data a_op{"a", graph};
  Data b_op{"b", graph};
  Load load_op{"load"};
  Load load_a_op{"load_a"};
  Load load_b_op{"load_b"};
  Gt gt_op{"gt"};
  Where where_op{"where"};
  Where where2_op{"where2"};
  Scalar constant_op{"constant"};
  af::AscNodePtr load;
  af::AscNodePtr load_a;
  af::AscNodePtr load_b;
  af::AscNodePtr gt;
  af::AscNodePtr where;
  af::AscNodePtr constant_node;
  codegen::Tiler tiler;
  codegen::TPipe tpipe{"tpipe", tiler};
};

void CreateBitMaskAxes(const BitMaskLayoutCase &param, BitMaskCodeContext &ctx) {
  ctx.s0 = ctx.graph.CreateSizeVar("s0");
  const af::Axis &z0 = ctx.graph.CreateAxis("z0", ctx.s0);
  ctx.axes.push_back(z0);
  ctx.axis_ids.push_back(z0.id);
  ctx.repeats.push_back(ctx.s0);
  for (size_t i = 0; i < param.tail_sizes.size(); i++) {
    const SizeSpec &size = param.tail_sizes[i];
    af::Expression size_expr;
    if (size.symbolic) {
      ctx.tail_symbols.push_back(ctx.graph.CreateSizeVar("s" + std::to_string(i + 1U)));
      size_expr = ctx.tail_symbols.back();
    } else {
      size_expr = af::Expression(af::Symbol(size.const_value));
    }
    const af::Axis &axis = ctx.graph.CreateAxis("z" + std::to_string(i + 1U), size_expr);
    ctx.axes.push_back(axis);
    ctx.axis_ids.push_back(axis.id);
    ctx.repeats.push_back(size_expr);
  }
}

void CreateBitMaskStrides(const BitMaskLayoutCase &param, BitMaskCodeContext &ctx) {
  const auto to_strides = [&ctx](const std::vector<StrideSpec> &specs) {
    std::vector<af::Expression> strides;
    for (const StrideSpec &spec : specs) {
      strides.push_back(ToExpression(spec, ctx.tail_symbols));
    }
    return strides;
  };
  ctx.x_strides = to_strides(param.x_strides);
  ctx.mask_strides = to_strides(param.mask_strides);
  ctx.data_strides = to_strides(param.data_strides);
  for (const std::vector<af::Expression> *strides : {&ctx.x_strides, &ctx.mask_strides, &ctx.data_strides}) {
    EXPECT_EQ(strides->size(), param.tail_sizes.size() + 1U);
  }
}

void AddBitMaskNodes(const BitMaskLayoutCase &param, BitMaskCodeContext &ctx) {
  ctx.constant_op.ir_attr.SetValue("1.0");
  ctx.graph.AddNode(ctx.load_op);
  ctx.graph.AddNode(ctx.load_a_op);
  ctx.graph.AddNode(ctx.load_b_op);
  ctx.graph.AddNode(ctx.gt_op);
  ctx.graph.AddNode(ctx.where_op);
  if (param.share_mask) {
    ctx.where2_op.x1 = ctx.gt_op.y;
    ctx.where2_op.x2 = ctx.load_a_op.y;
    ctx.where2_op.x3 = ctx.load_b_op.y;
    ctx.graph.AddNode(ctx.where2_op);
  }
  ctx.graph.AddNode(ctx.constant_op);
}

void LinkBitMaskNodes(BitMaskCodeContext &ctx) {
  const std::array<Load *, 3U> load_ops = {&ctx.load_op, &ctx.load_a_op, &ctx.load_b_op};
  const std::array<Data *, 3U> data_ops = {&ctx.x_op, &ctx.a_op, &ctx.b_op};
  const std::array<std::vector<af::Expression>, 3U> load_strides = {ctx.x_strides, ctx.data_strides, ctx.data_strides};
  for (size_t i = 0; i < load_ops.size(); i++) {
    load_ops[i]->x = data_ops[i]->y;
    load_ops[i]->attr.sched.axis = ctx.axis_ids;
    *load_ops[i]->y.axis = ctx.axis_ids;
    *load_ops[i]->y.repeats = ctx.repeats;
    *load_ops[i]->y.strides = load_strides[i];
  }
  ctx.gt_op.x1 = ctx.load_op.y;
  ctx.gt_op.x2 = ctx.constant_op.y;
  *ctx.gt_op.y.axis = ctx.axis_ids;
  *ctx.gt_op.y.repeats = ctx.repeats;
  *ctx.gt_op.y.strides = ctx.mask_strides;
  ctx.where_op.x1 = ctx.gt_op.y;
  ctx.where_op.x2 = ctx.load_a_op.y;
  ctx.where_op.x3 = ctx.load_b_op.y;
  *ctx.where_op.y.axis = ctx.axis_ids;
  *ctx.where_op.y.repeats = ctx.repeats;
  *ctx.where_op.y.strides = ctx.data_strides;
}

void FindBitMaskNodes(BitMaskCodeContext &ctx) {
  ctx.load = std::dynamic_pointer_cast<af::AscNode>(ctx.graph.FindNode("load"));
  ctx.load_a = std::dynamic_pointer_cast<af::AscNode>(ctx.graph.FindNode("load_a"));
  ctx.load_b = std::dynamic_pointer_cast<af::AscNode>(ctx.graph.FindNode("load_b"));
  ctx.gt = std::dynamic_pointer_cast<af::AscNode>(ctx.graph.FindNode("gt"));
  ctx.where = std::dynamic_pointer_cast<af::AscNode>(ctx.graph.FindNode("where"));
  ctx.constant_node = std::dynamic_pointer_cast<af::AscNode>(ctx.graph.FindNode("constant"));
}

void SetBitMaskTensorAttrs(const BitMaskLayoutCase &param, BitMaskCodeContext &ctx) {
  const std::array<af::AscNodePtr, 3U> loads = {ctx.load, ctx.load_a, ctx.load_b};

  // 设置 tensor 的向量轴布局、dtype 与 UB 队列；队列 id 与 tensor id 互不冲突
  const auto set_vector_tensor = [&ctx](const af::AscNodePtr &node, const std::vector<af::Expression> &strides,
                                        const ge::DataType dtype, const int64_t tensor_id,
                                        const af::Position position) {
    node->attr.api.type = af::ApiType::kAPITypeCompute;
    node->attr.api.compute_type = af::ComputeType::kComputeElewise;
    node->attr.api.unit = af::ComputeUnit::kUnitVector;
    node->attr.sched.loop_axis = ctx.axis_ids[0];
    node->attr.tmp_buffers = {{{af::Symbol(8192), -1}, af::MemAttr(), 0}};
    node->outputs[0].attr.vectorized_axis = ctx.axis_ids;
    node->outputs[0].attr.vectorized_strides = strides;
    node->outputs[0].attr.dtype = dtype;
    node->outputs[0].attr.mem.position = position;
    node->outputs[0].attr.mem.tensor_id = tensor_id;
    node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    node->outputs[0].attr.que.id = 10 + tensor_id;
    node->outputs[0].attr.opt.merge_scope = af::kIdNone;
  };
  const std::array<std::vector<af::Expression>, 3U> load_strides = {ctx.x_strides, ctx.data_strides, ctx.data_strides};
  for (size_t i = 0; i < loads.size(); i++) {
    set_vector_tensor(loads[i], load_strides[i], ge::DT_FLOAT, static_cast<int64_t>(i), af::Position::kPositionVecIn);
    loads[i]->attr.api.compute_type = af::ComputeType::kComputeLoad;
    loads[i]->attr.api.unit = af::ComputeUnit::kUnitMTE2;
    loads[i]->attr.tmp_buffers.clear();
  }
  set_vector_tensor(ctx.gt, ctx.mask_strides, ge::DT_UINT8, 3, af::Position::kPositionVecOut);
  set_vector_tensor(ctx.where, ctx.data_strides, ge::DT_FLOAT, 4, af::Position::kPositionVecOut);
  if (param.compare_marked) {
    EXPECT_TRUE(af::AttrUtils::SetBool(ctx.gt->GetOpDesc(), optimize::kCompareOutBitMaskAttr, true));
  }
  ctx.constant_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeInvalid;
  ctx.constant_node->outputs[0].attr.mem.tensor_id = 5;
  ctx.constant_node->outputs[0].attr.mem.position = af::Position::kPositionInvalid;
}

void InitBitMaskTiling(BitMaskCodeContext &ctx) {
  ctx.tpipe.CollectQues(ctx.graph);
  for (const af::AscNodePtr &node : {ctx.load, ctx.load_a, ctx.load_b}) {
    ctx.tpipe.AddTensor(node->outputs[0]);
  }
  ctx.tpipe.AddTensor(ctx.gt->outputs[0]);
  ctx.tpipe.AddTensor(ctx.where->outputs[0]);
  ctx.tpipe.AddTensor("1.0", ctx.constant_node->outputs[0], "const_y");
  for (const auto &axis : ctx.axes) {
    ctx.tiler.AddAxis(axis);
  }
  ctx.tiler.AddSizeVar(af::SizeVar(ctx.s0));
  for (const af::Expression &symbol : ctx.tail_symbols) {
    ctx.tiler.AddSizeVar(af::SizeVar(symbol));
  }
}

std::string GenerateBitMaskCall(const int64_t side, BitMaskCodeContext &ctx) {
  // 比较节点的输入是比较输入与常量标量；Select 节点的输入依次是比较输出与两个数据分支
  const std::vector<int64_t> input_ids =
      side == kCompareId ? std::vector<int64_t>{0, 5} : std::vector<int64_t>{3, 1, 2};
  std::vector<codegen::ApiTensor> api_inputs(input_ids.size());
  for (size_t i = 0; i < input_ids.size(); i++) {
    api_inputs[i].id = input_ids[i];
  }
  const std::vector<af::AxisId> current_axis = {ctx.axis_ids[0]};
  std::string result;
  if (side == kCompareId) {
    codegen::CompareApiCall call("GT");
    EXPECT_EQ(call.Init(ctx.gt), 0);
    for (codegen::ApiTensor &api_input : api_inputs) {
      call.inputs.push_back(&api_input);
    }
    EXPECT_EQ(call.Generate(ctx.tpipe, current_axis, result), 0);
    return result;
  }
  codegen::WhereApiCall call("Where");
  EXPECT_EQ(call.Init(ctx.where), 0);
  for (codegen::ApiTensor &api_input : api_inputs) {
    call.inputs.push_back(&api_input);
  }
  EXPECT_EQ(call.Generate(ctx.tpipe, current_axis, result), 0);
  return result;
}

// side 取 kCompareId 时生成比较节点的调用，取 kSelectId 时生成 Select 节点的调用
std::string GenerateBitMaskCode(const BitMaskLayoutCase &param, const int64_t side) {
  BitMaskCodeContext ctx;
  CreateBitMaskAxes(param, ctx);
  CreateBitMaskStrides(param, ctx);
  AddBitMaskNodes(param, ctx);
  LinkBitMaskNodes(ctx);
  FindBitMaskNodes(ctx);
  SetBitMaskTensorAttrs(param, ctx);
  InitBitMaskTiling(ctx);
  return GenerateBitMaskCall(side, ctx);
}

// 两侧都连续时 Select 节点的调用：各 tensor 的地址偏移是行号乘以各自的行步长
const std::string kFlatSelectCode =
    "WhereBitMask(local_4[(int64_t)z0 * (int64_t)t->s1], local_3[(int64_t)z0 * (int64_t)(2 * t->s1)], "
    "local_1[(int64_t)z0 * (int64_t)t->s1], local_2[(int64_t)z0 * (int64_t)t->s1], local_4_actual_size);\n";

const StrideSpec kOneRow = {1, -1, 1};
const StrideSpec kSymRow = {0, 0, 1};        // s1
const StrideSpec kDoubleSymRow = {0, 0, 2};  // 2 * s1

// 行数为符号，尾部只有一根轴：symbolic_row 为 true 时该轴大小是符号 s1，否则大小为 row_const
BitMaskLayoutCase SingleTailCase(const bool symbolic_row, const int64_t row_const, const StrideSpec &x_stride,
                                 const StrideSpec &mask_stride, const StrideSpec &data_stride) {
  BitMaskLayoutCase param;
  param.tail_sizes = {symbolic_row ? SizeSpec{true, 0} : SizeSpec{false, row_const}};
  param.x_strides = {x_stride, kOneRow};
  param.mask_strides = {mask_stride, kOneRow};
  param.data_strides = {data_stride, kOneRow};
  return param;
}

bool UseByteMask(const std::string &compare_code, const std::string &select_code) {
  return compare_code.find("CompareExtend<float, CMPMODE::GT>(") != std::string::npos &&
         select_code.find("Where<false, false>(") != std::string::npos;
}
}  // namespace

TEST(CompareSelectBitMaskCodegenTest, ShouldUseBitMaskWhenBothSidesAreFlat) {
  // 掩码的行步长翻倍，但比较输入与 Select 的数据都连续，两侧按连续布局访问掩码
  const BitMaskLayoutCase param = SingleTailCase(true, 0, kSymRow, kDoubleSymRow, kSymRow);
  EXPECT_EQ(GenerateBitMaskCode(param, kCompareId),
            std::string{"CompareScalarBitMask(local_3[(int64_t)z0 * (int64_t)(2 * t->s1)], "
                        "local_0[(int64_t)z0 * (int64_t)t->s1], scalar_5, CMPMODE::GT, local_0_actual_size, "
                        "tmp_buf_0);\n"});
  EXPECT_EQ(GenerateBitMaskCode(param, kSelectId), kFlatSelectCode);
}

TEST(CompareSelectBitMaskCodegenTest, ShouldUseTwoAxisBitMaskWhenRowStridesAreKnownAndSmall) {
  // 两侧都不能整体合并，但行结构相同，且行步长是编译期可确认的 104 个 float，即 13 个 block
  const StrideSpec row_104 = {104, -1, 1};
  const BitMaskLayoutCase param = SingleTailCase(false, 100, row_104, row_104, row_104);
  EXPECT_EQ(GenerateBitMaskCode(param, kCompareId),
            std::string{"CompareScalarBitMask(local_3[0], local_0[0], scalar_5, CMPMODE::GT, t->s0, 100, 104, "
                        "tmp_buf_0);\n"});
  EXPECT_EQ(GenerateBitMaskCode(param, kSelectId),
            std::string{"WhereBitMask(local_4[0], local_3[0], local_1[0], local_2[0], t->s0, 100, 104, 104, 104);\n"});
}

TEST(CompareSelectBitMaskCodegenTest, ShouldFallbackToByteMaskWhenRowStrideExceedsUint8) {
  // 行步长 2048 个 float 是 256 个 block，超出 repeat stride 字段能表示的范围，两侧都回退到字节掩码
  const StrideSpec row_2048 = {2048, -1, 1};
  const BitMaskLayoutCase param = SingleTailCase(false, 2045, row_2048, row_2048, row_2048);
  EXPECT_TRUE(UseByteMask(GenerateBitMaskCode(param, kCompareId), GenerateBitMaskCode(param, kSelectId)));
}

TEST(CompareSelectBitMaskCodegenTest, ShouldFallbackToByteMaskWhenRowStrideIsUnknownAtCompileTime) {
  // 行步长是运行时的符号值，无法在编译期确认不超过 255 个 block，两侧都回退到字节掩码
  const BitMaskLayoutCase param = SingleTailCase(true, 0, kDoubleSymRow, kOneRow, kDoubleSymRow);
  EXPECT_TRUE(UseByteMask(GenerateBitMaskCode(param, kCompareId), GenerateBitMaskCode(param, kSelectId)));
}

TEST(CompareSelectBitMaskCodegenTest, ShouldFallbackToByteMaskWhenOnlyOneSideIsFlat) {
  // 比较输入连续而 Select 的数据行尾有填充，只有一侧能整体合并
  const BitMaskLayoutCase param = SingleTailCase(true, 0, kSymRow, kOneRow, kDoubleSymRow);
  EXPECT_TRUE(UseByteMask(GenerateBitMaskCode(param, kCompareId), GenerateBitMaskCode(param, kSelectId)));
}

TEST(CompareSelectBitMaskCodegenTest, ShouldFallbackToByteMaskWhenRowStructuresDiffer) {
  // 两侧都不能整体合并，但比较输入在 z1 处不连续，Select 的数据在 z2 处不连续，两侧的行结构不同
  BitMaskLayoutCase param;
  param.tail_sizes = {SizeSpec{false, 8}, SizeSpec{false, 16}};
  param.x_strides = {StrideSpec{256, -1, 1}, StrideSpec{16, -1, 1}, kOneRow};
  param.mask_strides = {StrideSpec{128, -1, 1}, StrideSpec{16, -1, 1}, kOneRow};
  param.data_strides = {StrideSpec{512, -1, 1}, StrideSpec{32, -1, 1}, kOneRow};
  EXPECT_TRUE(UseByteMask(GenerateBitMaskCode(param, kCompareId), GenerateBitMaskCode(param, kSelectId)));
}

TEST(CompareSelectBitMaskCodegenTest, ShouldFallbackToByteMaskWhenCompareOutputIsShared) {
  // 比较输出同时作为两个 Select 的条件，任一 Select 都不是唯一消费者，两侧都回退到字节掩码
  BitMaskLayoutCase param = SingleTailCase(true, 0, kSymRow, kDoubleSymRow, kSymRow);
  param.share_mask = true;
  EXPECT_TRUE(UseByteMask(GenerateBitMaskCode(param, kCompareId), GenerateBitMaskCode(param, kSelectId)));
}

TEST(CompareSelectBitMaskCodegenTest, ShouldFallbackToByteMaskWhenRowStrideIsNotBlockAligned) {
  // 行步长 12 个 float 是 48 字节，不是 32 字节的整数倍，无法换算成整数个 block，两侧都回退到字节掩码
  const StrideSpec row_12 = {12, -1, 1};
  const BitMaskLayoutCase param = SingleTailCase(false, 10, row_12, row_12, row_12);
  EXPECT_TRUE(UseByteMask(GenerateBitMaskCode(param, kCompareId), GenerateBitMaskCode(param, kSelectId)));
}

TEST(CompareSelectBitMaskCodegenTest, SelectShouldFallbackToByteMaskWhenCompareIsNotMarked) {
  // 比较节点没有 bit 掩码标记时，即使两侧布局可以配套，Select 也走字节掩码路径
  BitMaskLayoutCase param = SingleTailCase(true, 0, kSymRow, kSymRow, kSymRow);
  param.compare_marked = false;
  EXPECT_EQ(GenerateBitMaskCode(param, kSelectId),
            std::string{"Where(local_4[(int64_t)z0 * (int64_t)t->s1], local_3[(int64_t)z0 * (int64_t)t->s1], "
                        "local_1[(int64_t)z0 * (int64_t)t->s1], local_2[(int64_t)z0 * (int64_t)t->s1], "
                        "local_3_actual_size, tmp_buf_0);\n"});
}

TEST(CompareSelectBitMaskCodegenTest, SelectShouldUseBitMaskWithoutGeneratingCompareFirst) {
  // 不经过比较节点的生成，只生成 Select 节点，掩码布局的判定结果不变
  const BitMaskLayoutCase param = SingleTailCase(true, 0, kSymRow, kDoubleSymRow, kSymRow);
  EXPECT_EQ(GenerateBitMaskCode(param, kSelectId), kFlatSelectCode);
}
