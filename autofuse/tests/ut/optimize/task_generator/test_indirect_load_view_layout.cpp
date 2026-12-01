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

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "task_generator/indirect_load/indirect_load_view_layout.h"

namespace optimize {
namespace indirect_load_detail {
namespace {

using namespace af::ascir_op;

// 构造一个 Data->Load->Broadcast->Store->Output 的最小图，用于取到 Broadcast 节点。
af::AscGraph BuildBroadcastGraph() {
  af::AscGraph graph("indirect_load_view_layout_ut");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x1("x1", graph);
  x1.attr.sched.axis = {z0.id, z1.id};
  x1.y.dtype = af::DT_FLOAT;
  *x1.y.axis = {z0.id, z1.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, af::Symbol(1)};

  af::ascir_op::Load load("load");
  load.x = x1.y;
  load.attr.sched.axis = {z0.id, z1.id};
  load.y.dtype = af::DT_FLOAT;
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, af::Symbol(1)};
  *load.y.vectorized_axis = {z0.id, z1.id};

  af::ascir_op::Broadcast brc("brc");
  brc.x = load.y;
  brc.attr.sched.axis = {z0.id, z1.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id};
  *brc.y.repeats = {s0, s1};
  *brc.y.strides = {s1, af::Symbol(1)};
  *brc.y.vectorized_axis = {z0.id, z1.id};

  af::ascir_op::Store store("store");
  store.x = brc.y;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = af::DT_FLOAT;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, af::Symbol(1)};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id};
  y.y.dtype = af::DT_FLOAT;
  *y.y.axis = {z0.id, z1.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, af::Symbol(1)};
  return graph;
}

class IndirectLoadViewLayoutTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

}  // namespace

// broadcast_index 越界时应直接淘汰当前 candidate（fail-closed），不做任何路径改写。
TEST_F(IndirectLoadViewLayoutTest, IsSupportedBroadcastPath_ShouldReject_WhenBroadcastIndexOutOfRange) {
  NodePath path;
  path.emplace_back(nullptr);
  ASSERT_FALSE(IsSupportedBroadcastPath(path, path.size(), ascir::TemplateId::kIndirectLoadSimd));
  ASSERT_FALSE(IsSupportedBroadcastPath(path, path.size() + 1U, ascir::TemplateId::kIndirectLoadSimt));
}

// 空路径下任意索引都越界，同样应被拒绝。
TEST_F(IndirectLoadViewLayoutTest, IsSupportedBroadcastPath_ShouldReject_WhenPathIsEmpty) {
  NodePath path;
  ASSERT_TRUE(path.empty());
  ASSERT_FALSE(IsSupportedBroadcastPath(path, 0U, ascir::TemplateId::kIndirectLoadSimd));
}

// sched rank 与物理布局 rank 不一致时，节点视图应保持原样（Preserve 分支），
// 不得被改写为 layout 视图。
TEST_F(IndirectLoadViewLayoutTest, ApplyPhysicalView_ShouldPreserveNode_WhenSchedRankMismatch) {
  auto graph = BuildBroadcastGraph();
  auto broadcast = graph.FindNode("brc");
  ASSERT_NE(broadcast, nullptr);

  NodePath path{broadcast};
  ascgen_utils::indirect_load::IndirectLoadTensorLayout layout;
  layout.axis_ids = {0, 1, 2};  // rank 3，与 sched.axis(rank 2) 不一致
  layout.sizes = {af::Symbol(2), af::Symbol(2), af::Symbol(2)};
  layout.physical_repeats = {af::Symbol(2), af::Symbol(2), af::Symbol(2)};
  layout.strides = {af::Symbol(4), af::Symbol(2), af::Symbol(1)};

  const auto sched_axis_before = broadcast->attr.sched.axis;
  const auto repeats_before = broadcast->outputs[0].attr.repeats;

  ASSERT_EQ(ApplyPhysicalView(path, layout), af::SUCCESS);
  EXPECT_EQ(broadcast->attr.sched.axis, sched_axis_before);
  EXPECT_EQ(broadcast->outputs[0].attr.repeats, repeats_before);
}

// rank 一致时按 layout 重写 sched.axis / repeats / strides（对照用例）。
TEST_F(IndirectLoadViewLayoutTest, ApplyPhysicalView_ShouldRewriteView_WhenSchedRankMatched) {
  auto graph = BuildBroadcastGraph();
  auto broadcast = graph.FindNode("brc");
  ASSERT_NE(broadcast, nullptr);

  NodePath path{broadcast};
  ascgen_utils::indirect_load::IndirectLoadTensorLayout layout;
  layout.axis_ids = {7, 8};  // 与 sched.axis 同 rank
  layout.sizes = {af::Symbol(3), af::Symbol(4)};
  layout.physical_repeats = {af::Symbol(3), af::Symbol(4)};
  layout.strides = {af::Symbol(4), af::Symbol(1)};

  ASSERT_EQ(ApplyPhysicalView(path, layout), af::SUCCESS);
  EXPECT_EQ(broadcast->attr.sched.axis, layout.axis_ids);
  EXPECT_EQ(broadcast->outputs[0].attr.repeats, layout.physical_repeats);
  EXPECT_EQ(broadcast->outputs[0].attr.strides, layout.strides);
}

// [UB 预算求解] 预算内取最大 8 对齐整除列块：col_size=8064、脊 31 份 fp32、可用预算
// 221184（=253952-32768）时上限 1781，向下取 8 对齐整除因子得 1344（0491 实测形态）。
TEST_F(IndirectLoadViewLayoutTest, SolveUbBudgetColumnTile_ShouldPickAlignedDivisor_WithinBudget) {
  const std::vector<int64_t> no_tmp;
  EXPECT_EQ(SolveUbBudgetColumnTile(8064L, 8064L, 221184L, 31L, 4L, no_tmp), 1344L);
}

// [UB 预算求解] 列宽无 8 倍数因子（如 8065=5×1613）时 8 对齐搜索死路，step-1 降级取
// 预算内最大整除因子（1613，失去 32B 对齐由 DataCopy 非对齐路径处理）。
TEST_F(IndirectLoadViewLayoutTest, SolveUbBudgetColumnTile_ShouldFallbackToStepOne_WhenNoAlignedFactor) {
  const std::vector<int64_t> no_tmp;
  EXPECT_EQ(SolveUbBudgetColumnTile(8065L, 8064L, 221184L, 31L, 4L, no_tmp), 1613L);
}

// [UB 预算求解] 预算极小（解不出 ≥8 的块）时返回 0（无解标记）——caller 据此放弃列
// 分块走回退，不再返回原大块（避免"静默保持超预算大块→静态过滤判死全模板"）。
TEST_F(IndirectLoadViewLayoutTest, SolveUbBudgetColumnTile_ShouldReturnZero_WhenNoSolution) {
  const std::vector<int64_t> no_tmp;
  EXPECT_EQ(SolveUbBudgetColumnTile(8064L, 8064L, 31L, 1L, 4L, no_tmp), 0L);
}

// [UB 预算求解] tmp 计入预算：固定 tmp=200000B 时 tensor+tmp 总占用把 8064 的块压到
// 4032（4×4032+200000=216128 ≤ 221184），验证 tmp 侧逐候选校验生效。
TEST_F(IndirectLoadViewLayoutTest, SolveUbBudgetColumnTile_ShouldShrinkForTmpBuffers) {
  const std::vector<int64_t> tmp{200000L};
  EXPECT_EQ(SolveUbBudgetColumnTile(8064L, 8064L, 221184L, 1L, 4L, tmp), 4032L);
}

// [UB 预算模型] 脊上 fp32 输出取 dtype_bytes=4；链上节点常量 tmp（8192B）被收集为
// 固定量，非常量 tmp 按 0 记（由 w×4B 动态口径覆盖）。
TEST_F(IndirectLoadViewLayoutTest, CollectUbBudgetModel_ShouldCollectDtypeAndTmp) {
  auto graph = BuildBroadcastGraph();
  auto broadcast = graph.FindNode("brc");
  auto load = graph.FindNode("load");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(load, nullptr);

  load->attr.tmp_buffers = {{{af::Symbol(8192L), -1}, af::MemAttr(), 0}};

  const NodeSet ub_resident{broadcast.get()};
  const NodeSet chain{load.get()};
  int64_t dtype_bytes = 0L;
  std::vector<int64_t> tmp_orig_bytes;
  CollectUbBudgetModel(ub_resident, chain, dtype_bytes, tmp_orig_bytes);
  EXPECT_EQ(dtype_bytes, 4L);  // brc 输出 DT_FLOAT
  ASSERT_EQ(tmp_orig_bytes.size(), 1UL);
  EXPECT_EQ(tmp_orig_bytes[0], 8192L);
}

// [P1-2 分母口径] vectorized 侧链节点（输出视图带 vectorized_axis）并入分母；IL 直接
// producer（GM 直读排除集）与已计入的脊节点不计；非 vectorized 节点不计。
// BuildBroadcastGraph：brc/load 输出视图均 vectorized，store 输出无 vectorized_axis。
TEST_F(IndirectLoadViewLayoutTest, IncludeVectorizedSideTenants_ShouldIncludeOnlyVectorizedNonExcluded) {
  auto graph = BuildBroadcastGraph();
  auto broadcast = graph.FindNode("brc");
  auto load = graph.FindNode("load");
  auto store = graph.FindNode("store");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(load, nullptr);
  ASSERT_NE(store, nullptr);

  const NodeSet chain{broadcast.get(), load.get(), store.get()};
  const NodeSet gm_direct_excluded{load.get()};  // load 视作 IL 直接 producer（GM 直读）
  NodeSet ub_resident{store.get()};              // 脊已含 store

  IncludeVectorizedSideTenants(chain, gm_direct_excluded, ub_resident);
  EXPECT_EQ(ub_resident.size(), 2UL);  // 脊 store + vectorized 侧链 brc
  EXPECT_TRUE(ub_resident.count(broadcast.get()) != 0UL);
  EXPECT_TRUE(ub_resident.count(load.get()) == 0UL);   // GM 直读排除
  EXPECT_TRUE(ub_resident.count(store.get()) != 0UL);  // 脊保留
}

// [UB 预算收缩] host UT 环境下 SetPlatform 无法初始化 PlatformInfo（TryGet 失败）时
// 保持原块宽（早退分支）。
TEST_F(IndirectLoadViewLayoutTest, ShrinkTileByUbBudget_ShouldKeepTile_WhenPlatformUninitialized) {
  class PlatformContextReset {
   public:
    ~PlatformContextReset() {
      ge::PlatformContext::GetInstance().Reset();
    }
  };
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();  // 未初始化平台信息
  NodeSet chain;
  NodeSet ub_resident;
  auto graph = BuildBroadcastGraph();
  const auto broadcast = graph.FindNode("brc");
  ASSERT_NE(broadcast, nullptr);
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, broadcast, 8064L, 8064L), 8064L);
}

// [UB 预算收缩] 平台 3510：host UT 环境 TryGetIndirectLoadPlatformUbSize 仍取不到平台
// 信息（SetPlatform 不加载平台表），走同一早退分支保持原块宽。设备运行时（0491 形态）
// 平台信息可用时才进入预算求解路径——该路径的求解逻辑由 SolveUbBudgetColumnTile 纯
// 函数测试覆盖；无解（solved<=0 → WARN + 放弃）分支同理仅在运行时环境可达。
TEST_F(IndirectLoadViewLayoutTest, ShrinkTileByUbBudget_ShouldKeepTile_WhenPlatformInfoUnavailable) {
  class PlatformContextReset {
   public:
    ~PlatformContextReset() {
      ge::PlatformContext::GetInstance().Reset();
    }
  };
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  auto graph = BuildBroadcastGraph();
  const auto broadcast = graph.FindNode("brc");
  const auto load = graph.FindNode("load");
  const auto store = graph.FindNode("store");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(load, nullptr);
  ASSERT_NE(store, nullptr);
  const NodeSet chain{broadcast.get(), load.get(), store.get()};
  NodeSet ub_resident{store.get()};
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, broadcast, 8064L, 8064L), 8064L);
}

// [UB 预算模型] fp16 输出取 dtype_bytes=2；非常量 tmp（Symbol 无常量值）按 0 记，由
// 候选宽 ×4B 动态口径覆盖。
TEST_F(IndirectLoadViewLayoutTest, CollectUbBudgetModel_ShouldCollectFp16DtypeAndNonConstTmp) {
  auto graph = BuildBroadcastGraph();
  auto broadcast = graph.FindNode("brc");
  auto load = graph.FindNode("load");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(load, nullptr);

  broadcast->outputs[0].attr.dtype = af::DT_FLOAT16;
  load->attr.tmp_buffers = {{{af::Symbol("dyn"), -1}, af::MemAttr(), 0}};  // 非常量 tmp

  const NodeSet ub_resident{broadcast.get()};
  const NodeSet chain{load.get()};
  int64_t dtype_bytes = 0L;
  std::vector<int64_t> tmp_orig_bytes;
  CollectUbBudgetModel(ub_resident, chain, dtype_bytes, tmp_orig_bytes);
  EXPECT_EQ(dtype_bytes, 2L);  // brc 输出 DT_FLOAT16
  ASSERT_EQ(tmp_orig_bytes.size(), 1UL);
  EXPECT_EQ(tmp_orig_bytes[0], 0L);  // 非常量按 0 记
}

// [链收集] brc 冒充 IL、store 为输出根时 backward 链收集成功：chain 含输出链与输入
// producer（Store 保持原版拆轴语义），Output/Workspace 汇点被擦除（P1-B 最小改动面：
// 覆盖校验不依赖它们在链内，其 GM 侧输出视图不该被列轴改写）；store_count 为真·Store
// 计数（P1-A 多分支门禁信号——单链图 = 1）。
TEST_F(IndirectLoadViewLayoutTest, CollectBoundaryFusionChain_ShouldCollectBackwardChain) {
  auto graph = BuildBroadcastGraph();
  const auto broadcast = graph.FindNode("brc");
  const auto store = graph.FindNode("store");
  const auto output = graph.FindNode("y");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_NE(output, nullptr);
  NodePath sink_roots;
  NodeSet chain;
  NodeSet ub_resident;
  size_t store_count = 0UL;
  const std::vector<af::AscNodePtr> index_region;
  const bool ok =
      CollectBoundaryFusionChain(graph, broadcast, store, index_region, sink_roots, chain, ub_resident, store_count);
  EXPECT_TRUE(ok);
  EXPECT_FALSE(sink_roots.empty());
  EXPECT_EQ(store_count, 1UL);                       // 单链图：真·Store 计数为 1
  EXPECT_TRUE(chain.count(broadcast.get()) != 0UL);  // 输出链生产者在链内
  EXPECT_TRUE(chain.count(store.get()) != 0UL);      // Store 保持原版拆轴语义
  EXPECT_TRUE(chain.count(output.get()) == 0UL);     // Output 汇点被擦除（P1-B）
  EXPECT_TRUE(ub_resident.count(output.get()) == 0UL);
}

// [UB 预算收缩] 收缩生效场景（份数超预算 → 块宽收缩为预算内最大整除因子）不在此直
// 测：收缩值依赖运行环境平台表的 ub_size 口径（host UT 与设备运行时可能不同，不可移
// 植断言）；收缩求解逻辑由 SolveUbBudgetColumnTile 的纯函数测试覆盖
// （ShouldPickAlignedDivisor/ShouldFallbackToStepOne/ShouldShrinkForTmpBuffers）。

// [链收集] Output 汇点根治：output_store 为空时收集循环把图内 Output（brc→store→y 的
// 数据汇点）也当 backward 根，链收集成功（修复前只认 Store，旁路 Workspace/Output 形
// 态会误判 not covered 而放弃）。
TEST_F(IndirectLoadViewLayoutTest, CollectBoundaryFusionChain_ShouldTreatOutputAsDataSink) {
  auto graph = BuildBroadcastGraph();
  const auto broadcast = graph.FindNode("brc");
  ASSERT_NE(broadcast, nullptr);
  NodePath sink_roots;
  NodeSet chain;
  NodeSet ub_resident;
  size_t store_count = 0UL;
  const std::vector<af::AscNodePtr> index_region;
  const bool ok =
      CollectBoundaryFusionChain(graph, broadcast, nullptr, index_region, sink_roots, chain, ub_resident, store_count);
  EXPECT_TRUE(ok);
  EXPECT_FALSE(sink_roots.empty());
  EXPECT_EQ(store_count, 1UL);  // Output 不计入多分支门禁（P1-A）
  EXPECT_TRUE(chain.count(broadcast.get()) != 0UL);
}

// 构造 Data→Load→Brc→(Store→Output 主链 + Exp 旁路悬空) 的图：旁路 Exp 消费 brc 输出
// 但不汇入任何数据汇点。
af::AscGraph BuildBypassGraph() {
  af::AscGraph graph("bypass_ut");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data x1("x1", graph);
  x1.attr.sched.axis = {z0.id};
  x1.y.dtype = af::DT_FLOAT;
  *x1.y.axis = {z0.id};
  *x1.y.repeats = {s0};
  *x1.y.strides = {af::Symbol(1)};

  af::ascir_op::Load load("load");
  load.x = x1.y;
  load.attr.sched.axis = {z0.id};
  load.y.dtype = af::DT_FLOAT;
  *load.y.axis = {z0.id};
  *load.y.repeats = {s0};
  *load.y.strides = {af::Symbol(1)};

  af::ascir_op::Broadcast brc("brc");
  brc.x = load.y;
  brc.attr.sched.axis = {z0.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id};
  *brc.y.repeats = {s0};
  *brc.y.strides = {af::Symbol(1)};

  af::ascir_op::Exp bypass("exp_bypass");
  bypass.x = brc.y;
  bypass.attr.sched.axis = {z0.id};
  bypass.y.dtype = af::DT_FLOAT;
  *bypass.y.axis = {z0.id};
  *bypass.y.repeats = {s0};
  *bypass.y.strides = {af::Symbol(1)};

  af::ascir_op::Store store("store");
  store.x = brc.y;
  store.attr.sched.axis = {z0.id};
  store.y.dtype = af::DT_FLOAT;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {af::Symbol(1)};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.sched.axis = {z0.id};
  y.y.dtype = af::DT_FLOAT;
  *y.y.axis = {z0.id};
  *y.y.repeats = {s0};
  *y.y.strides = {af::Symbol(1)};
  return graph;
}

// [链收集] 消费闭包内存在不汇入任何数据汇点的计算节点（旁路分支）时覆盖校验拒绝：
// 返回 false 且图未被改写（bail 语义——此时尚未建轴，原图不变，决策交还上游）。
// 旁路 Exp 节点消费 brc 输出但不连 Store：consumer 闭包含它、backward(Store) 不含
// → "not covered" 拒绝。
TEST_F(IndirectLoadViewLayoutTest, CollectBoundaryFusionChain_ShouldReject_WhenConsumerNotCovered) {
  auto graph = BuildBypassGraph();
  const auto broadcast = graph.FindNode("brc");
  const auto store = graph.FindNode("store");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(store, nullptr);

  const auto sched_axis_before = broadcast->attr.sched.axis;
  NodePath sink_roots;
  NodeSet chain;
  NodeSet ub_resident;
  size_t store_count = 0UL;
  const std::vector<af::AscNodePtr> index_region;
  const bool ok =
      CollectBoundaryFusionChain(graph, broadcast, store, index_region, sink_roots, chain, ub_resident, store_count);
  EXPECT_FALSE(ok);
  EXPECT_EQ(broadcast->attr.sched.axis, sched_axis_before);  // bail：图未改写
}

// [列分块应用] 按生效块宽建轴并拆链上节点视图：尾轴 z1 拆为 outer/inner 两轴（输出
// axis 数 2→3），column_tile_inner 属性按块宽标记供 lowering 使用。
TEST_F(IndirectLoadViewLayoutTest, ApplyBoundaryFusionColumnTile_ShouldSplitAxesAndMarkTile) {
  auto graph = BuildBroadcastGraph();
  const auto broadcast = graph.FindNode("brc");
  const auto store = graph.FindNode("store");
  const auto load = graph.FindNode("load");
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_NE(load, nullptr);

  const auto col_axis_id = broadcast->outputs[0].attr.axis.back();
  const auto axis_count_before = broadcast->outputs[0].attr.axis.size();
  const NodeSet chain{broadcast.get(), load.get(), store.get()};
  ASSERT_EQ(ApplyBoundaryFusionColumnTile(graph, chain, broadcast, col_axis_id, 16L), af::SUCCESS);
  EXPECT_EQ(broadcast->outputs[0].attr.axis.size(), axis_count_before + 1UL);  // z1 → outer+inner
  EXPECT_EQ(load->inputs[0].attr.axis.size(), axis_count_before + 1UL);        // 输入视图同步拆
  int64_t tile_inner = 0L;
  const auto il_op_desc = broadcast->GetOpDesc();
  ASSERT_NE(il_op_desc, nullptr);
  EXPECT_TRUE(af::AttrUtils::GetInt(il_op_desc, "af.internal.indirect_load.column_tile_inner", tile_inner));
  EXPECT_EQ(tile_inner, 16L);
}

}  // namespace indirect_load_detail
}  // namespace optimize
