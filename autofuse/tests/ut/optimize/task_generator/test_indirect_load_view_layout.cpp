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
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "task_generator/indirect_load/indirect_load_graph_utils.h"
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

TEST_F(IndirectLoadViewLayoutTest, CanKeepWholeColumn_RespectsWidthAndResidentBudget) {
  EXPECT_TRUE(CanKeepWholeColumn(40L, 253952L, 8L, 4L, {}));
  EXPECT_TRUE(CanKeepWholeColumn(8192L, 253952L, 1L, 4L, {}));
  EXPECT_FALSE(CanKeepWholeColumn(10250L, 253952L, 1L, 4L, {}));
  EXPECT_FALSE(CanKeepWholeColumn(8064L, 253952L, 31L, 4L, {}));
}

TEST_F(IndirectLoadViewLayoutTest, CanKeepWholeColumn_AccountsForPaddingDoubleBufferAndTmp) {
  // 41 个 fp32 对齐到 192B；两份驻留、双缓冲，临时空间分别取固定值和列宽下限。
  const int64_t required = 32768L + 2L * 2L * 192L + 256L + 164L;
  EXPECT_TRUE(CanKeepWholeColumn(41L, required, 2L, 4L, {256L, 0L}));
  EXPECT_FALSE(CanKeepWholeColumn(41L, required - 1L, 2L, 4L, {256L, 0L}));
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
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, broadcast, 8064L, 8064L, 2UL), 8064L);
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
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, broadcast, 8064L, 8064L, 2UL), 8064L);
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

// ==================== [R5] 广播投影轴留窗口切分 ====================

// [R5] 广播投影轴判定图：IL 输出轴 {a0, a1T, a1t}（列轴已拆 TileOut/TileInner），
// 输出链 Add ← (IL, src_brc)，src_brc ← src_load（广播源：视图在 a0 上 repeat==1/
// stride==0）。src_row_stride 控制广播源 a0 步长（0 = 广播），src_dense 控制源是否
// 稠密展开。add_consumer_type 控制广播源直接消费者的 ComputeType（kComputeBroadcast
// = 校验消费者，kComputeInvalid = 豁免消费者）。
struct BroadcastWindowGraphHandle {
  af::AscNodePtr indirect_load;
  af::AxisId a0 = af::kIdNone;
  af::AxisId a1_tile_outer = af::kIdNone;
  af::AxisId a1_tile_inner = af::kIdNone;
};

// [R5] gather 链与输出链构建：表/索引 Data→Load、IndirectLoad（gather 轴 axis=1）、
// Add(IL, src_brc)→Store→Output。视图统一按 caller 的 out 三元组设置，Add 第二输入
// 接 caller 构建好的广播源输出。索引链视图不影响判定（backward 闭包不穿过 IL）。
static void BuildBroadcastWindowGatherOutputChain(af::AscGraph &graph, af::ascir_op::Broadcast &src_brc,
                                                  const std::vector<af::AxisId> &out_axes,
                                                  const std::vector<af::Expression> &out_repeats,
                                                  const std::vector<af::Expression> &out_strides) {
  const auto set_view = [&out_axes](auto &op, const std::vector<af::Expression> &repeats,
                                    const std::vector<af::Expression> &strides) {
    op.y.dtype = af::DT_FLOAT;
    op.attr.sched.axis = out_axes;
    *op.y.axis = out_axes;
    *op.y.repeats = repeats;
    *op.y.strides = strides;
  };

  // gather 链：表 + 索引（IL 输入，backward 闭包不穿过 IL，视图不影响判定）。
  af::ascir_op::Data tbl_data("tbl_data", graph);
  tbl_data.ir_attr.SetIndex(1);
  set_view(tbl_data, out_repeats, out_strides);
  af::ascir_op::Load tbl_load("tbl_load");
  tbl_load.x = tbl_data.y;
  set_view(tbl_load, out_repeats, out_strides);
  af::ascir_op::Data idx_data("idx_data", graph);
  idx_data.ir_attr.SetIndex(2);
  set_view(idx_data, out_repeats, out_strides);
  af::ascir_op::Load idx_load("idx_load");
  idx_load.x = idx_data.y;
  set_view(idx_load, out_repeats, out_strides);

  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  indirect_load.x1 = tbl_load.y;
  indirect_load.x2 = idx_load.y;
  indirect_load.ir_attr.SetAxis(1);
  indirect_load.attr.api.compute_type = af::ComputeType::kComputeGather;
  set_view(indirect_load, out_repeats, out_strides);

  // 输出链：Add(IL, src_brc) -> Store -> Output。
  af::ascir_op::Add fused_add("fused_add");
  fused_add.x1 = indirect_load.y;
  fused_add.x2 = src_brc.y;
  fused_add.attr.api.compute_type = af::ComputeType::kComputeElewise;
  fused_add.attr.api.type = af::ApiType::kAPITypeCompute;
  set_view(fused_add, out_repeats, out_strides);
  af::ascir_op::Store store("store");
  store.x = fused_add.y;
  set_view(store, out_repeats, out_strides);
  af::ascir_op::Output output("output");
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  set_view(output, out_repeats, out_strides);
}

// row_axis_size 控制 a0 的轴尺寸（默认 3；传 1 构造尺寸为 1 的退化首轴）。
af::AscGraph BuildBroadcastWindowGraph(BroadcastWindowGraphHandle &handle, int64_t src_row_stride,
                                       af::ComputeType add_consumer_type, int64_t tile = 5L,
                                       const af::Expression &row_axis_size = af::Symbol(3)) {
  af::AscGraph graph("broadcast_window_split_ut");
  const af::Expression r = row_axis_size;  // a0: 输出行数
  const af::Symbol blocks(2);              // a1T: 列块数
  const af::Symbol cols(2 * tile);         // 整列宽 = blocks * tile
  const af::Symbol tile_size(tile);        // a1t: 列块宽
  const af::Axis a0 = graph.CreateAxis("a0", r);
  handle.a0 = a0.id;
  handle.a1_tile_outer = graph.CreateAxis("a1T", ascir::Axis::Type::kAxisTypeTileOuter, blocks, {}, af::kIdNone).id;
  handle.a1_tile_inner =
      graph.CreateAxis("a1t", ascir::Axis::Type::kAxisTypeTileInner, tile_size, {}, handle.a1_tile_outer).id;
  const std::vector<af::AxisId> out_axes{a0.id, handle.a1_tile_outer, handle.a1_tile_inner};
  const std::vector<af::Expression> out_repeats{r, blocks, tile_size};
  const std::vector<af::Expression> out_strides{cols, tile_size, af::sym::kSymbolOne};
  const auto set_view = [&out_axes](auto &op, const std::vector<af::Expression> &repeats,
                                    const std::vector<af::Expression> &strides) {
    op.y.dtype = af::DT_FLOAT;
    op.attr.sched.axis = out_axes;
    *op.y.axis = out_axes;
    *op.y.repeats = repeats;
    *op.y.strides = strides;
  };

  // 广播源链：Data -> Load(视图由参数控制) -> Broadcast(稠密展开)。
  af::ascir_op::Data src_data("src_data", graph);
  src_data.ir_attr.SetIndex(0);
  set_view(src_data, out_repeats, out_strides);
  af::ascir_op::Load src_load("src_load");
  src_load.x = src_data.y;
  // 广播源视图：a0 零步长时源张量在该维只有 1 个元素（真实形态 load2
  // (1, 2, 5125)/(0, 5125, 1)，repeat==1 + stride==0），由 Broadcast 消费者展开；
  // 非零步长为稠密（r 行）或跨维切片形态，a0 承载真实行数。
  af::Expression src_rows = r;
  if (src_row_stride == 0) {
    src_rows = af::Symbol(1);
  }
  const std::vector<af::Expression> src_repeats{src_rows, blocks, tile_size};
  set_view(src_load, src_repeats, {af::Symbol(src_row_stride), tile_size, af::sym::kSymbolOne});
  af::ascir_op::Broadcast src_brc("src_brc");
  src_brc.x = src_load.y;
  src_brc.attr.api.compute_type = add_consumer_type;
  src_brc.attr.api.type = af::ApiType::kAPITypeCompute;
  set_view(src_brc, out_repeats, out_strides);

  BuildBroadcastWindowGatherOutputChain(graph, src_brc, out_axes, out_repeats, out_strides);

  handle.indirect_load = graph.FindNode("indirect_load");
  return graph;
}

// 用显式注入的平台 UB 覆盖新增的整列保留分支：阈值内不切，低于阈值时单 Store
// 保留原候选块、多 Store 继续收缩。
class ScopedPlatformUb {
 public:
  explicit ScopedPlatformUb(int64_t ub_size) {
    ge::PlatformInfo platform_info;
    platform_info.soc_ver = "3510";
    platform_info.aiv_num = 48;
    platform_info.ub_size = ub_size;
    ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  }
  ~ScopedPlatformUb() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

TEST_F(IndirectLoadViewLayoutTest, ShrinkTileByUbBudget_ShouldKeepWholeColumn_WhenPlatformBudgetFits) {
  ScopedPlatformUb platform(40000L);
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  const auto store = graph.FindNode("store");
  const auto fused_add = graph.FindNode("fused_add");
  ASSERT_NE(handle.indirect_load, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_NE(fused_add, nullptr);
  NodeSet chain{handle.indirect_load.get(), fused_add.get(), store.get()};
  NodeSet ub_resident{store.get()};
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, handle.indirect_load, 40L, 20L, 1UL), 40L);
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, handle.indirect_load, 40L, 20L, 2UL), 40L);
}

TEST_F(IndirectLoadViewLayoutTest, ShrinkTileByUbBudget_ShouldKeepSingleStoreTile_WhenWholeColumnExceedsBudget) {
  ScopedPlatformUb platform(32847L);  // 整列需求 33088，预算少 241B；扣除预留后仍可缩到 8。
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  const auto store = graph.FindNode("store");
  const auto fused_add = graph.FindNode("fused_add");
  ASSERT_NE(handle.indirect_load, nullptr);
  ASSERT_NE(store, nullptr);
  ASSERT_NE(fused_add, nullptr);
  NodeSet chain{handle.indirect_load.get(), fused_add.get(), store.get()};
  NodeSet ub_resident{store.get()};
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, handle.indirect_load, 40L, 20L, 1UL), 20L);
  EXPECT_EQ(ShrinkTileByUbBudget(chain, ub_resident, handle.indirect_load, 40L, 20L, 2UL), 8L);
}

TEST_F(IndirectLoadViewLayoutTest,
       SplitBoundaryFusionColumnTile_ShouldKeepWholeColumn_WithoutColumnAxis_WhenBudgetFits) {
  ScopedPlatformUb platform(253952L);
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 24L);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  ASSERT_NE(handle.indirect_load, nullptr);
  ASSERT_NE(store, nullptr);
  const auto before = handle.indirect_load->outputs()[0]->attr.axis;
  ASSERT_EQ(before.size(), 3UL);
  ASSERT_EQ(SplitBoundaryFusionColumnTile(graph, handle.indirect_load, store, {idx_load}), af::SUCCESS);
  EXPECT_EQ(handle.indirect_load->outputs()[0]->attr.axis, before);
  int64_t tile_inner = 0L;
  EXPECT_FALSE(af::AttrUtils::GetInt(handle.indirect_load->GetOpDesc(), "af.internal.indirect_load.column_tile_inner",
                                     tile_inner));
}

TEST_F(IndirectLoadViewLayoutTest, SplitBoundaryFusionColumnTile_ShouldSplitSingleStore_WhenWholeColumnExceedsBudget) {
  ScopedPlatformUb platform(32769L);
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 24L);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  ASSERT_NE(handle.indirect_load, nullptr);
  ASSERT_NE(store, nullptr);
  const auto before = handle.indirect_load->outputs()[0]->attr.axis;
  ASSERT_EQ(before.size(), 3UL);
  ASSERT_EQ(SplitBoundaryFusionColumnTile(graph, handle.indirect_load, store, {idx_load}), af::SUCCESS);
  const auto &after = handle.indirect_load->outputs()[0]->attr;
  EXPECT_EQ(after.axis.size(), 4UL);
  int64_t tile_inner = 0L;
  ASSERT_TRUE(af::AttrUtils::GetInt(handle.indirect_load->GetOpDesc(), "af.internal.indirect_load.column_tile_inner",
                                    tile_inner));
  EXPECT_EQ(tile_inner, 8L);
}

// [R5] 广播源 a0 步长为 0 且消费者为 Broadcast（校验型）时：前缀切分必死（fatal），
// 剔除广播投影轴 a0 后 outer 保留 {a1T}，启用轴子集切分。
TEST_F(IndirectLoadViewLayoutTest, TryExcludeBroadcastProjectionAxes_ShouldExcludeRowAxis_WhenSourceBroadcasts) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast);
  ASSERT_NE(handle.indirect_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  // 广播投影轴 a0 被剔除，outer 只保留列块轴 a1T。
  ASSERT_EQ(outer_subset.size(), 1UL);
  EXPECT_EQ(outer_subset.front(), handle.a1_tile_outer);
}

// [dy_023 回归] 前缀组内的不连续仅来自尺寸为 1 的退化轴（调度轴尺寸 1、视图 repeat==1/stride==0，
// 前端对 size=1 轴的约定）时：调度期可把该轴合并到模板 outer 轴（AxisUtils::IsContinuousForMerge 豁免
// 单位尺寸轴），预判与调度同口径——不触发挽救式切分；该轴在 IL 输出上亦非稠密，无广播投影轴可剔。
TEST_F(IndirectLoadViewLayoutTest, TryExcludeBroadcastProjectionAxes_ShouldKeepPrefix_WhenOnlyUnitSizeAxisIsBroadcast) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 5L, af::sym::kSymbolOne);
  ASSERT_NE(handle.indirect_load, nullptr);
  const auto *a0 = graph.FindAxis(handle.a0);
  ASSERT_NE(a0, nullptr);
  EXPECT_TRUE(af::SymbolicUtils::StaticCheckEq(a0->size, af::sym::kSymbolOne) == af::TriBool::kTrue);
  std::vector<af::AxisId> outer_subset;
  EXPECT_FALSE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  EXPECT_TRUE(outer_subset.empty());
}

// [R5 触发硬约束] 源视图连续（无广播）时前缀切分可折叠，不启用轴子集切分（零改动路径）。
TEST_F(IndirectLoadViewLayoutTest, TryExcludeBroadcastProjectionAxes_ShouldKeepPrefix_WhenSourceIsDense) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 10, af::ComputeType::kComputeBroadcast);
  ASSERT_NE(handle.indirect_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  EXPECT_FALSE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  EXPECT_TRUE(outer_subset.empty());
}

// [R5] 广播源的直接消费者为豁免校验类型（Invalid）时不触发挽救（前缀切分下调度
// 不会因视图不连续拒绝该节点）。
TEST_F(IndirectLoadViewLayoutTest, TryExcludeBroadcastProjectionAxes_ShouldKeepPrefix_WhenConsumerExempt) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeInvalid);
  ASSERT_NE(handle.indirect_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  EXPECT_FALSE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  EXPECT_TRUE(outer_subset.empty());
}

// [R5] 源视图不连续但非广播（步长非零、与嵌套跨度不等，如跨维切片）时：无广播投影
// 轴可剔，维持既有 UNSUPPORTED 语义。
TEST_F(IndirectLoadViewLayoutTest, TryExcludeBroadcastProjectionAxes_ShouldKeepPrefix_WhenDiscontinuityNotBroadcast) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 7, af::ComputeType::kComputeBroadcast);
  ASSERT_NE(handle.indirect_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  EXPECT_FALSE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  EXPECT_TRUE(outer_subset.empty());
}

// [R5 触发硬约束] IL 输出仅一轴（无前缀组）时不启用。
TEST_F(IndirectLoadViewLayoutTest, TryExcludeBroadcastProjectionAxes_ShouldKeepPrefix_WhenOutputRankTooSmall) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast);
  ASSERT_NE(handle.indirect_load, nullptr);
  // 单轴输出：a0 保留、去掉 a1T/a1t，rank=1 无前缀组。
  auto &out_attr = handle.indirect_load->outputs[0].attr;
  out_attr.axis = {handle.a0};
  out_attr.repeats = {af::Symbol(3)};
  out_attr.strides = {af::sym::kSymbolOne};
  std::vector<af::AxisId> outer_subset;
  EXPECT_FALSE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  EXPECT_TRUE(outer_subset.empty());
}

// [R5] 轴子集建轴：outer 单轴直接引用原轴 id（与 B0Y3 single_outer 先例一致的
// MergeAxesForTemplate 语义），inner 为补集 merge（from 序列保留原轴序）。
TEST_F(IndirectLoadViewLayoutTest, BuildAxisViewByAxisSubset_ShouldBuildMergedInnerWindow) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast);
  const std::vector<af::AxisId> axes{handle.a0, handle.a1_tile_outer, handle.a1_tile_inner};
  af::AxisId outer_axis = af::kIdNone;
  af::AxisId inner_axis = af::kIdNone;
  ASSERT_EQ(BuildAxisViewByAxisSubset(graph, axes, {handle.a1_tile_outer}, outer_axis, inner_axis), af::SUCCESS);
  EXPECT_EQ(outer_axis, handle.a1_tile_outer);  // 单轴 outer 直接引用
  const auto *inner_axis_ptr = graph.FindAxis(inner_axis);
  ASSERT_NE(inner_axis_ptr, nullptr);
  EXPECT_EQ(inner_axis_ptr->type, ascir::Axis::Type::kAxisTypeMerged);
  EXPECT_EQ(inner_axis_ptr->from, (std::vector<af::AxisId>{handle.a0, handle.a1_tile_inner}));
}

// [R5] 视图表达式向量取常量值（EXPECT 断言在 helper 内合法：失败时报告 helper 行号）。
static std::vector<int64_t> GetViewConstValues(const std::vector<af::Expression> &exprs) {
  std::vector<int64_t> values;
  for (const auto &expr : exprs) {
    int64_t value = 0L;
    EXPECT_TRUE(expr.GetConstValue(value));
    values.emplace_back(value);
  }
  return values;
}

// [R5 列内轴预算再切分] 过滤器口径包络需求：驻留脊（IL/add/store/src_brc 各 3 行 +
// 广播源 src_load 1 行 = 13，fp32 无 tmp）下 demand(w) = 2×13×align32(w×4) + 32768
// （×2 双缓冲 + 32B 块对齐 + IL 预留）；demand(20)=35264 > 34800 时对列内轴 a1t 再
// 切分（整除因子 10 满足 demand(10)=34432 ≤ 34800）：输出视图 3 轴 → 4 轴
// （a1t 原位展开为 a1tT(2)×a1tt(10)），col_outer 并入 outer 子集，boundary 覆写为新
// rank-1，广播源 a0 的零步长窗口编码原样保留。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldShrinkInnerWidth_WhenWindowExceedsBudget) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  ASSERT_NE(handle.indirect_load, nullptr);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  ASSERT_NE(store, nullptr);
  ASSERT_NE(idx_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  ASSERT_EQ(outer_subset, (std::vector<af::AxisId>{handle.a1_tile_outer}));
  size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  const auto &out_attr = handle.indirect_load->outputs()[0]->attr;
  BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
  ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 34800L, outer_subset,
                                             boundary, mode),
            af::SUCCESS);
  EXPECT_EQ(mode, BroadcastWindowMode::kAdaptive);  // axis=1 未命中二维行广播重建分支，保持旧切分路径。
  // 列内轴被再切分：输出视图 3 轴 → 4 轴，outer 子集追加列外块轴。
  ASSERT_EQ(out_attr.axis.size(), 4UL);
  ASSERT_EQ(outer_subset, (std::vector<af::AxisId>{handle.a1_tile_outer, out_attr.axis[2]}));
  const auto *col_outer_axis = graph.FindAxis(out_attr.axis[2]);
  ASSERT_NE(col_outer_axis, nullptr);
  EXPECT_EQ(col_outer_axis->type, ascir::Axis::Type::kAxisTypeTileOuter);
  int64_t col_outer_size = 0L;
  ASSERT_TRUE(col_outer_axis->size.GetConstValue(col_outer_size));
  EXPECT_EQ(col_outer_size, 2L);  // Ceiling(20/10)
  const auto *col_inner_axis = graph.FindAxis(out_attr.axis[3]);
  ASSERT_NE(col_inner_axis, nullptr);
  EXPECT_EQ(col_inner_axis->type, ascir::Axis::Type::kAxisTypeTileInner);
  int64_t col_inner_size = 0L;
  ASSERT_TRUE(col_inner_axis->size.GetConstValue(col_inner_size));
  EXPECT_EQ(col_inner_size, 10L);
  EXPECT_EQ(boundary, 3UL);
  EXPECT_EQ(handle.indirect_load->attr.sched.axis, out_attr.axis);  // 调度轴同步拆分
  // 视图数学：a1t 原位 (20,1) 展开为 (2,10)/(10,1)，行维 a0 与列块轴 a1T 不动。
  EXPECT_EQ(GetViewConstValues(out_attr.repeats), (std::vector<int64_t>{3, 2, 2, 10}));
  EXPECT_EQ(GetViewConstValues(out_attr.strides), (std::vector<int64_t>{40, 20, 10, 1}));
  // 广播源零步长窗口编码保留：a0 仍为 repeat==1/stride==0（锯齿读取语义不因再切分改变）。
  const auto src_load = graph.FindNode("src_load");
  ASSERT_NE(src_load, nullptr);
  ASSERT_EQ(src_load->outputs()[0]->attr.axis.size(), 4UL);
  EXPECT_EQ(GetViewConstValues(src_load->outputs()[0]->attr.repeats), (std::vector<int64_t>{1, 2, 2, 10}));
  EXPECT_EQ(GetViewConstValues(src_load->outputs()[0]->attr.strides), (std::vector<int64_t>{0, 20, 10, 1}));
  // lowering 使用的 tile 内跨度按收缩后的窗口宽标记。
  int64_t tile_inner = 0L;
  const auto il_op_desc = handle.indirect_load->GetOpDesc();
  ASSERT_NE(il_op_desc, nullptr);
  EXPECT_TRUE(af::AttrUtils::GetInt(il_op_desc, "af.internal.indirect_load.column_tile_inner", tile_inner));
  EXPECT_EQ(tile_inner, 10L);
}

// [R5 列内轴预算再切分] 现块宽需求已满足预算（demand(20)=35264 ≤ 36000）时不切：保持
// R5 原布局（输出 3 轴、outer 子集与 boundary 不变），避免无谓收缩增加列块循环。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldKeepLayout_WhenBudgetSufficient) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  ASSERT_NE(handle.indirect_load, nullptr);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  ASSERT_NE(store, nullptr);
  ASSERT_NE(idx_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
  ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 36000L, outer_subset,
                                             boundary, mode),
            af::SUCCESS);
  EXPECT_EQ(mode, BroadcastWindowMode::kAdaptive);
  EXPECT_EQ(handle.indirect_load->outputs()[0]->attr.axis.size(), 3UL);
  EXPECT_EQ(outer_subset, (std::vector<af::AxisId>{handle.a1_tile_outer}));
  EXPECT_EQ(boundary, 2UL);
}

// [R5 列内轴预算再切分] 无解（预算容不下任何 ≥8 的整除因子：扣除预留后
// budget_elems=(33000-32768)/(4×26)=2）时放弃再切分（fail-safe）：保持 R5 原布局
// 交静态 UB 过滤终审，不劣于修复前。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldKeepLayout_WhenNoFeasibleInnerWidth) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  ASSERT_NE(handle.indirect_load, nullptr);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  ASSERT_NE(store, nullptr);
  ASSERT_NE(idx_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
  ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 33000L, outer_subset,
                                             boundary, mode),
            af::SUCCESS);
  EXPECT_EQ(mode, BroadcastWindowMode::kAdaptive);
  EXPECT_EQ(handle.indirect_load->outputs()[0]->attr.axis.size(), 3UL);
  EXPECT_EQ(outer_subset, (std::vector<af::AxisId>{handle.a1_tile_outer}));
  EXPECT_EQ(boundary, 2UL);
}

// [R5 列内轴预算再切分] 平台预算非正（如平台 UB 不大于 32KB IL 预留）时早退不切。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldKeepLayout_WhenUsableBudgetNotPositive) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  ASSERT_NE(handle.indirect_load, nullptr);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  ASSERT_NE(store, nullptr);
  ASSERT_NE(idx_load, nullptr);
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
  ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 0L, outer_subset, boundary,
                                             mode),
            af::SUCCESS);
  EXPECT_EQ(mode, BroadcastWindowMode::kAdaptive);
  EXPECT_EQ(handle.indirect_load->outputs()[0]->attr.axis.size(), 3UL);
  EXPECT_EQ(outer_subset, (std::vector<af::AxisId>{handle.a1_tile_outer}));
  EXPECT_EQ(boundary, 2UL);
}

static void SetPreSplitLogicalViewForColumnBlockWindow(const BroadcastWindowGraphHandle &handle, int64_t rows,
                                                       int64_t cols, bool row_broadcast_index = false) {
  ascgen_utils::indirect_load::TemplateLogicalView view;
  view.output.axis_ids = {handle.a0, handle.a1_tile_inner};
  view.output.sizes = {af::Symbol(rows), af::Symbol(cols)};
  view.output.strides = {af::Symbol(cols), af::sym::kSymbolOne};
  for (auto *layout : {&view.input, &view.index}) {
    layout->axis_ids = {handle.a0, handle.a1_tile_inner};
    layout->sizes = {af::Symbol(rows), af::Symbol(cols)};
    layout->strides = {af::Symbol(cols), af::sym::kSymbolOne};
    layout->physical_repeats = {af::Symbol(rows), af::Symbol(cols)};
    layout->kind = ascgen_utils::indirect_load::IndirectLoadLayoutKind::kStrided;
  }
  if (row_broadcast_index) {
    view.index.strides = {af::sym::kSymbolZero, af::sym::kSymbolOne};
    view.index.physical_repeats = {af::sym::kSymbolOne, af::Symbol(cols)};
  }
  ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateLogicalView(handle.indirect_load, view), af::SUCCESS);
}

// axis-0 gather 命中二维行广播：把原列轴重建为 block x column，逻辑视图改为块优先，
// 链上的物理视图保留行优先，并按新轴序重映射 gather 轴与访问信息。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldRebuildBlockMajorViews_ForRowAxisGather) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  ASSERT_NE(handle.indirect_load, nullptr);
  auto *ir = handle.indirect_load->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
  ASSERT_NE(ir, nullptr);
  ASSERT_EQ(ir->SetAxis(0L), af::SUCCESS);
  SetPreSplitLogicalViewForColumnBlockWindow(handle, 3L, 40L);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
  ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 34800L, outer_subset,
                                             boundary, mode),
            af::SUCCESS);
  EXPECT_EQ(mode, BroadcastWindowMode::kFixed);
  const auto &out_attr = handle.indirect_load->outputs()[0]->attr;
  ASSERT_EQ(out_attr.axis.size(), 3UL);
  ASSERT_EQ(outer_subset.size(), 1UL);
  EXPECT_EQ(outer_subset.front(), out_attr.axis[1]);
  EXPECT_EQ(GetViewConstValues(out_attr.repeats), (std::vector<int64_t>{3, 4, 10}));
  EXPECT_EQ(GetViewConstValues(out_attr.strides), (std::vector<int64_t>{40, 10, 1}));
  EXPECT_EQ(handle.indirect_load->attr.sched.axis,
            (std::vector<af::AxisId>{outer_subset.front(), handle.a0, out_attr.axis.back()}));
  EXPECT_EQ(GetIndirectLoadAxisIndex(handle.indirect_load), 1UL);
  int64_t tile_inner = 0L;
  ASSERT_TRUE(af::AttrUtils::GetInt(handle.indirect_load->GetOpDesc(), "af.internal.indirect_load.column_tile_inner",
                                    tile_inner));
  EXPECT_EQ(tile_inner, 10L);
  // 下游 VF/Store 的物理视图按 [row, block, column] 保留原始行距。
  const auto store_attr = store->outputs()[0]->attr;
  EXPECT_EQ(store_attr.axis, (std::vector<af::AxisId>{handle.a0, out_attr.axis[1], out_attr.axis[2]}));
  EXPECT_EQ(GetViewConstValues(store_attr.repeats), (std::vector<int64_t>{3, 4, 10}));
  EXPECT_EQ(GetViewConstValues(store_attr.strides), (std::vector<int64_t>{40, 10, 1}));
  const auto src_load = graph.FindNode("src_load");
  ASSERT_NE(src_load, nullptr);
  const auto src_attr = src_load->outputs()[0]->attr;
  EXPECT_EQ(GetViewConstValues(src_attr.repeats), (std::vector<int64_t>{1, 4, 10}));
  EXPECT_EQ(GetViewConstValues(src_attr.strides), (std::vector<int64_t>{0, 10, 1}));
  // SIMT 逻辑视图按 [block, row, column] 块优先寻址，输入/索引走带步长路径。
  ascgen_utils::indirect_load::TemplateLogicalView view;
  ASSERT_EQ(ascgen_utils::indirect_load::GetTemplateLogicalView(handle.indirect_load, view), af::SUCCESS);
  EXPECT_EQ(GetViewConstValues(view.output.sizes), (std::vector<int64_t>{4, 3, 10}));
  EXPECT_EQ(GetViewConstValues(view.output.strides), (std::vector<int64_t>{30, 10, 1}));
  EXPECT_EQ(GetViewConstValues(view.input.sizes), (std::vector<int64_t>{4, 3, 10}));
  EXPECT_EQ(GetViewConstValues(view.input.strides), (std::vector<int64_t>{10, 40, 1}));
  EXPECT_EQ(view.input.kind, ascgen_utils::indirect_load::IndirectLoadLayoutKind::kStrided);
  EXPECT_EQ(view.index.kind, ascgen_utils::indirect_load::IndirectLoadLayoutKind::kStrided);
}

// 行广播索引在逻辑视图中只沿列维展开：重建后的物理视图保留块/列维常量重复。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldPreserveRowBroadcastIndex) {
  BroadcastWindowGraphHandle handle;
  auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
  ASSERT_NE(handle.indirect_load, nullptr);
  auto *ir = handle.indirect_load->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
  ASSERT_NE(ir, nullptr);
  ASSERT_EQ(ir->SetAxis(0L), af::SUCCESS);
  SetPreSplitLogicalViewForColumnBlockWindow(handle, 3L, 40L, true);
  const auto store = graph.FindNode("store");
  const auto idx_load = graph.FindNode("idx_load");
  std::vector<af::AxisId> outer_subset;
  ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
  size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
  ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 34800L, outer_subset,
                                             boundary, mode),
            af::SUCCESS);
  EXPECT_EQ(mode, BroadcastWindowMode::kFixed);
  ascgen_utils::indirect_load::TemplateLogicalView view;
  ASSERT_EQ(ascgen_utils::indirect_load::GetTemplateLogicalView(handle.indirect_load, view), af::SUCCESS);
  EXPECT_EQ(GetViewConstValues(view.index.sizes), (std::vector<int64_t>{4, 3, 10}));
  EXPECT_EQ(GetViewConstValues(view.index.strides), (std::vector<int64_t>{10, 0, 1}));
  EXPECT_EQ(GetViewConstValues(view.index.physical_repeats), (std::vector<int64_t>{4, 1, 10}));
}

// 稠密计算结果对应按行读取的列广播源，窗口重建须保留实际行距。
TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldAddressCompactRowIndex_ByRow) {
  for (const int64_t row_stride : {1L, 3L}) {
    SCOPED_TRACE(row_stride);
    BroadcastWindowGraphHandle handle;
    auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
    ASSERT_NE(handle.indirect_load, nullptr);
    auto *ir = handle.indirect_load->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
    ASSERT_NE(ir, nullptr);
    ASSERT_EQ(ir->SetAxis(0L), af::SUCCESS);
    SetPreSplitLogicalViewForColumnBlockWindow(handle, 3L, 40L);
    const auto store = graph.FindNode("store");
    const auto idx_load = graph.FindNode("idx_load");
    ASSERT_NE(idx_load, nullptr);
    auto &source = idx_load->outputs()[0]->attr;
    source.repeats = {af::Symbol(3), af::sym::kSymbolOne, af::sym::kSymbolOne};
    source.strides = {af::Symbol(row_stride), af::sym::kSymbolZero, af::sym::kSymbolZero};
    std::vector<af::AxisId> outer_subset;
    ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, handle.indirect_load, outer_subset));
    size_t boundary = handle.indirect_load->outputs()[0]->attr.axis.size() - 1UL;
    BroadcastWindowMode mode = BroadcastWindowMode::kRejected;
    ASSERT_EQ(ResplitBroadcastWindowColumnTile(graph, handle.indirect_load, store, {idx_load}, 34800L, outer_subset,
                                               boundary, mode),
              af::SUCCESS);
    ASSERT_EQ(mode, BroadcastWindowMode::kFixed);
    ascgen_utils::indirect_load::TemplateLogicalView view;
    ASSERT_EQ(ascgen_utils::indirect_load::GetTemplateLogicalView(handle.indirect_load, view), af::SUCCESS);
    EXPECT_EQ(GetViewConstValues(view.index.sizes), (std::vector<int64_t>{4, 3, 10}));
    EXPECT_EQ(GetViewConstValues(view.index.strides), (std::vector<int64_t>{0, row_stride, 0}));
    EXPECT_EQ(GetViewConstValues(view.index.physical_repeats), (std::vector<int64_t>{1, 3, 1}));
  }
}

TEST_F(IndirectLoadViewLayoutTest, ResplitBroadcastWindowColumnTile_ShouldRejectBeforeChangingGraph) {
  enum class InvalidView { kRank, kTail, kPartialSchedule, kIndexAxes, kMixedStride };
  for (const auto invalid : {InvalidView::kRank, InvalidView::kTail, InvalidView::kPartialSchedule,
                             InvalidView::kIndexAxes, InvalidView::kMixedStride}) {
    SCOPED_TRACE(static_cast<int>(invalid));
    BroadcastWindowGraphHandle handle;
    auto graph = BuildBroadcastWindowGraph(handle, 0, af::ComputeType::kComputeBroadcast, 20L);
    const auto &load = handle.indirect_load;
    ASSERT_NE(load, nullptr);
    auto *ir = load->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
    ASSERT_NE(ir, nullptr);
    ASSERT_EQ(ir->SetAxis(0L), af::SUCCESS);
    SetPreSplitLogicalViewForColumnBlockWindow(handle, 3L, invalid == InvalidView::kTail ? 41L : 40L);
    const auto index = graph.FindNode("idx_load");
    ASSERT_NE(index, nullptr);
    std::vector<af::AxisId> outer;
    ASSERT_TRUE(TryExcludeBroadcastProjectionAxes(graph, load, outer));
    auto &attr = index->outputs()[0]->attr;
    if (invalid == InvalidView::kRank) {
      ascgen_utils::indirect_load::TemplateLogicalView view;
      ASSERT_EQ(ascgen_utils::indirect_load::GetTemplateLogicalView(load, view), af::SUCCESS);
      view.output.axis_ids.push_back(handle.a1_tile_outer);
      view.output.sizes.push_back(af::Symbol(40));
      view.output.strides.push_back(af::sym::kSymbolOne);
      ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateLogicalView(load, view), af::SUCCESS);
    } else if (invalid == InvalidView::kPartialSchedule) {
      index->attr.sched.axis.pop_back();
    } else if (invalid == InvalidView::kIndexAxes) {
      attr.axis = {handle.a0};
      attr.repeats = {af::Symbol(3)};
      attr.strides = {af::sym::kSymbolOne};
      index->attr.sched.axis = attr.axis;
    } else if (invalid == InvalidView::kMixedStride) {
      attr.strides.back() = af::sym::kSymbolZero;
    }
    const auto original_outer = outer;
    const auto original_axes = load->outputs()[0]->attr.axis;
    const auto axis_count = graph.GetAllAxis().size();
    size_t boundary = 2UL;
    BroadcastWindowMode mode = BroadcastWindowMode::kFixed;
    ASSERT_EQ(
        ResplitBroadcastWindowColumnTile(graph, load, graph.FindNode("store"), {index}, 34800L, outer, boundary, mode),
        af::SUCCESS);
    EXPECT_EQ(mode, BroadcastWindowMode::kRejected);
    EXPECT_EQ(graph.GetAllAxis().size(), axis_count);
    EXPECT_EQ(load->outputs()[0]->attr.axis, original_axes);
    EXPECT_EQ(outer, original_outer);
    EXPECT_EQ(boundary, 2UL);
    EXPECT_EQ(GetIndirectLoadAxisIndex(load), 0L);
  }
}

}  // namespace indirect_load_detail
}  // namespace optimize
