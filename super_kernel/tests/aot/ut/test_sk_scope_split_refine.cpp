/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sk_scope_split_test_fixture.h"

// ==================== ScopeBitFlags 相关测试用例 ====================

/**
 * @brief 不同ScopeBitFlags的节点分配到不同Scope
 *
 * 图结构:
 *   stream0: K1(scope=0, id=1) -> K2(scope=1, id=2)
 *   stream1: K3(scope=0, id=3)
 *
 * 预期结果:
 *   - K1/K3分配到Scope0 (相同ScopeBitFlags)
 *   - K2分配到Scope1
 *   - 生成2个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_DifferentFlagsSplit) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  std::bitset<MAX_SCOPE_NUM> flags0;
  flags0.set(0);
  k1->SetScopeBitFlags(flags0);

  auto *k2 = CreateKernelNode(2, 0, INVALID_TASK_ID);
  std::bitset<MAX_SCOPE_NUM> flags1;
  flags1.set(1);
  k2->SetScopeBitFlags(flags1);

  auto *k3 = CreateKernelNode(3, 1, INVALID_TASK_ID);
  k3->SetScopeBitFlags(flags0);

  SetupStreams({{1, 2}, {3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);

  EXPECT_EQ(scopeInfos[0].nodes_.size(), 2);
  EXPECT_EQ(scopeInfos[1].nodes_.size(), 1);

  EXPECT_EQ(scopeInfos[0].scopeBitFlags_, flags0);
  EXPECT_EQ(scopeInfos[1].scopeBitFlags_, flags1);
}

TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_UnfusibleNodeOutsideScopeDoesNotSetBreakReason) {
  auto *inScopeKernel = CreateKernelNode(1, 0, 2);
  std::bitset<MAX_SCOPE_NUM> scopeFlags;
  scopeFlags.set(0);
  inScopeKernel->SetScopeBitFlags(scopeFlags);

  CreateUnfusibleKernelNode(2, 0, INVALID_TASK_ID);
  SetupStreams({{1, 2}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  ASSERT_TRUE(splitter.SplitGraph());
  ASSERT_EQ(splitter.GetScopeInfos().size(), 1U);
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetBreakInfo().GetReason(), ScopeBreakReason::NONE);
}

TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_UnfusibleNodeInsideScopeSetsBreakReason) {
  auto *inScopeKernel = CreateKernelNode(1, 0, 2);
  auto *unfusibleKernel = CreateUnfusibleKernelNode(2, 0, INVALID_TASK_ID);
  std::bitset<MAX_SCOPE_NUM> scopeFlags;
  scopeFlags.set(0);
  inScopeKernel->SetScopeBitFlags(scopeFlags);
  unfusibleKernel->SetScopeBitFlags(scopeFlags);
  SetupStreams({{1, 2}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  ASSERT_TRUE(splitter.SplitGraph());
  ASSERT_EQ(splitter.GetScopeInfos().size(), 1U);
  const auto &breakInfo = splitter.GetScopeInfos()[0].GetBreakInfo();
  EXPECT_EQ(breakInfo.GetReason(), ScopeBreakReason::UNFUSIBLE_NODE);
  EXPECT_EQ(breakInfo.GetTriggerNodeId(), 2U);
}

/**
 * @brief 无ScopeBitFlags节点只能和无ScopeBitFlags节点融合
 *
 * 图结构:
 *   stream0: K1(scope=0, id=1) -> K2(no flags, id=2) -> K3(scope=1, id=3)
 *
 * 预期结果:
 *   - K1在Scope0
 *   - K2在独立Scope（无flags）
 *   - K3在Scope1
 *   - 生成3个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_NoFlagsOnlyFuseWithNoFlags) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  std::bitset<MAX_SCOPE_NUM> flags0;
  flags0.set(0);
  k1->SetScopeBitFlags(flags0);

  auto *k2 = CreateKernelNode(2, 0, 3);

  auto *k3 = CreateKernelNode(3, 0, INVALID_TASK_ID);
  std::bitset<MAX_SCOPE_NUM> flags1;
  flags1.set(1);
  k3->SetScopeBitFlags(flags1);

  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 3);

  EXPECT_EQ(scopeInfos[0].nodes_.size(), 1);
  EXPECT_EQ(scopeInfos[1].nodes_.size(), 1);
  EXPECT_EQ(scopeInfos[2].nodes_.size(), 1);
  EXPECT_EQ(scopeInfos[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(scopeInfos[1].nodes_[0]->GetNodeId(), 2);
  EXPECT_EQ(scopeInfos[2].nodes_[0]->GetNodeId(), 3);
}

/**
 * @brief 多个ScopeBitFlags位同时设置 - 不同flags分配到不同scope
 *
 * 图结构:
 *   stream0: K1(flags=011, id=1) -> K2(flags=011, id=2) -> K3(flags=001, id=3)
 *   stream1: K4(flags=011, id=4) -> K5(flags=111, id=5)
 *
 * 预期结果:
 *   - K1/K2/K4分配到Scope0 (flags=011)
 *   - K3分配到Scope1 (flags=001)
 *   - K5分配到Scope2 (flags=111)
 *   - 生成3个scope，每个scope的scopeBitFlags正确
 */
TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_MultipleFlagsBits) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  std::bitset<MAX_SCOPE_NUM> flags011;
  flags011.set(0);
  flags011.set(1);
  k1->SetScopeBitFlags(flags011);

  auto *k2 = CreateKernelNode(2, 0, 3);
  k2->SetScopeBitFlags(flags011);

  auto *k3 = CreateKernelNode(3, 0, INVALID_TASK_ID);
  std::bitset<MAX_SCOPE_NUM> flags001;
  flags001.set(0);
  k3->SetScopeBitFlags(flags001);

  auto *k4 = CreateKernelNode(4, 1, 5);
  k4->SetScopeBitFlags(flags011);

  auto *k5 = CreateKernelNode(5, 1, INVALID_TASK_ID);
  std::bitset<MAX_SCOPE_NUM> flags111;
  flags111.set(0);
  flags111.set(1);
  flags111.set(2);
  k5->SetScopeBitFlags(flags111);

  SetupStreams({{1, 2, 3}, {4, 5}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 3);

  size_t scope011Count = 0;
  size_t scope001Count = 0;
  size_t scope111Count = 0;
  for (const auto &scope : scopeInfos) {
    if (scope.scopeBitFlags_ == flags011) {
      scope011Count++;
      EXPECT_EQ(scope.nodes_.size(), 3);
    } else if (scope.scopeBitFlags_ == flags001) {
      scope001Count++;
      EXPECT_EQ(scope.nodes_.size(), 1);
    } else if (scope.scopeBitFlags_ == flags111) {
      scope111Count++;
      EXPECT_EQ(scope.nodes_.size(), 1);
    }
  }
  EXPECT_EQ(scope011Count, 1);
  EXPECT_EQ(scope001Count, 1);
  EXPECT_EQ(scope111Count, 1);
}

/**
 * @brief 复杂场景 - 多流多ScopeBitFlags
 *
 * 图结构:
 *   stream0-3: 各8个节点，4种ScopeBitFlags，包含事件同步
 *
 * 预期结果:
 *   - 生成2个scope
 *   - 每个scope16个节点
 */
TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_ComplexMultiStream) {
  std::bitset<MAX_SCOPE_NUM> scope0;
  scope0.set(0);
  std::bitset<MAX_SCOPE_NUM> scope1;
  scope1.set(1);

  for (int i = 1; i <= 8; ++i) {
    auto *node = CreateKernelNode(i, 0, i < 8 ? i + 1 : INVALID_TASK_ID);
    node->SetScopeBitFlags(scope0);
  }

  for (int i = 9; i <= 16; ++i) {
    auto *node = CreateKernelNode(i, 1, i < 16 ? i + 1 : INVALID_TASK_ID);
    node->SetScopeBitFlags(scope1);
  }

  for (int i = 17; i <= 24; ++i) {
    if (i == 19) {
      auto *node = CreateNotifyNode(19, 2, 100, 20);  // eventId=100
      node->SetScopeBitFlags(scope0);
    } else {
      auto *node = CreateKernelNode(i, 2, i < 24 ? i + 1 : INVALID_TASK_ID);
      node->SetScopeBitFlags(scope0);
    }
  }

  for (int i = 25; i <= 32; ++i) {
    if (i == 27) {
      auto *node = CreateWaitNode(27, 3, 19, 28);  // 等待 Notify1(K19)
      node->SetScopeBitFlags(scope1);
    } else {
      auto *node = CreateKernelNode(i, 3, i < 32 ? i + 1 : INVALID_TASK_ID);
      node->SetScopeBitFlags(scope1);
    }
  }

  SetupStreams({
      {1, 2, 3, 4, 5, 6, 7, 8},          // Stream 0
      {9, 10, 11, 12, 13, 14, 15, 16},   // Stream 1
      {17, 18, 19, 20, 21, 22, 23, 24},  // Stream 2
      {25, 26, 27, 28, 29, 30, 31, 32}   // Stream 3
  });

  SetupEvent(100, 19, {27});  // Event 100: Notify1(19) → Wait1(27)

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);

  int scope0Count = 0, scope1Count = 0;
  for (const auto &scope : scopeInfos) {
    if (scope.scopeBitFlags_ == scope0)
      scope0Count++;
    else if (scope.scopeBitFlags_ == scope1)
      scope1Count++;
  }
  EXPECT_EQ(scope0Count, 1);
  EXPECT_EQ(scope1Count, 1);

  size_t totalNodes = 0;
  for (const auto &scope : scopeInfos) {
    totalNodes += scope.nodes_.size();
  }
  EXPECT_EQ(totalNodes, 32);

  EXPECT_EQ(scopeInfos[0].nodes_.size(), 16);
  EXPECT_EQ(scopeInfos[1].nodes_.size(), 16);
}

/**
 * @brief ScopeBitFlags与事件同步交互
 *
 * 图结构:
 *   stream0: K1(scope=0, id=1) -> Wait1(scope=0, id=2) -> K3(scope=1, id=3)
 *   stream1: K4(scope=0, id=4) -> Notify1(scope=0, id=5) -> K6(scope=1, id=6)
 *   Event1: Notify1(5) -> Wait1(2)
 *
 * 预期结果:
 *   - Wait/Notify因scopeBitFlags匹配加入Scope0
 *   - K3/K6因scopeBitFlags不匹配加入Scope1
 *   - 生成2个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_WithEventSynchronization) {
  std::bitset<MAX_SCOPE_NUM> scope0;
  scope0.set(0);
  std::bitset<MAX_SCOPE_NUM> scope1;
  scope1.set(1);

  auto *k1 = CreateKernelNode(1, 0, 2);
  k1->SetScopeBitFlags(scope0);
  auto *wait1 = CreateWaitNode(2, 0, 5, 3);  // 等待 Notify1(id=5)
  wait1->SetScopeBitFlags(scope0);
  auto *k3 = CreateKernelNode(3, 0, INVALID_TASK_ID);
  k3->SetScopeBitFlags(scope1);

  auto *k4 = CreateKernelNode(4, 1, 5);
  k4->SetScopeBitFlags(scope0);
  auto *notify1 = CreateNotifyNode(5, 1, 100, 6);  // eventId=100
  notify1->SetScopeBitFlags(scope0);
  auto *k6 = CreateKernelNode(6, 1, INVALID_TASK_ID);
  k6->SetScopeBitFlags(scope1);

  SetupStreams({{1, 2, 3}, {4, 5, 6}});
  SetupEvent(100, 5, {2});

  wait1->nodeInfos.syncInfos.eventId = notify1->GetEventId();
  notify1->SetCorrespondingWaitNodeIds({2});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);

  EXPECT_EQ(scopeInfos[0].scopeBitFlags_, scope0);
  EXPECT_EQ(scopeInfos[0].nodes_.size(), 4);

  EXPECT_EQ(scopeInfos[1].scopeBitFlags_, scope1);
  EXPECT_EQ(scopeInfos[1].nodes_.size(), 2);
}

/**
 * @brief 跨流Wait-Notify依赖处理 - suspend/resume机制验证
 *
 * 图结构:
 *   stream0: [K1(1) -> Wait1(2) -> K2(3)]
 *   stream1: [K3(4) -> Notify1(5) -> K4(6)]
 *   Event1: Wait1(2) 等待 Notify1(5)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - InitialScopeSplitPass处理Wait的suspend/resume
 *   - Wait1(2)先于Notify1(5)处理时触发stream0暂停
 *   - Notify1(5)处理时恢复stream0
 *   - 所有节点 {1, 2, 3, 4, 5, 6} 融合到一个scope
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_CrossStreamWaitNotifySuspendResume) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *wait1 = CreateWaitNode(2, 0, 5, 3);  // 等待 Notify1(id=5)
  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(4, 1, 5);
  auto *notify1 = CreateNotifyNode(5, 1, 100, 6);
  auto *k4 = CreateKernelNode(6, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}, {4, 5, 6}});
  SetupEvent(100, 5, {2});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);

  std::set<uint64_t> allProcessedNodes;
  for (const auto *node : scopeInfos[0].nodes_) {
    allProcessedNodes.insert(node->GetNodeId());
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 5, 6};
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief SingleScopeDeadlockRefinePass资源不足导致死锁切分
 *
 * 场景描述:
 *   设备资源: cube=25, vec=32 (强制设置)
 *   stream A: K1(cube=12,id=1) -> Wait1(id=2) -> K2(cube=15,id=3)
 *   stream B: K3(cube=12,id=4,unfusible) -> Notify1(id=5,unfusible)
 *   Event100: Wait1等待Notify1
 *
 * 执行分析:
 *   1. InitialScopeSplitPass: Notify1(unfusible)加入visitedNotifies，不进scope
 *   2. Wait1发现Notify1已visited，融合进scope
 *   3. scope节点: K1 -> Wait1 -> K2
 *   4. SingleScopeDeadlockRefinePass检查:
 *      - 加入K1后，候选SK核数为12C
 *      - GetWaitNodeFusibleStatus(Wait1):
 *        -> HasDeadlock(Notify1) -> CheckKernelNodeDeadlock(K3)
 *        -> HasEnoughCores(K3, false): available={25-12=13}, 12<=13
 *        -> 记录外部依赖占用12C，Wait1可以继续融合
 *      - 加入K2后，候选SK核数增长为15C
 *        -> SK available={25-12=13}, 15>13
 *        -> K2触发资源死锁风险
 *   5. FindDeadlockInScope将K2记录为触发节点，将Wait1记录为切分点
 *   6. 在Wait1处切分（Wait是最近的Wait节点）
 *
 * 预期结果:
 *   - 检测到资源死锁，切分为2个scope
 *   - scope0: {K1(1)}，核心需求12
 *   - scope1: {K2(3)}，核心需求15
 *   - K3(12)可与scope0(12)并发: 12+12=24 < 25
 */
TEST_F(SuperKernelScopeSplitterTest, DeadlockRefine_ResourceDeadlockSplitAtWait) {
  // 强制设置设备核心数为25（匹配用户场景）
  LockDetector::deviceRealCubeNum = 25;
  LockDetector::deviceRealVecNum = 32;

  auto *k1 = CreateKernelNode(1, 0, 2);
  k1->nodeInfos.kernelInfos.cubeNum = 12;
  k1->nodeInfos.kernelInfos.numBlocks = 12;

  auto *wait1 = CreateWaitNode(2, 0, 5, 3);

  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);
  k2->nodeInfos.kernelInfos.cubeNum = 15;
  k2->nodeInfos.kernelInfos.numBlocks = 15;

  auto *k3 = CreateUnfusibleKernelNode(4, 1, 5);
  k3->nodeInfos.kernelInfos.cubeNum = 12;
  k3->nodeInfos.kernelInfos.numBlocks = 12;

  auto *notify1 = CreateNotifyNode(5, 1, 100, INVALID_TASK_ID);
  notify1->isFusible = false;

  SetupStreams({{1, 2, 3}, {4, 5}});
  SetupEvent(100, 5, {2});

  graph->BuildEventNodeAssociations();

  // 验证 Notify1 的前置节点关系是否正确设置
  auto *notifyNodeInGraph = graph->GetNodeById(5);
  ASSERT_NE(notifyNodeInGraph, nullptr);
  uint64_t notifyPreNodeId = notifyNodeInGraph->GetPreNodeId();
  EXPECT_EQ(notifyPreNodeId, 4) << "Notify1(5) preNodeId should be K3(4), but got " << notifyPreNodeId;

  // 验证 K3 的核需求是否正确设置
  auto *k3NodeInGraph = graph->GetNodeById(4);
  ASSERT_NE(k3NodeInGraph, nullptr);
  uint64_t k3CubeNum = k3NodeInGraph->GetCubeNum();
  EXPECT_EQ(k3CubeNum, 12) << "K3(4) cubeNum should be 12, but got " << k3CubeNum;

  // 关键：在 splitter 构造后设置设备核心数（LockDetector 构造时会调用 Init->GetDeviceCores）
  SuperKernelScopeSplitter splitter(*graph, *opts);
  LockDetector::deviceRealCubeNum = 25;
  LockDetector::deviceRealVecNum = 32;
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  ASSERT_EQ(scopeInfos.size(), 2U);
  ASSERT_EQ(scopeInfos[0].GetNodes().size(), 1U);
  ASSERT_EQ(scopeInfos[1].GetNodes().size(), 1U);
  EXPECT_EQ(scopeInfos[0].GetNodes()[0]->GetNodeId(), 1U);
  EXPECT_EQ(scopeInfos[1].GetNodes()[0]->GetNodeId(), 3U);
  EXPECT_EQ(scopeInfos[0].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
  EXPECT_EQ(scopeInfos[0].GetScopeCoreInfo().numBlocks, 12U);
  EXPECT_EQ(scopeInfos[1].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
  EXPECT_EQ(scopeInfos[1].GetScopeCoreInfo().numBlocks, 15U);
  EXPECT_EQ(wait1->GetFusionFailReason(), FusionFailReason::CAN_FUSE);
  EXPECT_EQ(k2->GetFusionFailReason(), FusionFailReason::EXIST_DEADLOCK);
  EXPECT_EQ(scopeInfos[0].GetBreakInfo().GetReason(), ScopeBreakReason::DEADLOCK_DETECTED);
  EXPECT_EQ(scopeInfos[0].GetBreakInfo().GetTriggerNodeId(), 3U);
  EXPECT_EQ(scopeInfos[0].GetBreakInfo().GetDetail(),
            "Deadlock at node 3, split at Wait node 2, parallelNodes=[4], parallelScopes=[]");

  // 恢复默认核心数
  LockDetector::deviceRealCubeNum = 32;
  LockDetector::deviceRealVecNum = 32;
}

TEST_F(SuperKernelScopeSplitterTest, DeadlockRefine_SplitUsesCandidateSnapshotBeforeWait) {
  LockDetector::deviceRealCubeNum = 25;
  LockDetector::deviceRealVecNum = 32;

  auto *k1 = CreateKernelNode(1, 0, 2);
  k1->nodeInfos.kernelInfos.cubeNum = 5;
  k1->nodeInfos.kernelInfos.numBlocks = 5;
  auto *wait = CreateWaitNode(2, 0, 6, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  k2->nodeInfos.kernelInfos.cubeNum = 10;
  k2->nodeInfos.kernelInfos.numBlocks = 10;
  auto *k3 = CreateKernelNode(4, 0, INVALID_TASK_ID);
  k3->nodeInfos.kernelInfos.cubeNum = 15;
  k3->nodeInfos.kernelInfos.numBlocks = 15;

  auto *dependency = CreateUnfusibleKernelNode(5, 1, 6);
  dependency->nodeInfos.kernelInfos.cubeNum = 12;
  dependency->nodeInfos.kernelInfos.numBlocks = 12;
  auto *notify = CreateNotifyNode(6, 1, 100, INVALID_TASK_ID);
  notify->isFusible = false;

  SetupStreams({{1, 2, 3, 4}, {5, 6}});
  SetupEvent(100, 6, {2});
  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  LockDetector::deviceRealCubeNum = 25;
  LockDetector::deviceRealVecNum = 32;
  ASSERT_TRUE(splitter.SplitGraph());

  const auto &scopes = splitter.GetScopeInfos();
  ASSERT_EQ(scopes.size(), 2U);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 5U);
  EXPECT_EQ(scopes[1].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
  EXPECT_EQ(scopes[1].GetScopeCoreInfo().numBlocks, 15U);
  EXPECT_EQ(wait->GetFusionFailReason(), FusionFailReason::CAN_FUSE);
  EXPECT_EQ(k2->GetFusionFailReason(), FusionFailReason::CAN_FUSE);
  EXPECT_EQ(k3->GetFusionFailReason(), FusionFailReason::EXIST_DEADLOCK);
  EXPECT_EQ(scopes[0].GetBreakInfo().GetTriggerNodeId(), 4U);

  LockDetector::deviceRealCubeNum = 32;
  LockDetector::deviceRealVecNum = 32;
}

/**
 * @brief EventOnlyStreamRemovePass - Pipeline单独Event
 *
 * 图结构:
 *   stream0: [Notify1(1)] (只有Event)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 无可融合Kernel，生成0个scope
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_FullPipelineOnlyEventNodes) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *notify1 = CreateNotifyNode(1, 0, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;

  SetupStreams({{1}});
  SetupEvent(0x100, 1, {});

  graph->BuildEventNodeAssociations();

  EXPECT_TRUE(notify1->IsFusible());
  EXPECT_TRUE(notify1->GetCorrespondingWaitNodeIds().empty());

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);

  const auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 0);
}

TEST_F(SuperKernelScopeSplitterTest, DeadlockRefinePassWithoutValueBreakerDropsUnpairedMemoryWaitOnSplit) {
  auto *wait1 = CreateWaitNode(1, 0, INVALID_TASK_ID, 2);
  auto *k2 = CreateKernelNode(2, 0, INVALID_TASK_ID);
  wait1->nodeInfos.syncInfos.addrValue = reinterpret_cast<void *>(0x1234);
  SuperKernelScopeSplitter splitter(*graph, *opts);
  auto *deadlockPass = dynamic_cast<SingleScopeDeadlockRefinePass *>(splitter.passes_[2].get());
  ASSERT_NE(deadlockPass, nullptr);

  SuperKernelScopeInfo scope;
  scope.AddNode(wait1);
  scope.AddNode(k2);
  scope.SetScopeStreamInfos({
      ScopeStreamInfo{0, 1, 2, 2},
  });
  scope.SetScopeCoreInfo({SkKernelType::AIC_ONLY, 1});

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.emplace_back(std::move(scope));

  ASSERT_TRUE(deadlockPass->Run(scopes));
  ASSERT_EQ(scopes.size(), 1);

  std::set<uint64_t> actualNodes;
  for (const auto *node : scopes[0].GetNodes()) {
    actualNodes.insert(node->GetNodeId());
  }
  EXPECT_EQ(actualNodes, (std::set<uint64_t>{2}));
  EXPECT_EQ(wait1->GetScopeId(), INVALID_SCOPE_ID);
  EXPECT_EQ(k2->GetScopeId(), scopes[0].GetScopeId());
}

TEST_F(SuperKernelScopeSplitterTest, DeadlockRefinePassValueBreakerBypassKeepsUnpairedMemoryWait) {
  auto *wait1 = CreateWaitNode(1, 0, INVALID_TASK_ID, 2);
  auto *k2 = CreateKernelNode(2, 0, INVALID_TASK_ID);
  wait1->nodeInfos.syncInfos.addrValue = reinterpret_cast<void *>(0x1234);

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.valueBreakerBypass = ACLSK_VALUE_BREAKER_BYPASS_UNPAIRED_WAIT;
  opts->SetOptOptionValue(&option);
  SuperKernelScopeSplitter splitter(*graph, *opts);
  auto *deadlockPass = dynamic_cast<SingleScopeDeadlockRefinePass *>(splitter.passes_[2].get());
  ASSERT_NE(deadlockPass, nullptr);

  SuperKernelScopeInfo scope;
  scope.AddNode(wait1);
  scope.AddNode(k2);
  scope.SetScopeStreamInfos({
      ScopeStreamInfo{0, 1, 2, 2},
  });
  scope.SetScopeCoreInfo({SkKernelType::AIC_ONLY, 1});

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.emplace_back(std::move(scope));

  ASSERT_TRUE(deadlockPass->Run(scopes));
  ASSERT_EQ(scopes.size(), 1);

  std::set<uint64_t> actualNodes;
  for (const auto *node : scopes[0].GetNodes()) {
    actualNodes.insert(node->GetNodeId());
  }
  EXPECT_EQ(actualNodes, (std::set<uint64_t>{1, 2}));
}

TEST_F(SuperKernelScopeSplitterTest, DeadlockRefinePassStoresScopeCoreInfoAfterCheck) {
  auto *kernel = CreateKernelNode(1, 0, INVALID_TASK_ID);
  SuperKernelScopeSplitter splitter(*graph, *opts);
  auto *deadlockPass = dynamic_cast<SingleScopeDeadlockRefinePass *>(splitter.passes_[2].get());
  ASSERT_NE(deadlockPass, nullptr);

  SuperKernelScopeInfo scope;
  scope.AddNode(kernel);
  scope.SetScopeStreamInfos({ScopeStreamInfo{0, 1, 1, 1}});
  std::vector<SuperKernelScopeInfo> scopes;
  scopes.emplace_back(std::move(scope));

  ASSERT_TRUE(deadlockPass->Run(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 1U);
}

TEST_F(SuperKernelScopeSplitterTest, DeadlockRefinePassRefreshesStaleScopeCoreInfoAfterCheck) {
  auto *kernel = CreateKernelNode(1, 0, INVALID_TASK_ID);
  SuperKernelScopeSplitter splitter(*graph, *opts);
  auto *deadlockPass = dynamic_cast<SingleScopeDeadlockRefinePass *>(splitter.passes_[2].get());
  ASSERT_NE(deadlockPass, nullptr);

  SuperKernelScopeInfo scope;
  scope.AddNode(kernel);
  scope.SetScopeStreamInfos({ScopeStreamInfo{0, 1, 1, 1}});
  scope.SetScopeCoreInfo({SkKernelType::AIC_ONLY, 2});
  std::vector<SuperKernelScopeInfo> scopes;
  scopes.emplace_back(std::move(scope));

  ASSERT_TRUE(deadlockPass->Run(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 1U);
  EXPECT_EQ(kernel->GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SuperKernelScopeSplitterTest, DeadlockRefinePassClearsStaleCoreInfoWhenUnavailable) {
  auto *kernel1 = CreateScheModeKernelNode(1, 0, 4, 0, true, 2);
  auto *kernel2 = CreateScheModeKernelNode(2, 0, 8, 0);
  SetupStreams({{1, 2}});

  SuperKernelScopeInfo scope;
  scope.AddNode(kernel1);
  scope.AddNode(kernel2);
  scope.SetScopeStreamInfos({ScopeStreamInfo{0, 1, 2, 2}});
  scope.SetScopeCoreInfo({SkKernelType::AIC_ONLY, 4});
  std::vector<SuperKernelScopeInfo> scopes;
  scopes.emplace_back(std::move(scope));

  ASSERT_TRUE(RunDeadlockRefine(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  VerifyScope(scopes[0], {1, 2});
  EXPECT_FALSE(scopes[0].GetScopeCoreInfo().IsValid());
  EXPECT_EQ(kernel1->GetFusionFailReason(), FusionFailReason::CAN_FUSE);
  EXPECT_EQ(kernel2->GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SuperKernelScopeSplitterTest, FinalizeScopeCoreInfoRejectsConflictingScheModeRequirements) {
  auto *kernel1 = CreateScheModeKernelNode(1, 0, 4, 0, true, 2);
  auto *kernel2 = CreateScheModeKernelNode(2, 0, 8, 0);
  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({kernel1, kernel2}));

  EXPECT_FALSE(FinalizeScopeCoreInfo(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  EXPECT_FALSE(scopes[0].GetScopeCoreInfo().IsValid());
}

/**
 * @brief 孤立Notify节点(无对应Wait)保持当前融合状态
 *
 * 图结构:
 *   stream0: [Notify1(1, eventId=100) -> K1(2)]
 *   Event100: Notify1(1) 无对应Wait节点(空等待列表)
 *
 * 预期结果:
 *   - Notify1保持当前融合状态
 *   - Notify1无对应Wait节点ID
 *   - SplitGraph返回true
 *   - 生成1个scope包含Notify1(1)和K1(2)
 */
TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_OrphanNotifyMarkedUnfusible) {
  auto *notify1 = CreateNotifyNode(1, 0, 100, 2);
  CreateKernelNode(2, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2}});
  SetupEvent(100, 1, {});

  graph->BuildEventNodeAssociations();

  EXPECT_TRUE(notify1->IsFusible());
  EXPECT_TRUE(notify1->GetCorrespondingWaitNodeIds().empty());

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : splitter.GetScopeInfos()) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }

  std::set<uint64_t> expectedNodes = {1, 2};
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief ResumeSuspendedWaitStreams错误处理 - Wait节点不存在
 *
 * 图结构:
 *   stream0: [Wait1(1,unfusible) -> K1(2)]
 *   stream1: [Notify1(3,unfusible)]
 *   Event1: Notify1对应不存在的Wait(id=999)
 *
 * 预期结果:
 *   - ResumeSuspendedWaitStreams发现Wait不存在
 *   - SplitGraph返回false
 */

TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_WaitNodeNotFound) {
  auto *wait1 = CreateWaitNode(1, 0, 3, 2);
  wait1->isFusible = false;  // 标记为不可融合，触发 suspend/resume 逻辑
  auto *k1 = CreateKernelNode(2, 0, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(3, 1, 100, INVALID_TASK_ID);
  notify1->isFusible = false;  // 标记为不可融合

  SetupStreams({{1, 2}, {3}});

  SetupEvent(100, 3, {999});

  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_FALSE(result);
}

/**
 * @brief 验证SkipUnfusibleNodesForStream跳过不可融合节点后正确处理可融合节点
 *
 * 图结构:
 *   stream0: [Wait1(1,unfusible) -> K1(2,unfusible) -> K2(3,fusible)]
 *   stream1: [Notify1(4,unfusible)]
 *   Event1: Wait1等待Notify1
 *
 * 预期结果:
 *   - SkipUnfusibleNodesForStream跳过Wait和K1
 *   - SplitGraph返回true
 *   - 生成scope包含K2(3)
 */
TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_SkipUnfusibleNodesFailure) {
  auto *wait1 = CreateWaitNode(1, 0, 4, 2);
  wait1->isFusible = false;
  auto *k1 = CreateUnfusibleKernelNode(2, 0, 3);  // 不可融合
  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(4, 1, 100, INVALID_TASK_ID);
  notify1->isFusible = false;

  SetupStreams({{1, 2, 3}, {4}});
  SetupEvent(100, 4, {1});

  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
}

/**
 * @brief HandleUnfusibleNotifyNode错误传播
 *
 * 图结构:
 *   stream0: [Wait1(1,unfusible) -> K1(2)]
 *   stream1: [Notify1(3,unfusible)]
 *   Event1: Notify1对应不存在的Wait(id=999)
 *
 * 预期结果:
 *   - HandleUnfusibleNotifyNode返回false
 *   - SplitGraph返回false
 */

TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_UnfusibleNotifyErrorPropagation) {
  auto *wait1 = CreateWaitNode(1, 0, 3, 2);
  wait1->isFusible = false;
  auto *k1 = CreateKernelNode(2, 0, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(3, 1, 100, INVALID_TASK_ID);
  notify1->isFusible = false;

  SetupStreams({{1, 2}, {3}});
  SetupEvent(100, 3, {999});

  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_FALSE(result);
}

/**
 * @brief 多Wait节点部分不存在
 *
 * 图结构:
 *   stream0: [Wait1(1,unfusible) -> K1(2)]
 *   stream1: [Wait2(3,unfusible) -> K2(4)]
 *   stream2: [Notify1(5,unfusible)]
 *   Event1: Notify1对应Wait1(1)和不存在的Wait(id=999)
 *
 * 预期结果:
 *   - SplitGraph返回false
 */

TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_MultipleWaitNodesPartialExistence) {
  auto *wait1 = CreateWaitNode(1, 0, 5, 2);
  wait1->isFusible = false;
  auto *k1 = CreateKernelNode(2, 0, INVALID_TASK_ID);

  auto *wait2 = CreateWaitNode(3, 1, 5, 4);
  wait2->isFusible = false;
  auto *k2 = CreateKernelNode(4, 1, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(5, 2, 100, INVALID_TASK_ID);
  notify1->isFusible = false;

  SetupStreams({{1, 2}, {3, 4}, {5}});
  SetupEvent(100, 5, {1, 999});  // 第二个 wait 节点不存在

  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_FALSE(result);
}

/**
 * @brief ResumeSuspendedWaitStreams成功 - 单流暂停
 *
 * 图结构:
 *   stream0: [Wait1(1,unfusible) -> K1(2)]
 *   stream1: [Notify1(3,unfusible) -> K2(4)]
 *   Event1: Wait1等待Notify1
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 只有Kernel节点被处理: {K1(2), K2(4)}
 */

TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_ResumeSuspendedWaitSuccess_Single) {
  auto *wait1 = CreateWaitNode(1, 0, 3, 2);
  wait1->isFusible = false;  // 不可融合，触发 suspend
  auto *k1 = CreateKernelNode(2, 0, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(3, 1, 100, 4);
  notify1->isFusible = false;  // 不可融合
  auto *k2 = CreateKernelNode(4, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2}, {3, 4}});
  SetupEvent(100, 3, {1});

  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {2, 4};  // 只有可融合的 Kernel 节点
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief ResumeSuspendedWaitStreams成功 - 多流暂停
 *
 * 图结构:
 *   stream0: [Wait1(1,unfusible) -> K1(2)]
 *   stream1: [Wait2(3,unfusible) -> K2(4)]
 *   stream2: [Notify1(5,unfusible) -> K3(6)]
 *   Event1: Wait1和Wait2都等待Notify1
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 只有Kernel节点被处理: {K1(2), K2(4), K3(6)}
 */

TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_ResumeSuspendedWaitSuccess_Multiple) {
  auto *wait1 = CreateWaitNode(1, 0, 5, 2);
  wait1->isFusible = false;
  auto *k1 = CreateKernelNode(2, 0, INVALID_TASK_ID);

  auto *wait2 = CreateWaitNode(3, 1, 5, 4);
  wait2->isFusible = false;
  auto *k2 = CreateKernelNode(4, 1, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(5, 2, 100, 6);
  notify1->isFusible = false;
  auto *k3 = CreateKernelNode(6, 2, INVALID_TASK_ID);

  SetupStreams({{1, 2}, {3, 4}, {5, 6}});
  SetupEvent(100, 5, {1, 3});

  graph->BuildEventNodeAssociations();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {2, 4, 6};  // 只有可融合的 Kernel 节点
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief SkipUnfusibleNodesForStream错误处理 - 节点不存在
 *
 * 图结构:
 *   stream0: [K1(1,unfusible) -> K2(id=999,不存在)]
 *
 * 预期结果:
 *   - SkipUnfusibleNodesForStream遍历到不存在节点
 *   - SplitGraph返回false
 */

TEST_F(SuperKernelScopeSplitterTest, ErrorHandling_SkipUnfusibleNodeNotFound) {
  auto *k1 = CreateUnfusibleKernelNode(1, 0, 999);  // 不可融合，指向不存在的节点

  SetupStreams({{1}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_FALSE(result);
}

// ==================== EventOnly Tests: EventOnly流移除 ====================

// ==================== EventOnly: 单个纯Event流 ====================

/**
 * @brief EventOnlyStreamRemovePass - 单个纯Event流
 *
 * 手动构建scope:
 *   Stream0: [Notify1(id=1)] (纯Event)
 *   Stream1: [K1(id=2)] (有Kernel)
 *
 * 预期结果:
 *   - Notify1标记为non-fusible
 *   - scopes清空触发重新切分
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_SingleEventOnlyStream) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *notify1 = CreateNotifyNode(1, 0, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *k1 = CreateKernelNode(2, 1, INVALID_TASK_ID);

  SetupStreams({{1}, {2}});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.nodes_.push_back(notify1);
  scope.nodes_.push_back(k1);
  ScopeStreamInfo info0{0, 1, 1, 1};
  ScopeStreamInfo info1{1, 2, 2, 1};
  scope.scopeStreamInfos_.push_back(info0);
  scope.scopeStreamInfos_.push_back(info1);
  scopes.push_back(std::move(scope));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_FALSE(notify1->IsFusible());
  EXPECT_TRUE(k1->IsFusible());
  EXPECT_EQ(scopes.size(), 0);
}

// ==================== EventOnly: 全部纯Event流 ====================

/**
 * @brief EventOnlyStreamRemovePass - 全部纯Event流
 *
 * 手动构建scope:
 *   Stream0: [Notify1(id=1)]
 *   Stream1: [Wait1(id=2)]
 *
 * 预期结果:
 *   - 所有Event节点标记为non-fusible
 *   - scopes清空
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_AllEventOnlyStreams) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *notify1 = CreateNotifyNode(1, 0, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *wait1 = CreateWaitNode(2, 1, 100, INVALID_TASK_ID);

  SetupStreams({{1}, {2}});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.nodes_.push_back(notify1);
  scope.nodes_.push_back(wait1);
  ScopeStreamInfo info0{0, 1, 1, 1};
  ScopeStreamInfo info1{1, 2, 2, 1};
  scope.scopeStreamInfos_.push_back(info0);
  scope.scopeStreamInfos_.push_back(info1);
  scopes.push_back(std::move(scope));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_FALSE(notify1->IsFusible());
  EXPECT_FALSE(wait1->IsFusible());
  EXPECT_EQ(scopes.size(), 0);
}

// ==================== EventOnly: 混合Stream部分移除 ====================

/**
 * @brief EventOnlyStreamRemovePass - 混合Stream部分移除
 *
 * 手动构建scope:
 *   Stream0: [Notify1(id=1)] (纯Event)
 *   Stream1: [K1(2) -> Notify2(3) -> K2(4)] (混合)
 *   Stream2: [Wait1(5) -> Reset1(6)] (纯Event)
 *
 * 预期结果:
 *   - Stream0/Stream2纯Event标记为non-fusible
 *   - Stream1混合保持不变
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_MixedStreamsPartialRemove) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *notify1 = CreateNotifyNode(1, 0, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *k1 = CreateKernelNode(2, 1, 3);
  auto *notify2 = CreateNotifyNode(3, 1, 0x200, 4);
  notify2->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *k2 = CreateKernelNode(4, 1, INVALID_TASK_ID);
  auto *wait1 = CreateWaitNode(5, 2, 100, 6);
  auto *reset1 = CreateResetNode(6, 2, 0x300, INVALID_TASK_ID);

  SetPreNodeId(3, 2);
  SetPreNodeId(4, 3);
  SetPreNodeId(6, 5);

  SetupStreams({{1}, {2}, {5}});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.nodes_.push_back(notify1);
  scope.nodes_.push_back(k1);
  scope.nodes_.push_back(notify2);
  scope.nodes_.push_back(k2);
  scope.nodes_.push_back(wait1);
  scope.nodes_.push_back(reset1);
  ScopeStreamInfo info0{0, 1, 1, 1};
  ScopeStreamInfo info1{1, 2, 4, 3};
  ScopeStreamInfo info2{2, 5, 6, 2};
  scope.scopeStreamInfos_.push_back(info0);
  scope.scopeStreamInfos_.push_back(info1);
  scope.scopeStreamInfos_.push_back(info2);
  scopes.push_back(std::move(scope));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_FALSE(notify1->IsFusible());
  EXPECT_FALSE(wait1->IsFusible());
  EXPECT_FALSE(reset1->IsFusible());
  EXPECT_TRUE(k1->IsFusible());
  EXPECT_TRUE(notify2->IsFusible());  // 混合stream中的event节点不被标记
  EXPECT_TRUE(k2->IsFusible());
  EXPECT_EQ(scopes.size(), 0);
}

// ==================== EventOnly: 无Event节点Stream保留 ====================

/**
 * @brief EventOnlyStreamRemovePass - 无Event节点Stream保留
 *
 * 手动构建scope:
 *   Stream0: [K1(1) -> K2(2)] (无Event)
 *
 * 预期结果:
 *   - Stream无Event节点，scope保留
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_NoEventNodesStreamKept) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateKernelNode(2, 0, INVALID_TASK_ID);
  SetPreNodeId(2, 1);

  SetupStreams({{1}});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.nodes_.push_back(k1);
  scope.nodes_.push_back(k2);
  ScopeStreamInfo info0{0, 1, 2, 2};
  scope.scopeStreamInfos_.push_back(info0);
  scopes.push_back(std::move(scope));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(scopes.size(), 1);
  EXPECT_EQ(scopes[0].nodes_.size(), 2);
}

// ==================== EventOnly: Kernel+Event混合保留 ====================

/**
 * @brief EventOnlyStreamRemovePass - Kernel+Event混合保留
 *
 * 手动构建scope:
 *   Stream0: [K1(1) -> Notify1(2) -> K2(3)] (混合)
 *
 * 预期结果:
 *   - Stream有Kernel和Event混合，scope保留
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_KernelWithEventStreamKept) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *notify1 = CreateNotifyNode(2, 0, 0x100, 3);
  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);
  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);

  SetupStreams({{1}});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.nodes_.push_back(k1);
  scope.nodes_.push_back(notify1);
  scope.nodes_.push_back(k2);
  ScopeStreamInfo info0{0, 1, 3, 3};
  scope.scopeStreamInfos_.push_back(info0);
  scopes.push_back(std::move(scope));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(scopes.size(), 1);
  EXPECT_EQ(scopes[0].nodes_.size(), 3);
}

// ==================== EventOnly: 多个Scope处理 ====================

/**
 * @brief EventOnlyStreamRemovePass - 多个Scope处理
 *
 * 手动构建3个scope:
 *   Scope0: [K1(1)] (有Kernel)
 *   Scope1: [Notify1(2)] (纯Event)
 *   Scope2: [K2(3)] (有Kernel)
 *
 * 预期结果:
 *   - Scope1纯Event标记为non-fusible
 *   - scopes清空触发重切分
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_MultipleScopesProcessed) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *k1 = CreateKernelNode(1, 0, INVALID_TASK_ID);
  auto *notify1 = CreateNotifyNode(2, 1, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *k2 = CreateKernelNode(3, 2, INVALID_TASK_ID);

  SetupStreams({{1}, {2}, {3}});

  std::vector<SuperKernelScopeInfo> scopes;

  SuperKernelScopeInfo scope0;
  scope0.nodes_.push_back(k1);
  scope0.scopeStreamInfos_.push_back({0, 1, 1, 1});
  scopes.push_back(std::move(scope0));

  SuperKernelScopeInfo scope1;
  scope1.nodes_.push_back(notify1);
  scope1.scopeStreamInfos_.push_back({1, 2, 2, 1});
  scopes.push_back(std::move(scope1));

  SuperKernelScopeInfo scope2;
  scope2.nodes_.push_back(k2);
  scope2.scopeStreamInfos_.push_back({2, 3, 3, 1});
  scopes.push_back(std::move(scope2));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_FALSE(notify1->IsFusible());
  EXPECT_EQ(scopes.size(), 0);
}

// ==================== EventOnly: FullPipeline集成 ====================

/**
 * @brief EventOnlyStreamRemovePass - FullPipeline集成验证
 *
 * 图结构:
 *   stream0: [K1(1) -> K2(2)] (有Kernel)
 *   stream1: [Notify1(3)] (只有Event)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - Notify1在BuildEventNodeAssociations后保持当前融合状态
 *   - Stream1只有Event节点，后续由EventOnlyStreamRemovePass移除
 *   - 生成1个scope仅包含K1/K2
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_FullPipelineWithEventOnlyStream) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateKernelNode(2, 0, INVALID_TASK_ID);
  auto *notify1 = CreateNotifyNode(3, 1, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;

  SetPreNodeId(2, 1);

  SetupStreams({{1}, {3}});
  SetupEvent(0x100, 3, {});

  graph->BuildEventNodeAssociations();

  EXPECT_TRUE(notify1->IsFusible());
  EXPECT_TRUE(notify1->GetCorrespondingWaitNodeIds().empty());

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);

  const auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 1);
  VerifyScope(scopes[0], {1, 2});
}

// ==================== EventOnly: 相邻Event节点 ====================

/**
 * @brief EventOnlyStreamRemovePass - 相邻Event节点
 *
 * 手动构建scope:
 *   Stream0: [Notify1(1) -> Wait1(2) -> Reset1(3)] (纯Event)
 *
 * 预期结果:
 *   - 所有Event节点标记为non-fusible
 *   - scopes清空
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_AdjacentEventNodesRemoved) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *notify1 = CreateNotifyNode(1, 0, 0x100, 2);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *wait1 = CreateWaitNode(2, 0, 100, 3);
  auto *reset1 = CreateResetNode(3, 0, 0x200, INVALID_TASK_ID);

  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);

  SetupStreams({{1}});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.nodes_.push_back(notify1);
  scope.nodes_.push_back(wait1);
  scope.nodes_.push_back(reset1);
  scope.scopeStreamInfos_.push_back({0, 1, 3, 3});
  scopes.push_back(std::move(scope));

  EventOnlyStreamRemovePass removePass(*graph);
  removePass.SetScopeSplitResultReporter(&reporter);
  bool result = removePass.Run(scopes);

  EXPECT_TRUE(result);
  EXPECT_FALSE(notify1->IsFusible());
  EXPECT_FALSE(wait1->IsFusible());
  EXPECT_FALSE(reset1->IsFusible());
  EXPECT_EQ(scopes.size(), 0);
}

// ==================== EventOnly: 多个单独Event节点 ====================

/**
 * @brief EventOnlyStreamRemovePass - 多个单独Event节点
 *
 * 图结构:
 *   stream0: [Notify1(1)]
 *   stream1: [Notify2(2)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 无可融合Kernel，生成0个scope
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_MultipleOnlyEventNodes) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *notify1 = CreateNotifyNode(1, 0, 0x100, INVALID_TASK_ID);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *notify2 = CreateNotifyNode(2, 1, 0x200, INVALID_TASK_ID);
  notify2->nodeInfos.syncInfos.addrValue = &notifyValue;

  SetupStreams({{1}, {2}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);

  const auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 0);
}
