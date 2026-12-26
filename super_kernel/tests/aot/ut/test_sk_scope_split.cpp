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

// ==================== Basic Tests: 基础图切分和融合 ====================

TEST_F(SuperKernelScopeSplitterTest, PassOrder_ScheModeSplitBeforeDeadlockRefine) {
  SuperKernelScopeSplitter splitter(*graph, *opts);

  ASSERT_GE(splitter.passes_.size(), 3);
  EXPECT_NE(dynamic_cast<InitialScopeSplitPass *>(splitter.passes_[0].get()), nullptr);
  EXPECT_NE(dynamic_cast<ScheModeKernelSplitPass *>(splitter.passes_[1].get()), nullptr);
  EXPECT_NE(dynamic_cast<SingleScopeDeadlockRefinePass *>(splitter.passes_[2].get()), nullptr);
}

TEST_F(SuperKernelScopeSplitterTest, LockDetectorRecordsScopeInfoByScopeId) {
  auto *notify = CreateNotifyNode(1, 0, 7);
  auto *wait = CreateWaitNode(2, 1, notify->GetNodeId());

  SuperKernelScopeInfo scope;
  scope.AddNode(wait);
  scope.AddScopeStreamInfo({1, wait->GetNodeId(), wait->GetNodeId(), 1});

  SingleScopeDeadlockRefinePass pass(*graph, *opts);
  const ScopeCoreInfo scopeCoreInfo{SkKernelType::MIX_AIC_1_2, 4};
  scope.SetScopeCoreInfo(scopeCoreInfo);
  pass.lockDetector_.UpdateScopeInfo(scope);

  const auto &scopeInfo = pass.lockDetector_.scopeInfos_.at(scope.GetScopeId());
  EXPECT_EQ(scopeInfo.streamIds, (std::unordered_set<uint32_t>{1}));
  EXPECT_EQ(scopeInfo.headNodeIds.at(1), wait->GetNodeId());
  EXPECT_EQ(scopeInfo.tailNodeIds.at(1), wait->GetNodeId());
  EXPECT_EQ(scopeInfo.coreInfo.GetCubeNum(), 4U);
  EXPECT_EQ(scopeInfo.coreInfo.GetVectorNum(), 8U);
}

/**
 * @brief 基础多流融合 - 无跨流依赖
 *
 * 图结构:
 *   stream0: [K1(id=1) -> K2(id=2) -> K3(id=3)]
 *   stream1: [K4(id=4) -> K5(id=5) -> K6(id=6)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6} (所有节点融合)
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_MultiStreamNoCrossStreamDependency) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateKernelNode(2, 0, 3);
  auto *k3 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *k4 = CreateKernelNode(4, 1, 5);
  auto *k5 = CreateKernelNode(5, 1, 6);
  auto *k6 = CreateKernelNode(6, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}, {4, 5, 6}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6});
}

/**
 * @brief 单个跨流Wait-Notify依赖
 *
 * 图结构:
 *   stream0: [K1(id=1) -> Wait1(id=3) -> K2(id=5)]
 *   stream1: [K3(id=2) -> Notify1(id=4) -> K4(id=6)]
 *   Event1(eventId=100): Wait1(3) 等待 Notify1(4)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6}
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_SingleCrossStreamWaitNotify) {
  auto *k1 = CreateKernelNode(1, 0, 3);
  auto *wait1 = CreateWaitNode(3, 0, 4, 5);
  auto *k2 = CreateKernelNode(5, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(2, 1, 4);
  auto *notify1 = CreateNotifyNode(4, 1, 100, 6);
  auto *k4 = CreateKernelNode(6, 1, INVALID_TASK_ID);

  SetupStreams({{1, 3, 5}, {2, 4, 6}});
  SetupEvent(100, 4, {3});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6});
}

/**
 * @brief 多个Wait-Notify依赖链
 *
 * 图结构:
 *   stream0: [K1(id=1) -> Wait1(id=4) -> K2(id=7)]
 *   stream1: [K3(id=2) -> Notify1(id=5) -> Wait2(id=8) -> K4(id=10)]
 *   stream2: [K5(id=3) -> Notify2(id=6) -> K6(id=9)]
 *   Event1: Wait1(4) 等待 Notify1(5)
 *   Event2: Wait2(8) 等待 Notify2(6)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_MultipleWaitNotifyDependencies) {
  auto *k1 = CreateKernelNode(1, 0, 4);
  auto *wait1 = CreateWaitNode(4, 0, 5, 7);
  auto *k2 = CreateKernelNode(7, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(2, 1, 5);
  auto *notify1 = CreateNotifyNode(5, 1, 100, 8);
  auto *wait2 = CreateWaitNode(8, 1, 6, 10);
  auto *k4 = CreateKernelNode(10, 1, INVALID_TASK_ID);

  auto *k5 = CreateKernelNode(3, 2, 6);
  auto *notify2 = CreateNotifyNode(6, 2, 200, 9);
  auto *k6 = CreateKernelNode(9, 2, INVALID_TASK_ID);

  SetupStreams({{1, 4, 7}, {2, 5, 8, 10}, {3, 6, 9}});
  SetupEvent(100, 5, {4});
  SetupEvent(200, 6, {8});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
}

/**
 * @brief 不可融合节点单流测试 - 触发scope切分
 *
 * 图结构:
 *   stream0: [K1(id=1, fusible) -> UF1(id=2, unfusible) -> K2(id=3, fusible)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成2个scope: Scope0={K1(1)}, Scope1={K2(3)}
 *   - UF1作为切分边界
 */
TEST_F(SuperKernelScopeSplitterTest, Unfusible_SingleStream) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *uf1 = CreateUnfusibleKernelNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);
  VerifyScope(scopeInfos[0], {1});
  VerifyScope(scopeInfos[1], {3});
}

/**
 * @brief 不可融合节点多流测试
 *
 * 图结构:
 *   stream0: [K1(id=1, fusible) -> UF1(id=2, unfusible) -> K2(id=3, fusible)]
 *   stream1: [K3(id=4, fusible)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成2个scope: {K1(1), K3(4)}, {K2(3)}
 */
TEST_F(SuperKernelScopeSplitterTest, Unfusible_MultiStream) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *uf1 = CreateUnfusibleKernelNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(4, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}, {4}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);
  VerifyScope(scopeInfos[0], {1, 4});
  VerifyScope(scopeInfos[1], {3});
}

/**
 * @brief 多Wait等待同一Notify
 *
 * 图结构:
 *   stream0: [K1(id=1) -> Wait1(id=4) -> K2(id=7)]
 *   stream1: [K3(id=2) -> Wait2(id=5) -> K4(id=8)]
 *   stream2: [K5(id=3) -> Notify1(id=6) -> K6(id=9)]
 *   Event1: Wait1(4)和Wait2(5) 都等待 Notify1(6)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6, 7, 8, 9}
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_MultipleWaitsOnSameNotify) {
  auto *k1 = CreateKernelNode(1, 0, 4);
  auto *wait1 = CreateWaitNode(4, 0, 6, 7);
  auto *k2 = CreateKernelNode(7, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(2, 1, 5);
  auto *wait2 = CreateWaitNode(5, 1, 6, 8);
  auto *k4 = CreateKernelNode(8, 1, INVALID_TASK_ID);

  auto *k5 = CreateKernelNode(3, 2, 6);
  auto *notify1 = CreateNotifyNode(6, 2, 100, 9);
  auto *k6 = CreateKernelNode(9, 2, INVALID_TASK_ID);

  SetupStreams({{1, 4, 7}, {2, 5, 8}, {3, 6, 9}});
  SetupEvent(100, 6, {4, 5});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6, 7, 8, 9});
}

/**
 * @brief 连续不可融合节点
 *
 * 图结构:
 *   stream0: [K1(id=1, fusible) -> UF1(id=2) -> UF2(id=3) -> K2(id=4, fusible)]
 *   stream1: [K3(id=5, fusible)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成2个scope: {K1(1), K3(5)}, {K2(4)}
 */
TEST_F(SuperKernelScopeSplitterTest, Unfusible_ConsecutiveUnfusibleNodes) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *uf1 = CreateUnfusibleKernelNode(2, 0, 3);
  auto *uf2 = CreateUnfusibleKernelNode(3, 0, 4);
  auto *k2 = CreateKernelNode(4, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(5, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4}, {5}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);
  VerifyScope(scopeInfos[0], {1, 5});
  VerifyScope(scopeInfos[1], {4});
}

/**
 * @brief EventOnlyStreamRemovePass检测纯Event流 - 独立Pass验证
 *
 * 手动构建scope包含纯Event流:
 *   Stream0: [Wait1(id=1) -> K1(id=3)] (混合)
 *   Stream1: [Notify1(id=5) -> Notify2(id=6)] (纯Event)
 *   Stream2: [Wait2(id=2) -> K2(id=4)] (混合)
 *
 * 预期结果:
 *   - EventOnlyStreamRemovePass.Run返回true
 *   - Stream1纯Event节点标记为non-fusible
 *   - scopes清空触发重切分
 */
TEST_F(SuperKernelScopeSplitterTest, EventOnly_PassDetectsPureEventStream) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *wait1 = CreateWaitNode(1, 0, 5, 3);
  auto *k1 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *wait2 = CreateWaitNode(2, 1, 6, 4);
  auto *k2 = CreateKernelNode(4, 1, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(5, 2, 100, 6);
  notify1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *notify2 = CreateNotifyNode(6, 2, 200, INVALID_TASK_ID);
  notify2->nodeInfos.syncInfos.addrValue = &notifyValue;

  SetupStreams({{1, 3}, {2, 4}, {5, 6}});
  SetupEvent(100, 5, {1});
  SetupEvent(200, 6, {2});

  std::vector<SuperKernelScopeInfo> scopes;
  SuperKernelScopeInfo scope;
  scope.AddNode(wait1);
  scope.AddNode(k1);
  scope.AddNode(wait2);
  scope.AddNode(k2);
  scope.AddNode(notify1);
  scope.AddNode(notify2);
  ScopeStreamInfo info0{0, 1, 3, 2};
  ScopeStreamInfo info1{1, 2, 4, 2};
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
  EXPECT_FALSE(notify2->IsFusible());
  EXPECT_TRUE(k1->IsFusible());
  EXPECT_TRUE(k2->IsFusible());
  EXPECT_EQ(scopes.size(), 0);
  EXPECT_EQ(wait1->GetScopeId(), INVALID_SCOPE_ID);
  EXPECT_EQ(k1->GetScopeId(), INVALID_SCOPE_ID);
  EXPECT_EQ(wait2->GetScopeId(), INVALID_SCOPE_ID);
  EXPECT_EQ(k2->GetScopeId(), INVALID_SCOPE_ID);
  EXPECT_EQ(notify1->GetScopeId(), INVALID_SCOPE_ID);
  EXPECT_EQ(notify2->GetScopeId(), INVALID_SCOPE_ID);
}

/**
 * @brief 三流多Wait-Notify + 不可融合节点
 *
 * 图结构:
 *   stream0: [K1(1) -> K2(3) -> Wait1(5) -> K3(7) -> UF1(9) -> K4(11) -> K5(13)]
 *   stream1: [K6(2) -> Notify1(4) -> K7(6) -> Wait2(8) -> K8(10)]
 *   stream2: [K9(12) -> Notify2(14) -> K10(16)]
 *   Event1: Wait1(5) 等待 Notify1(4)
 *   Event2: Wait2(8) 等待 Notify2(14)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - UF1(9)触发切分，生成2个scope
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_ThreeStreamsWithWaitNotifyAndUnfusible) {
  auto *k1 = CreateKernelNode(1, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 5);
  auto *wait1 = CreateWaitNode(5, 0, 4, 7);
  auto *k3 = CreateKernelNode(7, 0, 9);
  auto *uf1 = CreateUnfusibleKernelNode(9, 0, 11);
  auto *k4 = CreateKernelNode(11, 0, 13);
  auto *k5 = CreateKernelNode(13, 0, INVALID_TASK_ID);

  auto *k6 = CreateKernelNode(2, 1, 4);
  auto *notify1 = CreateNotifyNode(4, 1, 100, 6);
  auto *k7 = CreateKernelNode(6, 1, 8);
  auto *wait2 = CreateWaitNode(8, 1, 14, 10);
  auto *k8 = CreateKernelNode(10, 1, INVALID_TASK_ID);

  auto *k9 = CreateKernelNode(12, 2, 14);
  auto *notify2 = CreateNotifyNode(14, 2, 200, 16);
  auto *k10 = CreateKernelNode(16, 2, INVALID_TASK_ID);

  SetupStreams({{1, 3, 5, 7, 9, 11, 13}, {2, 4, 6, 8, 10}, {12, 14, 16}});
  SetupEvent(100, 4, {5});
  SetupEvent(200, 14, {8});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16});
  VerifyScope(scopeInfos[1], {11, 13});
}

/**
 * @brief 嵌套Wait-Notify
 *
 * 图结构:
 *   stream0: [K1(1) -> Wait1(4) -> K2(7)]
 *   stream1: [K3(2) -> Notify1(5) -> Wait2(8) -> K4(10)]
 *   stream2: [K5(3) -> K6(6) -> Notify2(9)]
 *   Event1: Wait1(4) 等待 Notify1(5)
 *   Event2: Wait2(8) 等待 Notify2(9)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_NestedWaitNotify) {
  auto *k1 = CreateKernelNode(1, 0, 4);
  auto *wait1 = CreateWaitNode(4, 0, 5, 7);
  auto *k2 = CreateKernelNode(7, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(2, 1, 5);
  auto *notify1 = CreateNotifyNode(5, 1, 100, 8);
  auto *wait2 = CreateWaitNode(8, 1, 9, 10);
  auto *k4 = CreateKernelNode(10, 1, INVALID_TASK_ID);

  auto *k5 = CreateKernelNode(3, 2, 6);
  auto *k6 = CreateKernelNode(6, 2, 9);
  auto *notify2 = CreateNotifyNode(9, 2, 200, INVALID_TASK_ID);

  SetupStreams({{1, 4, 7}, {2, 5, 8, 10}, {3, 6, 9}});
  SetupEvent(100, 5, {4});
  SetupEvent(200, 9, {8});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
}

/**
 * @brief 单流多节点 - 统一SplitGraph路径
 *
 * 图结构:
 *   stream0: [K1(1) -> K2(2) -> K3(3)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {K1(1), K2(2), K3(3)}
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_SingleStreamMultipleNodes) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateKernelNode(2, 0, 3);
  auto *k3 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3});
}

// ==================== ScopeBitFlags 相关测试用例 ====================

/**
 * @brief 全部不可融合节点 - 无scope生成
 *
 * 图结构:
 *   stream0: [UF1(1, unfusible) -> UF2(2, unfusible)]
 *   stream1: [UF3(3, unfusible)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成0个scope (无可融合节点)
 */
TEST_F(SuperKernelScopeSplitterTest, Unfusible_AllNodesUnfusible) {
  auto *uf1 = CreateUnfusibleKernelNode(1, 0, 2);
  auto *uf2 = CreateUnfusibleKernelNode(2, 0, INVALID_TASK_ID);
  auto *uf3 = CreateUnfusibleKernelNode(3, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2}, {3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 0);
}

/**
 * @brief 流内节点执行顺序保持验证
 *
 * 图结构:
 *   stream0: [K1(10) -> K2(30) -> K3(50)]
 *   stream1: [K4(20) -> K5(40) -> K6(60)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {10, 20, 30, 40, 50, 60}
 *   - Stream0节点顺序: K1(10)在K2(30)之前，K2(30)在K3(50)之前
 *   - Stream1节点顺序: K4(20)在K5(40)之前，K5(40)在K6(60)之前
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_StreamOrderPreserved) {
  auto *k1 = CreateKernelNode(10, 0, 30);
  auto *k2 = CreateKernelNode(30, 0, 50);
  auto *k3 = CreateKernelNode(50, 0, INVALID_TASK_ID);

  auto *k4 = CreateKernelNode(20, 1, 40);
  auto *k5 = CreateKernelNode(40, 1, 60);
  auto *k6 = CreateKernelNode(60, 1, INVALID_TASK_ID);

  SetupStreams({{10, 30, 50}, {20, 40, 60}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {10, 20, 30, 40, 50, 60});

  const auto &scopeNodes = scopeInfos[0].nodes_;
  std::vector<size_t> stream0Positions;
  std::vector<size_t> stream1Positions;

  for (size_t i = 0; i < scopeNodes.size(); ++i) {
    uint32_t streamIdx = scopeNodes[i]->GetStreamIdxInGraph();
    if (streamIdx == 0) {
      stream0Positions.push_back(i);
    } else if (streamIdx == 1) {
      stream1Positions.push_back(i);
    }
  }

  ASSERT_EQ(stream0Positions.size(), 3);
  ASSERT_EQ(stream1Positions.size(), 3);

  std::vector<uint64_t> stream0NodeIds;
  std::vector<uint64_t> stream1NodeIds;
  for (size_t pos : stream0Positions) {
    stream0NodeIds.push_back(scopeNodes[pos]->GetNodeId());
  }
  for (size_t pos : stream1Positions) {
    stream1NodeIds.push_back(scopeNodes[pos]->GetNodeId());
  }

  EXPECT_TRUE(stream0NodeIds[0] < stream0NodeIds[1]);
  EXPECT_TRUE(stream0NodeIds[1] < stream0NodeIds[2]);

  EXPECT_TRUE(stream1NodeIds[0] < stream1NodeIds[1]);
  EXPECT_TRUE(stream1NodeIds[1] < stream1NodeIds[2]);
}

/**
 * @brief 多个Scope切分 - Wait-Notify在不同Scope
 *
 * 图结构:
 *   stream0: [K1(1) -> Wait1(3) -> K2(5)]
 *   stream1: [K3(2) -> K4(4) -> Notify1(6)]
 *   Event1: Wait1(3) 等待 Notify1(6)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成多个scope，所有节点 {1, 2, 3, 4, 5, 6} 被融合
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_MultipleScopesWithWaitNotify) {
  auto *k1 = CreateKernelNode(1, 0, 3);
  auto *wait1 = CreateWaitNode(3, 0, 6, 5);
  auto *k2 = CreateKernelNode(5, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(2, 1, 4);
  auto *k4 = CreateKernelNode(4, 1, 6);
  auto *notify1 = CreateNotifyNode(6, 1, 100, INVALID_TASK_ID);

  SetupStreams({{1, 3, 5}, {2, 4, 6}});
  SetupEvent(100, 6, {3});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_GE(scopeInfos.size(), 1);

  std::vector<uint64_t> allNodeIds;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allNodeIds.push_back(node->GetNodeId());
    }
  }
  std::sort(allNodeIds.begin(), allNodeIds.end());
  std::vector<uint64_t> expectedIds = {1, 2, 3, 4, 5, 6};
  std::sort(expectedIds.begin(), expectedIds.end());
  EXPECT_EQ(allNodeIds, expectedIds);
}

/**
 * @brief 验证四流无跨流依赖时全部节点融合到单个scope
 *
 * 图结构:
 *   stream0: [K1(1) -> K5(5)]
 *   stream1: [K2(2) -> K6(6)]
 *   stream2: [K3(3) -> K7(7)]
 *   stream3: [K4(4) -> K8(8)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6, 7, 8}
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_FourStreamParallelFusion) {
  auto *k1 = CreateKernelNode(1, 0, 5);
  auto *k2 = CreateKernelNode(5, 0, INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(2, 1, 6);
  auto *k4 = CreateKernelNode(6, 1, INVALID_TASK_ID);

  auto *k5 = CreateKernelNode(3, 2, 7);
  auto *k6 = CreateKernelNode(7, 2, INVALID_TASK_ID);

  auto *k7 = CreateKernelNode(4, 3, 8);
  auto *k8 = CreateKernelNode(8, 3, INVALID_TASK_ID);

  SetupStreams({{1, 5}, {2, 6}, {3, 7}, {4, 8}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6, 7, 8});
}

/**
 * @brief Wait在Notify之前 - 触发suspend机制
 *
 * 图结构:
 *   stream0: [Wait1(1) -> K1(3)]
 *   stream1: [K2(2) -> Notify1(4)]
 *   Event1: Wait1(1) 等待 Notify1(4)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {Wait1(1), K2(2), K1(3), Notify1(4)}
 *   - Wait1在Notify1之后处理（通过suspend/resume）
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_WaitBeforeNotifySuspend) {
  auto *wait1 = CreateWaitNode(1, 0, 4, 3);
  auto *k1 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *k2 = CreateKernelNode(2, 1, 4);
  auto *notify1 = CreateNotifyNode(4, 1, 100, INVALID_TASK_ID);

  SetupStreams({{1, 3}, {2, 4}});
  SetupEvent(100, 4, {1});

  wait1->nodeInfos.syncInfos.eventId = notify1->GetEventId();
  notify1->SetCorrespondingWaitNodeIds({1});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4});

  const auto &scopeNodes = scopeInfos[0].nodes_;
  size_t waitPos = 0, notifyPos = 0;
  for (size_t i = 0; i < scopeNodes.size(); ++i) {
    if (scopeNodes[i]->GetNodeId() == 1) {
      waitPos = i;
    } else if (scopeNodes[i]->GetNodeId() == 4) {
      notifyPos = i;
    }
  }
  EXPECT_GT(waitPos, notifyPos);
}

/**
 * @brief 不可融合节点在流中间 - 多Scope切分
 *
 * 图结构:
 *   stream0: [K1(1) -> UF1(2, unfusible) -> K2(3) -> K3(4)]
 *   stream1: [K4(6) -> K5(5)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成2个scope: {K1(1), K5(5), K4(6)}, {K2(3), K3(4)}
 */
TEST_F(SuperKernelScopeSplitterTest, Unfusible_NodeInMiddle) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *uf1 = CreateUnfusibleKernelNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *k3 = CreateKernelNode(4, 0, INVALID_TASK_ID);

  auto *k4 = CreateKernelNode(6, 1, 5);
  auto *k5 = CreateKernelNode(5, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4}, {6, 5}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);
  VerifyScope(scopeInfos[0], {1, 5, 6});
  VerifyScope(scopeInfos[1], {3, 4});
}

/**
 * @brief 复杂Wait-Notify链验证多流依赖处理
 *
 * 图结构:
 *   stream0: [K1(1) -> Wait1(5) -> K2(9) -> Wait2(13) -> K3(17)]
 *   stream1: [K4(2) -> Notify1(6) -> K5(10) -> Notify2(14) -> K7(18)]
 *   stream2: [K6(3) -> Notify3(15) -> Wait3(7) -> K8(11) -> K9(19)]
 *   stream3: [K10(4) -> Notify4(8) -> K11(12) -> Wait4(16) -> K12(20)]
 *   Event100: Wait1(5) 等待 Notify1(6)
 *   Event200: Wait2(13) 等待 Notify2(14)
 *   Event300: Wait3(7) 等待 Notify3(15)
 *   Event400: Wait4(16) 等待 Notify4(8)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成>=1个scope
 *   - 所有节点 {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20} 被处理
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_ComplexWaitNotifyChain) {
  auto *k1 = CreateKernelNode(1, 0, 5);
  auto *wait1 = CreateWaitNode(5, 0, 6, 9);
  auto *k2 = CreateKernelNode(9, 0, 13);
  auto *wait2 = CreateWaitNode(13, 0, 14, 17);
  auto *k3 = CreateKernelNode(17, 0, INVALID_TASK_ID);

  auto *k4 = CreateKernelNode(2, 1, 6);
  auto *notify1 = CreateNotifyNode(6, 1, 100, 10);
  auto *k5 = CreateKernelNode(10, 1, 14);
  auto *notify2 = CreateNotifyNode(14, 1, 200, 18);
  auto *k7 = CreateKernelNode(18, 1, INVALID_TASK_ID);

  auto *k6 = CreateKernelNode(3, 2, 15);
  auto *notify3 = CreateNotifyNode(15, 2, 300, 7);
  auto *wait3 = CreateWaitNode(7, 2, 15, 11);
  auto *k8 = CreateKernelNode(11, 2, 19);
  auto *k9 = CreateKernelNode(19, 2, INVALID_TASK_ID);

  auto *k10 = CreateKernelNode(4, 3, 8);
  auto *notify4 = CreateNotifyNode(8, 3, 400, 12);
  auto *k11 = CreateKernelNode(12, 3, 16);
  auto *wait4 = CreateWaitNode(16, 3, 8, 20);
  auto *k12 = CreateKernelNode(20, 3, INVALID_TASK_ID);

  SetupStreams({{1, 5, 9, 13, 17}, {2, 6, 10, 14, 18}, {3, 15, 7, 11, 19}, {4, 8, 12, 16, 20}});
  SetupEvent(100, 6, {5});
  SetupEvent(200, 14, {13});
  SetupEvent(300, 15, {7});
  SetupEvent(400, 8, {16});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_GE(scopeInfos.size(), 1);

  std::vector<uint64_t> allNodeIds;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allNodeIds.push_back(node->GetNodeId());
    }
  }
  std::sort(allNodeIds.begin(), allNodeIds.end());
  std::vector<uint64_t> expectedIds = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  std::sort(expectedIds.begin(), expectedIds.end());
  EXPECT_EQ(allNodeIds, expectedIds);
}

/**
 * @brief 单流单节点
 *
 * 图结构:
 *   stream0: [K1(1)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {K1(1)}
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_SingleStreamSingleNode) {
  auto *k1 = CreateKernelNode(1, 0, INVALID_TASK_ID);

  SetupStreams({{1}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1});
}

/**
 * @brief 多流每流单节点
 *
 * 图结构:
 *   stream0: [K1(1)]
 *   stream1: [K2(2)]
 *   stream2: [K3(3)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {K1(1), K2(2), K3(3)}
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_MultiStreamSingleNodeEach) {
  auto *k1 = CreateKernelNode(1, 0, INVALID_TASK_ID);
  auto *k2 = CreateKernelNode(2, 1, INVALID_TASK_ID);
  auto *k3 = CreateKernelNode(3, 2, INVALID_TASK_ID);

  SetupStreams({{1}, {2}, {3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3});
}

/**
 * @brief ResetStreamStates恢复暂停的流
 *
 * 图结构:
 *   stream0: [K1(1, 4 cores) -> Wait1(3) -> K2(5, 4 cores)]
 *   stream1: [K3(2, 2 cores) -> Notify1(4)]
 *   stream2: [K4(6, 2 cores) -> Notify2(8)]
 *   Event100: Wait1(3) 等待 Notify1(4)
 *   Event200: Notify2(8) 无对应Wait(用于测试无依赖Notify)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - Wait1(3)触发stream0暂停
 *   - Notify1(4)处理时恢复stream0
 *   - 所有节点 {1, 2, 3, 4, 5, 6, 8} 被处理
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_ResetStreamStatesResume) {
  auto *k1 = CreateKernelNodeWithCores(1, 0, 3, 4, SkKernelType::AIC_ONLY);
  auto *wait1 = CreateWaitNode(3, 0, 4, 5);
  auto *k2 = CreateKernelNodeWithCores(5, 0, INVALID_TASK_ID, 4, SkKernelType::AIC_ONLY);

  auto *k3 = CreateKernelNodeWithCores(2, 1, 4, 2, SkKernelType::AIC_ONLY);
  auto *notify1 = CreateNotifyNode(4, 1, 100, INVALID_TASK_ID);

  auto *k4 = CreateKernelNodeWithCores(6, 2, 8, 2, SkKernelType::AIC_ONLY);
  auto *notify2 = CreateNotifyNode(8, 2, 200, INVALID_TASK_ID);

  SetupStreams({{1, 3, 5}, {2, 4}, {6, 8}});
  SetupEvent(100, 4, {3});
  SetupEvent(200, 8, {});

  graph->BuildEventNodeAssociations();

  EXPECT_TRUE(notify2->IsFusible());
  EXPECT_TRUE(notify2->GetCorrespondingWaitNodeIds().empty());

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_GE(scopeInfos.size(), 1);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 5, 6, 8};
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief 多次暂停恢复
 *
 * 图结构:
 *   stream0: [Wait1(1) -> K1(3) -> Wait2(5) -> K2(7)]
 *   stream1: [Notify1(2) -> K3(4) -> Notify2(6) -> K4(8)]
 *   stream2: [K5(9)]
 *   Event1: Wait1(1) 等待 Notify1(2)
 *   Event2: Wait2(5) 等待 Notify2(6)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 全部节点被处理: {1, 2, 3, 4, 5, 6, 7, 8, 9}
 */
TEST_F(SuperKernelScopeSplitterTest, Sync_MultipleSuspendResume) {
  auto *wait1 = CreateWaitNode(1, 0, 2, 3);
  auto *k1 = CreateKernelNode(3, 0, 5);
  auto *wait2 = CreateWaitNode(5, 0, 6, 7);
  auto *k2 = CreateKernelNode(7, 0, INVALID_TASK_ID);

  auto *notify1 = CreateNotifyNode(2, 1, 100, 4);
  auto *k3 = CreateKernelNode(4, 1, 6);
  auto *notify2 = CreateNotifyNode(6, 1, 200, 8);
  auto *k4 = CreateKernelNode(8, 1, INVALID_TASK_ID);

  auto *k5 = CreateKernelNode(9, 2, INVALID_TASK_ID);

  SetupStreams({{1, 3, 5, 7}, {2, 4, 6, 8}, {9}});
  SetupEvent(100, 2, {1});
  SetupEvent(200, 6, {5});

  wait1->nodeInfos.syncInfos.eventId = notify1->GetEventId();
  notify1->SetCorrespondingWaitNodeIds({1});
  wait2->nodeInfos.syncInfos.eventId = notify2->GetEventId();
  notify2->SetCorrespondingWaitNodeIds({5});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief 无Scope节点全图融合
 *
 * 图结构:
 *   stream0: [K1(1) -> K2(2) -> K3(3)]
 *   stream1: [K4(4) -> K5(5) -> K6(6)]
 *   无Scope标记节点
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6}
 */
TEST_F(SuperKernelScopeSplitterTest, Basic_NoScopeNodesFullGraphFusion) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateKernelNode(2, 0, 3);
  auto *k3 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  auto *k4 = CreateKernelNode(4, 1, 5);
  auto *k5 = CreateKernelNode(5, 1, 6);
  auto *k6 = CreateKernelNode(6, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}, {4, 5, 6}});

  graph->scopeNameToIdx.clear();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);
  VerifyScope(scopeInfos[0], {1, 2, 3, 4, 5, 6});
}

/**
 * @brief 单个可融合Scope - ScopeBitFlags标记
 *
 * 图结构:
 *   stream0: [K1(1) -> ScopeBegin_A(2) -> K2(3) -> K3(4) -> ScopeEnd_A(5) -> K4(6)]
 *   scope_A为可融合Scope
 *
 * 预期结果:
 *   - UpdateNodeScopeBitFlags标记:
 *     - K1/K4: scopeBitFlags=0 (不属于任何scope)
 *     - ScopeBegin_A/K2/K3/ScopeEnd_A: scopeBitFlags第0位为1
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_SingleFusibleScope) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *scopeBegin = CreateScopeBeginNode(2, 0, "scope_A", 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *k3 = CreateKernelNode(4, 0, 5);
  auto *scopeEnd = CreateScopeEndNode(5, 0, "scope_A", 6);
  auto *k4 = CreateKernelNode(6, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6}});

  graph->scopeNameToIdx["scope_A"] = 0;

  graph->UpdateNodeScopeBitFlags();

  EXPECT_EQ(k1->GetScopeBitFlags().count(), 0);

  EXPECT_TRUE(scopeBegin->GetScopeBitFlags().test(0));
  EXPECT_EQ(scopeBegin->GetScopeBitFlags().count(), 1);

  EXPECT_TRUE(k2->GetScopeBitFlags().test(0));
  EXPECT_EQ(k2->GetScopeBitFlags().count(), 1);
  EXPECT_TRUE(k3->GetScopeBitFlags().test(0));
  EXPECT_EQ(k3->GetScopeBitFlags().count(), 1);

  EXPECT_TRUE(scopeEnd->GetScopeBitFlags().test(0));
  EXPECT_EQ(scopeEnd->GetScopeBitFlags().count(), 1);

  EXPECT_EQ(k4->GetScopeBitFlags().count(), 0);
}

/**
 * @brief 多个可融合Scope - 不同ScopeBitFlags
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> K1(2) -> ScopeEnd_A(3) -> K2(4) -> ScopeBegin_B(5) -> K3(6) -> ScopeEnd_B(7)]
 *
 * 预期结果:
 *   - Scope_A节点: scopeBitFlags第0位为1
 *   - K2(4): scopeBitFlags=0
 *   - Scope_B节点: scopeBitFlags第1位为1
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_MultipleFusibleScopes) {
  auto *scopeBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *scopeEndA = CreateScopeEndNode(3, 0, "scope_A", 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *scopeBeginB = CreateScopeBeginNode(5, 0, "scope_B", 6);
  auto *k3 = CreateKernelNode(6, 0, 7);
  auto *scopeEndB = CreateScopeEndNode(7, 0, "scope_B", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7}});

  graph->scopeNameToIdx["scope_A"] = 0;
  graph->scopeNameToIdx["scope_B"] = 1;

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(scopeBeginA->GetScopeBitFlags().test(0));
  EXPECT_TRUE(k1->GetScopeBitFlags().test(0));
  EXPECT_TRUE(scopeEndA->GetScopeBitFlags().test(0));

  EXPECT_EQ(k2->GetScopeBitFlags().count(), 0);

  EXPECT_TRUE(scopeBeginB->GetScopeBitFlags().test(1));
  EXPECT_TRUE(k3->GetScopeBitFlags().test(1));
  EXPECT_TRUE(scopeEndB->GetScopeBitFlags().test(1));

  EXPECT_FALSE(scopeBeginA->GetScopeBitFlags().test(1));
  EXPECT_FALSE(k1->GetScopeBitFlags().test(1));
  EXPECT_FALSE(scopeEndA->GetScopeBitFlags().test(1));

  EXPECT_FALSE(scopeBeginB->GetScopeBitFlags().test(0));
  EXPECT_FALSE(k3->GetScopeBitFlags().test(0));
  EXPECT_FALSE(scopeEndB->GetScopeBitFlags().test(0));
}

/**
 * @brief 不可融合Scope - 中间节点标记为不可融合
 *
 * 图结构:
 *   stream0: [K1(1) -> UnfusibleBegin(2) -> K2(3) -> K3(4) -> UnfusibleEnd(5) -> K4(6)]
 *   UnfusibleBegin/End为不可融合Scope节点
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 生成2个scope: {K1(1), UnfusibleBegin(2)}, {UnfusibleEnd(5), K4(6)}
 *   - K2(3)和K3(4)被标记为不可融合
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnfusibleScope) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *k3 = CreateKernelNode(4, 0, 5);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(5, 0, 6);
  auto *k4 = CreateKernelNode(6, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6}});

  graph->UpdateNodeScopeBitFlags();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);

  EXPECT_EQ(scopeInfos[0].nodes_.size(), 2);
  EXPECT_EQ(scopeInfos[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(scopeInfos[0].nodes_[1]->GetNodeId(), 2);

  EXPECT_EQ(scopeInfos[1].nodes_.size(), 2);
  EXPECT_EQ(scopeInfos[1].nodes_[0]->GetNodeId(), 5);
  EXPECT_EQ(scopeInfos[1].nodes_[1]->GetNodeId(), 6);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 5, 6};  // K1, UnfusibleBegin, UnfusibleEnd, K4
  EXPECT_EQ(allProcessedNodes, expectedNodes);

  EXPECT_FALSE(k2->IsFusible());
  EXPECT_FALSE(k3->IsFusible());
  EXPECT_TRUE(k1->IsFusible());
  EXPECT_TRUE(k4->IsFusible());
}

/**
 * @brief 可融合+不可融合Scope混合
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> K1(2) -> ScopeEnd_A(3) -> UnfusibleBegin(4) -> K2(5) -> UnfusibleEnd(6) -> K3(7)]
 *
 * 预期结果:
 *   - 生成3个scope
 *   - K2(5)在unfusible scope内不可融合
 *   - K3(7)在命名scope外不可融合
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_MixedFusibleAndUnfusible) {
  auto *scopeBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *scopeEndA = CreateScopeEndNode(3, 0, "scope_A", 4);
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(4, 0, 5);
  auto *k2 = CreateKernelNode(5, 0, 6);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(6, 0, 7);
  auto *k3 = CreateKernelNode(7, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7}});

  graph->scopeNameToIdx["scope_A"] = 0;

  graph->UpdateNodeScopeBitFlags();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 3);

  EXPECT_EQ(scopeInfos[0].nodes_.size(), 3);
  EXPECT_EQ(scopeInfos[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(scopeInfos[0].nodes_[1]->GetNodeId(), 2);
  EXPECT_EQ(scopeInfos[0].nodes_[2]->GetNodeId(), 3);

  EXPECT_EQ(scopeInfos[1].nodes_.size(), 1);
  EXPECT_EQ(scopeInfos[1].nodes_[0]->GetNodeId(), 4);

  EXPECT_EQ(scopeInfos[2].nodes_.size(), 1);
  EXPECT_EQ(scopeInfos[2].nodes_[0]->GetNodeId(), 6);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 6};  // ScopeBegin_A, K1, ScopeEnd_A, UnfusibleBegin, UnfusibleEnd
  EXPECT_EQ(allProcessedNodes, expectedNodes);

  EXPECT_TRUE(k1->IsFusible());
  EXPECT_FALSE(k2->IsFusible());
  EXPECT_FALSE(k3->IsFusible());  // K3在scope外，被标记为不可融合
}

/**
 * @brief 相同Scope名称跨流
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> K1(2) -> ScopeEnd_A(3)]
 *   stream1: [K2(4) -> ScopeBegin_A(5) -> K3(6) -> ScopeEnd_A(7)]
 *   两流使用相同scope名称"scope_A"
 *
 * 预期结果:
 *   - 相同scope名称节点使用相同ScopeBitFlags
 *   - 生成1个scope: {1, 2, 3, 4, 5, 6, 7}
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_SameNameAcrossStreams) {
  auto *scopeBeginA0 = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *scopeEndA0 = CreateScopeEndNode(3, 0, "scope_A", INVALID_TASK_ID);

  auto *k2 = CreateKernelNode(4, 1, 5);
  auto *scopeBeginA1 = CreateScopeBeginNode(5, 1, "scope_A", 6);
  auto *k3 = CreateKernelNode(6, 1, 7);
  auto *scopeEndA1 = CreateScopeEndNode(7, 1, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}, {4, 5, 6, 7}});

  graph->scopeNameToIdx["scope_A"] = 0;

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 5, 6, 7};  // 所有节点
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief 嵌套Scope - ScopeBitFlags多位设置
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> ScopeBegin_B(2) -> K1(3) -> ScopeEnd_B(4) -> K2(5) -> ScopeEnd_A(6)]
 *   scope_B嵌套在scope_A内部
 *
 * 预期结果:
 *   - K1: scopeBitFlags同时包含scope_A和scope_B
 *   - K2: scopeBitFlags只包含scope_A
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_NestedScopes) {
  auto *scopeBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *scopeBeginB = CreateScopeBeginNode(2, 0, "scope_B", 3);
  auto *k1 = CreateKernelNode(3, 0, 4);
  auto *scopeEndB = CreateScopeEndNode(4, 0, "scope_B", 5);
  auto *k2 = CreateKernelNode(5, 0, 6);
  auto *scopeEndA = CreateScopeEndNode(6, 0, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6}});

  graph->scopeNameToIdx["scope_A"] = 0;
  graph->scopeNameToIdx["scope_B"] = 1;

  graph->UpdateNodeScopeBitFlags();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 3);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 5, 6};  // 所有节点
  EXPECT_EQ(allProcessedNodes, expectedNodes);

  auto k1BitFlags = k1->GetScopeBitFlags();
  EXPECT_TRUE(k1BitFlags.test(0));  // scope_A
  EXPECT_TRUE(k1BitFlags.test(1));  // scope_B

  auto k2BitFlags = k2->GetScopeBitFlags();
  EXPECT_TRUE(k2BitFlags.test(0));   // scope_A
  EXPECT_FALSE(k2BitFlags.test(1));  // scope_B
}

/**
 * @brief Scope与跨流依赖
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> K1(2) -> Wait1(3) -> K2(4) -> ScopeEnd_A(5)]
 *   stream1: [K3(6) -> Notify1(7) -> K4(8)]
 *   Event1: Wait1(3) 等待 Notify1(7)
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 所有节点 {1, 2, 3, 4, 5, 6, 7, 8} 融合到同一个scope
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_WithCrossStreamDependency) {
  auto *scopeBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *wait1 = CreateWaitNode(3, 0, 7, 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *scopeEndA = CreateScopeEndNode(5, 0, "scope_A", INVALID_TASK_ID);

  auto *k3 = CreateKernelNode(6, 1, 7);
  auto *notify1 = CreateNotifyNode(7, 1, 100, 8);
  auto *k4 = CreateKernelNode(8, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5}, {6, 7, 8}});
  SetupEvent(100, 7, {3});

  graph->scopeNameToIdx["scope_A"] = 0;

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3, 4, 5, 6, 7, 8};  // 所有节点
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief 超过最大Scope数量限制
 *
 * 图结构:
 *   创建超过MAX_SCOPE_NUM(64)个scope定义
 *   stream0: [K1(1) -> ScopeBegin_64(2) -> K2(3)]
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 超过限制的scope不生效
 *   - 所有节点 {1, 2, 3} 被处理
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_ExceedMaxScopeNumLimit) {
  for (uint32_t i = 0; i < MAX_SCOPE_NUM + 1; ++i) {
    graph->scopeNameToIdx["scope_" + std::to_string(i)] = i;
  }

  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *scopeBegin = CreateScopeBeginNode(2, 0, "scope_64", 3);
  auto *k2 = CreateKernelNode(3, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 1);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 3};  // 所有节点（包括scopeBegin）
  EXPECT_EQ(allProcessedNodes, expectedNodes);
}

/**
 * @brief Scope内包含不可融合节点
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> K1(2) -> UF1(3, unfusible) -> K2(4) -> ScopeEnd_A(5)]
 *
 * 预期结果:
 *   - 生成2个scope: {ScopeBegin_A(1), K1(2)}, {K2(4), ScopeEnd_A(5)}
 *   - UF1作为切分边界
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_WithUnfusibleNodes) {
  auto *scopeBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *unfusibleK = CreateUnfusibleKernelNode(3, 0, 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *scopeEndA = CreateScopeEndNode(5, 0, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5}});

  graph->scopeNameToIdx["scope_A"] = 0;

  graph->UpdateNodeScopeBitFlags();

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  ASSERT_TRUE(result);
  const auto &scopeInfos = splitter.GetScopeInfos();

  EXPECT_EQ(scopeInfos.size(), 2);

  EXPECT_EQ(scopeInfos[0].nodes_.size(), 2);
  EXPECT_EQ(scopeInfos[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(scopeInfos[0].nodes_[1]->GetNodeId(), 2);

  EXPECT_EQ(scopeInfos[1].nodes_.size(), 2);
  EXPECT_EQ(scopeInfos[1].nodes_[0]->GetNodeId(), 4);
  EXPECT_EQ(scopeInfos[1].nodes_[1]->GetNodeId(), 5);

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }
  std::set<uint64_t> expectedNodes = {1, 2, 4, 5};  // ScopeBegin_A, K1, K2, ScopeEnd_A
  EXPECT_EQ(allProcessedNodes, expectedNodes);

  EXPECT_TRUE(k1->IsFusible());
  EXPECT_FALSE(unfusibleK->IsFusible());
  EXPECT_TRUE(k2->IsFusible());
}

/**
 * @brief Scope begin/end不成对 - 只有begin
 *
 * 图结构:
 *   stream0: [K1(1) -> ScopeBegin_A(2) -> K2(3) -> K3(4)]
 *   scope_A缺少ScopeEnd节点
 *
 * 预期结果:
 *   - UpdateNodeScopeBitFlags检测到未关闭scope
 *   - Scope bit flag更新失败
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnpairedScopeBegin) {
  CreateKernelNode(1, 0, 2);
  CreateScopeBeginNode(2, 0, "scope_A", 3);
  CreateKernelNode(3, 0, 4);
  CreateKernelNode(4, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4}});

  graph->scopeNameToIdx["scope_A"] = 0;

  EXPECT_FALSE(graph->UpdateNodeScopeBitFlags());
}

/**
 * @brief Scope begin/end不成对 - 只有end
 *
 * 图结构:
 *   stream0: [K1(1) -> ScopeEnd_A(2) -> K2(3) -> K3(4)]
 *   scope_A缺少ScopeBegin节点
 *
 * 预期结果:
 *   - UpdateNodeScopeBitFlags检测到没有匹配begin的scope end
 *   - Scope bit flag更新失败
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnpairedScopeEnd) {
  CreateKernelNode(1, 0, 2);
  CreateScopeEndNode(2, 0, "scope_A", 3);
  CreateKernelNode(3, 0, 4);
  CreateKernelNode(4, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4}});

  graph->scopeNameToIdx["scope_A"] = 0;

  EXPECT_FALSE(graph->UpdateNodeScopeBitFlags());
}

/**
 * @brief 重复的Scope begin
 *
 * 图结构:
 *   stream0: [ScopeBegin_A(1) -> K1(2) -> ScopeBegin_A(3) -> K2(4) -> ScopeEnd_A(5)]
 *   scope_A有两个ScopeBegin节点
 *
 * 预期结果:
 *   - UpdateNodeScopeBitFlags检测到未关闭的scope begin
 *   - Scope bit flag更新失败
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_DuplicateScopeBegin) {
  CreateScopeBeginNode(1, 0, "scope_A", 2);
  CreateKernelNode(2, 0, 3);
  CreateScopeBeginNode(3, 0, "scope_A", 4);
  CreateKernelNode(4, 0, 5);
  CreateScopeEndNode(5, 0, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5}});

  graph->scopeNameToIdx["scope_A"] = 0;

  EXPECT_FALSE(graph->UpdateNodeScopeBitFlags());
}

/**
 * @brief 多个Scope的ScopeBitFlags验证
 *
 * 图结构:
 *   stream0: [K1(1) -> ScopeBegin_A(2) -> K2(3) -> ScopeEnd_A(4) -> K3(5) -> ScopeBegin_B(6) -> K4(7) -> ScopeEnd_B(8)
 * -> K5(9)]
 *
 * 预期结果:
 *   - K1(1): scopeBitFlags=0 (不在任何scope内)
 *   - Scope_A节点: {ScopeBegin_A(2), K2(3), ScopeEnd_A(4)} scopeBitFlags第0位为1
 *   - K3(5): scopeBitFlags=0 (不在任何scope内)
 *   - Scope_B节点: {ScopeBegin_B(6), K4(7), ScopeEnd_B(8)} scopeBitFlags第1位为1
 *   - K5(9): scopeBitFlags=0 (不在任何scope内)
 */
TEST_F(SuperKernelScopeSplitterTest, ScopeBitFlags_MultipleScopeBitFlags) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *scopeBeginA = CreateScopeBeginNode(2, 0, "scope_A", 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *scopeEndA = CreateScopeEndNode(4, 0, "scope_A", 5);
  auto *k3 = CreateKernelNode(5, 0, 6);
  auto *scopeBeginB = CreateScopeBeginNode(6, 0, "scope_B", 7);
  auto *k4 = CreateKernelNode(7, 0, 8);
  auto *scopeEndB = CreateScopeEndNode(8, 0, "scope_B", 9);
  auto *k5 = CreateKernelNode(9, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7, 8, 9}});

  graph->scopeNameToIdx["scope_A"] = 0;
  graph->scopeNameToIdx["scope_B"] = 1;

  EXPECT_TRUE(graph->UpdateNodeScopeBitFlags());

  EXPECT_EQ(k1->GetScopeBitFlags().count(), 0);

  EXPECT_TRUE(scopeBeginA->GetScopeBitFlags().test(0));
  EXPECT_TRUE(k2->GetScopeBitFlags().test(0));
  EXPECT_TRUE(scopeEndA->GetScopeBitFlags().test(0));

  EXPECT_EQ(k3->GetScopeBitFlags().count(), 0);

  EXPECT_TRUE(scopeBeginB->GetScopeBitFlags().test(1));
  EXPECT_TRUE(k4->GetScopeBitFlags().test(1));
  EXPECT_TRUE(scopeEndB->GetScopeBitFlags().test(1));

  EXPECT_EQ(k5->GetScopeBitFlags().count(), 0);

  EXPECT_FALSE(scopeBeginA->GetScopeBitFlags().test(1));
  EXPECT_FALSE(k2->GetScopeBitFlags().test(1));
  EXPECT_FALSE(scopeEndA->GetScopeBitFlags().test(1));

  EXPECT_FALSE(scopeBeginB->GetScopeBitFlags().test(0));
  EXPECT_FALSE(k4->GetScopeBitFlags().test(0));
  EXPECT_FALSE(scopeEndB->GetScopeBitFlags().test(0));
}

/**
 * @brief Unfusible Scope内部节点标记为不可融合，外部节点可融合
 *
 * 图结构:
 *   stream0: [K1(1) -> UnfusibleBegin(2) -> K2(3) -> K3(4) -> UnfusibleEnd(5) -> K4(6)]
 *   UnfusibleBegin/End为不可融合Scope节点
 *
 * 预期结果:
 *   - K1/K4可融合（在scope外）
 *   - UnfusibleBegin/End可融合（Scope节点始终可融合）
 *   - K2/K3不可融合（在unfusible scope内）
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_PureUnfusibleScope) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *scopeBegin = CreateUnfusibleScopeBeginNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *k3 = CreateKernelNode(4, 0, 5);
  auto *scopeEnd = CreateUnfusibleScopeEndNode(5, 0, 6);
  auto *k4 = CreateKernelNode(6, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6}});

  EXPECT_TRUE(graph->scopeNameToIdx.empty());

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(k1->IsFusible()) << "K1 should be fusible (outside scope)";
  EXPECT_EQ(k1->GetScopeBitFlags().count(), 0) << "K1 should have no scope flags";

  EXPECT_TRUE(scopeBegin->IsFusible()) << "ScopeBegin should be fusible (scope nodes are always fusible)";

  EXPECT_FALSE(k2->IsFusible()) << "K2 should be unfusible (inside unfusible scope)";
  EXPECT_EQ(k2->GetScopeBitFlags().count(), 0) << "K2 should have no scope flags (unfusible scope)";

  EXPECT_FALSE(k3->IsFusible()) << "K3 should be unfusible (inside unfusible scope)";
  EXPECT_EQ(k3->GetScopeBitFlags().count(), 0) << "K3 should have no scope flags (unfusible scope)";

  EXPECT_TRUE(scopeEnd->IsFusible()) << "ScopeEnd should be fusible (scope nodes are always fusible)";

  EXPECT_TRUE(k4->IsFusible()) << "K4 should be fusible (outside scope)";
  EXPECT_EQ(k4->GetScopeBitFlags().count(), 0) << "K4 should have no scope flags";
}

/**
 * @brief 多个不可融合Scope
 *
 * 图结构:
 *   stream0: [K1(1) -> UnfusibleBegin1(2) -> K2(3) -> UnfusibleEnd1(4) -> K3(5) -> UnfusibleBegin2(6) -> K4(7) ->
 * UnfusibleEnd2(8) -> K5(9)]
 *
 * 预期结果:
 *   - K1/K3/K5可融合（在scope外）
 *   - K2/K4不可融合（在unfusible scope内）
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_MultipleUnfusibleScopes) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *scopeBegin1 = CreateUnfusibleScopeBeginNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *scopeEnd1 = CreateUnfusibleScopeEndNode(4, 0, 5);
  auto *k3 = CreateKernelNode(5, 0, 6);
  auto *scopeBegin2 = CreateUnfusibleScopeBeginNode(6, 0, 7);
  auto *k4 = CreateKernelNode(7, 0, 8);
  auto *scopeEnd2 = CreateUnfusibleScopeEndNode(8, 0, 9);
  auto *k5 = CreateKernelNode(9, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7, 8, 9}});

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(k1->IsFusible());
  EXPECT_TRUE(k3->IsFusible());
  EXPECT_TRUE(k5->IsFusible());

  EXPECT_FALSE(k2->IsFusible());
  EXPECT_FALSE(k4->IsFusible());
}

/**
 * @brief Fusible和Unfusible Scope混合
 *
 * 图结构:
 *   stream0: [FusibleBegin_A(1) -> K1(2) -> UnfusibleBegin(3) -> K2(4) -> UnfusibleEnd(5) -> K3(6) -> FusibleEnd_A(7)]
 *
 * 预期结果:
 *   - K1/K3可融合（在fusible scope_A中）
 *   - K2不可融合（unfusible覆盖fusible）
 *   - ScopeBitFlags包含scope_A标记
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_MixedFusibleUnfusible) {
  auto *fusibleBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(3, 0, 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(5, 0, 6);
  auto *k3 = CreateKernelNode(6, 0, 7);
  auto *fusibleEndA = CreateScopeEndNode(7, 0, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7}});

  graph->scopeNameToIdx["scope_A"] = 0;

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(k1->IsFusible()) << "K1 should be fusible";
  EXPECT_TRUE(k1->GetScopeBitFlags().test(0)) << "K1 should have scope_A flag";
  EXPECT_EQ(k1->GetScopeBitFlags().count(), 1) << "K1 should have exactly 1 scope flag";

  EXPECT_FALSE(k2->IsFusible()) << "K2 should be unfusible (unfusible scope overrides fusible)";
  EXPECT_TRUE(k2->GetScopeBitFlags().test(0)) << "K2 should have scope_A flag";
  EXPECT_EQ(k2->GetScopeBitFlags().count(), 1) << "K2 should have exactly 1 scope flag";

  EXPECT_TRUE(k3->IsFusible()) << "K3 should be fusible";
  EXPECT_TRUE(k3->GetScopeBitFlags().test(0)) << "K3 should have scope_A flag";
  EXPECT_EQ(k3->GetScopeBitFlags().count(), 1) << "K3 should have exactly 1 scope flag";
}

/**
 * @brief 嵌套Fusible和Unfusible Scope
 *
 * 图结构:
 *   stream0: [FusibleBegin_A(1) -> UnfusibleBegin(2) -> FusibleBegin_B(3) -> K1(4) -> FusibleEnd_B(5) -> K2(6) ->
 * UnfusibleEnd(7) -> K3(8) -> FusibleEnd_A(9)]
 *
 * 预期结果:
 *   - K1/K2不可融合（外层unfusible覆盖内层fusible）
 *   - K3可融合（回到fusible scope_A）
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_NestedFusibleUnfusible) {
  auto *fusibleBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(2, 0, 3);
  auto *fusibleBeginB = CreateScopeBeginNode(3, 0, "scope_B", 4);
  auto *k1 = CreateKernelNode(4, 0, 5);
  auto *fusibleEndB = CreateScopeEndNode(5, 0, "scope_B", 6);
  auto *k2 = CreateKernelNode(6, 0, 7);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(7, 0, 8);
  auto *k3 = CreateKernelNode(8, 0, 9);
  auto *fusibleEndA = CreateScopeEndNode(9, 0, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7, 8, 9}});

  graph->scopeNameToIdx["scope_A"] = 0;
  graph->scopeNameToIdx["scope_B"] = 1;

  graph->UpdateNodeScopeBitFlags();

  EXPECT_FALSE(k1->IsFusible()) << "K1 should be unfusible (unfusible outer scope overrides)";
  EXPECT_TRUE(k1->GetScopeBitFlags().test(0)) << "K1 should have scope_A flag";
  EXPECT_TRUE(k1->GetScopeBitFlags().test(1)) << "K1 should have scope_B flag";
  EXPECT_EQ(k1->GetScopeBitFlags().count(), 2) << "K1 should have 2 scope flags";

  EXPECT_FALSE(k2->IsFusible()) << "K2 should be unfusible";
  EXPECT_TRUE(k2->GetScopeBitFlags().test(0)) << "K2 should have scope_A flag";
  EXPECT_EQ(k2->GetScopeBitFlags().count(), 1) << "K2 should have 1 scope flag";

  EXPECT_TRUE(k3->IsFusible()) << "K3 should be fusible";
  EXPECT_TRUE(k3->GetScopeBitFlags().test(0)) << "K3 should have scope_A flag";
  EXPECT_EQ(k3->GetScopeBitFlags().count(), 1) << "K3 should have 1 scope flag";
}

/**
 * @brief Unfusible Scope跨越整个图 - Scope节点可融合，内部节点不可融合
 *
 * 图结构:
 *   stream0: [UnfusibleBegin(1) -> K1(2) -> K2(3) -> K3(4) -> UnfusibleEnd(5)]
 *
 * 预期结果:
 *   - Scope节点(UnfusibleBegin/End)可融合
 *   - 所有普通节点(K1/K2/K3)不可融合
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnfusibleSpanningWholeGraph) {
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(1, 0, 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *k3 = CreateKernelNode(4, 0, 5);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(5, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5}});

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(unfusibleBegin->IsFusible());
  EXPECT_TRUE(unfusibleEnd->IsFusible());
  EXPECT_FALSE(k1->IsFusible());
  EXPECT_FALSE(k2->IsFusible());
  EXPECT_FALSE(k3->IsFusible());
}

/**
 * @brief 重复的Unfusible Scope begin/end
 *
 * 图结构:
 *   stream0: [UnfusibleBegin1(1) -> K1(2) -> UnfusibleBegin2(3) -> K2(4) -> UnfusibleEnd1(5) -> K3(6) ->
 * UnfusibleEnd2(7)]
 *
 * 预期结果:
 *   - 所有 kernel 节点 {K1(2), K2(4), K3(6)} 不可融合
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_DuplicateUnfusibleScopeBeginEnd) {
  auto *unfusibleBegin1 = CreateUnfusibleScopeBeginNode(1, 0, 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *unfusibleBegin2 = CreateUnfusibleScopeBeginNode(3, 0, 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *unfusibleEnd1 = CreateUnfusibleScopeEndNode(5, 0, 6);
  auto *k3 = CreateKernelNode(6, 0, 7);
  auto *unfusibleEnd2 = CreateUnfusibleScopeEndNode(7, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7}});

  graph->UpdateNodeScopeBitFlags();

  EXPECT_FALSE(k1->IsFusible());
  EXPECT_FALSE(k2->IsFusible());
  EXPECT_FALSE(k3->IsFusible());
}

/**
 * @brief Unfusible Scope在Fusible Scope内部
 *
 * 图结构:
 *   stream0: [FusibleBegin_A(1) -> K1(2) -> UnfusibleBegin(3) -> K2(4) -> UnfusibleEnd(5) -> K3(6) -> FusibleEnd_A(7)]
 *
 * 预期结果:
 *   - K1/K3可融合（只在fusible scope中）
 *   - K2不可融合（在unfusible scope中）
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnfusibleInsideFusible) {
  auto *fusibleBeginA = CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(3, 0, 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(5, 0, 6);
  auto *k3 = CreateKernelNode(6, 0, 7);
  auto *fusibleEndA = CreateScopeEndNode(7, 0, "scope_A", INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7}});

  graph->scopeNameToIdx["scope_A"] = 0;

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(k1->IsFusible());
  EXPECT_TRUE(k1->GetScopeBitFlags().test(0));

  EXPECT_FALSE(k2->IsFusible());
  EXPECT_TRUE(k2->GetScopeBitFlags().test(0));  // 仍在fusible scope_A中

  EXPECT_TRUE(k3->IsFusible());
  EXPECT_TRUE(k3->GetScopeBitFlags().test(0));
}

/**
 * @brief Unfusible和Fusible Scope并列
 *
 * 图结构:
 *   stream0: [K1(1) -> UnfusibleBegin(2) -> K2(3) -> UnfusibleEnd(4) -> K3(5) -> FusibleBegin_A(6) -> K4(7) ->
 * FusibleEnd_A(8) -> K5(9)]
 *
 * 预期结果:
 *   - K1/K3/K5不可融合（在命名scope外或unfusible scope内）
 *   - K4可融合（在fusible scope中）
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnfusibleFusibleSideBySide) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(4, 0, 5);
  auto *k3 = CreateKernelNode(5, 0, 6);
  auto *fusibleBeginA = CreateScopeBeginNode(6, 0, "scope_A", 7);
  auto *k4 = CreateKernelNode(7, 0, 8);
  auto *fusibleEndA = CreateScopeEndNode(8, 0, "scope_A", 9);
  auto *k5 = CreateKernelNode(9, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7, 8, 9}});

  graph->scopeNameToIdx["scope_A"] = 0;

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(k4->IsFusible());  // 在fusible scope中

  EXPECT_FALSE(k1->IsFusible());  // 在命名scope外
  EXPECT_FALSE(k2->IsFusible());  // 在unfusible scope中
  EXPECT_FALSE(k3->IsFusible());  // 在命名scope外
  EXPECT_FALSE(k5->IsFusible());  // 在命名scope外

  EXPECT_EQ(k1->GetScopeBitFlags().count(), 0);
  EXPECT_TRUE(k4->GetScopeBitFlags().test(0));
  EXPECT_EQ(k3->GetScopeBitFlags().count(), 0);
  EXPECT_EQ(k5->GetScopeBitFlags().count(), 0);
}

/**
 * @brief 未关闭的Unfusible Scope
 *
 * 图结构:
 *   stream0: [K1(1) -> UnfusibleBegin(2) -> K2(3) -> K3(4)]
 *   Unfusible Scope缺少End节点
 *
 * 预期结果:
 *   - UpdateNodeScopeBitFlags检测到未关闭scope
 *   - Scope bit flag更新失败
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_UnclosedUnfusibleScope) {
  CreateKernelNode(1, 0, 2);
  CreateUnfusibleScopeBeginNode(2, 0, 3);
  CreateKernelNode(3, 0, 4);
  CreateKernelNode(4, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3, 4}});

  EXPECT_FALSE(graph->UpdateNodeScopeBitFlags());
}

/**
 * @brief 只有Unfusible Scope节点 - 无普通节点
 *
 * 图结构:
 *   stream0: [UnfusibleBegin(1) -> UnfusibleEnd(2)]
 *
 * 预期结果:
 *   - Scope节点总是可融合
 */
TEST_F(SuperKernelScopeSplitterTest, Scope_OnlyUnfusibleScopeNodes) {
  auto *unfusibleBegin = CreateUnfusibleScopeBeginNode(1, 0, 2);
  auto *unfusibleEnd = CreateUnfusibleScopeEndNode(2, 0, INVALID_TASK_ID);

  SetupStreams({{1, 2}});

  graph->UpdateNodeScopeBitFlags();

  EXPECT_TRUE(unfusibleBegin->IsFusible());
  EXPECT_TRUE(unfusibleEnd->IsFusible());
}
