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

// ==================== ScheMode 测试 1: 空Scope被丢弃 ====================
/**
 * @brief ScheMode空Scope丢弃测试
 *
 * 输入scope: 空
 *
 * 预期结果:
 *   - Run返回true
 *   - 空scope被丢弃，输出0个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_EmptyScope_Dropped) {
  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 0);
}

// ==================== ScheMode: 单节点不分割 ====================
/**
 * @brief ScheMode单节点不分割测试
 *
 * 输入scope: [K1(cube=4, vec=2, ScheMode=true)]
 *
 * 预期结果:
 *   - Run返回true
 *   - 单节点不分割，输出1个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_SingleNode_NoSplit) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 1);            // 只有一个scope
  EXPECT_EQ(inputScopes[0].nodes_.size(), 1);  // 包含该节点
  EXPECT_TRUE(inputScopes[0].GetScopeCoreInfo().IsValid());
}

// ==================== ScheMode: 非ScheMode不分割 ====================
/**
 * @brief ScheMode非ScheMode节点不分割
 *
 * 输入scope: [K1(cube=2,vec=1,ScheMode=false) -> K2(cube=4,vec=2,ScheMode=false) -> K3(cube=8,vec=4,ScheMode=false)]
 *
 * 预期结果:
 *   - Run返回true
 *   - 非ScheMode节点不分割
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_AllNonScheModeNodes_NoSplit) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 2, 1, false, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, false, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 8, 4, false);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 1);            // 不分割，保持1个scope
  EXPECT_EQ(inputScopes[0].nodes_.size(), 3);  // 3个节点全部保留
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_NoReporterSkipsBreakInfoReporting) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 2, 1, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true);
  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  ASSERT_TRUE(pass.Run(inputScopes));

  ASSERT_EQ(inputScopes.size(), 2U);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetReason(), ScopeBreakReason::NONE);
}

// ==================== ScheMode: Core递增分割(CORE_RISE) ====================
/**
 * @brief ScheMode Core递增触发分割(CORE_RISE)
 *
 * 输入scope: [K1(cube=2,vec=1) -> K2(cube=4,vec=2) -> K3(cube=8,vec=4)] (ScheMode=true)
 *
 * 预期结果:
 *   - Run返回true
 *   - 前面融合了ScheMode算子后，核数递增也需要断开
 *   - K2比K1核数大(CORE_RISE)，K3比K2核数大(CORE_RISE)，分割为3个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_IncreasingCores_SplitAtRisePoint) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 2, 1, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 8, 4, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 3);  // core递增，每个上升点都分割
  EXPECT_TRUE(inputScopes[0].GetScopeCoreInfo().IsValid());
  EXPECT_TRUE(inputScopes[1].GetScopeCoreInfo().IsValid());
  EXPECT_TRUE(inputScopes[2].GetScopeCoreInfo().IsValid());
  ASSERT_GE(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetSyncAllNodeIds(), std::vector<uint64_t>({1}));
  ASSERT_GE(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 2);
  EXPECT_EQ(inputScopes[1].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(inputScopes[1].GetBreakInfo().GetSyncAllNodeIds(), std::vector<uint64_t>({2}));
  ASSERT_GE(inputScopes[2].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[2].nodes_[0]->GetNodeId(), 3);
}

// ==================== ScheMode: Core相等不分割 ====================
/**
 * @brief ScheMode Core相等不分割
 *
 * 输入scope: [K1(cube=4,vec=2) -> K2(cube=4,vec=2) -> K3(cube=4,vec=2)] (ScheMode=true)
 *
 * 预期结果:
 *   - Run返回true
 *   - Core相等，不分割
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_EqualCores_NoSplit) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 2, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 1);            // core相等，不分割
  EXPECT_EQ(inputScopes[0].nodes_.size(), 3);  // 全部在一个scope中
}

// ==================== ScheMode: Cube下降分割 ====================
/**
 * @brief ScheMode Cube下降分割
 *
 * 输入scope: [K1(cube=8,vec=4) -> K2(cube=4,vec=2) -> K3(cube=2,vec=1)] (ScheMode=true)
 *
 * 预期结果:
 *   - Run返回true
 *   - Cube连续下降，分割为3个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_DecreasingCube_SplitAtDropPoint) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 8, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true, 3);  // 第一次分割点
  auto *k3 = CreateScheModeKernelNode(3, 0, 2, 1, true);     // 第二次分割点

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 3);  // 连续下降，分成3个scope
  ASSERT_GE(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetSyncAllNodeIds(), std::vector<uint64_t>({1}));
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetDetail(),
            "beforeSk=MIX_1_1(blocks=8,C=8,V=8), candidateSk=MIX_1_1(blocks=8,C=8,V=8), "
            "mismatch=ScheMode C(expected=4,actual=8)");
  ASSERT_GE(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 2);
  EXPECT_EQ(inputScopes[1].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(inputScopes[1].GetBreakInfo().GetSyncAllNodeIds(), std::vector<uint64_t>({2}));
  ASSERT_GE(inputScopes[2].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[2].nodes_[0]->GetNodeId(), 3);
}

// ==================== ScheMode: C核相同且Vec下降 ====================
/**
 * @brief 非pure-V ScheMode算子按C核精确匹配
 *
 * 输入scope: [K1(cube=4,vec=8) -> K2(cube=4,vec=4) -> K3(cube=4,vec=2)] (ScheMode=true)
 *
 * 预期结果:
 *   - Run返回true
 *   - 三个算子的C核数相同，不因Vec下降切分
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_SameCubeDecreasingVec_DoesNotSplit) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 8, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 4, true, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  ASSERT_EQ(inputScopes.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_.size(), 3);
  ASSERT_TRUE(FinalizeScopeCoreInfo(inputScopes));
  EXPECT_EQ(inputScopes[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_2);
  EXPECT_EQ(inputScopes[0].GetScopeCoreInfo().numBlocks, 4U);
}

// ==================== ScheMode: 混合非ScheMode ====================
/**
 * @brief ScheMode混合非ScheMode节点
 *
 * 输入scope: [K1(cube=8,vec=4,ScheMode=true) -> K2(cube=2,vec=1,ScheMode=false) -> K3(cube=4,vec=2,ScheMode=true)]
 *
 * 预期结果:
 *   - K2按非ScheMode上限规则参与合并，但不改变当前最大核数
 *   - K3要求C精确为4，与K1要求C精确为8冲突
 *   - 输出2个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_MixedWithNonScheMode_UsesUpperBound) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 8, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 2, 1, false, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 2);                     // 在k3处分割
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);  // scopeBefore含k1,k2
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 3);  // scopeAfter从k3开始
}

// ==================== ScheMode: 多次分割 ====================
/**
 * @brief ScheMode多次分割
 *
 * 输入scope: [K1(cube=8,vec=4) -> K2(cube=4,vec=2)[分割点] -> K3(cube=2,vec=1)[分割点]]
 *
 * 预期结果:
 *   - 输出3个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_MultipleSplits_ConsecutiveDrops) {
  // k1(8,4) -> k2(4,2)[降,分割] -> k3(2,1)[再降,再分割]
  auto *k1 = CreateScheModeKernelNode(1, 0, 8, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true, 3);  // 第一次分割点
  auto *k3 = CreateScheModeKernelNode(3, 0, 2, 1, true);     // 第二次分割点

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 3);  // 连续下降，分成3个scope
  EXPECT_EQ(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 2);
  EXPECT_EQ(inputScopes[2].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[2].nodes_[0]->GetNodeId(), 3);
}

// ==================== ScheMode: 先增后降 ====================
/**
 * @brief ScheMode先增后降
 *
 * 输入scope: [K1(cube=2,vec=1)[增] -> K2(cube=4,vec=2)[增] ->
 *             K3(cube=8,vec=4)[增] -> K4(cube=4,vec=2)[降,分割]]
 *
 * 预期结果:
 *   - 相邻ScheMode算子的精确C核数均不相同
 *   - 输出4个单算子scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_IncreaseThenDecrease_SplitAtRiseAndDrop) {
  // k1(2,1) -> k2(4,2)[增,CORE_RISE] -> k3(8,4)[增,CORE_RISE] -> k4(4,2)[降,CORE_DROP]
  auto *k1 = CreateScheModeKernelNode(1, 0, 2, 1, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 8, 4, true, 4);
  auto *k4 = CreateScheModeKernelNode(4, 0, 4, 2, true);  // 分割点

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3, k4}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 4);  // k2,k3核数上升分割，k4核数下降分割
  EXPECT_EQ(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 2);
  EXPECT_EQ(inputScopes[2].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[2].nodes_[0]->GetNodeId(), 3);
  EXPECT_EQ(inputScopes[3].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[3].nodes_[0]->GetNodeId(), 4);
}

// ==================== ScheMode: 多Scope独立处理 ====================
/**
 * @brief ScheMode多Scope独立处理
 *
 * 输入:
 *   - ScopeA: [K1(cube=4,vec=2) -> K2(cube=2,vec=1)] (下降，应分割)
 *   - ScopeB: [K3(cube=2,vec=1) -> K4(cube=4,vec=2)] (精确C核冲突，应分割)
 *
 * 预期结果:
 *   - 输出共4个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_MultipleInputScopes_ProcessedIndependently) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 2, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 2, 1, true);
  auto *k3 = CreateScheModeKernelNode(3, 0, 2, 1, true, 4);
  auto *k4 = CreateScheModeKernelNode(4, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));
  inputScopes.push_back(BuildTestScope({k3, k4}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 4);
  bool foundK1 = false, foundK2 = false, foundK3 = false, foundK4 = false;
  for (const auto &scope : inputScopes) {
    if (scope.nodes_.size() == 1 && scope.nodes_[0]->GetNodeId() == 1) foundK1 = true;
    if (scope.nodes_.size() == 1 && scope.nodes_[0]->GetNodeId() == 2) foundK2 = true;
    if (scope.nodes_.size() == 1 && scope.nodes_[0]->GetNodeId() == 3) foundK3 = true;
    if (scope.nodes_.size() == 1 && scope.nodes_[0]->GetNodeId() == 4) foundK4 = true;
  }
  EXPECT_TRUE(foundK1);
  EXPECT_TRUE(foundK2);
  EXPECT_TRUE(foundK3);
  EXPECT_TRUE(foundK4);
}

// ==================== ScheMode: Cube相同Vec小分割 ====================
/**
 * @brief ScheMode Cube相同Vec更小分割
 *
 * 输入scope: [K1(cube=4,vec=4) -> K2(cube=4,vec=2)] (ScheMode=true)
 *
 * 预期结果:
 *   - Cube相同但Vec更小，分割
 *   - 输出2个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_SameCubeSmallerVec_Split) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 1);  // C/MIX ScheMode only requires exact cube cores
}

// ==================== ScheMode: Cube大Vec小分割 ====================
/**
 * @brief ScheMode精确C核数变化时分割
 *
 * 输入scope: [K1(cube=4,vec=4) -> K2(cube=8,vec=2)] (ScheMode=true)
 *
 * 预期结果:
 *   - C核从4变为8，精确C核约束冲突并触发分割
 *   - 输出2个scope
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_LargerCubeSmallerVec_Split) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 8, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 2);
  EXPECT_EQ(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_.size(), 1);
}

// ==================== ScheMode: 0值维度 ====================
/**
 * @brief ScheMode使用非零维度建立精确约束
 *
 * 输入scope: [k1(4,4) -> k2(0,8) -> k3(8,0)]
 *   - k2是pure-V，要求V精确为8，可与k1组成MIX1:2
 *   - k3要求C精确为8，与k1已有的C精确为4冲突
 *
 * 预期结果:
 *   - Run返回true
 *   - 在k3前切分，输出2个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_ZeroDimensionUsesNonZeroExactRequirement) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 0, 8, true, 3);
  auto *k3 = CreateScheModeKernelNode(3, 0, 8, 0, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  ASSERT_EQ(inputScopes.size(), 2);
  ASSERT_GE(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  ASSERT_GE(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 3);
}

// ==================== ScheMode: 非ScheMode算子核数上升分割(CORE_RISE) ====================
/**
 * @brief 前面融合了ScheMode算子后，后续非ScheMode算子核数上升也分割
 *
 * 输入scope: [K1(cube=4,vec=2,ScheMode=true) -> K2(cube=8,vec=4,ScheMode=false)]
 *
 * 预期结果:
 *   - K2非ScheMode但核数大于merged(4,2)，触发CORE_RISE分割
 *   - 输出2个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_NonScheModeCoreRise_Split) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 2, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 8, 4, false);  // 非ScheMode但核数大

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 2);  // K2核数上升触发CORE_RISE分割
  EXPECT_EQ(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 2);
}

// ==================== ScheMode: ScheMode算子后非ScheMode核数上升Cube分割 ====================
/**
 * @brief 前面融合了ScheMode算子后，后续非ScheMode算子仅cube上升也分割
 *
 * 输入scope: [K1(cube=4,vec=4,ScheMode=true) -> K2(cube=8,vec=2,ScheMode=false)]
 *
 * 预期结果:
 *   - K2的cube=8 > merged_cube=4，触发CORE_RISE分割
 *   - 输出2个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_NonScheModeCubeRise_Split) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 4, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 8, 2, false);  // cube上升，vec下降

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 2);  // K2的cube上升触发CORE_RISE分割
}

// ==================== ScheMode: 无ScheMode算子时核数上升不分割 ====================
/**
 * @brief 所有算子都未开启ScheMode时，核数上升不分割
 *
 * 输入scope: [K1(cube=2,vec=1,ScheMode=false) -> K2(cube=4,vec=2,ScheMode=false)]
 *
 * 预期结果:
 *   - 没有ScheMode算子，核数上升不触发分割
 *   - 输出1个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_NoScheModeCoreRise_NoSplit) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 2, 1, false, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, false);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 1);  // 无ScheMode，核数上升不分割
  EXPECT_EQ(inputScopes[0].nodes_.size(), 2);
}

// ==================== ScheMode: 混合ScheMode先降后升分割 ====================
/**
 * @brief ScheMode算子后先降后升，分别触发CORE_DROP和CORE_RISE分割
 *
 * 输入scope: [K1(cube=8,vec=4,ScheMode=true) -> K2(cube=4,vec=2,ScheMode=true) -> K3(cube=6,vec=3,ScheMode=false)]
 *
 * 预期结果:
 *   - K2比K1核数小，CORE_DROP分割
 *   - K3比K2核数大且K2开启了ScheMode，CORE_RISE分割
 *   - 输出3个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_CoreDropThenRise_SplitAtDropAndRise) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 8, 4, true, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true, 3);  // CORE_DROP分割点
  auto *k3 = CreateScheModeKernelNode(3, 0, 6, 3, false);    // CORE_RISE分割点

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2, k3}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 3);  // k2处CORE_DROP分割，k3处CORE_RISE分割
  ASSERT_GE(inputScopes[0].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_[0]->GetNodeId(), 1);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(inputScopes[0].GetBreakInfo().GetSyncAllNodeIds(), std::vector<uint64_t>({1}));
  ASSERT_GE(inputScopes[1].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[1].nodes_[0]->GetNodeId(), 2);
  EXPECT_EQ(inputScopes[1].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(inputScopes[1].GetBreakInfo().GetSyncAllNodeIds(), std::vector<uint64_t>({2}));
  ASSERT_GE(inputScopes[2].nodes_.size(), 1);
  EXPECT_EQ(inputScopes[2].nodes_[0]->GetNodeId(), 3);
}

// ==================== ScheMode: 非ScheMode算子作为首节点 ====================
/**
 * @brief 首节点非ScheMode需求不超过后续ScheMode精确核数
 *
 * 输入scope: [K1(cube=2,vec=1,ScheMode=false) -> K2(cube=4,vec=2,ScheMode=true)]
 *
 * 预期结果:
 *   - K1按非ScheMode上限规则要求C/V不超过最终SK
 *   - K2要求C精确为4，可形成满足两者的最终SK
 *   - 输出1个scope
 */
TEST_F(SuperKernelScopeSplitterTest, ScheMode_NonScheModeFirst_FitsFinalExactCore) {
  auto *k1 = CreateScheModeKernelNode(1, 0, 2, 1, false, 2);
  auto *k2 = CreateScheModeKernelNode(2, 0, 4, 2, true);

  std::vector<SuperKernelScopeInfo> inputScopes;
  inputScopes.push_back(BuildTestScope({k1, k2}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  bool result = pass.Run(inputScopes);

  EXPECT_TRUE(result);
  EXPECT_EQ(inputScopes.size(), 1);
  EXPECT_EQ(inputScopes[0].nodes_.size(), 2);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_OddVectorAndNativeMix12_SplitBeforeMix12) {
  auto *vectorNode = CreateKernelNodeWithCores(1, 0, 2, 31, SkKernelType::AIV_ONLY);
  vectorNode->nodeInfos.kernelInfos.isScheModeOn = true;
  auto *mix12Node = CreateKernelNodeWithCores(2, 0, INVALID_TASK_ID, 8, SkKernelType::MIX_AIC_1_2);

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({vectorNode, mix12Node}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 2);
  EXPECT_EQ(scopes[0].GetBreakInfo().GetDetail(),
            "beforeSk=AIV_ONLY(blocks=31,C=0,V=31), candidateSk=MIX_1_2(blocks=16,C=16,V=32), "
            "mismatch=ScheMode V(expected=31,actual=32)");
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::AIV_ONLY);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 31U);
  EXPECT_EQ(scopes[0].GetBreakInfo().GetReason(), ScopeBreakReason::SYNCALL_OP_DROP);
  EXPECT_EQ(scopes[1].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_2);
  EXPECT_EQ(scopes[1].GetScopeCoreInfo().numBlocks, 8U);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_OddVectorAndNonScheCube_UseMix11) {
  auto *vectorNode = CreateKernelNodeWithCores(1, 0, 2, 5, SkKernelType::AIV_ONLY);
  vectorNode->nodeInfos.kernelInfos.isScheModeOn = true;
  auto *cubeNode = CreateKernelNodeWithCores(2, 0, INVALID_TASK_ID, 3, SkKernelType::AIC_ONLY);

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({vectorNode, cubeNode}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 1);
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_1);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 5U);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_NonScheOddVectorAndCube_UseMix12) {
  auto *vectorNode = CreateKernelNodeWithCores(1, 0, 2, 5, SkKernelType::AIV_ONLY);
  auto *cubeNode = CreateKernelNodeWithCores(2, 0, INVALID_TASK_ID, 3, SkKernelType::AIC_ONLY);

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({vectorNode, cubeNode}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_2);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 3U);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_OddVectorAndScheCube_SplitForExactMismatch) {
  auto *vectorNode = CreateKernelNodeWithCores(1, 0, 2, 5, SkKernelType::AIV_ONLY);
  vectorNode->nodeInfos.kernelInfos.isScheModeOn = true;
  auto *cubeNode = CreateKernelNodeWithCores(2, 0, INVALID_TASK_ID, 3, SkKernelType::AIC_ONLY);
  cubeNode->nodeInfos.kernelInfos.isScheModeOn = true;

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({vectorNode, cubeNode}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 2);
  EXPECT_EQ(scopes[0].GetBreakInfo().GetDetail(),
            "beforeSk=AIV_ONLY(blocks=5,C=0,V=5), candidateSk=MIX_1_2(blocks=3,C=3,V=6), "
            "mismatch=ScheMode V(expected=5,actual=6)");
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::AIV_ONLY);
  EXPECT_EQ(scopes[1].GetScopeCoreInfo().type, SkKernelType::AIC_ONLY);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_Mix11AdaptsVectorSideToMix12) {
  auto *mix11Node = CreateKernelNodeWithCores(1, 0, 2, 5, SkKernelType::MIX_AIC_1_1);
  mix11Node->nodeInfos.kernelInfos.isScheModeOn = true;
  auto *vectorNode = CreateKernelNodeWithCores(2, 0, INVALID_TASK_ID, 10, SkKernelType::AIV_ONLY);
  vectorNode->nodeInfos.kernelInfos.isScheModeOn = true;

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({mix11Node, vectorNode}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_2);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 5U);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_CandidatesUseRawTaskCoreRequirements) {
  auto *cube8 = CreateKernelNodeWithCores(1, 0, 2, 8, SkKernelType::AIC_ONLY);
  auto *vector10 = CreateKernelNodeWithCores(2, 0, 3, 10, SkKernelType::AIV_ONLY);
  auto *cube12 = CreateKernelNodeWithCores(3, 0, INVALID_TASK_ID, 12, SkKernelType::AIC_ONLY);

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({cube8, vector10, cube12}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_1);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 12U);
}

TEST_F(SuperKernelScopeSplitterTest, ScheMode_NativeMix12ConstrainsFinalSkType) {
  auto *mix12 = CreateKernelNodeWithCores(1, 0, 2, 3, SkKernelType::MIX_AIC_1_2);
  auto *cube = CreateKernelNodeWithCores(2, 0, INVALID_TASK_ID, 8, SkKernelType::AIC_ONLY);

  std::vector<SuperKernelScopeInfo> scopes;
  scopes.push_back(BuildTestScope({mix12, cube}));

  ScheModeKernelSplitPass pass(*graph);
  pass.SetScopeSplitResultReporter(&reporter);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 1U);
  ASSERT_TRUE(FinalizeScopeCoreInfo(scopes));
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_2);
  EXPECT_EQ(scopes[0].GetScopeCoreInfo().numBlocks, 8U);
}

// ==================== ScheMode: Pass名称验证 ====================
/**
 * @brief ScheMode Pass名称验证
 *
 * 预期结果:
 *   - Pass名称应为"ScheModeKernelSplitPass"
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_PassName_Verification) {
  ScheModeKernelSplitPass pass(*graph);
  EXPECT_EQ(pass.GetName(), "ScheModeKernelSplitPass");
}

// ==================== ScheMode: Run返回值 ====================
/**
 * @brief ScheMode Run返回值验证
 *
 * 预期结果:
 *   - 空scope和合法scope场景下Run返回true
 */

TEST_F(SuperKernelScopeSplitterTest, ScheMode_RunReturnsTrueForEmptyAndValidScopes) {
  {  // 空输入
    std::vector<SuperKernelScopeInfo> emptyScopes;
    ScheModeKernelSplitPass pass(*graph);
    pass.SetScopeSplitResultReporter(&reporter);
    EXPECT_TRUE(pass.Run(emptyScopes));
  }
  {  // 正常输入
    auto *k1 = CreateScheModeKernelNode(1, 0, 4, 2, true);
    std::vector<SuperKernelScopeInfo> scopes;
    scopes.push_back(BuildTestScope({k1}));
    ScheModeKernelSplitPass pass(*graph);
    pass.SetScopeSplitResultReporter(&reporter);
    EXPECT_TRUE(pass.Run(scopes));
  }
}

// ==================== DefaultNode Tests: Default节点处理 ====================
/**
 * @file DefaultNode Tests
 *
 * 测试AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用时，Default节点的处理逻辑：
 * - 有Kernel的流中Default触发scope重切分
 * - 无Kernel的流中Default被移除
 */

// 测试1: 选项禁用时，default节点保持原有行为（不进入scope）
/**
 * @brief DefaultNode选项禁用 - 原有行为
 *
 * 图结构:
 *   stream0: [K1(1) -> Default1(2) -> K2(3)]
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass禁用
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - Default不进入scope，触发切分
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_OptionDisabled_Legacy) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *d1 = CreateDefaultNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0);
  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
}

// 测试2: 选项启用时，default在有kernel流中触发重切分
/**
 * @brief DefaultNode选项启用 - 有Kernel流触发重切分
 *
 * 图结构:
 *   stream0: [K1(1) -> Default1(2) -> K2(3)]
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - Default标记为不可融合，触发重切分
 *   - 生成2个scope: {K1(1)}, {K2(3)}
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_OptionEnabled_StreamWithKernel_Resplit) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *d1 = CreateDefaultNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0);
  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetupStreams({{1, 2, 3}});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 2);
}

// 测试3: 选项启用时，default在无kernel流中被移除
/**
 * @brief DefaultNode选项启用 - 无Kernel流被移除
 *
 * 图结构:
 *   stream0: [K1(1)]
 *   stream1: [Default1(2) -> Notify1(3) -> Wait1(4)] (无Kernel)
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用
 *
 * 预期结果:
 *   - stream1无Kernel，被移除
 *   - 生成1个scope: {K1(1)}
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_OptionEnabled_StreamWithoutKernel_Removed) {
  auto *k1 = CreateKernelNode(1, 0);
  auto *d1 = CreateDefaultNode(2, 1, 3);
  auto *n1 = CreateNotifyNode(3, 1, 100, 4);
  auto *w1 = CreateWaitNode(4, 1, 100);
  SetPreNodeId(3, 2);
  SetPreNodeId(4, 3);
  SetupStreams({{1}, {2, 3, 4}});
  SetupEvent(100, 3, {4});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 1);
  EXPECT_EQ(scopes[0].GetNodes().size(), 1);  // 只有kernel1
}

// 测试4: 用户场景完整验证
/**
 * @brief DefaultNode用户场景完整验证
 *
 * 复杂图结构，验证实际使用场景
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - 正确处理Default和Event依赖
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_UserScenario) {
  auto *n1 = CreateNotifyNode(1, 0, 101, 2);
  auto *k1 = CreateKernelNode(2, 0, 3);
  auto *w2 = CreateWaitNode(3, 0, 102, 4);
  auto *k2 = CreateKernelNode(4, 0, 5);
  auto *n3 = CreateNotifyNode(5, 0, 103, 6);
  auto *k3 = CreateKernelNode(6, 0, 7);
  auto *w4 = CreateWaitNode(7, 0, 104);

  auto *w1 = CreateWaitNode(11, 1, 101, 12);
  auto *d1 = CreateDefaultNode(12, 1, 13);
  auto *n2 = CreateNotifyNode(13, 1, 102, 14);
  auto *w3 = CreateWaitNode(14, 1, 103, 15);
  auto *d2 = CreateDefaultNode(15, 1, 16);
  auto *n4 = CreateNotifyNode(16, 1, 104);

  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetPreNodeId(4, 3);
  SetPreNodeId(5, 4);
  SetPreNodeId(6, 5);
  SetPreNodeId(7, 6);
  SetPreNodeId(12, 11);
  SetPreNodeId(13, 12);
  SetPreNodeId(14, 13);
  SetPreNodeId(15, 14);
  SetPreNodeId(16, 15);

  SetupStreams({{1, 2, 3, 4, 5, 6, 7}, {11, 12, 13, 14, 15, 16}});
  SetupEvent(101, 1, {11});
  SetupEvent(102, 13, {3});
  SetupEvent(103, 5, {14});
  SetupEvent(104, 16, {7});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 1);
}

// 测试5: 多个default节点在同一条有kernel流中
/**
 * @brief DefaultNode多Default有Kernel流
 *
 * 图结构:
 *   stream0: [K1(1) -> Default1(2) -> K2(3) -> Default2(4) -> K3(5)]
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用
 *
 * 预期结果:
 *   - 所有Default作为边界
 *   - 生成3个scope
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_MultipleDefaults_StreamWithKernel) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *d1 = CreateDefaultNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *d2 = CreateDefaultNode(4, 0, 5);
  auto *k3 = CreateKernelNode(5, 0);
  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetPreNodeId(4, 3);
  SetPreNodeId(5, 4);
  SetupStreams({{1, 2, 3, 4, 5}});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 3);
}

// 测试6: 空scope在移除default后被丢弃
/**
 * @brief DefaultNode移除后空Scope丢弃
 *
 * 图结构:
 *   stream0: [Default1(1) -> Notify1(2) -> Wait1(3)] (无Kernel)
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用
 *
 * 预期结果:
 *   - 移除Default后只剩Event，整体移除
 *   - 生成0个scope
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_EmptyScopeAfterRemoval_Dropped) {
  auto *d1 = CreateDefaultNode(1, 0, 2);
  auto *n1 = CreateNotifyNode(2, 0, 100, 3);
  auto *w1 = CreateWaitNode(3, 0, 100);
  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetupStreams({{1, 2, 3}});
  SetupEvent(100, 2, {3});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 0);
}

// 测试7: DefaultNodeProcessPass名称验证
/**
 * @brief DefaultNode Pass名称验证
 *
 * 预期结果:
 *   - Pass名称应为"DefaultNodeProcessPass"
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_PassName_Verification) {
  DefaultNodeProcessPass pass(*graph);
  EXPECT_EQ(pass.GetName(), "DefaultNodeProcessPass");
}

// 测试8: 多scope独立处理
/**
 * @brief DefaultNode多Scope独立处理
 *
 * 图结构:
 *   stream0: [K1(1) -> Default1(2) -> K2(3)]
 *   stream1: [Default2(4)]
 *   stream2: [K3(5) -> Default3(6) -> K4(7)]
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用
 *
 * 预期结果:
 *   - SplitGraph返回true
 *   - Default1/Default3触发切分
 *   - Default2所在流移除
 */

TEST_F(SuperKernelScopeSplitterTest, DefaultNode_MultipleScopes_Independent) {
  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *d1 = CreateDefaultNode(2, 0, 3);
  auto *k2 = CreateKernelNode(3, 0);
  auto *d2 = CreateDefaultNode(4, 1);
  auto *k3 = CreateKernelNode(5, 2, 6);
  auto *d3 = CreateDefaultNode(6, 2, 7);
  auto *k4 = CreateKernelNode(7, 2);

  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetPreNodeId(6, 5);
  SetPreNodeId(7, 6);
  SetupStreams({{1, 2, 3}, {4}, {5, 6, 7}});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
}

// 测试9: 有default的stream和无default的纯event流混合场景
/**
 * @brief DefaultNode混合EventOnly流
 *
 * 图结构:
 *   stream0: [Default1(1) -> Notify1(2) -> Wait1(3)] (有Default无Kernel)
 *   stream1: [Notify2(11) -> Wait2(12)] (纯Event无Default)
 *   stream2: [K1(21)]
 *   AGGRESSIVE_OPT_STRATEGIES.taskBreakerBypass启用
 *
 * 预期结果:
 *   - stream0由DefaultNodeProcessPass移除
 *   - stream1由EventOnlyStreamRemovePass处理
 *   - stream2单独成scope
 */

// streamA(default+event)应被移除，streamB(纯event)应交给EventOnlyStreamRemovePass
TEST_F(SuperKernelScopeSplitterTest, DefaultNode_StreamWithDefaultAndStreamOnlyEvent) {
  // Keep write-only notifications to exercise boundary/stream handling.
  uint64_t notifyValue = 0;
  auto *d1 = CreateDefaultNode(1, 0, 2);
  auto *n1 = CreateNotifyNode(2, 0, 100, 3);
  n1->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *w1 = CreateWaitNode(3, 0, 100);

  auto *n2 = CreateNotifyNode(11, 1, 101, 12);
  n2->nodeInfos.syncInfos.addrValue = &notifyValue;
  auto *w2 = CreateWaitNode(12, 1, 101);

  auto *k1 = CreateKernelNode(21, 2);

  SetPreNodeId(2, 1);
  SetPreNodeId(3, 2);
  SetPreNodeId(12, 11);
  SetupStreams({{1, 2, 3}, {11, 12}, {21}});
  SetupEvent(100, 2, {3});
  SetupEvent(101, 11, {12});

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  auto &scopes = splitter.GetScopeInfos();
  EXPECT_EQ(scopes.size(), 1);
  EXPECT_EQ(scopes[0].GetNodes().size(), 1);  // 只有kernel1
}

/**
 * @brief DefaultNode所在流有unfusible Kernel+fusible Notify，流剔除后触发死锁切分
 *
 * 场景描述:
 *   - 流1有unfusible Kernel(K3)和fusible Notify1
 *   - K3是unfusible不进入scope，Notify1是fusible进入初始scope
 *   - DefaultNodeProcessPass检测scope内stream 1没有Kernel，移除Default1及Notify1
 *   - Wait1依赖Notify1(已被移除)，检查Notify1前驱K3(12)占用资源
 *   - K2(15)检查时资源不足，触发死锁切分
 *
 * 图结构:
 *   stream0: K1(1, cube=12) -> Wait1(2, 等待Notify1) -> K2(3, cube=15)
 *   stream1: K3(4, cube=12, unfusible) -> Notify1(5, eventId=100, fusible) -> Default1(6)
 *   Event100: Notify1(5) -> Wait1(2)
 *
 * 执行流程:
 *   1. taskBreakerBypass启用，Default1初始化为fusible=true
 *   2. InitialScopeSplitPass跳过K3(unfusible)，Notify1(fusible)进入scope
 *      - scope: {K1,Notify1,Wait1,K2,Default1} (按nodeId排序加入)
 *   3. DefaultNodeProcessPass检测scope内stream 1:
 *      - stream 1在scope内只有Notify1和Default1，没有Kernel(K3不在scope)
 *      - 执行RemoveDefaultsAndStreams移除Default1
 *      - RemoveStreamFromScope移除stream 1所有节点（Notify1被移除）
 *   4. 剩余scope: {K1,Wait1,K2}
 *   5. SingleScopeDeadlockRefinePass检查:
 *      - 加入K1后，候选SK核数为12C
 *      - Wait1检查Notify1(不在scope内):
 *        -> GetWaitNodeFusibleStatus: Notify1不在SK stream
 *        -> HasDeadlock(Notify1): preNode=K3(4, unfusible)
 *        -> CheckKernelNodeDeadlock(K3):
 *           HasEnoughCores(K3, false): available={25-12=13}, 12<=13
 *        -> 记录外部依赖占用12C，Wait1可以继续融合
 *      - 加入K2后，候选SK核数增长为15C，大于剩余13C，K2触发资源死锁风险
 *   6. 报告K2为触发节点，在Wait1处切分
 *
 * 预期结果:
 *   - 最终2个scope: {K1}, {K2}
 *   - K3(unfusible), Notify1(被移除), Default1(被移除), Wait1(切分边界)不在scope中
 */
TEST_F(SuperKernelScopeSplitterTest, DefaultNode_StreamWithKernelNotify_TriggerDeadlockAfterResplit) {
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

  auto *notify1 = CreateNotifyNode(5, 1, 100, 6);

  auto *d1 = CreateDefaultNode(6, 1, INVALID_TASK_ID);

  SetupStreams({{1, 2, 3}, {4, 5, 6}});
  SetupEvent(100, 5, {2});

  graph->BuildEventNodeAssociations();

  aclskOption option{};
  option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
  option.aggressiveOpts.taskBreakerBypass = 1;
  opts->SetOptOptionValue(&option);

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

  std::set<uint64_t> allProcessedNodes;
  for (const auto &scope : scopeInfos) {
    for (const auto *node : scope.nodes_) {
      allProcessedNodes.insert(node->GetNodeId());
    }
  }

  EXPECT_TRUE(allProcessedNodes.find(1) != allProcessedNodes.end()) << "K1 should be in scope";
  EXPECT_TRUE(allProcessedNodes.find(3) != allProcessedNodes.end()) << "K2 should be in scope";
  EXPECT_TRUE(allProcessedNodes.find(4) == allProcessedNodes.end()) << "K3(unfusible) should not be in scope";
  EXPECT_TRUE(allProcessedNodes.find(5) == allProcessedNodes.end())
      << "Notify1 should be removed by DefaultNodeProcessPass";
  EXPECT_TRUE(allProcessedNodes.find(6) == allProcessedNodes.end())
      << "Default1 should be removed by DefaultNodeProcessPass";

  LockDetector::deviceRealCubeNum = 32;
  LockDetector::deviceRealVecNum = 32;
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_EmptyGraph_ReturnsTrue) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  SetupStreams({});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 0);
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_SingleKernel_CreatesSingleScope) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  auto *k1 = CreateKernelNode(1, 0);

  SetupStreams({{1}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 1);
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetNodes().size(), 1);
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_PreservesScopeName) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));
  CreateScopeBeginNode(1, 0, "scope_A", 2);
  auto *kernel = CreateKernelNode(2, 0, 3);
  CreateScopeEndNode(3, 0, "scope_A");
  SetupStreams({{1, 2, 3}});
  graph->scopeNameToIdx["scope_A"] = 0;
  graph->scopeIdxToName[0] = "scope_A";
  ASSERT_TRUE(graph->UpdateNodeScopeBitFlags());

  SuperKernelScopeSplitter splitter(*graph, *opts);
  ASSERT_TRUE(splitter.SplitGraph());
  ASSERT_EQ(splitter.GetScopeInfos().size(), 3U);

  const auto &scope = splitter.GetScopeInfos()[1];
  EXPECT_EQ(scope.GetScopeBitFlags(), kernel->GetScopeBitFlags());
  EXPECT_EQ(ScopeSplitPass::GetScopeNamesFromBitFlags(scope.GetScopeBitFlags(), *graph), "scope_A");
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_OddVectorScheModeKeepsAivResult) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));
  auto *kernel = CreateKernelNodeWithCores(1, 0, INVALID_TASK_ID, 5, SkKernelType::AIV_ONLY);
  kernel->nodeInfos.kernelInfos.isScheModeOn = true;
  SetupStreams({{1}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  ASSERT_TRUE(splitter.SplitGraph());
  ASSERT_EQ(splitter.GetScopeInfos().size(), 1U);
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetScopeCoreInfo().type, SkKernelType::AIV_ONLY);
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetScopeCoreInfo().numBlocks, 5U);
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_EvenVectorScheModeKeepsMix12Behavior) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));
  auto *kernel = CreateKernelNodeWithCores(1, 0, INVALID_TASK_ID, 6, SkKernelType::AIV_ONLY);
  kernel->nodeInfos.kernelInfos.isScheModeOn = true;
  SetupStreams({{1}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  ASSERT_TRUE(splitter.SplitGraph());
  ASSERT_EQ(splitter.GetScopeInfos().size(), 1U);
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_2);
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetScopeCoreInfo().numBlocks, 3U);
}

TEST_F(SuperKernelScopeSplitterTest, A6PerOpDebugSkipsMix12AndKeepsExactVectorCount) {
  MOCKER(GetCurrentSkKernelArch).stubs().will(returnValue(SkKernelArch::DAV_9201));
  CreateKernelNodeWithCores(1, 0, 2, 3, SkKernelType::MIX_AIC_1_2);
  auto *batch = CreateKernelNodeWithCores(2, 0, 3, 6, SkKernelType::AIV_ONLY);
  batch->nodeInfos.kernelInfos.isScheModeOn = true;
  CreateKernelNodeWithCores(3, 0, INVALID_TASK_ID, 3, SkKernelType::AIC_ONLY);
  SetupStreams({{1, 2, 3}});

  std::vector<SuperKernelScopeInfo> scopes;
  PerOpMaxCoreSplitPass pass(*graph);
  ASSERT_TRUE(pass.Run(scopes));
  ASSERT_EQ(scopes.size(), 2U);
  ASSERT_EQ(scopes.front().GetNodes().size(), 1U);
  EXPECT_EQ(scopes.front().GetNodes().front(), batch);
  EXPECT_EQ(scopes.front().GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_1);
  EXPECT_EQ(scopes.front().GetScopeCoreInfo().numBlocks, batch->GetVecNum());
  EXPECT_EQ(scopes.back().GetScopeCoreInfo().type, SkKernelType::MIX_AIC_1_1);
  EXPECT_EQ(scopes.back().GetScopeCoreInfo().numBlocks,
            std::min(LockDetector::GetDeviceCubeNum(), LockDetector::GetDeviceVecNum()));
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_MultipleKernels_CreatesMultipleScopes) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateKernelNode(2, 0, 3);
  auto *k3 = CreateKernelNode(3, 0);

  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 3);
  for (size_t i = 0; i < splitter.GetScopeInfos().size(); ++i) {
    EXPECT_EQ(splitter.GetScopeInfos()[i].GetNodes().size(), 1);
  }
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_UnfusibleKernel_Skipped) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *k2 = CreateUnfusibleKernelNode(2, 0, 3);
  auto *k3 = CreateKernelNode(3, 0);

  SetupStreams({{1, 2, 3}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 2);
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_NotifyWaitNodes_Skipped) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  auto *k1 = CreateKernelNode(1, 0, 2);
  auto *n1 = CreateNotifyNode(2, 0, 100, 3);
  auto *k2 = CreateKernelNode(3, 0, 4);
  auto *w1 = CreateWaitNode(4, 0, 100);

  SetupStreams({{1, 2, 3, 4}});
  SetupEvent(100, 2, {4});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 2);
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_MultipleHeadNodes_CreatesAllScopes) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  auto *k1 = CreateKernelNode(1, 0);
  auto *k2 = CreateKernelNode(11, 1);
  auto *k3 = CreateKernelNode(21, 2);

  SetupStreams({{1}, {11}, {21}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 3);
}

TEST_F(SuperKernelScopeSplitterTest, PerOpMaxCoreSplitPass_DoesNotSetBreakReason) {
  opts->AddOption(std::make_unique<NumberOptOption>("debug_per_op_max_core_num",
                                                    aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM, 1, 0, 1));

  auto *k1 = CreateKernelNode(1, 0);

  SetupStreams({{1}});

  SuperKernelScopeSplitter splitter(*graph, *opts);
  bool result = splitter.SplitGraph();

  EXPECT_TRUE(result);
  EXPECT_EQ(splitter.GetScopeInfos().size(), 1);
  EXPECT_TRUE(splitter.IsDebugPerOpMaxCoreEnabled());
  EXPECT_EQ(splitter.GetScopeInfos()[0].GetBreakInfo().GetReason(), ScopeBreakReason::NONE);
}

TEST_F(SuperKernelScopeSplitterTest, ScopeSplitResultReporter_RestoreOnlyMatchesCompleteScopeStructure) {
  auto *kernel = CreateKernelNode(1, 0);
  auto *defaultNode = CreateDefaultNode(2, 0);
  std::bitset<MAX_SCOPE_NUM> scopeFlags;
  scopeFlags.set(1);

  SuperKernelScopeInfo originalScope;
  originalScope.SetNodes({kernel, defaultNode});
  originalScope.SetScopeBitFlags(scopeFlags);
  ScopeBreakInfo originalBreakInfo;
  originalBreakInfo.SetReason(ScopeBreakReason::UNFUSIBLE_NODE)
      .SetTriggerNode(3, 0)
      .SetDetail("unfused node causes scope break")
      .SetParentScopeId(1);
  originalScope.SetBreakInfo(originalBreakInfo);

  std::vector<SuperKernelScopeInfo> previousScopes;
  previousScopes.push_back(std::move(originalScope));
  ScopeSplitResultReporter reporter;
  reporter.CaptureResplitScopes(previousScopes);

  SuperKernelScopeInfo matchedScope;
  matchedScope.SetNodes({kernel, defaultNode});
  matchedScope.SetScopeBitFlags(scopeFlags);
  SuperKernelScopeInfo defaultChangedScope;
  defaultChangedScope.SetNodes({kernel});
  defaultChangedScope.SetScopeBitFlags(scopeFlags);
  SuperKernelScopeInfo flagsChangedScope;
  flagsChangedScope.SetNodes({kernel, defaultNode});
  scopeFlags.set(2);
  flagsChangedScope.SetScopeBitFlags(scopeFlags);

  std::vector<SuperKernelScopeInfo> currentScopes;
  currentScopes.push_back(std::move(matchedScope));
  currentScopes.push_back(std::move(defaultChangedScope));
  currentScopes.push_back(std::move(flagsChangedScope));
  reporter.RestoreResplitBreakInfos(currentScopes);

  EXPECT_EQ(currentScopes[0].GetBreakInfo().GetReason(), ScopeBreakReason::UNFUSIBLE_NODE);
  EXPECT_EQ(currentScopes[0].GetBreakInfo().GetParentScopeId(), originalBreakInfo.GetParentScopeId());
  EXPECT_EQ(currentScopes[1].GetBreakInfo().GetReason(), ScopeBreakReason::NONE);
  EXPECT_EQ(currentScopes[2].GetBreakInfo().GetReason(), ScopeBreakReason::NONE);
}

TEST_F(SuperKernelScopeSplitterTest, ScopeSplitResultReporter_InheritedBreakPreservesCompleteBreakInfo) {
  ScopeBreakInfo sourceBreakInfo;
  sourceBreakInfo.SetReason(ScopeBreakReason::DEADLOCK_DETECTED)
      .SetTriggerNode(3, 2)
      .SetSyncAllNodeIds({1, 2, 3})
      .SetDetail("deadlock causes scope break")
      .SetParentScopeId(1);
  SuperKernelScopeInfo inheritedScope;
  ScopeSplitResultReporter reporter;

  reporter.ReportInheritedBreak(inheritedScope, sourceBreakInfo);

  const auto &inheritedBreakInfo = inheritedScope.GetBreakInfo();
  EXPECT_EQ(inheritedBreakInfo.GetReason(), sourceBreakInfo.GetReason());
  EXPECT_EQ(inheritedBreakInfo.GetTriggerNodeId(), sourceBreakInfo.GetTriggerNodeId());
  EXPECT_EQ(inheritedBreakInfo.GetTriggerStreamIdx(), sourceBreakInfo.GetTriggerStreamIdx());
  EXPECT_EQ(inheritedBreakInfo.GetSyncAllNodeIds(), sourceBreakInfo.GetSyncAllNodeIds());
  EXPECT_EQ(inheritedBreakInfo.GetDetail(), sourceBreakInfo.GetDetail());
  EXPECT_EQ(inheritedBreakInfo.GetParentScopeId(), sourceBreakInfo.GetParentScopeId());
}

TEST_F(SuperKernelScopeSplitterTest, A6RejectsMix12AndUsesMix11ForVectorHeavyScopes) {
  auto *cube = CreateKernelNodeWithCores(1, 0, 2, 3, SkKernelType::AIC_ONLY);
  auto *vector = CreateKernelNodeWithCores(2, 0, 3, 6, SkKernelType::AIV_ONLY);
  auto *mix12 = CreateKernelNodeWithCores(3, 0, INVALID_TASK_ID, 3, SkKernelType::MIX_AIC_1_2);
  for (auto arch : {SkKernelArch::DAV_9201, SkKernelArch::DAV_9202}) {
    MOCKER(GetCurrentSkKernelArch).stubs().will(returnValue(arch));
    ScopeCoreInfoCalculator calculator(8, 8);
    ScopeCoreInfo info;
    ASSERT_TRUE(calculator.GetValidScopeCoreInfo({cube, vector}, info));
    EXPECT_EQ(info.type, SkKernelType::MIX_AIC_1_1);
    EXPECT_EQ(info.numBlocks, 6U);
    EXPECT_FALSE(calculator.GetValidScopeCoreInfo({mix12}, info));
    ASSERT_TRUE(calculator.UpdateScopeCoreInfo(*cube, info));
    EXPECT_FALSE(calculator.UpdateScopeCoreInfo(*mix12, info));
    ASSERT_TRUE(calculator.UpdateScopeCoreInfo(*vector, info));
    EXPECT_EQ(info.type, SkKernelType::MIX_AIC_1_1);
    cube->nodeInfos.kernelInfos.isScheModeOn = true;
    EXPECT_FALSE(calculator.GetValidScopeCoreInfo({cube, vector}, info));
    cube->nodeInfos.kernelInfos.isScheModeOn = false;
    vector->nodeInfos.kernelInfos.isScheModeOn = true;
    ASSERT_TRUE(calculator.GetValidScopeCoreInfo({cube, vector}, info));
    EXPECT_EQ(info.type, SkKernelType::MIX_AIC_1_1);
    EXPECT_EQ(info.numBlocks, vector->GetVecNum());
    ScopeCoreInfoCalculator limited(cube->GetCubeNum(), vector->GetVecNum());
    EXPECT_FALSE(limited.GetValidScopeCoreInfo({cube, vector}));
    vector->nodeInfos.kernelInfos.isScheModeOn = false;
    GlobalMockObject::verify();
  }
}
