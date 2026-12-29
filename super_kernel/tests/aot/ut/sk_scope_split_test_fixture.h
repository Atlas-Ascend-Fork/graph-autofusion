/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "mockcpp/mockcpp.hpp"
#include <memory>
#include <vector>
#include <algorithm>

#define private public
#define protected public
#include "super_kernel.h"
#include "sk_graph.h"
#include "sk_scope_split.h"
#include "sk_scope_split_result_reporter.h"
#include "sk_node.h"
#include "sk_lock_detector.h"
#include "sk_options_manager.h"
#undef protected
#undef private

/**
 * @brief Test fixture class for SuperKernelScopeSplitter unit tests
 */
class SuperKernelScopeSplitterTest : public testing::Test {
 protected:
  void SetUp() override {
    // Clear any lingering mock state from previous tests
    GlobalMockObject::verify();
    opts = std::make_unique<SuperKernelOptionsManager>();
    graph = std::make_unique<SuperKernelGraph>();
    LockDetector::GetDeviceCores();
  }

  void TearDown() override {
    graph.reset();
    opts.reset();
    // Clear mock state
    GlobalMockObject::verify();
  }

  // Helper function to create a kernel node
  SuperKernelBaseNode *CreateKernelNode(uint64_t nodeId, uint32_t streamIdx, uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    // Mark as fusible for testing
    node->isFusible = true;
    // Set kernel parameters to pass LockDetector check
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = 1;
    node->nodeInfos.kernelInfos.vecNum = 0;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to set preNodeId for a node
  void SetPreNodeId(uint64_t nodeId, uint64_t preNodeId) {
    auto *node = graph->GetNodeById(nodeId);
    if (node != nullptr) {
      node->SetPreNodeId(preNodeId);
    }
  }

  // Helper function to create a wait node
  SuperKernelBaseNode *CreateWaitNode(uint64_t nodeId, uint32_t streamIdx, uint64_t notifyNodeId,
                                      uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelMemoryNode>(nullptr, ACL_MODEL_RI_TASK_VALUE_WAIT, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->nodeInfos.syncInfos.correspondingNotifyNodeId = notifyNodeId;
    // eventId is not used in LockDetector, but needed for eventToNodes mapping
    // We'll set it based on the corresponding notify node's eventId
    node->isFusible = true;
    // Manually set nodeType since InitNode() is not called
    node->nodeType = SkNodeType::NODE_WAIT;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a notify node
  SuperKernelBaseNode *CreateNotifyNode(uint64_t nodeId, uint32_t streamIdx, uint64_t eventId,
                                        uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelMemoryNode>(nullptr, ACL_MODEL_RI_TASK_VALUE_WRITE, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->nodeInfos.syncInfos.eventId = eventId;
    node->isFusible = true;
    // Manually set nodeType since InitNode() is not called
    node->nodeType = SkNodeType::NODE_NOTIFY;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a kernel node with high core requirement
  SuperKernelBaseNode *CreateLargeKernelNode(uint64_t nodeId, uint32_t streamIdx, uint64_t nextNodeId = INVALID_TASK_ID,
                                             uint32_t cubeNum = 1000, uint32_t vecNum = 0) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = true;
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = cubeNum;
    node->nodeInfos.kernelInfos.vecNum = vecNum;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create an unfusible kernel node
  SuperKernelBaseNode *CreateUnfusibleKernelNode(uint64_t nodeId, uint32_t streamIdx,
                                                 uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->isFusible = false;
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = 0;
    node->nodeInfos.kernelInfos.vecNum = 0;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a reset node
  SuperKernelBaseNode *CreateResetNode(uint64_t nodeId, uint32_t streamIdx, uint64_t eventId,
                                       uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelMemoryNode>(nullptr, ACL_MODEL_RI_TASK_VALUE_WRITE, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->nodeInfos.syncInfos.eventId = eventId;
    node->isFusible = true;
    // Manually set nodeType since InitNode() is not called
    node->nodeType = SkNodeType::NODE_RESET;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a kernel node with custom core counts
  SuperKernelBaseNode *CreateKernelNodeWithCores(uint64_t nodeId, uint32_t streamIdx, uint64_t nextNodeId,
                                                 uint32_t numBlocks, SkKernelType kernelType) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->nodeType = SkNodeType::NODE_KERNEL;
    // Mark as fusible for testing
    node->isFusible = true;
    // Set custom kernel parameters
    node->nodeInfos.kernelInfos.numBlocks = numBlocks;
    node->nodeInfos.kernelInfos.kernelType = kernelType;
    // Calculate vecNum and cubeNum based on kernelType and numBlocks
    if (kernelType == SkKernelType::AIC_ONLY || kernelType == SkKernelType::MIX_AIC_1_0) {
      node->nodeInfos.kernelInfos.cubeNum = numBlocks;
      node->nodeInfos.kernelInfos.vecNum = 0;
    } else if (kernelType == SkKernelType::AIV_ONLY || kernelType == SkKernelType::MIX_AIV_1_0) {
      node->nodeInfos.kernelInfos.cubeNum = 0;
      node->nodeInfos.kernelInfos.vecNum = numBlocks;
    } else if (kernelType == SkKernelType::MIX_AIC_1_1) {
      node->nodeInfos.kernelInfos.cubeNum = numBlocks;
      node->nodeInfos.kernelInfos.vecNum = numBlocks;
    } else if (kernelType == SkKernelType::MIX_AIC_1_2) {
      node->nodeInfos.kernelInfos.cubeNum = numBlocks;
      node->nodeInfos.kernelInfos.vecNum = numBlocks << 1;
    }
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a scope begin node (fusible)
  SuperKernelBaseNode *CreateScopeBeginNode(uint64_t nodeId, uint32_t streamIdx, const std::string &scopeName,
                                            uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = true;
    node->SetIsScopeNode(true);
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = 1;
    node->nodeInfos.kernelInfos.vecNum = 0;
    // Set scope name through reflection (need to access private member)
    SuperKernelKernelNode *kernelNode = static_cast<SuperKernelKernelNode *>(node.get());
    kernelNode->scopeName = scopeName;
    kernelNode->isScopeBegin = true;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a scope end node (fusible)
  SuperKernelBaseNode *CreateScopeEndNode(uint64_t nodeId, uint32_t streamIdx, const std::string &scopeName,
                                          uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = true;
    node->SetIsScopeNode(true);
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = 1;
    node->nodeInfos.kernelInfos.vecNum = 0;
    // Set scope name through reflection
    SuperKernelKernelNode *kernelNode = static_cast<SuperKernelKernelNode *>(node.get());
    kernelNode->scopeName = scopeName;
    kernelNode->isScopeBegin = false;
    kernelNode->isScopeEnd = true;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create an unfusible scope begin node
  SuperKernelBaseNode *CreateUnfusibleScopeBeginNode(uint64_t nodeId, uint32_t streamIdx,
                                                     uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = false;
    node->SetIsScopeNode(true);
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = 1;
    node->nodeInfos.kernelInfos.vecNum = 0;
    SuperKernelKernelNode *kernelNode = static_cast<SuperKernelKernelNode *>(node.get());
    kernelNode->scopeName = DEFAULT_SK_SCOPE_NAME;
    kernelNode->isScopeBegin = true;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create an unfusible scope end node
  SuperKernelBaseNode *CreateUnfusibleScopeEndNode(uint64_t nodeId, uint32_t streamIdx,
                                                   uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = false;
    node->SetIsScopeNode(true);
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = 1;
    node->nodeInfos.kernelInfos.vecNum = 0;
    SuperKernelKernelNode *kernelNode = static_cast<SuperKernelKernelNode *>(node.get());
    kernelNode->scopeName = DEFAULT_SK_SCOPE_NAME;
    kernelNode->isScopeBegin = false;
    kernelNode->isScopeEnd = true;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to create a default node
  SuperKernelBaseNode *CreateDefaultNode(uint64_t nodeId, uint32_t streamIdx, uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelDefaultNode>(nullptr, ACL_MODEL_RI_TASK_DEFAULT, 0, streamIdx,
                                                         INVALID_STREAM_ID, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = false;  // Default is unfusible, will be set by InitDefaultNodeFusibility
    node->nodeType = SkNodeType::NODE_DEFAULT;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to setup streams in graph
  // This function also sets up preNodeId, nextNodeId, and nodeIdxInStream for each node
  void SetupStreams(const std::vector<std::vector<uint64_t>> &streamNodes) {
    graph->streams.clear();
    graph->headNodes.clear();
    graph->tailNodes.clear();

    for (size_t streamIdx = 0; streamIdx < streamNodes.size(); ++streamIdx) {
      const auto &nodes = streamNodes[streamIdx];
      graph->streams.emplace_back();
      if (!nodes.empty()) {
        graph->headNodes.push_back(nodes[0]);
        graph->tailNodes.push_back(nodes.back());
        // Set up nodeIdxInStream, preNodeId and nextNodeId for each node
        for (size_t i = 0; i < nodes.size(); ++i) {
          auto *currentNode = graph->GetNodeById(nodes[i]);
          if (currentNode != nullptr) {
            currentNode->nodeIdxInStream = i;
            currentNode->streamIdxInGraph = static_cast<uint32_t>(streamIdx);
            if (i > 0) {
              currentNode->SetPreNodeId(nodes[i - 1]);
            }
            if (i < nodes.size() - 1) {
              currentNode->SetNextNodeId(nodes[i + 1]);
            }
          }
        }
      } else {
        graph->headNodes.push_back(INVALID_TASK_ID);
        graph->tailNodes.push_back(INVALID_TASK_ID);
      }
    }
  }

  // Helper function to setup event mapping
  void SetupEvent(uint64_t eventId, uint64_t notifyNodeId, const std::vector<uint64_t> &waitNodeIds) {
    EventInfos eventInfo;
    eventInfo.notifyNodeId = notifyNodeId;
    for (auto waitNodeId : waitNodeIds) {
      eventInfo.waitNodeIdList.insert(waitNodeId);
    }
    graph->eventToNodes[eventId] = eventInfo;
  }

  // Helper function to verify scope result
  void VerifyScope(const SuperKernelScopeInfo &scope, const std::vector<uint64_t> &expectedNodeIds) {
    EXPECT_EQ(scope.nodes_.size(), expectedNodeIds.size());
    std::vector<uint64_t> actualNodeIds;
    for (const auto *node : scope.nodes_) {
      actualNodeIds.push_back(node->GetNodeId());
    }
    std::sort(actualNodeIds.begin(), actualNodeIds.end());
    std::vector<uint64_t> sortedExpected = expectedNodeIds;
    std::sort(sortedExpected.begin(), sortedExpected.end());
    EXPECT_EQ(actualNodeIds, sortedExpected);
  }

  // Helper function to create a kernel node with ScheMode configuration
  SuperKernelBaseNode *CreateScheModeKernelNode(uint64_t nodeId, uint32_t streamIdx, uint32_t cubeNum, uint32_t vecNum,
                                                bool isScheModeOn = true, uint64_t nextNodeId = INVALID_TASK_ID) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, streamIdx,
                                                        INVALID_STREAM_ID, INVALID_TASK_ID);
    node->nodeType = SkNodeType::NODE_KERNEL;
    node->SetNodeId(nodeId);
    node->SetNextNodeId(nextNodeId);
    node->isFusible = true;
    node->nodeInfos.kernelInfos.numBlocks = 1;
    node->nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
    node->nodeInfos.kernelInfos.cubeNum = cubeNum;
    node->nodeInfos.kernelInfos.vecNum = vecNum;
    // 打桩：直接设置 isScheModeOn
    node->nodeInfos.kernelInfos.isScheModeOn = isScheModeOn;
    SuperKernelBaseNode *ptr = node.get();
    graph->graphMap[nodeId] = std::move(node);
    return ptr;
  }

  // Helper function to build a test scope from a node list
  SuperKernelScopeInfo BuildTestScope(const std::vector<SuperKernelBaseNode *> &nodeList) {
    SuperKernelScopeInfo scope;
    scope.nodes_ = nodeList;
    return scope;
  }

  bool RunDeadlockRefine(std::vector<SuperKernelScopeInfo> &scopes) {
    SingleScopeDeadlockRefinePass pass(*graph, *opts);
    pass.SetScopeSplitResultReporter(&reporter);
    return pass.Run(scopes);
  }

  bool FinalizeScopeCoreInfo(std::vector<SuperKernelScopeInfo> &scopes) {
    SuperKernelScopeSplitter splitter(*graph, *opts);
    splitter.scopeInfos_ = std::move(scopes);
    const bool result = splitter.FinalizeScopeCoreInfo();
    scopes = std::move(splitter.scopeInfos_);
    return result;
  }

  std::unique_ptr<SuperKernelGraph> graph;
  std::unique_ptr<SuperKernelOptionsManager> opts;
  ScopeSplitResultReporter reporter;
};
