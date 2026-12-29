/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sk_node_test_fixture.h"

struct JudgeTaskKernelInfo {
  bool isBegin = true;
  bool isEnd = false;
  bool isPlaceholder = false;
  bool isFuseEnable = true;
  std::unique_ptr<char[]> scopeName;
};

extern bool GetScopeKernelInfo(aclmdlRIKernelTaskParams params, const void *devArgs, JudgeTaskKernelInfo *info);

TEST_F(SkNodeTest, GetScopeKernelInfo_GetFunctionName_Failed) {
  aclmdlRIKernelTaskParams params{};
  params.funcHandle = nullptr;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameFailure));
  bool ret = GetScopeKernelInfo(params, params.args, &info);
  EXPECT_EQ(ret, false);
}

int Fake_aclrtGetFunctionNameBeginDav2201(void *funcHandle, size_t size, char *name) {
  const char *src = "sk_scope_kernel_begin_dav_2201";
  snprintf_s(name, size, size, "%s", src);
  return 0;
}

int Fake_aclrtGetFunctionNameEndDav3510(void *funcHandle, size_t size, char *name) {
  const char *src = "sk_scope_kernel_end_dav_3510";
  snprintf_s(name, size, size, "%s", src);
  return 0;
}

int Fake_aclrtGetFunctionNamePlaceholderDav2201(void *funcHandle, size_t size, char *name) {
  const char *src = "sk_placeholder_kernel_dav_2201";
  snprintf_s(name, size, size, "%s", src);
  return 0;
}

int Fake_aclrtGetFunctionNameBeginWithoutSuffix(void *funcHandle, size_t size, char *name) {
  const char *src = "sk_scope_kernel_begin";
  snprintf_s(name, size, size, "%s", src);
  return 0;
}

int Fake_aclrtMemcpy(void *dst, size_t dstSize, const void *src, size_t count, aclrtMemcpyKind kind) {
  ScopeKernelArgs fakeArgs;
  snprintf_s(fakeArgs.name, sizeof(fakeArgs.name), sizeof(fakeArgs.name), "%s", DEFAULT_SK_SCOPE_NAME);
  fakeArgs.name[MAX_SCOPE_NAME_LEN - 1] = '\0';
  return memcpy_s(dst, dstSize, &fakeArgs, sizeof(fakeArgs));
}

int Fake_aclrtMemcpyFailed(void *dst, size_t dstSize, const void *src, size_t count, aclrtMemcpyKind kind) {
  return ACL_ERROR_FAILURE;
}

TEST_F(SkNodeTest, GetScopeKernelInfo_UsesCopiedDeviceArgs) {
  ScopeKernelArgs original;
  ScopeKernelArgs copied;
  ASSERT_EQ(memcpy_s(original.name, sizeof(original.name), "original_scope", sizeof("original_scope")), 0);
  ASSERT_EQ(memcpy_s(copied.name, sizeof(copied.name), "copied_scope", sizeof("copied_scope")), 0);
  aclmdlRIKernelTaskParams params{};
  params.args = &original;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(Fake_aclrtGetFunctionNameBeginDav2201));
  MOCKER(aclrtMemcpy)
      .expects(once())
      .with(any(), eq(sizeof(ScopeKernelArgs)), eq(static_cast<const void *>(&copied)), eq(sizeof(ScopeKernelArgs)),
            eq(ACL_MEMCPY_DEVICE_TO_HOST))
      .will(invoke(+[](void *dst, size_t dstSize, const void *src, size_t count, aclrtMemcpyKind) -> aclError {
        return memcpy_s(dst, dstSize, src, count) == 0 ? ACL_SUCCESS : ACL_ERROR_FAILURE;
      }));
  ASSERT_TRUE(GetScopeKernelInfo(params, &copied, &info));
  ASSERT_NE(info.scopeName, nullptr);
  EXPECT_STREQ(info.scopeName.get(), "copied_scope");
}

TEST_F(SkNodeTest, GetScopeKernelInfo_CopyScopeArgsFailed) {
  aclmdlRIKernelTaskParams params{};
  params.funcHandle = nullptr;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(Fake_aclrtGetFunctionNameBeginDav2201));
  MOCKER(aclrtMemcpy).stubs().will(invoke(Fake_aclrtMemcpyFailed));
  EXPECT_FALSE(GetScopeKernelInfo(params, params.args, &info));
}

TEST_F(SkNodeTest, GetScopeKernelInfo_Normal_ScopeName) {
  aclmdlRIKernelTaskParams params{};
  params.funcHandle = nullptr;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(Fake_aclrtGetFunctionNameBeginDav2201));
  MOCKER(aclrtMemcpy).stubs().will(invoke(Fake_aclrtMemcpy));
  bool ret = GetScopeKernelInfo(params, params.args, &info);
  EXPECT_EQ(ret, true);
  EXPECT_TRUE(info.isBegin);
  EXPECT_FALSE(info.isEnd);
  EXPECT_FALSE(info.isPlaceholder);
}

TEST_F(SkNodeTest, GetScopeKernelInfo_Dav3510EndScopeName) {
  aclmdlRIKernelTaskParams params{};
  params.funcHandle = nullptr;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(Fake_aclrtGetFunctionNameEndDav3510));
  MOCKER(aclrtMemcpy).stubs().will(invoke(Fake_aclrtMemcpy));
  bool ret = GetScopeKernelInfo(params, params.args, &info);
  EXPECT_EQ(ret, true);
  EXPECT_FALSE(info.isBegin);
  EXPECT_TRUE(info.isEnd);
  EXPECT_FALSE(info.isPlaceholder);
}

TEST_F(SkNodeTest, GetScopeKernelInfo_PlaceholderScopeName) {
  aclmdlRIKernelTaskParams params{};
  params.funcHandle = nullptr;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(Fake_aclrtGetFunctionNamePlaceholderDav2201));
  MOCKER(aclrtMemcpy).stubs().will(invoke(Fake_aclrtMemcpy));
  bool ret = GetScopeKernelInfo(params, params.args, &info);
  EXPECT_EQ(ret, true);
  EXPECT_FALSE(info.isBegin);
  EXPECT_FALSE(info.isEnd);
  EXPECT_TRUE(info.isPlaceholder);
}

TEST_F(SkNodeTest, GetScopeKernelInfo_WithoutArchSuffix_ReturnsRegularKernelInfo) {
  aclmdlRIKernelTaskParams params{};
  params.funcHandle = nullptr;
  JudgeTaskKernelInfo info;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(Fake_aclrtGetFunctionNameBeginWithoutSuffix));
  bool ret = GetScopeKernelInfo(params, params.args, &info);
  EXPECT_TRUE(ret);
  EXPECT_FALSE(info.isBegin);
  EXPECT_FALSE(info.isEnd);
  EXPECT_FALSE(info.isPlaceholder);
}

TEST_F(SkNodeTest, FusionFailReasonInfo_BindmapDetailsAndStrings) {
  FusionFailReasonInfo noneInfo(BindmapFailReason::NONE);
  EXPECT_EQ(noneInfo.GetBindmapFailReason(), BindmapFailReason::NONE);
  EXPECT_EQ(noneInfo.primary, FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(FusionFailReasonToStr(noneInfo), "OP_UNSUPPORT");
  EXPECT_EQ(FusionFailReasonDetailToStr(noneInfo), "Failed to resolve SuperKernel bind map for the operator");
  EXPECT_STREQ(to_string(FusionFailReason::OP_UNSUPPORT), "OP_UNSUPPORT");

  FusionFailReasonInfo info(BindmapFailReason::FUNCHDL_NULL);
  EXPECT_EQ(info.GetBindmapFailReason(), BindmapFailReason::FUNCHDL_NULL);
  EXPECT_EQ(FusionFailReasonToStr(info), "OP_UNSUPPORT [FUNCHDL_NULL]");
  EXPECT_EQ(FusionFailReasonDetailToStr(info),
            "Failed to resolve SuperKernel bind map for the operator, funcHdl is null");

  info.SetBindmapFailReason(BindmapFailReason::FUNC_NOT_FOUND);
  EXPECT_EQ(info.GetBindmapFailReason(), BindmapFailReason::FUNC_NOT_FOUND);
  EXPECT_EQ(FusionFailReasonToStr(info), "OP_UNSUPPORT [FUNC_NOT_FOUND]");
  EXPECT_EQ(FusionFailReasonDetailToStr(info),
            "Failed to resolve SuperKernel bind map for the operator, "
            "function not found in bind map");

  EXPECT_STREQ(to_string(BindmapFailReason::BINDMAP_INIT_EMPTY), "BINDMAP_INIT_EMPTY");
  EXPECT_STREQ(to_string(BindmapFailReason::BINHDL_NULL), "BINHDL_NULL");
  EXPECT_STREQ(to_string(static_cast<BindmapFailReason>(255)), "UNKNOWN_BINDMAP_REASON");
  EXPECT_STREQ(FusionFailReasonInfo(BindmapFailReason::BINHDL_NULL).GetBindmapDetail(), "binHdl is null");
  EXPECT_STREQ(FusionFailReasonInfo(static_cast<BindmapFailReason>(255)).GetBindmapDetail(), "");

  struct BindmapReasonCase {
    BindmapFailReason reason;
    const char *name;
    const char *detail;
  };
  const std::vector<BindmapReasonCase> bindmapCases = {
      {BindmapFailReason::NONE, "NONE", ""},
      {BindmapFailReason::BINDMAP_INIT_EMPTY, "BINDMAP_INIT_EMPTY", "bindmap init empty"},
      {BindmapFailReason::BINHDL_NULL, "BINHDL_NULL", "binHdl is null"},
      {BindmapFailReason::FUNCHDL_NULL, "FUNCHDL_NULL", "funcHdl is null"},
      {BindmapFailReason::FUNC_NOT_FOUND, "FUNC_NOT_FOUND", "function not found in bind map"},
      {BindmapFailReason::BIN_DEV_ADDR_GET_FAILED, "BIN_DEV_ADDR_GET_FAILED", "failed to get binary device address"},
      {BindmapFailReason::FUNC_ADDR_GET_FAILED, "FUNC_ADDR_GET_FAILED", "failed to get function address"},
      {BindmapFailReason::BINDMAP_ENTRY_CONFLICT, "BINDMAP_ENTRY_CONFLICT", "bind map entry conflict"},
      {BindmapFailReason::BINDMAP_CAP_INCONSISTENT, "BINDMAP_CAP_INCONSISTENT", "bind map cap inconsistent"},
      {BindmapFailReason::BIN_HOST_ADDR_GET_FAILED, "BIN_HOST_ADDR_GET_FAILED", "failed to get binary host address"},
  };
  for (const auto &item : bindmapCases) {
    EXPECT_STREQ(to_string(item.reason), item.name);
    EXPECT_STREQ(FusionFailReasonInfo(item.reason).GetBindmapDetail(), item.detail);
  }
}

TEST_F(SkNodeTest, FusionFailReasonInfo_ScopeAndDeadlockDetails) {
  FusionFailReasonInfo scopeInfo(ScopeProcessStatus::RESOURCE_INSUFFICIENT);
  EXPECT_EQ(scopeInfo.primary, FusionFailReason::SCOPE_FUSE_PART);
  EXPECT_EQ(scopeInfo.GetScopeProcessStatus(), ScopeProcessStatus::RESOURCE_INSUFFICIENT);
  EXPECT_STREQ(scopeInfo.GetScopeDetail(), "Insufficient stream task slots or event memory resources");
  EXPECT_EQ(FusionFailReasonToStr(scopeInfo), "SCOPE_FUSE_PART [RESOURCE_INSUFFICIENT]");
  EXPECT_EQ(FusionFailReasonDetailToStr(scopeInfo),
            "scope fuse failed, "
            "Insufficient stream task slots or event memory resources");

  FusionFailReasonInfo deadlockInfo(static_cast<DeadlockFailReason>(1));
  EXPECT_EQ(deadlockInfo.primary, FusionFailReason::EXIST_DEADLOCK);
  EXPECT_EQ(deadlockInfo.GetDeadlockFailReason(), static_cast<DeadlockFailReason>(1));
  EXPECT_EQ(FusionFailReasonToStr(deadlockInfo), "EXIST_DEADLOCK [KERNEL_INSUFFICIENT_CORES]");
  EXPECT_EQ(FusionFailReasonDetailToStr(deadlockInfo),
            "deadlock exists, "
            "The wait node depends on a kernel node that requires more cores than available");
  EXPECT_STREQ(to_string(DeadlockFailReason::NOTIFY_NOT_IN_GRAPH), "NOTIFY_NOT_IN_GRAPH");
  EXPECT_STREQ(to_string(static_cast<DeadlockFailReason>(255)), "UNKNOWN_DEADLOCK_REASON");
  EXPECT_STREQ(FusionFailReasonInfo(DeadlockFailReason::FIRST_WAIT).GetDeadlockDetail(),
               "The wait node is first node in scope");
  EXPECT_STREQ(FusionFailReasonInfo(static_cast<DeadlockFailReason>(255)).GetDeadlockDetail(), "");

  struct DeadlockReasonCase {
    DeadlockFailReason reason;
    const char *name;
    const char *detail;
  };
  const std::vector<DeadlockReasonCase> deadlockCases = {
      {DeadlockFailReason::NOT_FIND_DEADLOCK, "NOT_FIND_DEADLOCK", ""},
      {DeadlockFailReason::KERNEL_INSUFFICIENT_CORES, "KERNEL_INSUFFICIENT_CORES",
       "The wait node depends on a kernel node that requires more cores than available"},
      {DeadlockFailReason::NOTIFY_INSUFFICIENT_CORES, "NOTIFY_INSUFFICIENT_CORES",
       "The wait node depends on a notify node which has fused in other SK that it requires more cores"},
      {DeadlockFailReason::NOTIFY_NOT_IN_GRAPH, "NOTIFY_NOT_IN_GRAPH",
       "The wait node depends on a notify node that it is not in graph"},
      {DeadlockFailReason::NOTIFY_AFTER_SK_RANGE, "NOTIFY_AFTER_SK_RANGE",
       "The wait node depends on a notify node that it is after SK range"},
      {DeadlockFailReason::NOTIFY_INVALID, "NOTIFY_INVALID",
       "In check deadlock of this wait node, get invalid notify node"},
      {DeadlockFailReason::FIRST_WAIT, "FIRST_WAIT", "The wait node is first node in scope"},
      {DeadlockFailReason::NO_SUPPORT_NODE, "NO_SUPPORT_NODE", "The wait node waiting for unsupport node type"},
  };
  for (const auto &item : deadlockCases) {
    EXPECT_STREQ(to_string(item.reason), item.name);
    EXPECT_STREQ(FusionFailReasonInfo(item.reason).GetDeadlockDetail(), item.detail);
  }

  scopeInfo.SetScopeProcessStatus(ScopeProcessStatus::INIT);
  deadlockInfo.SetDeadlockFailReason(static_cast<DeadlockFailReason>(0));
  EXPECT_EQ(scopeInfo.GetScopeProcessStatus(), ScopeProcessStatus::INIT);
  EXPECT_EQ(deadlockInfo.GetDeadlockFailReason(), static_cast<DeadlockFailReason>(0));
}

TEST_F(SkNodeTest, FusionFailReasonStrings_CoverAllEnumNamesAndDetails) {
  struct FusionReasonCase {
    FusionFailReason reason;
    const char *name;
    const char *detail;
  };
  const std::vector<FusionReasonCase> fusionReasonCases = {
      {FusionFailReason::CAN_FUSE, "CAN_FUSE", "node can fuse"},
      {FusionFailReason::OP_UNSUPPORT, "OP_UNSUPPORT", "Failed to resolve SuperKernel bind map for the operator"},
      {FusionFailReason::DYNAMIC_TASK_UNSUPPORT, "DYNAMIC_TASK_UNSUPPORT",
       "The operator will refresh task information at runtime"},
      {FusionFailReason::NOT_IN_SCOPE, "NOT_IN_SCOPE", "The user actively marked that this operator is not fused"},
      {FusionFailReason::IN_UNFUSIBLE_SCOPE, "IN_UNFUSIBLE_SCOPE",
       "This operator is not within the fusion range marked by the user"},
      {FusionFailReason::EXCEED_CORE_MAX, "EXCEED_CORE_MAX",
       "exceeds the maximum number of kernels that the device can provide"},
      {FusionFailReason::RESET_TYPE_NODE, "RESET_TYPE_NODE", "reset type node in end"},
      {FusionFailReason::ISOLATED_EVENT, "ISOLATED_EVENT", "There is no kernel node on the stream"},
      {FusionFailReason::EXIST_DEADLOCK, "EXIST_DEADLOCK", "deadlock exists"},
      {FusionFailReason::SCOPE_FUSE_PART, "SCOPE_FUSE_PART", "scope fuse failed"},
      {FusionFailReason::EXTERNAL_DEPEND, "EXTERNAL_DEPEND", "event node has external dependency"},
      {FusionFailReason::UNSUPPORT_EVENT_TYPE, "UNSUPPORT_EVENT_TYPE", "unsupported event type"},
      {FusionFailReason::MEMORY_WAIT_NODE_ONLY, "MEMORY_WAIT_NODE_ONLY", "No memory write exists"},
      {FusionFailReason::MEMORY_WRITE_NODE_ONLY, "MEMORY_WRITE_NODE_ONLY", "only exists memory write nodes"},
      {FusionFailReason::DEFAULT_NODE, "DEFAULT_NODE", "default node uses aicpu resources"},
      {FusionFailReason::KERNEL_ATTR_GET_FAILED, "KERNEL_ATTR_GET_FAILED",
       "Failed to get kernel attribute for SuperKernel fusion"},
      {FusionFailReason::EXCEED_SCOPE_MAX, "EXCEED_SCOPE_MAX", "Exceeded maximum scope number limit"},
      {FusionFailReason::MIX12_UNSUPPORTED, "MIX12_UNSUPPORTED",
       "MIX 1:2 kernels must run outside SuperKernel on this architecture"},
      {FusionFailReason::MIX_COMPAT_UNSUPPORTED, "MIX_COMPAT_UNSUPPORTED",
       "Compatibility-mode MIX kernels must run outside SuperKernel"},
      {FusionFailReason::MIX_COMPAT_CHECK_FAILED, "MIX_COMPAT_CHECK_FAILED",
       "Failed to determine whether the MIX kernel uses compatibility mode"},
      {FusionFailReason::MIX_COMPAT_BINARY_GET_FAILED, "MIX_COMPAT_BINARY_GET_FAILED",
       "Failed to get Host Binary for MIX kernel compatibility mode check"},
  };
  for (const auto &item : fusionReasonCases) {
    EXPECT_STREQ(to_string(item.reason), item.name);
    FusionFailReasonInfo info(item.reason);
    EXPECT_EQ(FusionFailReasonToStr(info), item.name);
    EXPECT_NE(FusionFailReasonDetailToStr(info).find(item.detail), std::string::npos);
  }

  EXPECT_STREQ(to_string(static_cast<FusionFailReason>(255)), "UNKNOWN_FUSION_FAIL_REASON");
  EXPECT_EQ(FusionFailReasonToStr(FusionFailReasonInfo(static_cast<FusionFailReason>(255))),
            "UNKNOWN_FUSION_FAIL_REASON");
  EXPECT_EQ(FusionFailReasonDetailToStr(FusionFailReasonInfo(static_cast<FusionFailReason>(255))), "UNKNOWN_REASON");
}

TEST_F(SkNodeTest, AlignUpAndClamp_CoversAlignmentAndCoreClamp) {
  EXPECT_EQ(AlignUpAndClamp(1, 0), 1);
  EXPECT_EQ(AlignUpAndClamp(SK_PRELOAD_BLOCK_SIZE_BYTES + 1, 0), 2);
  EXPECT_EQ(AlignUpAndClamp(SK_PRELOAD_BLOCK_SIZE_BYTES * 20, 0), 16);
  EXPECT_EQ(AlignUpAndClamp(SK_PRELOAD_BLOCK_SIZE_BYTES * 20, 1), 8);
  EXPECT_EQ(AlignUpAndClamp(SK_PRELOAD_BLOCK_SIZE_BYTES * 20, 2), 20);
}

TEST_F(SkNodeTest, MemoryNodeInitNode_NullOriginTask_ReturnsFalse) {
  SuperKernelMemoryNode node(nullptr, ACL_MODEL_RI_TASK_EVENT_RECORD, 0, 0, INVALID_STREAM_ID, INVALID_TASK_ID);

  EXPECT_FALSE(node.InitNode());
}

TEST_F(SkNodeTest, MemoryNodeInitNode_EventRecordInternalFusible) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 101;
  task.type = ACL_MODEL_RI_TASK_EVENT_RECORD;
  task.params.eventRecordTaskParams.event = reinterpret_cast<aclrtEvent>(0x1000);
  task.params.eventRecordTaskParams.eventFlag = 0;
  task.params.eventRecordTaskParams.recordFlag = ACL_EVENT_RECORD_DEFAULT;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_EVENT_RECORD, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);

  ASSERT_TRUE(node.InitNode());
  EXPECT_EQ(node.GetNodeId(), 101U);
  EXPECT_EQ(node.GetNodeType(), SkNodeType::NODE_NOTIFY);
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.syncInfos.eventId, 0x1000U);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventFlag, 0U);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventTaskFlag, ACL_EVENT_RECORD_DEFAULT);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryValue, SK_DEFAULT_NOTIFY_VALUE);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryWaitFlag, SK_DEFAULT_WRITE_FLAG);
}

TEST_F(SkNodeTest, MemoryNodeInitNode_EventRecordExternalTaskFlagNotFusible) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 105;
  task.type = ACL_MODEL_RI_TASK_EVENT_RECORD;
  task.params.eventRecordTaskParams.event = reinterpret_cast<aclrtEvent>(0x5000);
  task.params.eventRecordTaskParams.eventFlag = 0;
  task.params.eventRecordTaskParams.recordFlag = ACL_EVENT_RECORD_EXTERNAL;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_EVENT_RECORD, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);

  ASSERT_TRUE(node.InitNode());
  EXPECT_EQ(node.GetNodeType(), SkNodeType::NODE_NOTIFY);
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::EXTERNAL_DEPEND);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventId, 0x5000U);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventFlag, 0U);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventTaskFlag, ACL_EVENT_RECORD_EXTERNAL);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryValue, SK_DEFAULT_NOTIFY_VALUE);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryWaitFlag, SK_DEFAULT_WRITE_FLAG);
}

TEST_F(SkNodeTest, MemoryNodeInitNode_EventWaitExternalNotFusible) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 102;
  task.type = ACL_MODEL_RI_TASK_EVENT_WAIT;
  task.params.eventWaitTaskParams.event = reinterpret_cast<aclrtEvent>(0x2000);
  task.params.eventWaitTaskParams.eventFlag = ACL_EVENT_EXTERNAL;
  task.params.eventWaitTaskParams.waitFlag = ACL_EVENT_WAIT_EXTERNAL;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_EVENT_WAIT, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);

  ASSERT_TRUE(node.InitNode());
  EXPECT_EQ(node.GetNodeType(), SkNodeType::NODE_WAIT);
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.syncInfos.eventId, 0x2000U);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventFlag, ACL_EVENT_EXTERNAL);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventTaskFlag, ACL_EVENT_WAIT_EXTERNAL);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryValue, SK_DEFAULT_WAIT_VALUE);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryWaitFlag, static_cast<uint32_t>(SkMemoryWaitFlag::EQ));
}

TEST_F(SkNodeTest, MemoryNodeInitNode_EventResetInternalNotFusible) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 103;
  task.type = ACL_MODEL_RI_TASK_EVENT_RESET;
  task.params.eventResetTaskParams.event = reinterpret_cast<aclrtEvent>(0x3000);
  task.params.eventResetTaskParams.eventFlag = 0;
  task.params.eventResetTaskParams.resetFlag = 1;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_EVENT_RESET, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);

  ASSERT_TRUE(node.InitNode());
  EXPECT_EQ(node.GetNodeType(), SkNodeType::NODE_RESET);
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::RESET_TYPE_NODE);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventId, 0x3000U);
  EXPECT_EQ(node.nodeInfos.syncInfos.eventTaskFlag, 1U);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryValue, SK_DEFAULT_RESET_VALUE);
  EXPECT_EQ(node.nodeInfos.syncInfos.memoryWaitFlag, SK_DEFAULT_WRITE_FLAG);
}

TEST_F(SkNodeTest, MemoryNodeInitNode_UnsupportedEventType_ReturnsFalse) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 104;
  task.type = ACL_MODEL_RI_TASK_KERNEL;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, INVALID_STREAM_ID, INVALID_TASK_ID);

  EXPECT_FALSE(node.InitNode());
}

TEST_F(SkNodeTest, MemoryNodeInitNode_ValueWriteAndWait) {
  UtSkNodeRITaskInternal writeTask{};
  writeTask.taskId = 105;
  writeTask.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  writeTask.params.valueWriteTaskParams.devAddr = reinterpret_cast<void *>(0x4000);
  writeTask.params.valueWriteTaskParams.value = 0x55;
  SuperKernelMemoryNode writeNode(MakeOriginTask(writeTask), ACL_MODEL_RI_TASK_VALUE_WRITE, 0, 0, INVALID_STREAM_ID,
                                  INVALID_TASK_ID);

  ASSERT_TRUE(writeNode.InitNode());
  EXPECT_EQ(writeNode.GetNodeType(), SkNodeType::NODE_MEMORY_WRITE);
  EXPECT_FALSE(writeNode.IsFusible());
  EXPECT_EQ(writeNode.nodeInfos.syncInfos.eventId, 0x4000U);
  EXPECT_EQ(writeNode.nodeInfos.syncInfos.addrValue, reinterpret_cast<void *>(0x4000));
  EXPECT_EQ(writeNode.nodeInfos.syncInfos.memoryValue, 0x55U);

  UtSkNodeRITaskInternal waitTask{};
  waitTask.taskId = 106;
  waitTask.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  waitTask.params.valueWaitTaskParams.devAddr = reinterpret_cast<void *>(0x5000);
  waitTask.params.valueWaitTaskParams.value = 0x66;
  waitTask.params.valueWaitTaskParams.flag = static_cast<uint32_t>(SkMemoryWaitFlag::AND);
  SuperKernelMemoryNode waitNode(MakeOriginTask(waitTask), ACL_MODEL_RI_TASK_VALUE_WAIT, 0, 0, INVALID_STREAM_ID,
                                 INVALID_TASK_ID);

  ASSERT_TRUE(waitNode.InitNode());
  EXPECT_EQ(waitNode.GetNodeType(), SkNodeType::NODE_MEMORY_WAIT);
  EXPECT_FALSE(waitNode.IsFusible());
  EXPECT_EQ(waitNode.nodeInfos.syncInfos.eventId, 0x5000U);
  EXPECT_EQ(waitNode.nodeInfos.syncInfos.addrValue, reinterpret_cast<void *>(0x5000));
  EXPECT_EQ(waitNode.nodeInfos.syncInfos.memoryValue, 0x66U);
  EXPECT_EQ(waitNode.nodeInfos.syncInfos.memoryWaitFlag, static_cast<uint32_t>(SkMemoryWaitFlag::AND));
}

TEST_F(SkNodeTest, MemoryNodeInitNode_ValueWriteNullAddr_ReturnsFalse) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 107;
  task.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  task.params.valueWriteTaskParams.devAddr = nullptr;
  task.params.valueWriteTaskParams.value = 0x55;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_VALUE_WRITE, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);

  EXPECT_FALSE(node.InitNode());
}

TEST_F(SkNodeTest, MemoryNodeInitNode_ValueWaitNullAddr_ReturnsFalse) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 108;
  task.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  task.params.valueWaitTaskParams.devAddr = nullptr;
  task.params.valueWaitTaskParams.value = 0x66;
  task.params.valueWaitTaskParams.flag = static_cast<uint32_t>(SkMemoryWaitFlag::EQ);

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_VALUE_WAIT, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);

  EXPECT_FALSE(node.InitNode());
}

// ==================== GetKernelTypeString Tests ====================

TEST_F(SkNodeTest, GetKernelTypeString_CoversAllKernelTypes) {
  uint32_t taskRatio[2] = {1, 0};

  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_CUBE, taskRatio), "AIC_ONLY");
  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_VECTOR, taskRatio), "AIV_ONLY");

  taskRatio[1] = 0;
  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_MIX, taskRatio), "AIC_ONLY");

  taskRatio[1] = 1;
  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_MIX, taskRatio), "MIX_AIC_1_1");

  taskRatio[1] = 2;
  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_MIX, taskRatio), "MIX_AIC_1_2");

  // taskRatio[1] > 2 falls back to DEFAULT
  taskRatio[1] = 3;
  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_MIX, taskRatio), "DEFAULT");

  EXPECT_STREQ(GetKernelTypeString(ACL_KERNEL_TYPE_AICPU, taskRatio), "DEFAULT");
  EXPECT_STREQ(GetKernelTypeString(static_cast<uint32_t>(99), taskRatio), "DEFAULT");
}

// ==================== SuperKernelMemoryNode Corresponsive Tests ====================

TEST_F(SkNodeTest, MemoryNode_CorresponsiveNodeIdsManagement) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 200;
  task.type = ACL_MODEL_RI_TASK_EVENT_RECORD;
  task.params.eventRecordTaskParams.event = reinterpret_cast<aclrtEvent>(0x2000);
  task.params.eventRecordTaskParams.eventFlag = 0;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_EVENT_RECORD, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  auto waitIds = node.GetCorrespondingWaitNodeIds();
  EXPECT_TRUE(waitIds.empty());

  std::vector<uint64_t> newWaitIds = {301, 302, 303};
  node.SetCorrespondingWaitNodeIds(newWaitIds);
  waitIds = node.GetCorrespondingWaitNodeIds();
  EXPECT_EQ(waitIds.size(), 3);
  EXPECT_EQ(waitIds[0], 301);
  EXPECT_EQ(waitIds[1], 302);
  EXPECT_EQ(waitIds[2], 303);

  node.SetCorrespondingNotifyNodeId(100);
  EXPECT_EQ(node.GetCorrespondingNotifyNodeId(), 100U);
}

// ==================== ScopeBitFlags Tests ====================

TEST_F(SkNodeTest, Node_ScopeBitFlagsManagement) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 300;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  std::bitset<MAX_SCOPE_NUM> flags = node.GetScopeBitFlags();
  EXPECT_TRUE(flags.none());

  flags.set(0);
  flags.set(3);
  flags.set(5);
  node.SetScopeBitFlags(flags);
  flags = node.GetScopeBitFlags();
  EXPECT_TRUE(flags.test(0));
  EXPECT_TRUE(flags.test(3));
  EXPECT_TRUE(flags.test(5));

  node.ClearScopeBitFlags();
  flags = node.GetScopeBitFlags();
  EXPECT_TRUE(flags.none());

  node.SetIsScopeNode(true);
  EXPECT_TRUE(node.IsScopeNode());
  // isScopeBegin and isScopeEnd are set based on scopeKernelInfo during InitNode
  // Setting isScopeNode alone doesn't make it a scope begin/end
  EXPECT_FALSE(node.IsScopeBegin());
  EXPECT_FALSE(node.IsScopeEnd());
  EXPECT_FALSE(node.IsScopePlaceholder());
}

// ==================== Node Update After Update Tests ====================

TEST_F(SkNodeTest, KernelNode_UpdateAfterUpdate) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 400;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  // First update should succeed
  aclmdlRITaskParams custom1{};
  custom1.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  custom1.valueWriteTaskParams.devAddr = reinterpret_cast<void *>(0x1000);
  custom1.valueWriteTaskParams.value = 0x1111;

  UpdateContext ctx1{};
  ctx1.customParams = &custom1;
  EXPECT_TRUE(node.Update(ctx1));
  EXPECT_TRUE(node.IsUpdated());

  // Second update should fail (already updated)
  aclmdlRITaskParams custom2{};
  custom2.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  custom2.valueWaitTaskParams.devAddr = reinterpret_cast<void *>(0x2000);
  custom2.valueWaitTaskParams.value = 0x2222;

  UpdateContext ctx2{};
  ctx2.customParams = &custom2;
  EXPECT_FALSE(node.Update(ctx2));
}

TEST_F(SkNodeTest, MemoryNode_UpdateAfterUpdate) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 401;
  task.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  task.params.valueWriteTaskParams.devAddr = reinterpret_cast<void *>(0x1000);
  task.params.valueWriteTaskParams.value = 0x1111;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_VALUE_WRITE, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  aclmdlRITaskParams custom1{};
  custom1.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  custom1.valueWriteTaskParams.devAddr = reinterpret_cast<void *>(0x2000);
  custom1.valueWriteTaskParams.value = 0x2222;

  UpdateContext ctx1{};
  ctx1.customParams = &custom1;
  EXPECT_TRUE(node.Update(ctx1));
  EXPECT_TRUE(node.IsUpdated());

  aclmdlRITaskParams custom2{};
  custom2.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  custom2.valueWaitTaskParams.devAddr = reinterpret_cast<void *>(0x3000);
  custom2.valueWaitTaskParams.value = 0x3333;

  UpdateContext ctx2{};
  ctx2.customParams = &custom2;
  EXPECT_FALSE(node.Update(ctx2));
}

// ==================== Node FusionFailReason Tests ====================

TEST_F(SkNodeTest, Node_FusionFailReasonManagement) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 500;
  task.type = ACL_MODEL_RI_TASK_EVENT_RESET;
  task.params.eventResetTaskParams.event = reinterpret_cast<aclrtEvent>(0x5000);
  task.params.eventResetTaskParams.eventFlag = 0;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_EVENT_RESET, 0, 0, INVALID_STREAM_ID,
                             INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::RESET_TYPE_NODE);

  node.SetFusionFailReason(ScopeProcessStatus::RESOURCE_INSUFFICIENT);
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::SCOPE_FUSE_PART);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetScopeProcessStatus(), ScopeProcessStatus::RESOURCE_INSUFFICIENT);

  node.SetFusionFailReason(DeadlockFailReason::NOTIFY_NOT_IN_GRAPH);
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::EXIST_DEADLOCK);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetDeadlockFailReason(), DeadlockFailReason::NOTIFY_NOT_IN_GRAPH);

  node.SetFusionFailReason(BindmapFailReason::FUNC_NOT_FOUND);
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::FUNC_NOT_FOUND);
}

// ==================== Node Stream and Index Tests ====================

TEST_F(SkNodeTest, Node_StreamAndIndexManagement) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 600;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.numBlocks = 8;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  // Constructor: (nodeIdxInStream, streamIdxInGraph, streamId, preNodeId)
  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 3, 2, 5, INVALID_TASK_ID);

  EXPECT_EQ(node.GetStreamId(), 5U);
  EXPECT_EQ(node.GetNodeIdxInStream(), 3U);
  EXPECT_EQ(node.GetStreamIdxInGraph(), 2U);

  EXPECT_EQ(node.GetPreNodeId(), INVALID_TASK_ID);
  node.SetPreNodeId(100);
  EXPECT_EQ(node.GetPreNodeId(), 100U);

  EXPECT_EQ(node.GetNextNodeId(), INVALID_TASK_ID);
  node.SetNextNodeId(200);
  EXPECT_EQ(node.GetNextNodeId(), 200U);
}

// ==================== KernelNode ScheMode Tests ====================

TEST_F(SkNodeTest, KernelNode_GetScheMode) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 700;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  bool scheMode = node.GetScheMode();
  EXPECT_FALSE(scheMode);
}

TEST_F(SkNodeTest, KernelNode_LaunchModeOverridesFunctionAndFallsBackWhenUnavailable) {
  sk::test::Model model;
  sk::test::KernelSpec spec;
  spec.scheMode = 1U;
  auto task = model.AddKernel(model.AddStream(), "batch_function", spec);
  SuperKernelKernelNode node(std::make_unique<aclmdlRITask>(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());
  // The task stub reports a valid OFF value until the attribute query fails.
  EXPECT_FALSE(node.GetScheMode());
  MOCKER(aclmdlRIKernelTaskGetAttribute).stubs().will(returnValue(ACL_ERROR_INVALID_PARAM));
  EXPECT_TRUE(node.GetScheMode());
  MOCKER(aclrtGetFunctionAttribute).stubs().will(returnValue(ACL_ERROR_INVALID_PARAM));
  EXPECT_FALSE(node.GetScheMode());
}

// ==================== KernelNode NumBlocks VecNum CubeNum Tests ====================

TEST_F(SkNodeTest, KernelNode_NumBlocksVecNumCubeNum) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 800;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.numBlocks = 16;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  node.nodeInfos.kernelInfos.numBlocks = 16;
  node.nodeInfos.kernelInfos.vecNum = 8;
  node.nodeInfos.kernelInfos.cubeNum = 4;

  EXPECT_EQ(node.GetNumBlocks(), 16U);
  EXPECT_EQ(node.GetVecNum(), 8U);
  EXPECT_EQ(node.GetCubeNum(), 4U);
}

// ==================== SuperKernelDefaultNode Tests ====================

TEST_F(SkNodeTest, DefaultNode_BasicOperations) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 900;
  task.type = ACL_MODEL_RI_TASK_DEFAULT;

  SuperKernelDefaultNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_DEFAULT, 0, 0, INVALID_STREAM_ID,
                              INVALID_TASK_ID);

  // InitNode returns true but logs that node cannot be fused
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  // InValidateNode fails for default node
  EXPECT_EQ(node.InValidateNode(), ACL_ERROR_FAILURE);

  aclmdlRITaskParams custom{};
  UpdateContext ctx{};
  ctx.customParams = &custom;
  // Update returns true (base class Update succeeds)
  EXPECT_TRUE(node.Update(ctx));
}

// ==================== Node Visit Status Tests ====================

TEST_F(SkNodeTest, Node_VisitStatusManagement) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 1000;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());

  EXPECT_FALSE(node.IsVisited());
  node.SetVisited(true);
  EXPECT_TRUE(node.IsVisited());
  node.SetVisited(false);
  EXPECT_FALSE(node.IsVisited());
}

// ==================== KernelInfosToJson Tests ====================

TEST_F(SkNodeTest, KernelInfosToJson_CoversBasicFields) {
  KernelInfos info;
  info.kernelType = SkKernelType::AIC_ONLY;
  info.numBlocks = 32;
  info.funcName = "test_kernel";
  info.vecNum = 8;
  info.cubeNum = 16;
  info.cap = 0x1234567890abcdef;

  Json json = KernelInfosToJson(info);
  EXPECT_EQ(json["kernelType"], "AIC_ONLY");
  EXPECT_EQ(json["numBlocks"], 32);
  EXPECT_EQ(json["funcName"], "test_kernel");
  EXPECT_EQ(json["cap"], "0x1234567890abcdef");
  EXPECT_EQ(json["isScheModeOn"], false);
  info.isScheModeOn = true;
  EXPECT_EQ(KernelInfosToJson(info)["isScheModeOn"], true);
  // vecNum and cubeNum are not included in KernelInfosToJson output
}

// ==================== SyncInfosToJson Tests ====================

TEST_F(SkNodeTest, SyncInfosToJson_CoversEventRecordAndWait) {
  SyncInfos syncInfo;
  syncInfo.eventId = 0x1234;
  syncInfo.memoryValue = 0x5678;

  Json recordJson = SyncInfosToJson(syncInfo, SkNodeType::NODE_MEMORY_WRITE);
  EXPECT_EQ(recordJson["eventId"], "0x1234");

  Json waitJson = SyncInfosToJson(syncInfo, SkNodeType::NODE_MEMORY_WAIT);
  EXPECT_EQ(waitJson["eventId"], "0x1234");
}

// ==================== InitSuperKernelBindMap Tests ====================

TEST_F(SkNodeTest, InitSuperKernelBindMap_NullBinHdlReturnsEmpty) {
  SkBindMap bindMap = InitSuperKernelBindMap(nullptr);
  EXPECT_TRUE(bindMap.empty());
}

TEST_F(SkNodeTest, InitSuperKernelBindMap_MetaNumZeroReturnsEmpty) {
  MOCKER(rtBinaryGetMetaNum).stubs().will(returnValue(0));
  aclrtBinHandle binHdl = reinterpret_cast<aclrtBinHandle>(0x9000);
  SkBindMap bindMap = InitSuperKernelBindMap(binHdl);
  EXPECT_TRUE(bindMap.empty());
}

// ==================== NodeInfosToJson Tests ====================

TEST_F(SkNodeTest, NodeInfosToJson_KernelNodeInfos) {
  NodeInfos nodeInfos;
  nodeInfos.kernelInfos.kernelType = SkKernelType::AIC_ONLY;
  nodeInfos.kernelInfos.kernelTypeInt = 1;
  nodeInfos.kernelInfos.numBlocks = 32;
  nodeInfos.kernelInfos.funcName = "test_kernel";
  nodeInfos.kernelInfos.vecNum = 8;
  nodeInfos.kernelInfos.cubeNum = 16;
  nodeInfos.kernelInfos.resolvedNum = 2;
  nodeInfos.kernelInfos.resolvedFuncs[0].funcAddr[0] = 0x1000;
  nodeInfos.kernelInfos.resolvedFuncs[0].funcAddr[1] = 0x2000;

  Json nodeInfosJson = NodeInfosToJson(nodeInfos, SkNodeType::NODE_KERNEL);

  EXPECT_TRUE(nodeInfosJson.contains("kernelInfos"));
  EXPECT_TRUE(nodeInfosJson["kernelInfos"].contains("kernelType"));
  EXPECT_EQ(nodeInfosJson["kernelInfos"]["kernelType"], "AIC_ONLY");
  EXPECT_EQ(nodeInfosJson["kernelInfos"]["numBlocks"], 32);
  EXPECT_EQ(nodeInfosJson["kernelInfos"]["funcName"], "test_kernel");
}

TEST_F(SkNodeTest, NodeInfosToJson_MemoryNodeInfos) {
  NodeInfos nodeInfos;
  nodeInfos.kernelInfos.kernelType = SkKernelType::DEFAULT;
  nodeInfos.syncInfos.eventId = 0x1234;
  nodeInfos.syncInfos.addrValue = reinterpret_cast<void *>(0x5678);
  nodeInfos.syncInfos.memoryValue = 0x9abc;
  nodeInfos.syncInfos.memoryWaitFlag = 7;

  Json nodeInfosJson = NodeInfosToJson(nodeInfos, SkNodeType::NODE_MEMORY_WRITE);

  EXPECT_TRUE(nodeInfosJson.contains("kernelInfos"));
  EXPECT_TRUE(nodeInfosJson.contains("syncInfos"));
  EXPECT_TRUE(nodeInfosJson["syncInfos"].contains("eventId"));
}

// ==================== KernelInfosToJson Extended Tests ====================

TEST_F(SkNodeTest, KernelInfosToJson_WithResolvedFuncs) {
  KernelInfos info;
  info.kernelType = SkKernelType::MIX_AIC_1_1;
  info.kernelTypeInt = 3;
  info.numBlocks = 64;
  info.funcName = "mixed_kernel";
  info.cap = 0xabcd;
  info.resolvedNum = 3;
  info.resolvedFuncs[0].funcAddr[0] = 0x1000;
  info.resolvedFuncs[0].funcAddr[1] = 0x2000;
  info.resolvedFuncs[0].prefetchCnt[0] = 10;
  info.resolvedFuncs[0].prefetchCnt[1] = 20;
  info.resolvedFuncs[0].funcOffset[0] = 0x50;
  info.resolvedFuncs[0].funcOffset[1] = 0x60;
  info.resolvedFuncs[0].symbolBind[0] = "GLOBAL";
  info.resolvedFuncs[0].symbolBind[1] = "WEAK";
  info.resolvedFuncs[1].funcAddr[0] = 0x3000;
  info.resolvedFuncs[1].funcAddr[1] = 0x4000;
  info.resolvedFuncs[2].funcAddr[0] = 0x5000;
  info.resolvedFuncs[2].funcAddr[1] = 0x6000;

  Json json = KernelInfosToJson(info);

  EXPECT_EQ(json["kernelType"], "MIX_1_1");
  EXPECT_EQ(json["kernelTypeInt"], 3);
  EXPECT_EQ(json["numBlocks"], 64);
  EXPECT_EQ(json["cap"], "0xabcd");
  EXPECT_EQ(json["resolvedNum"], 3);
  EXPECT_TRUE(json.contains("resolvedFuncs"));
  EXPECT_EQ(json["resolvedFuncs"].size(), 3);

  EXPECT_EQ(json["resolvedFuncs"][0]["funcAddr"][0], "0x1000");
  EXPECT_EQ(json["resolvedFuncs"][0]["funcAddr"][1], "0x2000");
  EXPECT_EQ(json["resolvedFuncs"][0]["prefetchCnt"][0], 10);
  EXPECT_EQ(json["resolvedFuncs"][0]["prefetchCnt"][1], 20);
  EXPECT_EQ(json["resolvedFuncs"][0]["funcOffset"][0], "0x50");
  EXPECT_EQ(json["resolvedFuncs"][0]["funcOffset"][1], "0x60");
  EXPECT_EQ(json["resolvedFuncs"][0]["symbolBind"][0], "GLOBAL");
  EXPECT_EQ(json["resolvedFuncs"][0]["symbolBind"][1], "WEAK");
}

TEST_F(SkNodeTest, KernelInfosToJson_WithTaskRatio) {
  KernelInfos info;
  info.kernelType = SkKernelType::MIX_AIC_1_2;
  info.kernelTypeInt = 4;
  info.taskRatio[0] = 5;
  info.taskRatio[1] = 10;

  Json json = KernelInfosToJson(info);

  EXPECT_EQ(json["kernelType"], "MIX_1_2");
  EXPECT_TRUE(json.contains("taskRatio"));
  EXPECT_EQ(json["taskRatio"].size(), 2);
  EXPECT_EQ(json["taskRatio"][0], 5);
  EXPECT_EQ(json["taskRatio"][1], 10);
}

TEST_F(SkNodeTest, KernelInfosToJson_WithSimtOpFlag) {
  KernelInfos info;
  info.funcName = "simt_kernel";
  info.isSimtOp = true;

  Json json = KernelInfosToJson(info);

  EXPECT_TRUE(json.contains("isSimtOp"));
  EXPECT_EQ(json["isSimtOp"], true);

  info.isSimtOp = false;
  json = KernelInfosToJson(info);
  EXPECT_TRUE(json.contains("isSimtOp"));
  EXPECT_EQ(json["isSimtOp"], false);
}

// ==================== SyncInfosToJson Extended Tests ====================

TEST_F(SkNodeTest, SyncInfosToJson_WithCorrespondingNodes) {
  SyncInfos syncInfo;
  syncInfo.eventId = 0x1234;
  syncInfo.addrValue = reinterpret_cast<void *>(0x5678);
  syncInfo.memoryValue = 0x9abc;
  syncInfo.memoryWaitFlag = 7;
  syncInfo.correspondingWaitNodeIds = {101, 102, 103};
  syncInfo.correspondingResetNodeIds = {201, 202};
  syncInfo.eventFlag = 0x55;
  syncInfo.eventTaskFlag = 1;

  Json notifyJson = SyncInfosToJson(syncInfo, SkNodeType::NODE_NOTIFY);

  EXPECT_EQ(notifyJson["eventId"], "0x1234");
  EXPECT_TRUE(notifyJson.contains("correspondingWaitNodeIds"));
  EXPECT_EQ(notifyJson["correspondingWaitNodeIds"].size(), 3);
  EXPECT_TRUE(notifyJson.contains("correspondingResetNodeIds"));
  EXPECT_EQ(notifyJson["correspondingResetNodeIds"].size(), 2);
  EXPECT_EQ(notifyJson["eventFlag"], "0x55");
  EXPECT_EQ(notifyJson["eventTaskFlag"], 1);
}

TEST_F(SkNodeTest, SyncInfosToJson_WaitNodeWithCorrespondingNotify) {
  SyncInfos syncInfo;
  syncInfo.eventId = 0x1234;
  syncInfo.correspondingNotifyNodeId = 100;
  syncInfo.addrValue = reinterpret_cast<void *>(0x5678);
  syncInfo.memoryValue = 0x9abc;
  syncInfo.memoryWaitFlag = 3;

  Json waitJson = SyncInfosToJson(syncInfo, SkNodeType::NODE_WAIT);

  EXPECT_EQ(waitJson["eventId"], "0x1234");
  EXPECT_TRUE(waitJson.contains("correspondingNotifyNodeId"));
  EXPECT_EQ(waitJson["correspondingNotifyNodeId"], 100);
  EXPECT_EQ(waitJson["memoryWaitFlag"], 3);
}

TEST_F(SkNodeTest, SyncInfosToJson_MemoryWaitNodeWithCorrespondingNotify) {
  SyncInfos syncInfo;
  syncInfo.eventId = 0x2222;
  syncInfo.correspondingNotifyNodeId = 200;
  syncInfo.addrValue = reinterpret_cast<void *>(0x3333);
  syncInfo.memoryValue = 0x4444;
  syncInfo.memoryWaitFlag = 5;

  Json memWaitJson = SyncInfosToJson(syncInfo, SkNodeType::NODE_MEMORY_WAIT);

  EXPECT_EQ(memWaitJson["eventId"], "0x2222");
  EXPECT_TRUE(memWaitJson.contains("correspondingNotifyNodeId"));
  EXPECT_EQ(memWaitJson["correspondingNotifyNodeId"], 200);
}

TEST_F(SkNodeTest, SyncInfosToJson_DefaultValuesFiltered) {
  SyncInfos syncInfo;
  syncInfo.eventId = 0x1234;
  syncInfo.addrValue = reinterpret_cast<void *>(0x5678);
  syncInfo.memoryValue = std::numeric_limits<uint64_t>::max();
  syncInfo.memoryWaitFlag = std::numeric_limits<uint32_t>::max();
  syncInfo.eventFlag = std::numeric_limits<uint32_t>::max();
  syncInfo.eventTaskFlag = std::numeric_limits<uint32_t>::max();
  syncInfo.correspondingWaitNodeIds = {};
  syncInfo.correspondingResetNodeIds = {};

  Json json = SyncInfosToJson(syncInfo, SkNodeType::NODE_NOTIFY);

  EXPECT_TRUE(json.contains("eventId"));
  EXPECT_TRUE(json.contains("addrValue"));
  EXPECT_FALSE(json.contains("memoryValue"));
  EXPECT_FALSE(json.contains("memoryWaitFlag"));
  EXPECT_FALSE(json.contains("eventFlag"));
  EXPECT_FALSE(json.contains("eventTaskFlag"));
  EXPECT_FALSE(json.contains("correspondingWaitNodeIds"));
  EXPECT_FALSE(json.contains("correspondingResetNodeIds"));
}

// ==================== KernelCapBits 结构体测试 ====================

TEST_F(SkNodeTest, KernelCapBits_DefaultValues) {
  KernelCapBits bits;
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableDcci);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, KernelCapBits_SetDisableDcci) {
  KernelCapBits bits;
  bits.disableDcci = true;
  EXPECT_TRUE(bits.disableDcci);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

// ==================== ParseKernelCapBits 函数测试 ====================

TEST_F(SkNodeTest, ParseKernelCapBits_AllBitsZero) {
  KernelCapBits bits = ParseKernelCapBits(0x0);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableDcci);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_Bit0Set) {
  KernelCapBits bits = ParseKernelCapBits(0x1);
  EXPECT_TRUE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableDcci);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_Bit1Set) {
  KernelCapBits bits = ParseKernelCapBits(0x2);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_TRUE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableDcci);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_Bit2Set_DisableDcci) {
  KernelCapBits bits = ParseKernelCapBits(0x4);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_TRUE(bits.disableDcci);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_Bit3Set_DisableScheMode) {
  KernelCapBits bits = ParseKernelCapBits(0x8);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableDcci);
  EXPECT_TRUE(bits.disableScheMode);
  EXPECT_FALSE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_Bit4Set_BlockDimScaleUp) {
  KernelCapBits bits = ParseKernelCapBits(0x10);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_FALSE(bits.disableDcci);
  EXPECT_FALSE(bits.disableScheMode);
  EXPECT_TRUE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_MultipleBitsSet) {
  KernelCapBits bits = ParseKernelCapBits(0x1F);
  EXPECT_TRUE(bits.earlyStartWaitFlag);
  EXPECT_TRUE(bits.earlyStartSetFlag);
  EXPECT_TRUE(bits.disableDcci);
  EXPECT_TRUE(bits.disableScheMode);
  EXPECT_TRUE(bits.blockDimScaleUp);
}

TEST_F(SkNodeTest, ParseKernelCapBits_OnlyDisableDcciAndDisableScheMode) {
  KernelCapBits bits = ParseKernelCapBits(0xC);
  EXPECT_FALSE(bits.earlyStartWaitFlag);
  EXPECT_FALSE(bits.earlyStartSetFlag);
  EXPECT_TRUE(bits.disableDcci);
  EXPECT_TRUE(bits.disableScheMode);
}

TEST_F(SkNodeTest, ParseKernelCapBits_LargeValue) {
  KernelCapBits bits = ParseKernelCapBits(0xFFFFFFFFFFFFFFFFULL);
  EXPECT_TRUE(bits.earlyStartWaitFlag);
  EXPECT_TRUE(bits.earlyStartSetFlag);
  EXPECT_TRUE(bits.disableDcci);
  EXPECT_TRUE(bits.disableScheMode);
  EXPECT_TRUE(bits.blockDimScaleUp);
}
