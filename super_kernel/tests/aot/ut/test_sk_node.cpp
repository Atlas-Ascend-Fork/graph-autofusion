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

namespace {
void SetSimtOpSupportCapability(SuperKernelOptionsManager &options, uint32_t value) {
  options.innerOptionMap[SkInnerOptionType::SIMT_OP_SUPPORT]->SetValue(value);
}

static const std::string &MaxLengthKernelName() {
  static const std::string name = [] {
    const std::string prefix = "regular_kernel_";
    return prefix + std::string(MAX_FUNC_NAME_LEN - 1U - prefix.size(), 'x');
  }();
  return name;
}

aclError FakeAclrtGetFunctionName_MaxLengthKernel(aclrtFuncHandle funcHandle, uint32_t maxLen, char *name) {
  (void)funcHandle;
  const std::string &functionName = MaxLengthKernelName();
  if (name == nullptr || maxLen <= functionName.size()) {
    return ACL_ERROR_INVALID_PARAM;
  }
  errno_t ret = memcpy_s(name, maxLen, functionName.c_str(), functionName.size() + 1U);
  return ret == EOK ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

aclError FakeAclrtGetFunctionNameIgnoredMix(aclrtFuncHandle funcHandle, uint32_t maxLen, char *name) {
  (void)funcHandle;
  const char *src = "IgnoredMix";
  return snprintf_s(name, maxLen, maxLen, "%s", src) < 0 ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionAttributeMix11(aclrtFuncHandle funcHandle, aclrtFuncAttribute attrType,
                                            int64_t *attrValue) {
  (void)funcHandle;
  if (attrValue == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_TYPE) {
    *attrValue = ACL_KERNEL_TYPE_MIX;
    return ACL_SUCCESS;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_RATIO) {
    *attrValue = 1;
    return ACL_SUCCESS;
  }
  *attrValue = 0;
  return ACL_SUCCESS;
}

aclError FakeAclrtFunctionGetBinaryForSkNodeCap(aclrtFuncHandle funcHandle, aclrtBinHandle *binHandle) {
  if (binHandle == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (funcHandle == reinterpret_cast<aclrtFuncHandle>(0x6101)) {
    *binHandle = reinterpret_cast<aclrtBinHandle>(0x5101);
  } else {
    *binHandle = reinterpret_cast<aclrtBinHandle>(0x5102);
  }
  return ACL_SUCCESS;
}

aclError FakeAclrtFunctionGetBinaryForBindmapReason(aclrtFuncHandle funcHandle, aclrtBinHandle *binHandle) {
  if (binHandle == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (funcHandle == reinterpret_cast<aclrtFuncHandle>(0x6103)) {
    *binHandle = reinterpret_cast<aclrtBinHandle>(0x5103);
  } else if (funcHandle == reinterpret_cast<aclrtFuncHandle>(0x6104)) {
    *binHandle = reinterpret_cast<aclrtBinHandle>(0x5104);
  } else if (funcHandle == reinterpret_cast<aclrtFuncHandle>(0x6105)) {
    *binHandle = reinterpret_cast<aclrtBinHandle>(0x5105);
  } else {
    *binHandle = reinterpret_cast<aclrtBinHandle>(funcHandle);
  }
  return ACL_SUCCESS;
}

int FakeRtGetBinBufferForNodeDump(void *binHdl, int addrType, void **buffer, uint32_t *size) {
  (void)binHdl;
  (void)addrType;
  static const char kBinData[] = "node-binary";
  if (buffer == nullptr || size == nullptr) {
    return -1;
  }
  *buffer = const_cast<char *>(kBinData);
  *size = sizeof(kBinData);
  return 0;
}

int FakeRtGetBinBufferFailureForNodeDump(void *binHdl, int addrType, void **buffer, uint32_t *size) {
  (void)binHdl;
  (void)addrType;
  if (buffer != nullptr) {
    *buffer = nullptr;
  }
  if (size != nullptr) {
    *size = 0;
  }
  return -1;
}

aclError FakeAclrtBinaryGetDevAddressForNodeDump(aclrtBinHandle binHdl, void **devAddr, size_t *devSize) {
  (void)binHdl;
  if (devAddr == nullptr || devSize == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *devAddr = reinterpret_cast<void *>(0xABC000);
  *devSize = 0x1000;
  return ACL_SUCCESS;
}

aclError FakeAclrtBinaryGetDevAddressFromHandleForNodeDump(aclrtBinHandle binHdl, void **devAddr, size_t *devSize) {
  *devAddr = reinterpret_cast<void *>(binHdl);
  *devSize = 0x1000;
  return ACL_SUCCESS;
}

aclError FakeAclrtBinaryGetDevAddressFailureForNodeDump(aclrtBinHandle binHdl, void **devAddr, size_t *devSize) {
  (void)binHdl;
  (void)devAddr;
  (void)devSize;
  return ACL_ERROR_FAILURE;
}

struct __attribute__((packed)) UtSkNodeSknlValuePayload {
  uint32_t res;
  SknlMapInfo info;
};

constexpr uint64_t UT_SK_NODE_BIN_DEV_ADDR = 0xABC000;
constexpr uint64_t UT_SK_NODE_AIC_GLOBAL_OFFSET = 0x100;
constexpr uint64_t UT_SK_NODE_AIV_GLOBAL_OFFSET = 0x200;

int FakeRtBinaryGetMetaNumTwoEntriesForSkNode(void *binHdl, int typeEnum, size_t *metaNum) {
  (void)binHdl;
  (void)typeEnum;
  if (metaNum == nullptr) {
    return -1;
  }
  *metaNum = 2;
  return 0;
}

void FillSkNodeBindPayloads(UtSkNodeSknlValuePayload (&payloads)[2], uint64_t aicCap, uint64_t aivCap) {
  payloads[0].info.cap = aicCap;
  payloads[0].info.globalFunc = reinterpret_cast<void *>(UT_SK_NODE_AIC_GLOBAL_OFFSET);
  payloads[0].info.sknlFunc[0] = reinterpret_cast<void *>(0x1000);
  payloads[0].info.sknlFunc[1] = reinterpret_cast<void *>(0x1100);
  payloads[0].info.sknlFunc[2] = reinterpret_cast<void *>(0x1200);
  payloads[0].info.sknlFunc[3] = reinterpret_cast<void *>(0x1300);

  payloads[1].info.cap = aivCap;
  payloads[1].info.globalFunc = reinterpret_cast<void *>(UT_SK_NODE_AIV_GLOBAL_OFFSET);
  payloads[1].info.sknlFunc[0] = reinterpret_cast<void *>(0x2000);
  payloads[1].info.sknlFunc[1] = reinterpret_cast<void *>(0x2100);
  payloads[1].info.sknlFunc[2] = reinterpret_cast<void *>(0x2200);
  payloads[1].info.sknlFunc[3] = reinterpret_cast<void *>(0x2300);
}

void CopySkNodeBindPayloads(void **dataList, size_t *sizeList, const UtSkNodeSknlValuePayload (&payloads)[2],
                            size_t metaNum) {
  for (size_t i = 0; i < metaNum && i < 2; ++i) {
    *static_cast<UtSkNodeSknlValuePayload *>(dataList[i]) = payloads[i];
    sizeList[i] = sizeof(UtSkNodeSknlValuePayload);
  }
}

int FakeRtBinaryGetMetaInfoSameCapForSkNode(void *binHdl, int typeEnum, size_t metaNum, void **dataList,
                                            size_t *sizeList) {
  (void)binHdl;
  (void)typeEnum;
  UtSkNodeSknlValuePayload payloads[2]{};
  FillSkNodeBindPayloads(payloads, 4, 4);
  CopySkNodeBindPayloads(dataList, sizeList, payloads, metaNum);
  return 0;
}

int FakeRtBinaryGetMetaInfoDifferentCapForSkNode(void *binHdl, int typeEnum, size_t metaNum, void **dataList,
                                                 size_t *sizeList) {
  (void)binHdl;
  (void)typeEnum;
  UtSkNodeSknlValuePayload payloads[2]{};
  FillSkNodeBindPayloads(payloads, 4, 8);
  CopySkNodeBindPayloads(dataList, sizeList, payloads, metaNum);
  return 0;
}

int FakeRtBinaryGetMetaInfoConflictForSkNode(void *binHdl, int typeEnum, size_t metaNum, void **dataList,
                                             size_t *sizeList) {
  (void)binHdl;
  (void)typeEnum;
  UtSkNodeSknlValuePayload payloads[2]{};
  FillSkNodeBindPayloads(payloads, 4, 4);
  payloads[1].info.globalFunc = reinterpret_cast<void *>(UT_SK_NODE_AIC_GLOBAL_OFFSET);
  payloads[1].info.sknlFunc[0] = reinterpret_cast<void *>(0x3000);
  CopySkNodeBindPayloads(dataList, sizeList, payloads, metaNum);
  return 0;
}

int FakeRtGetBinBufferEmptyForSkNode(void *binHdl, int addrType, void **buffer, uint32_t *size) {
  (void)binHdl;
  (void)addrType;
  if (buffer != nullptr) {
    *buffer = nullptr;
  }
  if (size != nullptr) {
    *size = 0;
  }
  return 0;
}

int FakeRtGetBinBufferForCompatCheck(void *binHdl, int addrType, void **buffer, uint32_t *size) {
  (void)binHdl;
  (void)addrType;
  static char data = 0;
  *buffer = &data;
  *size = 1;
  return 0;
}

int FakeRtGetBinBufferFailureForCompatCheck(void *binHdl, int addrType, void **buffer, uint32_t *size) {
  (void)binHdl;
  (void)addrType;
  (void)buffer;
  (void)size;
  return -1;
}

SkKernelArch FakeGetCurrentSkKernelArchDav9201() {
  return SkKernelArch::DAV_9201;
}

SkCompatModeResult FakeGetKernelCompatModeCompatible(const char *binAddr, size_t binSize, const std::string &funcName) {
  (void)binAddr;
  (void)binSize;
  (void)funcName;
  return SkCompatModeResult::COMPATIBLE;
}

SkCompatModeResult FakeGetKernelCompatModeUnknown(const char *binAddr, size_t binSize, const std::string &funcName) {
  (void)binAddr;
  (void)binSize;
  (void)funcName;
  return SkCompatModeResult::UNKNOWN;
}

aclError FakeAclrtBinaryGetDevAddressForSkNode(aclrtBinHandle binHdl, void **devAddr, size_t *devSize) {
  (void)binHdl;
  if (devAddr == nullptr || devSize == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *devAddr = reinterpret_cast<void *>(UT_SK_NODE_BIN_DEV_ADDR);
  *devSize = 0x10000;
  return ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionAddrForSkNode(aclrtFuncHandle funcHdl, void **addrAicore, void **addrAiv) {
  (void)funcHdl;
  if (addrAicore == nullptr || addrAiv == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *addrAicore = reinterpret_cast<void *>(UT_SK_NODE_BIN_DEV_ADDR + UT_SK_NODE_AIC_GLOBAL_OFFSET);
  *addrAiv = reinterpret_cast<void *>(UT_SK_NODE_BIN_DEV_ADDR + UT_SK_NODE_AIV_GLOBAL_OFFSET);
  return ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionAddrNotInBindMapForSkNode(aclrtFuncHandle funcHdl, void **addrAicore, void **addrAiv) {
  (void)funcHdl;
  if (addrAicore == nullptr || addrAiv == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *addrAicore = reinterpret_cast<void *>(UT_SK_NODE_BIN_DEV_ADDR + 0x300);
  *addrAiv = reinterpret_cast<void *>(UT_SK_NODE_BIN_DEV_ADDR + 0x400);
  return ACL_SUCCESS;
}

std::string MakeTmpDir(const std::string &suffix) {
  std::string dir = "/tmp/sk_node_ut_" + suffix + "_XXXXXX";
  EXPECT_NE(mkdtemp(dir.data()), nullptr);
  return dir;
}

void CheckMappedBinaries(const std::string &binDir, const std::set<std::string> &expectedNames) {
  std::ifstream mapping(binDir + "bin_map.txt");
  ASSERT_TRUE(mapping.is_open());
  std::set<std::string> names;
  std::string previousKey;
  std::string line;
  while (std::getline(mapping, line)) {
    const auto separator = line.find('\t');
    ASSERT_EQ(separator, 16U);
    const auto key = line.substr(0, separator);
    EXPECT_LT(previousKey, key);
    previousKey = key;
    EXPECT_TRUE(names.insert(line.substr(separator + 1)).second);
    std::ifstream binary(binDir + key + ".o", std::ios::binary);
    ASSERT_TRUE(binary.is_open());
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>(binary), std::istreambuf_iterator<char>()),
              std::string("node-binary", sizeof("node-binary")));
  }
  EXPECT_EQ(names, expectedNames);
}

}  // namespace

TEST_F(SkNodeTest, InValidateNode_SetsInvalidatedFlag) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 7;
  task.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  task.params.type = ACL_MODEL_RI_TASK_VALUE_WRITE;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_VALUE_WRITE, 0, 0, 0, INVALID_TASK_ID);
  node.SetNodeId(7);

  EXPECT_FALSE(node.IsInvalidated());
  EXPECT_EQ(node.InValidateNode(), ACL_SUCCESS);
  EXPECT_TRUE(node.IsInvalidated());
}

TEST_F(SkNodeTest, KernelUpdate_CustomParamsStoredSeparatelyForDump) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 8;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3008);
  task.params.kernelTaskParams.numBlocks = 1;

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  node.SetNodeId(8);
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
  ASSERT_TRUE(node.InitNode());

  int value = 0;
  aclmdlRITaskParams custom{};
  custom.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  custom.valueWriteTaskParams.devAddr = &value;
  custom.valueWriteTaskParams.value = 0x1234;

  UpdateContext ctx{};
  ctx.customParams = &custom;
  EXPECT_TRUE(node.Update(ctx));
  EXPECT_TRUE(node.IsUpdated());
  EXPECT_EQ(node.GetTaskParams().type, ACL_MODEL_RI_TASK_KERNEL);
  EXPECT_EQ(node.GetUpdateParams().type, ACL_MODEL_RI_TASK_VALUE_WRITE);
  EXPECT_EQ(node.GetUpdateParams().valueWriteTaskParams.devAddr, &value);
  EXPECT_EQ(node.GetUpdateParams().valueWriteTaskParams.value, 0x1234U);
}

TEST_F(SkNodeTest, KernelInitNode_StoresCopiedArgsAndPreservesOriginalParams) {
  for (auto argsType : {ACL_RT_KERNEL_ARGS_HOST_BUFFER, ACL_RT_KERNEL_ARGS_DEVICE_BUFFER, ACL_RT_KERNEL_ARGS_ARRAY}) {
    UtSkNodeRITaskInternal task{};
    task.type = ACL_MODEL_RI_TASK_KERNEL;
    task.params.type = ACL_MODEL_RI_TASK_KERNEL;
    char original[64]{};
    char copied[96]{};
    auto &params = task.params.kernelTaskParams;
    params.args = original;
    params.argsSize = sizeof(original);
    params.isHostArgs = 0;
    params.argsType = argsType;
    void *array[] = {original};
    if (argsType == ACL_RT_KERNEL_ARGS_HOST_BUFFER) {
      params.hostBuffer = {original, sizeof(original), nullptr, 0};
    } else if (argsType == ACL_RT_KERNEL_ARGS_DEVICE_BUFFER) {
      params.deviceBuffer = {original, sizeof(original)};
    } else {
      params.argsArray = array;
    }
    params.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3008);
    params.numBlocks = 1;
    SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
    void *copiedAddress = copied;
    size_t copiedSize = sizeof(copied);
    MOCKER(rtModelTaskCopyArgsDeviceBuffer)
        .expects(once())
        .with(eq(static_cast<rtTask_t>(&task)), outBoundP(&copiedAddress, sizeof(copiedAddress)),
              outBoundP(&copiedSize, sizeof(copiedSize)))
        .will(returnValue(RT_ERROR_NONE));
    MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
    MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
    MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
    ASSERT_TRUE(node.InitNode());
    EXPECT_EQ(node.GetNodeInfos().kernelInfos.devArgs, copiedAddress);
    EXPECT_EQ(node.GetNodeInfos().kernelInfos.devArgsSize, sizeof(copied));
    EXPECT_EQ(node.GetTaskParams().kernelTaskParams.args, original);
    EXPECT_EQ(node.GetTaskParams().kernelTaskParams.argsSize, sizeof(original));
    const auto &stored = node.GetTaskParams().kernelTaskParams;
    EXPECT_EQ(stored.argsType, argsType);
    if (argsType == ACL_RT_KERNEL_ARGS_HOST_BUFFER) {
      EXPECT_EQ(stored.hostBuffer.hostArgs, original);
      EXPECT_EQ(stored.hostBuffer.hostArgsSize, sizeof(original));
    } else if (argsType == ACL_RT_KERNEL_ARGS_DEVICE_BUFFER) {
      EXPECT_EQ(stored.deviceBuffer.deviceArgs, original);
      EXPECT_EQ(stored.deviceBuffer.deviceArgsSize, sizeof(original));
    } else {
      EXPECT_EQ(stored.argsArray, array);
    }
    GlobalMockObject::verify();
  }
}

TEST_F(SkNodeTest, KernelInitNode_AcceptsMaximumFunctionName) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 9;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3009);
  task.params.kernelTaskParams.numBlocks = 1;

  ASSERT_EQ(MaxLengthKernelName().size(), MAX_FUNC_NAME_LEN - 1U);
  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionName_MaxLengthKernel));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  ASSERT_TRUE(node.InitNode());
  EXPECT_EQ(node.nodeInfos.kernelInfos.funcName, MaxLengthKernelName());
}

TEST_F(SkNodeTest, KernelUpdate_LaunchInfoBuildsBatchAndDynUbufCfg) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 18;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3018);
  task.params.kernelTaskParams.numBlocks = 1;
  task.params.reserved0[0] = 0x12;
  task.params.reserved1[0] = 0x34;
  task.params.kernelTaskParams.rsv[0] = 0x56;

  aclrtLaunchKernelAttr originAttr{};
  originAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  originAttr.value.schemMode = 1;
  aclrtLaunchKernelCfg originCfg{};
  originCfg.attrs = &originAttr;
  originCfg.numAttrs = 1;
  task.params.kernelTaskParams.cfg = &originCfg;

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
  ASSERT_TRUE(node.InitNode());

  SkLaunchInfo launchInfo{};
  launchInfo.entryInfo.skEntryFunc = reinterpret_cast<aclrtFuncHandle>(0x4018);
  launchInfo.entryInfo.numBlocks = 2;
  ASSERT_TRUE(launchInfo.devArgs.Init(sizeof(SkDeviceEntryArgs)));
  launchInfo.devArgs.Get()->skHeader.totalSize = sizeof(SkDeviceEntryArgs);
  launchInfo.useSimtEntry = true;
  launchInfo.isScheModeOn = true;
  launchInfo.skMaxDcacheSize = 32768;
  SetFunctionAllocUbufSize(4096);

  UpdateContext ctx{};
  ctx.launchInfo = &launchInfo;
  EXPECT_TRUE(node.Update(ctx));

  const auto &params = node.GetUpdateParams();
  ASSERT_NE(params.kernelTaskParams.cfg, nullptr);
  ASSERT_EQ(params.kernelTaskParams.cfg->numAttrs, 2U);
  ASSERT_NE(params.kernelTaskParams.cfg->attrs, nullptr);
  EXPECT_EQ(params.kernelTaskParams.cfg->attrs[0].id, ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE);
  EXPECT_EQ(params.kernelTaskParams.cfg->attrs[0].value.schemMode, 1U);
  EXPECT_EQ(params.kernelTaskParams.cfg->attrs[1].id, ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE);
  EXPECT_EQ(params.kernelTaskParams.cfg->attrs[1].value.dynUBufSize, SK_TOTAL_UB_SIZE - 32768U - 4096U);
  EXPECT_EQ(params.reserved0[0], 0U);
  EXPECT_EQ(params.reserved1[0], 0);
  EXPECT_EQ(params.kernelTaskParams.rsv[0], 0U);
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.cfg, &originCfg);
  EXPECT_EQ(node.GetTaskParams().reserved0[0], 0x12U);
  EXPECT_EQ(node.GetTaskParams().reserved1[0], 0x34U);
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.rsv[0], 0x56U);
  EXPECT_EQ(task.params.reserved0[0], 0U);
  EXPECT_EQ(task.params.reserved1[0], 0U);
  EXPECT_EQ(task.params.kernelTaskParams.rsv[0], 0U);
  ASSERT_NE(task.params.kernelTaskParams.cfg, nullptr);
  EXPECT_EQ(task.params.kernelTaskParams.cfg->numAttrs, 2U);
}

TEST_F(SkNodeTest, KernelUpdate_LaunchInfoDoesNotInheritOriginParams) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 19;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.reserved0[0] = 0x12;
  task.params.reserved1[0] = 0x34;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3019);
  char originArgs[32]{};
  task.params.kernelTaskParams.argsType = ACL_RT_KERNEL_ARGS_DEVICE_BUFFER;
  task.params.kernelTaskParams.deviceBuffer = {originArgs, sizeof(originArgs)};
  task.params.kernelTaskParams.numBlocks = 1;
  task.params.kernelTaskParams.rsv[0] = 0x56;
  aclrtLaunchKernelAttr originAttr{};
  originAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  originAttr.value.schemMode = 0;
  aclrtLaunchKernelCfg originCfg{};
  originCfg.attrs = &originAttr;
  originCfg.numAttrs = 1;
  task.params.kernelTaskParams.cfg = &originCfg;

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
  ASSERT_TRUE(node.InitNode());

  SkLaunchInfo launchInfo{};
  launchInfo.entryInfo.skEntryFunc = reinterpret_cast<aclrtFuncHandle>(0x4019);
  launchInfo.entryInfo.numBlocks = 2;
  ASSERT_TRUE(launchInfo.devArgs.Init(sizeof(SkDeviceEntryArgs)));
  launchInfo.devArgs.Get()->skHeader.totalSize = sizeof(SkDeviceEntryArgs);

  UpdateContext ctx{};
  ctx.launchInfo = &launchInfo;
  EXPECT_TRUE(node.Update(ctx));

  const auto &params = node.GetUpdateParams();
  EXPECT_EQ(params.type, ACL_MODEL_RI_TASK_KERNEL);
  EXPECT_EQ(params.taskGrp, nullptr);
  EXPECT_EQ(params.opInfoPtr, nullptr);
  EXPECT_EQ(params.opInfoSize, 0U);
  EXPECT_EQ(params.kernelTaskParams.funcHandle, launchInfo.entryInfo.skEntryFunc);
  EXPECT_EQ(params.kernelTaskParams.argsType, ACL_RT_KERNEL_ARGS_HOST_BUFFER);
  EXPECT_EQ(params.kernelTaskParams.hostBuffer.hostArgs, launchInfo.devArgs.Get());
  EXPECT_EQ(params.kernelTaskParams.hostBuffer.hostArgsSize, sizeof(SkDeviceEntryArgs));
  EXPECT_EQ(params.kernelTaskParams.hostBuffer.placeHolderArray, nullptr);
  EXPECT_EQ(params.kernelTaskParams.hostBuffer.placeHolderNum, 0U);
  EXPECT_EQ(params.kernelTaskParams.numBlocks, launchInfo.entryInfo.numBlocks);
  EXPECT_EQ(params.kernelTaskParams.cfg, nullptr);
  EXPECT_EQ(params.reserved0[0], 0U);
  EXPECT_EQ(params.reserved1[0], 0);
  EXPECT_EQ(params.kernelTaskParams.rsv[0], 0U);
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.argsType, ACL_RT_KERNEL_ARGS_DEVICE_BUFFER);
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.deviceBuffer.deviceArgs, originArgs);
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.deviceBuffer.deviceArgsSize, sizeof(originArgs));
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.cfg, &originCfg);
  EXPECT_EQ(node.GetTaskParams().reserved0[0], 0x12U);
  EXPECT_EQ(node.GetTaskParams().reserved1[0], 0x34U);
  EXPECT_EQ(node.GetTaskParams().kernelTaskParams.rsv[0], 0x56U);
  EXPECT_EQ(task.params.reserved0[0], 0U);
  EXPECT_EQ(task.params.reserved1[0], 0U);
  EXPECT_EQ(task.params.kernelTaskParams.rsv[0], 0U);
  EXPECT_EQ(task.params.kernelTaskParams.cfg, params.kernelTaskParams.cfg);
  EXPECT_EQ(originAttr.value.schemMode, 0U);
}

TEST_F(SkNodeTest, MemoryUpdate_CustomParamsSyncTaskParamsForDump) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 9;
  task.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  task.params.type = ACL_MODEL_RI_TASK_VALUE_WAIT;

  SuperKernelMemoryNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_VALUE_WAIT, 0, 0, 0, INVALID_TASK_ID);
  node.SetNodeId(9);

  int value = 0;
  aclmdlRITaskParams custom{};
  custom.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  custom.valueWaitTaskParams.devAddr = &value;
  custom.valueWaitTaskParams.value = 0x5678;
  custom.valueWaitTaskParams.flag = 0x9;

  UpdateContext ctx{};
  ctx.customParams = &custom;
  EXPECT_TRUE(node.Update(ctx));
  EXPECT_TRUE(node.IsUpdated());
  EXPECT_EQ(node.GetTaskParams().type, ACL_MODEL_RI_TASK_VALUE_WAIT);
  EXPECT_EQ(node.GetTaskParams().valueWaitTaskParams.devAddr, &value);
  EXPECT_EQ(node.GetTaskParams().valueWaitTaskParams.value, 0x5678U);
  EXPECT_EQ(node.GetTaskParams().valueWaitTaskParams.flag, 0x9U);
}

TEST_F(SkNodeTest, KernelInitNode_BindmapEmptyReasonIsRecorded) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 10;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2000);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::BINDMAP_INIT_EMPTY);
}

TEST_F(SkNodeTest, KernelInitNode_RejectsCompatibilityModeMix11OnDav9201) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 16;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6106);
  task.params.kernelTaskParams.numBlocks = 6;

  MOCKER(GetCurrentSkKernelArch).stubs().will(invoke(FakeGetCurrentSkKernelArchDav9201));
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForCompatCheck));
  MOCKER(GetKernelCompatMode).stubs().will(invoke(FakeGetKernelCompatModeCompatible));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::MIX_COMPAT_UNSUPPORTED);
}

TEST_F(SkNodeTest, KernelInitNode_RecordsCompatibilityBinaryGetFailureOnDav9201) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 17;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6107);
  task.params.kernelTaskParams.numBlocks = 6;

  MOCKER(GetCurrentSkKernelArch).stubs().will(invoke(FakeGetCurrentSkKernelArchDav9201));
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferFailureForCompatCheck));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::MIX_COMPAT_BINARY_GET_FAILED);
}

TEST_F(SkNodeTest, KernelInitNode_RecordsCompatibilityCheckUnknownOnDav9201) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 18;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6108);
  task.params.kernelTaskParams.numBlocks = 6;

  MOCKER(GetCurrentSkKernelArch).stubs().will(invoke(FakeGetCurrentSkKernelArchDav9201));
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForCompatCheck));
  MOCKER(GetKernelCompatMode).stubs().will(invoke(FakeGetKernelCompatModeUnknown));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::MIX_COMPAT_CHECK_FAILED);
}

TEST_F(SkNodeTest, KernelInitNode_MixSplitFlagHonorsUbufLockIgnoreKernel) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 15;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2015);
  task.params.kernelTaskParams.numBlocks = 4;

  char ignoredMix[] = "IgnoredMix";
  char *ignoredMixKernels[] = {ignoredMix};
  aclskOption option{};
  option.optionType = aclskOptionType::UBUF_LOCK_IGNORE_KERNEL;
  option.ubufLockIgnoreKernel.ubufLockIgnoreKernelCnt = 1;
  option.ubufLockIgnoreKernel.ubufLockIgnoreKernel = ignoredMixKernels;
  SuperKernelOptionsManager opts;
  opts.SetOptOptionValue(&option);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameIgnoredMix));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::MIX_AIC_1_1);
  EXPECT_FALSE(node.nodeInfos.kernelInfos.needMixKernelSplit);
}

TEST_F(SkNodeTest, KernelInitNode_NullFuncHandleRecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 11;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = nullptr;
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::FUNCHDL_NULL);
}

TEST_F(SkNodeTest, SetupLaunchKernelCfg_IndependentAttrsDoNotRetainPreviousValues) {
  SuperKernelKernelNode node(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, 0, INVALID_STREAM_ID, INVALID_TASK_ID);
  SkLaunchInfo launchInfo{};
  launchInfo.entryInfo.skEntryFunc = reinterpret_cast<aclrtFuncHandle>(0x9000);
  launchInfo.skMaxDcacheSize = 32768;
  SetFunctionAllocUbufSize(4096);
  for (bool useSimtEntry : {true, false}) {
    for (bool scheModeOn : {true, false, true}) {
      launchInfo.useSimtEntry = useSimtEntry;
      launchInfo.isScheModeOn = scheModeOn;
      ASSERT_TRUE(node.SetupLaunchKernelCfg(launchInfo));
      ASSERT_EQ(node.launchKernelCfg_.numAttrs, static_cast<size_t>(useSimtEntry) + scheModeOn);
      if (scheModeOn) {
        EXPECT_EQ(node.launchKernelCfg_.attrs[0].id, ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE);
        EXPECT_EQ(node.launchKernelCfg_.attrs[0].value.schemMode, 1U);
      }
      if (useSimtEntry) {
        const auto &attr = node.launchKernelCfg_.attrs[scheModeOn ? 1 : 0];
        EXPECT_EQ(attr.id, ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE);
        EXPECT_EQ(attr.value.dynUBufSize, SK_TOTAL_UB_SIZE - 32768U - 4096U);
      }
    }
  }
}

TEST_F(SkNodeTest, KernelInitNode_RecordsConsistentCapInKernelInfos) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 13;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6101);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForSkNodeCap));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferEmptyForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.kernelInfos.cap, 4U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.bindmapFailReason, BindmapFailReason::NONE);
  EXPECT_EQ(node.nodeInfos.kernelInfos.resolvedNum, K_MAX_SPLIT_BIN_COUNT);
  EXPECT_EQ(node.nodeInfos.kernelInfos.resolvedFuncs[0].funcOffset[0], 0x1000U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.resolvedFuncs[0].funcOffset[1], 0x2000U);
}

TEST_F(SkNodeTest, KernelInitNode_InconsistentCapRecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 14;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6102);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForSkNodeCap));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoDifferentCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.kernelInfos.cap, 0U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.bindmapFailReason, BindmapFailReason::BINDMAP_CAP_INCONSISTENT);
  EXPECT_EQ(node.nodeInfos.kernelInfos.resolvedNum, 0U);
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::BINDMAP_CAP_INCONSISTENT);
}

TEST_F(SkNodeTest, KernelInitNode_BindmapEntryConflictRecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 16;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6103);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoConflictForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.kernelInfos.bindmapFailReason, BindmapFailReason::BINDMAP_ENTRY_CONFLICT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::BINDMAP_ENTRY_CONFLICT);
}

TEST_F(SkNodeTest, KernelInitNode_FunctionNotInBindmapRecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 17;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6104);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrNotInBindMapForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.kernelInfos.bindmapFailReason, BindmapFailReason::FUNC_NOT_FOUND);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::FUNC_NOT_FOUND);
}

TEST_F(SkNodeTest, KernelInitNode_BinHostAddrGetFailedRecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 18;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x6105);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferFailureForNodeDump));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.kernelInfos.bindmapFailReason, BindmapFailReason::BIN_HOST_ADDR_GET_FAILED);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::BIN_HOST_ADDR_GET_FAILED);
}

TEST_F(SkNodeTest, KernelInitNode_TaskGroupNotEmptyRecordsReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 12;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.taskGrp = reinterpret_cast<aclrtTaskGrp>(0x6000);
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2000);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::DYNAMIC_TASK_UNSUPPORT);
}

TEST_F(SkNodeTest, DumpKernelBinaries_DisabledLoggerSkipsWork) {
  SuperKernelGraph graph;
  EXPECT_TRUE(DumpKernelBinaries(graph, MakeTmpDir("disabled")));
}

TEST_F(SkNodeTest, DumpSingleKernelBinary_CoversSuccessAndFailurePaths) {
  KernelInfos kernelInfo;
  kernelInfo.binHdl = reinterpret_cast<aclrtBinHandle>(0x7000);
  kernelInfo.funcName = "kernel/name:with*chars";
  std::map<std::string, std::string> mappingEntries;

  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferFailureForNodeDump));
  EXPECT_FALSE(DumpSingleKernelBinary(kernelInfo, MakeTmpDir("bin_fail"), mappingEntries));
  GlobalMockObject::verify();

  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressFailureForNodeDump));
  EXPECT_FALSE(DumpSingleKernelBinary(kernelInfo, MakeTmpDir("dev_fail"), mappingEntries));
  GlobalMockObject::verify();

  std::string outDir = MakeTmpDir("bin_success");
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));
  EXPECT_TRUE(DumpSingleKernelBinary(kernelInfo, outDir, mappingEntries));
  EXPECT_TRUE(mappingEntries.empty());
}

TEST_F(SkNodeTest, DumpKernelBinaries_EnabledDumpsKernelAndEntryBinary) {
  SuperKernelGraph graph;
  auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  node->SetNodeId(13);
  node->SetNodeType(SkNodeType::NODE_KERNEL);
  node->nodeInfos.kernelInfos.binHdl = reinterpret_cast<aclrtBinHandle>(0x8000);
  node->nodeInfos.kernelInfos.funcName = "regular_kernel";
  graph.graphMap[13] = std::move(node);

  sk::logger::FileLogger::Instance().SetEnabled(true);
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));

  const std::string outDir = MakeTmpDir("short_names_only");
  ASSERT_TRUE(DumpKernelBinaries(graph, outDir));
  EXPECT_EQ(access((outDir + "/bin_files/regular_kernel_0xABC000.o").c_str(), F_OK), 0);
  EXPECT_NE(access((outDir + "/bin_files/bin_map.txt").c_str(), F_OK), 0);
}

TEST_F(SkNodeTest, DumpKernelBinaries_LongNamesUseStableHashesAndMapping) {
  SuperKernelGraph graph;
  const std::string longNameA(250, 'a');
  const std::string longNameB(250, 'b');
  auto addNode = [&graph](uint64_t nodeId, uintptr_t binHandle, const std::string &name) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
    node->SetNodeId(nodeId);
    node->SetNodeType(SkNodeType::NODE_KERNEL);
    node->nodeInfos.kernelInfos.binHdl = reinterpret_cast<aclrtBinHandle>(binHandle);
    node->nodeInfos.kernelInfos.funcName = name;
    graph.graphMap[nodeId] = std::move(node);
  };
  addNode(30, 0x8002, longNameB);
  addNode(10, 0x8000, "short_kernel");
  addNode(20, 0x8001, longNameA);
  addNode(40, 0x8001, "duplicate_binary");

  sk::logger::FileLogger::Instance().SetEnabled(true);
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));

  const std::string firstDir = MakeTmpDir("long_names_first");
  ASSERT_TRUE(DumpKernelBinaries(graph, firstDir));
  const std::string binDir = firstDir + "/bin_files/";
  EXPECT_EQ(access((binDir + "short_kernel_0xABC000.o").c_str(), F_OK), 0);
  const std::set<std::string> expectedNames{longNameA + "_0xABC000.o", longNameB + "_0xABC000.o"};
  CheckMappedBinaries(binDir, expectedNames);

  const std::string secondDir = MakeTmpDir("long_names_second");
  graph.graphMap[20]->nodeInfos.kernelInfos.funcName = longNameB;
  graph.graphMap[30]->nodeInfos.kernelInfos.funcName = longNameA;
  ASSERT_TRUE(DumpKernelBinaries(graph, secondDir));
  CheckMappedBinaries(secondDir + "/bin_files/", expectedNames);
  std::ifstream firstMapping(binDir + "bin_map.txt");
  std::ifstream secondMapping(secondDir + "/bin_files/bin_map.txt");
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(firstMapping), std::istreambuf_iterator<char>()),
            std::string(std::istreambuf_iterator<char>(secondMapping), std::istreambuf_iterator<char>()));
}

TEST_F(SkNodeTest, DumpSingleKernelBinary_FileNameBoundariesAndHashCollision) {
  KernelInfos kernelInfo;
  kernelInfo.binHdl = reinterpret_cast<aclrtBinHandle>(0x7001);
  std::map<std::string, std::string> mappingEntries;
  const std::string outDir = MakeTmpDir("dump_boundaries");

  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));

  kernelInfo.funcName = std::string(255 - std::string("_0xABC000.o").size(), 's');
  ASSERT_TRUE(DumpSingleKernelBinary(kernelInfo, outDir, mappingEntries));
  EXPECT_TRUE(mappingEntries.empty());
  EXPECT_EQ(access((outDir + "/" + kernelInfo.funcName + "_0xABC000.o").c_str(), F_OK), 0);

  kernelInfo.funcName.push_back('s');
  ASSERT_TRUE(DumpSingleKernelBinary(kernelInfo, outDir, mappingEntries));
  ASSERT_EQ(mappingEntries.size(), 1U);
  const std::string mappingKey = mappingEntries.begin()->first;
  EXPECT_EQ(access((outDir + "/" + mappingKey + ".o").c_str(), F_OK), 0);
  EXPECT_EQ(mappingEntries.begin()->second, kernelInfo.funcName + "_0xABC000.o");
  ASSERT_TRUE(DumpSingleKernelBinary(kernelInfo, outDir, mappingEntries));
  EXPECT_EQ(mappingEntries.size(), 1U);

  mappingEntries[mappingKey] = "another_kernel_0xABC000.o";
  const std::string collisionDir = MakeTmpDir("hash_collision");
  EXPECT_FALSE(DumpSingleKernelBinary(kernelInfo, collisionDir, mappingEntries));
  EXPECT_NE(access((collisionDir + "/" + mappingKey + ".o").c_str(), F_OK), 0);
  EXPECT_EQ(mappingEntries.at(mappingKey), "another_kernel_0xABC000.o");
}

TEST_F(SkNodeTest, DumpSingleKernelBinary_SameNameDifferentAddressesUseDifferentHashes) {
  KernelInfos kernelInfo;
  kernelInfo.funcName = std::string(250, 'a');
  kernelInfo.binHdl = reinterpret_cast<aclrtBinHandle>(0xABC000);
  std::map<std::string, std::string> mappingEntries;
  const std::string outDir = MakeTmpDir("hash_addresses");
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressFromHandleForNodeDump));

  ASSERT_TRUE(DumpSingleKernelBinary(kernelInfo, outDir, mappingEntries));
  kernelInfo.binHdl = reinterpret_cast<aclrtBinHandle>(0xABC001);
  ASSERT_TRUE(DumpSingleKernelBinary(kernelInfo, outDir, mappingEntries));
  ASSERT_EQ(mappingEntries.size(), 2U);
  std::set<std::string> names;
  for (const auto &entry : mappingEntries) {
    names.insert(entry.second);
    EXPECT_GT(std::filesystem::file_size(outDir + "/" + entry.first + ".o"), 0U);
  }
  EXPECT_EQ(names, (std::set<std::string>{kernelInfo.funcName + "_0xABC000.o", kernelInfo.funcName + "_0xABC001.o"}));
}

TEST_F(SkNodeTest, DumpKernelBinaries_ContinuesAfterSingleBinaryFailure) {
  SuperKernelGraph graph;
  sk::logger::FileLogger::Instance().SetEnabled(true);
  for (uint64_t id : {1U, 2U}) {
    auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
    node->SetNodeId(id);
    node->SetNodeType(SkNodeType::NODE_KERNEL);
    node->nodeInfos.kernelInfos.binHdl = reinterpret_cast<aclrtBinHandle>(0x8000 + id);
    node->nodeInfos.kernelInfos.funcName = "kernel_" + std::to_string(id);
    graph.graphMap[id] = std::move(node);
  }
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));
  const std::string outDir = MakeTmpDir("partial_dump");
  const std::string binDir = outDir + "/bin_files";
  ASSERT_TRUE(mkdir(binDir.c_str(), 0755) == 0 || errno == EEXIST);
  ASSERT_TRUE(mkdir((binDir + "/kernel_1_0xABC000.o").c_str(), 0755) == 0 || errno == EEXIST);
  EXPECT_TRUE(DumpKernelBinaries(graph, outDir));
  EXPECT_EQ(access((binDir + "/kernel_2_0xABC000.o").c_str(), F_OK), 0);
}

TEST_F(SkNodeTest, DumpKernelBinaries_DirectoryCreationFailureIsFatal) {
  SuperKernelGraph graph;
  sk::logger::FileLogger::Instance().SetEnabled(true);
  const std::string path = MakeTmpDir("blocked_dump") + "/file";
  ASSERT_TRUE(std::ofstream(path).is_open());
  EXPECT_FALSE(DumpKernelBinaries(graph, path));
}

TEST_F(SkNodeTest, DumpKernelBinaries_MappingWriteFailureIsNonFatal) {
  SuperKernelGraph graph;
  auto node = std::make_unique<SuperKernelKernelNode>(nullptr, ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  node->SetNodeId(13);
  node->SetNodeType(SkNodeType::NODE_KERNEL);
  node->nodeInfos.kernelInfos.binHdl = reinterpret_cast<aclrtBinHandle>(0x8000);
  node->nodeInfos.kernelInfos.funcName = std::string(250, 'a');
  graph.graphMap[13] = std::move(node);
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));
  sk::logger::FileLogger::Instance().SetEnabled(true);
  const std::string outDir = MakeTmpDir("mapping_failure");
  const std::string binDir = outDir + "/bin_files";
  ASSERT_TRUE(mkdir(binDir.c_str(), 0755) == 0 || errno == EEXIST);
  ASSERT_TRUE(mkdir((binDir + "/bin_map.txt.tmp").c_str(), 0755) == 0 || errno == EEXIST);

  EXPECT_TRUE(DumpKernelBinaries(graph, outDir));
  size_t mappedBinaries = 0;
  for (const auto &file : std::filesystem::directory_iterator(binDir)) {
    if (file.path().extension() == ".o" && file.path().stem().string().size() == 16U && file.file_size() > 0) {
      ++mappedBinaries;
    }
  }
  EXPECT_EQ(mappedBinaries, 1U);
  EXPECT_NE(access((binDir + "/bin_map.txt").c_str(), F_OK), 0);
}

class SkNodeScheModeTest : public SkNodeTest, public testing::WithParamInterface<std::tuple<uint64_t, bool>> {
 protected:
  static int GetMetaInfo(void *, int, size_t metaNum, void **dataList, size_t *sizeList) {
    UtSkNodeSknlValuePayload payloads[2]{};
    const uint64_t cap = std::get<0>(GetParam());
    FillSkNodeBindPayloads(payloads, cap, cap);
    CopySkNodeBindPayloads(dataList, sizeList, payloads, metaNum);
    return 0;
  }
};

TEST_P(SkNodeScheModeTest, KernelInitNode_OnlyDisableScheModeOverridesOriginalMode) {
  const uint64_t cap = std::get<0>(GetParam());
  const bool scheModeOn = std::get<1>(GetParam());
  UtSkNodeRITaskInternal task{};
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  // Bind maps are cached by binary handle; isolate each parameter combination.
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x9000 + cap * 2 + scheModeOn);
  task.params.kernelTaskParams.numBlocks = 4;
  aclrtLaunchKernelAttr scheModeAttr{};
  scheModeAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  scheModeAttr.value.schemMode = scheModeOn;
  aclrtLaunchKernelCfg launchCfg{&scheModeAttr, 1};
  task.params.kernelTaskParams.cfg = &launchCfg;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(GetMetaInfo));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferEmptyForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());
  ASSERT_TRUE(node.IsFusible());
  EXPECT_EQ(node.GetNodeInfos().kernelInfos.cap, cap);
  const bool expectedScheMode = scheModeOn && (cap == 0 || cap == 0x10);
  EXPECT_EQ(node.IsScheModeOn(), expectedScheMode);
  EXPECT_EQ(node.RequiresExactCoreMatch(), scheModeOn && cap == 0);
  EXPECT_EQ(scheModeAttr.value.schemMode, scheModeOn);
}

INSTANTIATE_TEST_SUITE_P(KernelCaps, SkNodeScheModeTest,
                         testing::Combine(testing::Values(0ULL, 0x8ULL, 0x10ULL, 0x18ULL), testing::Bool()));

TEST_F(SkNodeTest, KernelInfos_IsSimtOpFlag) {
  KernelInfos infos;
  infos.isSimtOp = true;
  EXPECT_TRUE(infos.isSimtOp);

  infos.isSimtOp = false;
  EXPECT_FALSE(infos.isSimtOp);
}

TEST_F(SkNodeTest, KernelInfos_FormatWithSimtFlag) {
  KernelInfos infos;
  infos.funcName = "test_kernel";
  infos.isSimtOp = true;
  std::string formatted = infos.Format();
  EXPECT_TRUE(formatted.find("isSimtOp:1") != std::string::npos);

  infos.isSimtOp = false;
  formatted = infos.Format();
  EXPECT_TRUE(formatted.find("isSimtOp") == std::string::npos);
}

TEST_F(SkNodeTest, SimtAivType_SimdOnly) {
  SetSimtAivType(1);
  uint32_t aivType = 0;
  int ret = rtFunctionGetMetaInfo(nullptr, RT_FUNCTION_TYPE_AIV_TYPE_FLAG, &aivType, sizeof(aivType));
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(aivType, 1);
}

TEST_F(SkNodeTest, SimtAivType_SimtVfOnly) {
  SetSimtAivType(3);
  uint32_t aivType = 0;
  int ret = rtFunctionGetMetaInfo(nullptr, RT_FUNCTION_TYPE_AIV_TYPE_FLAG, &aivType, sizeof(aivType));
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(aivType, 3);
}

TEST_F(SkNodeTest, SimtAivType_SimdSimtMix) {
  SetSimtAivType(4);
  uint32_t aivType = 0;
  int ret = rtFunctionGetMetaInfo(nullptr, RT_FUNCTION_TYPE_AIV_TYPE_FLAG, &aivType, sizeof(aivType));
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(aivType, 4);
}

TEST_F(SkNodeTest, BindmapFailReasonStrings_NewReasons) {
  EXPECT_STREQ(to_string(BindmapFailReason::BIN_DEV_ADDR_GET_FAILED), "BIN_DEV_ADDR_GET_FAILED");
  EXPECT_STREQ(to_string(BindmapFailReason::FUNC_ADDR_GET_FAILED), "FUNC_ADDR_GET_FAILED");
  EXPECT_STREQ(to_string(BindmapFailReason::BINDMAP_ENTRY_CONFLICT), "BINDMAP_ENTRY_CONFLICT");
  EXPECT_STREQ(to_string(BindmapFailReason::BINDMAP_CAP_INCONSISTENT), "BINDMAP_CAP_INCONSISTENT");
  EXPECT_STREQ(to_string(BindmapFailReason::BIN_HOST_ADDR_GET_FAILED), "BIN_HOST_ADDR_GET_FAILED");
}

TEST_F(SkNodeTest, FusionFailReasonInfo_BindmapNewReasons) {
  FusionFailReasonInfo info1(BindmapFailReason::BIN_DEV_ADDR_GET_FAILED);
  EXPECT_EQ(info1.GetBindmapFailReason(), BindmapFailReason::BIN_DEV_ADDR_GET_FAILED);
  std::string str1 = FusionFailReasonToStr(info1);
  EXPECT_EQ(str1, "OP_UNSUPPORT [BIN_DEV_ADDR_GET_FAILED]");

  FusionFailReasonInfo info2(BindmapFailReason::FUNC_ADDR_GET_FAILED);
  EXPECT_EQ(info2.GetBindmapFailReason(), BindmapFailReason::FUNC_ADDR_GET_FAILED);
  std::string str2 = FusionFailReasonToStr(info2);
  EXPECT_EQ(str2, "OP_UNSUPPORT [FUNC_ADDR_GET_FAILED]");

  info1.SetBindmapFailReason(BindmapFailReason::FUNC_ADDR_GET_FAILED);
  EXPECT_EQ(info1.GetBindmapFailReason(), BindmapFailReason::FUNC_ADDR_GET_FAILED);
}

TEST_F(SkNodeTest, FusionFailReasonToStr_NewKernelAttrFailed) {
  const char *str = to_string(FusionFailReason::KERNEL_ATTR_GET_FAILED);
  EXPECT_STREQ(str, "KERNEL_ATTR_GET_FAILED");
  FusionFailReasonInfo info(FusionFailReason::KERNEL_ATTR_GET_FAILED);
  EXPECT_EQ(FusionFailReasonToStr(info), "KERNEL_ATTR_GET_FAILED");
  EXPECT_NE(FusionFailReasonDetailToStr(info).find("Failed to get kernel attribute"), std::string::npos);
}

TEST_F(SkNodeTest, FusionFailReasonToStr_ExceedScopeMax) {
  const char *str = to_string(FusionFailReason::EXCEED_SCOPE_MAX);
  EXPECT_STREQ(str, "EXCEED_SCOPE_MAX");
  FusionFailReasonInfo info(FusionFailReason::EXCEED_SCOPE_MAX);
  EXPECT_EQ(FusionFailReasonToStr(info), "EXCEED_SCOPE_MAX");
  EXPECT_NE(FusionFailReasonDetailToStr(info).find("Exceeded maximum scope number limit"), std::string::npos);
}

aclError FakeAclrtBinaryGetDevAddressFailure(aclrtBinHandle binHdl, void **devAddr, size_t *devSize) {
  (void)binHdl;
  (void)devAddr;
  (void)devSize;
  return ACL_ERROR_FAILURE;
}

aclError FakeAclrtFunctionGetBinaryForBindmapBinDevAddrFail(aclrtFuncHandle funcHandle, aclrtBinHandle *binHandle) {
  (void)funcHandle;
  if (binHandle == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *binHandle = reinterpret_cast<aclrtBinHandle>(0x5100);
  return ACL_SUCCESS;
}

aclError FakeAclrtFunctionGetBinaryForBindmapFuncAddrFail(aclrtFuncHandle funcHandle, aclrtBinHandle *binHandle) {
  (void)funcHandle;
  if (binHandle == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *binHandle = reinterpret_cast<aclrtBinHandle>(0x5101);
  return ACL_SUCCESS;
}

TEST_F(SkNodeTest, KernelInitNode_BinaryDevAddrGetFailed_RecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 1100;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3100);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapBinDevAddrFail));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressFailure));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::BIN_DEV_ADDR_GET_FAILED);
}

aclError FakeAclrtGetFunctionAddrFailure(aclrtFuncHandle funcHdl, void **addrAicore, void **addrAiv) {
  (void)funcHdl;
  (void)addrAicore;
  (void)addrAiv;
  return ACL_ERROR_FAILURE;
}

TEST_F(SkNodeTest, KernelInitNode_FunctionAddrGetFailed_RecordsBindmapReason) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 1101;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3101);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapFuncAddrFail));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrFailure));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::OP_UNSUPPORT);
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::FUNC_ADDR_GET_FAILED);
}

aclError FakeAclrtGetFunctionAttributeKernelTypeFailure(aclrtFuncHandle funcHandle, aclrtFuncAttribute attrType,
                                                        int64_t *attrValue) {
  (void)funcHandle;
  (void)attrType;
  (void)attrValue;
  return ACL_ERROR_FAILURE;
}

TEST_F(SkNodeTest, KernelInitNode_KernelTypeGetFailed_RecordsKernelAttrFailed) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 1102;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3002);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeKernelTypeFailure));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_FALSE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::KERNEL_ATTR_GET_FAILED);
}

TEST_F(SkNodeTest, KernelInitNode_FunctionNameGetFailed_ReturnsFalse) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 1103;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x3003);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameFailure));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_FALSE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
}

// ==================== IdentifyAndHandleSimtKernel Tests ====================

aclError FakeAclrtGetFunctionAttributeAicOnly(aclrtFuncHandle funcHandle, aclrtFuncAttribute attrType,
                                              int64_t *attrValue) {
  (void)funcHandle;
  if (attrValue == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_TYPE) {
    *attrValue = ACL_KERNEL_TYPE_CUBE;
    return ACL_SUCCESS;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_RATIO) {
    *attrValue = 0;
    return ACL_SUCCESS;
  }
  *attrValue = 0;
  return ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionAttributeAivOnly(aclrtFuncHandle funcHandle, aclrtFuncAttribute attrType,
                                              int64_t *attrValue) {
  (void)funcHandle;
  if (attrValue == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_TYPE) {
    *attrValue = ACL_KERNEL_TYPE_VECTOR;
    return ACL_SUCCESS;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_RATIO) {
    *attrValue = 0;
    return ACL_SUCCESS;
  }
  *attrValue = 0;
  return ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionAttributeMixAic10(aclrtFuncHandle funcHandle, aclrtFuncAttribute attrType,
                                               int64_t *attrValue) {
  (void)funcHandle;
  if (attrValue == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_TYPE) {
    *attrValue = ACL_KERNEL_TYPE_MIX;
    return ACL_SUCCESS;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_RATIO) {
    *attrValue = 0;
    return ACL_SUCCESS;
  }
  *attrValue = 0;
  return ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionAttributeMix12(aclrtFuncHandle funcHandle, aclrtFuncAttribute attrType,
                                            int64_t *attrValue) {
  (void)funcHandle;
  if (attrValue == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_TYPE) {
    *attrValue = ACL_KERNEL_TYPE_MIX;
    return ACL_SUCCESS;
  }
  if (attrType == ACL_FUNC_ATTR_KERNEL_RATIO) {
    *attrValue = 2;
    return ACL_SUCCESS;
  }
  *attrValue = 0;
  return ACL_SUCCESS;
}

TEST_F(SkNodeTest, KernelInitNode_OddPureVecScheMode_RemainsFusibleForScopePlanning) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2013;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2013);
  task.params.kernelTaskParams.numBlocks = 45;

  aclrtLaunchKernelAttr scheModeAttr{};
  scheModeAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  scheModeAttr.value.schemMode = 1;
  aclrtLaunchKernelCfg launchCfg{&scheModeAttr, 1};
  task.params.kernelTaskParams.cfg = &launchCfg;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());
  EXPECT_TRUE(node.IsScheModeOn());
  EXPECT_EQ(node.GetCubeNum(), 0U);
  EXPECT_EQ(node.GetVecNum(), 45U);
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SkNodeTest, KernelInitNode_EvenPureVecScheMode_RemainsFusible) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2014;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2014);
  task.params.kernelTaskParams.numBlocks = 44;

  aclrtLaunchKernelAttr scheModeAttr{};
  scheModeAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  scheModeAttr.value.schemMode = 1;
  aclrtLaunchKernelCfg launchCfg{&scheModeAttr, 1};
  task.params.kernelTaskParams.cfg = &launchCfg;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  ASSERT_TRUE(node.InitNode());
  EXPECT_TRUE(node.IsScheModeOn());
  EXPECT_EQ(node.GetCubeNum(), 0U);
  EXPECT_EQ(node.GetVecNum(), 44U);
  EXPECT_TRUE(node.IsFusible());
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_NullOptions_SkipCheck) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2001;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2001);
  task.params.kernelTaskParams.numBlocks = 4;

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(nullptr));
  EXPECT_FALSE(node.nodeInfos.kernelInfos.isSimtOp);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_SimtOpSupportDisabled_SkipAnalysis) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2002;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2002);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 0);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_FALSE(node.nodeInfos.kernelInfos.isSimtOp);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_AicOnly_SkipCheck) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2003;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2003);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAicOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::AIC_ONLY);
  EXPECT_FALSE(node.nodeInfos.kernelInfos.isSimtOp);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_MixAic10_SkipCheck) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2004;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2004);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMixAic10));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::AIC_ONLY);
  EXPECT_FALSE(node.nodeInfos.kernelInfos.isSimtOp);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_AivOnly_NotSimtType) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2005;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2005);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(0);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::AIV_ONLY);
  EXPECT_FALSE(node.nodeInfos.kernelInfos.isSimtOp);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_AivOnly_SimtType3) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2006;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2006);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(3);
  SkUtSetAclrtFunctionAvailDynUbufSize(4096);
  SetFunctionAllocUbufSize(1024);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferEmptyForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::AIV_ONLY);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.isSimtOp);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasDynUbufSize);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasAllocUbufSize);
  EXPECT_EQ(node.nodeInfos.kernelInfos.dynUbufSize, 4096U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.allocUbufSize, 1024U);
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_AivOnly_SimtType4) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2007;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2007);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(4);
  SkUtSetAclrtFunctionAvailDynUbufSize(8192);
  SetFunctionAllocUbufSize(2048);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferEmptyForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::AIV_ONLY);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.isSimtOp);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasDynUbufSize);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasAllocUbufSize);
  EXPECT_EQ(node.nodeInfos.kernelInfos.dynUbufSize, 8192U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.allocUbufSize, 2048U);
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_Mix11_SimtType) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2008;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2008);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(3);
  SkUtSetAclrtFunctionAvailDynUbufSize(12288);
  SetFunctionAllocUbufSize(4096);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix11));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferEmptyForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::MIX_AIC_1_1);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.isSimtOp);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasDynUbufSize);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasAllocUbufSize);
  EXPECT_EQ(node.nodeInfos.kernelInfos.dynUbufSize, 12288U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.allocUbufSize, 4096U);
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_Mix12_SimtType) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2009;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2009);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(4);
  SkUtSetAclrtFunctionAvailDynUbufSize(16384);
  SetFunctionAllocUbufSize(8192);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeMix12));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferEmptyForSkNode));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_EQ(node.nodeInfos.kernelInfos.kernelType, SkKernelType::MIX_AIC_1_2);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.isSimtOp);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasDynUbufSize);
  EXPECT_TRUE(node.nodeInfos.kernelInfos.hasAllocUbufSize);
  EXPECT_EQ(node.nodeInfos.kernelInfos.dynUbufSize, 16384U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.allocUbufSize, 8192U);
  EXPECT_TRUE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::CAN_FUSE);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_DynUbufQueryFailed) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2010;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2010);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(3);
  SkUtSetAclrtFunctionGetAvailDynUbufPerBlockRet(ACL_ERROR_FAILURE);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_TRUE(node.nodeInfos.kernelInfos.isSimtOp);
  EXPECT_FALSE(node.nodeInfos.kernelInfos.hasDynUbufSize);
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::KERNEL_ATTR_GET_FAILED);
}

TEST_F(SkNodeTest, IdentifyAndHandleSimtKernel_AllocUbufQueryFailed) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 2011;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x2011);
  task.params.kernelTaskParams.numBlocks = 4;

  SuperKernelOptionsManager opts;
  opts.RegisterDefaultOptions();
  SetSimtOpSupportCapability(opts, 1);
  SetSimtAivType(3);
  SkUtSetAclrtFunctionAvailDynUbufSize(4096);
  SetRtFunctionGetMetaInfoRet(-1);

  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtGetFunctionAttribute).stubs().will(invoke(FakeAclrtGetFunctionAttributeAivOnly));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryNonNull));

  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode(&opts));
  EXPECT_TRUE(node.nodeInfos.kernelInfos.isSimtOp);
  EXPECT_FALSE(node.nodeInfos.kernelInfos.hasAllocUbufSize);
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReason(), FusionFailReason::KERNEL_ATTR_GET_FAILED);
}

TEST_F(SkNodeTest, BindMapRejectsOverflowBeforeMetadataCopy) {
  auto hugeCount = +[](void *, int, size_t *count) -> int {
    *count = std::numeric_limits<size_t>::max();
    return 0;
  };
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(hugeCount));
  MOCKER(rtBinaryGetMetaInfo).expects(never());
  EXPECT_TRUE(InitSuperKernelBindMap(reinterpret_cast<aclrtBinHandle>(0x9101)).empty());
}

TEST_F(SkNodeTest, BindMapReportsOriginalRuntimeError) {
  MOCKER(rtBinaryGetMetaNum).stubs().will(returnValue(-73));
  ut_log::LogBuffer::Instance().Clear();
  EXPECT_TRUE(InitSuperKernelBindMap(reinterpret_cast<aclrtBinHandle>(0x9102)).empty());
  EXPECT_NE(ut_log::LogBuffer::Instance().GetContent().find("ret=-73"), std::string::npos);
}

TEST_F(SkNodeTest, BindMapReportsMetadataCopyError) {
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(returnValue(-74));
  ut_log::LogBuffer::Instance().Clear();
  EXPECT_TRUE(InitSuperKernelBindMap(reinterpret_cast<aclrtBinHandle>(0x9103)).empty());
  EXPECT_NE(ut_log::LogBuffer::Instance().GetContent().find("ret=-74"), std::string::npos);
}

TEST_F(SkNodeTest, MixedKernelSecondCoreFailureKeepsNodeUnfusible) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 100;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x9104);
  task.params.kernelTaskParams.numBlocks = 4;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForSkNode));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump)).then(returnValue(-75));
  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.nodeInfos.kernelInfos.resolvedNum, 0U);
  EXPECT_EQ(node.nodeInfos.kernelInfos.bindmapFailReason, BindmapFailReason::BIN_HOST_ADDR_GET_FAILED);
}

TEST_F(SkNodeTest, FunctionOffsetAtCodeEndIsRejected) {
  UtSkNodeRITaskInternal task{};
  task.taskId = 100;
  task.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.type = ACL_MODEL_RI_TASK_KERNEL;
  task.params.kernelTaskParams.funcHandle = reinterpret_cast<aclrtFuncHandle>(0x9105);
  task.params.kernelTaskParams.numBlocks = 4;
  MOCKER(aclrtGetFunctionName).stubs().will(invoke(FakeAclrtGetFunctionNameRegular));
  MOCKER(aclrtFunctionGetBinary).stubs().will(invoke(FakeAclrtFunctionGetBinaryForBindmapReason));
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(FakeRtBinaryGetMetaNumTwoEntriesForSkNode));
  MOCKER(rtBinaryGetMetaInfo).stubs().will(invoke(FakeRtBinaryGetMetaInfoSameCapForSkNode));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));
  MOCKER(aclrtGetFunctionAddr).stubs().will(invoke(FakeAclrtGetFunctionAddrForSkNode));
  MOCKER(rtGetBinBuffer).expects(never());
  SuperKernelKernelNode node(MakeOriginTask(task), ACL_MODEL_RI_TASK_KERNEL, 0, 0, 0, INVALID_TASK_ID);
  EXPECT_TRUE(node.InitNode());
  EXPECT_FALSE(node.IsFusible());
  EXPECT_EQ(node.GetFusionFailReasonInfo().GetBindmapFailReason(), BindmapFailReason::INVALID_CODE_RANGE);
}

TEST_F(SkNodeTest, DumpSingleKernelBinaryReportsBufferedWriteFailure) {
  const std::string dir = MakeTmpDir("write_full");
  const std::string path = dir + "/write_full_0xABC000.o";
  ASSERT_EQ(symlink("/dev/full", path.c_str()), 0);
  MOCKER(rtGetBinBuffer).stubs().will(invoke(FakeRtGetBinBufferForNodeDump));
  MOCKER(aclrtBinaryGetDevAddress).stubs().will(invoke(FakeAclrtBinaryGetDevAddressForNodeDump));
  KernelInfos info;
  info.funcName = "write_full";
  std::map<std::string, std::string> mappingEntries;
  EXPECT_FALSE(DumpSingleKernelBinary(info, dir, mappingEntries));
  EXPECT_TRUE(mappingEntries.empty());
  unlink(path.c_str());
  rmdir(dir.c_str());
}

TEST_F(SkNodeTest, MetadataFailurePreservesModelOptimizationAndReasonReporting) {
  sk::test::Model model;
  auto badStream = model.AddStream();
  // The fixture reuses handles by name and GetSkBindMap caches even failed lookups across gtest iterations.
  static uint64_t nextBinaryId = 0U;
  auto badTask = model.AddKernel(badStream, "metadata_failure_" + std::to_string(nextBinaryId++));
  auto goodStream = model.AddStream();
  model.AddKernel(goodStream, "fusible_first");
  model.AddKernel(goodStream, "fusible_second");
  aclmdlRITaskParams params{};
  ASSERT_EQ(aclmdlRITaskGetParams(badTask, &params), ACL_SUCCESS);
  aclrtBinHandle badBinary = nullptr;
  ASSERT_EQ(aclrtFunctionGetBinary(params.kernelTaskParams.funcHandle, &badBinary), ACL_SUCCESS);
  auto secondBadTask = model.AddKernel(badStream, "metadata_failure_again");
  ASSERT_EQ(aclmdlRITaskSetParams(secondBadTask, &params), ACL_SUCCESS);
  MOCKER(rtBinaryGetMetaNum).expects(once()).with(eq(badBinary), any(), any()).will(returnValue(-73));
  auto count = +[](void *binary, int, size_t *num) -> int {
    *num = sk::test::BinaryMetadataCount(binary);
    return 0;
  };
  MOCKER(rtBinaryGetMetaNum).stubs().will(invoke(count));
  ut_log::LogBuffer::Instance().Clear();
  EXPECT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);
  EXPECT_EQ(model.SuccessfulUpdates(), 1U);
  const auto bad = model.Snapshot(badTask);
  EXPECT_FALSE(bad.disabled);
  EXPECT_EQ(bad.setParamsCount, 0U);
  bool fused = false;
  for (const auto &task : model.Tasks(goodStream)) {
    fused |= !task.disabled && task.function.find("sk_entry_") == 0;
  }
  EXPECT_TRUE(fused);
  const auto logs = ut_log::LogBuffer::Instance().GetContent();
  EXPECT_NE(logs.find("ret=-73"), std::string::npos);
  EXPECT_NE(logs.find("BINDMAP_INIT_EMPTY"), std::string::npos);
  EXPECT_NE(logs.find("Completed dumping fusion fail reasons"), std::string::npos);
  EXPECT_NE(logs.find("Dumping all task queues to JSON"), std::string::npos);
}
