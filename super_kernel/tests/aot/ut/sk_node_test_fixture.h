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
#include "mockcpp/mockcpp.hpp"
#include <memory>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <sys/stat.h>
#include <unistd.h>
#include <bitset>
#include <limits>

#define private public
#define protected public
#include "sk_graph.h"
#include "sk_node.h"
#include "sk_common.h"
#include "sk_options_manager.h"
#include "ut_common_stubs.h"
#include "runtime/kernel.h"
#include "runtime/rt.h"
#include "securec.h"
#include "sk_lock_detector.h"
#include "super_kernel.h"
#include "model_fixture.h"
#include "model_fixture_internal.h"
#undef protected
#undef private

// Forward declaration for InitSuperKernelBindMap (defined in sk_dump_json.cpp)
SkBindMap InitSuperKernelBindMap(aclrtBinHandle binHdl);

class SkNodeTest : public testing::Test {
 protected:
  void SetUp() override {
    SkUtResetTestControls();
    sk::logger::FileLogger::Instance().SetEnabled(false);
  }

  void TearDown() override {
    GlobalMockObject::verify();
    sk::logger::FileLogger::Instance().SetEnabled(false);
    SkUtResetTestControls();
  }
};

namespace {

struct UtSkNodeRITaskInternal {
  uint32_t taskId;
  aclmdlRITaskType type;
  aclmdlRITaskParams params;
};

std::unique_ptr<aclmdlRITask> MakeOriginTask(UtSkNodeRITaskInternal &task) {
  return std::make_unique<aclmdlRITask>(reinterpret_cast<aclmdlRITask>(&task));
}

aclError FakeAclrtGetFunctionNameRegular(aclrtFuncHandle funcHandle, uint32_t maxLen, char *name) {
  (void)funcHandle;
  const char *src = "regular_kernel";
  return snprintf_s(name, maxLen, maxLen, "%s", src) < 0 ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

aclError FakeAclrtFunctionGetBinaryNonNull(aclrtFuncHandle funcHandle, aclrtBinHandle *binHandle) {
  (void)funcHandle;
  if (binHandle == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  *binHandle = reinterpret_cast<aclrtBinHandle>(0x5000);
  return ACL_SUCCESS;
}

aclError FakeAclrtGetFunctionNameFailure(aclrtFuncHandle funcHandle, uint32_t maxLen, char *name) {
  (void)funcHandle;
  (void)maxLen;
  (void)name;
  return ACL_ERROR_FAILURE;
}

}  // namespace
