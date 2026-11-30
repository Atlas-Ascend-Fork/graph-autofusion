/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>

#include "gtest/gtest.h"
#include "api_tiling_gen/api_tiling_gen_register.h"

namespace att {
namespace {

af::Status StubInvokeCode(const std::string &, const af::AscGraph &, const af::AscNodePtr &, std::string &code,
                          uint32_t) {
  code = "invoke";
  return af::SUCCESS;
}

af::Status StubImplCode(const std::string &, const af::AscGraph &, const af::AscNodePtr &, std::string &code,
                        uint32_t) {
  code = "impl";
  return af::SUCCESS;
}

af::Status StubHeadFiles(const std::string &, const af::AscGraph &, const af::AscNodePtr &, std::string &code,
                         uint32_t) {
  code = "headers";
  return af::SUCCESS;
}

class ApiTilingGenRegisterCoverageTest : public testing::Test {};

TEST_F(ApiTilingGenRegisterCoverageTest, UnknownOpTypeReturnsNullGenerators) {
  auto &registry = ApiTilingGenRegistry::Instance();
  EXPECT_EQ(registry.GetApiTilingGenImplFunc("Issue347UnknownOp"), nullptr);
  EXPECT_EQ(registry.GetApiTilingGenInvokeFunc("Issue347UnknownOp"), nullptr);
  EXPECT_EQ(registry.GetApiTilingGenHeadFiles("Issue347UnknownOp"), nullptr);
}

TEST_F(ApiTilingGenRegisterCoverageTest, RegisterAndLookupPreservesThreeGenerators) {
  // RegFunc 入参顺序与 struct 字段命名不一致：首参写入 invoke，次参写入 impl。
  const std::string op_type = "Issue347ApiTilingRegistryOp";
  ApiTilingGenRegister registration(op_type, StubInvokeCode, StubImplCode, StubHeadFiles);
  auto &registry = ApiTilingGenRegistry::Instance();
  auto impl = registry.GetApiTilingGenImplFunc(op_type);
  auto invoke = registry.GetApiTilingGenInvokeFunc(op_type);
  auto headers = registry.GetApiTilingGenHeadFiles(op_type);
  ASSERT_NE(impl, nullptr);
  ASSERT_NE(invoke, nullptr);
  ASSERT_NE(headers, nullptr);

  af::AscGraph graph("issue347_registry");
  af::AscNodePtr null_node;
  std::string code;
  EXPECT_EQ(invoke("TilingData", graph, null_node, code, 0U), af::SUCCESS);
  EXPECT_EQ(code, "invoke");
  EXPECT_EQ(impl("TilingData", graph, null_node, code, 1U), af::SUCCESS);
  EXPECT_EQ(code, "impl");
  EXPECT_EQ(headers("TilingData", graph, null_node, code, 2U), af::SUCCESS);
  EXPECT_EQ(code, "headers");
}

TEST_F(ApiTilingGenRegisterCoverageTest, LaterRegistrationOverwritesSameOpType) {
  const std::string op_type = "Issue347ApiTilingOverwriteOp";
  ApiTilingGenRegister first(op_type, StubInvokeCode, StubImplCode, StubHeadFiles);
  auto first_impl = ApiTilingGenRegistry::Instance().GetApiTilingGenImplFunc(op_type);
  ASSERT_NE(first_impl, nullptr);

  auto alt_impl = [](const std::string &, const af::AscGraph &, const af::AscNodePtr &, std::string &code,
                     uint32_t) -> af::Status {
    code = "alt-impl";
    return af::SUCCESS;
  };
  ApiTilingGenRegister second(op_type, StubInvokeCode, alt_impl, StubHeadFiles);
  auto impl = ApiTilingGenRegistry::Instance().GetApiTilingGenImplFunc(op_type);
  ASSERT_NE(impl, nullptr);
  af::AscGraph graph("overwrite");
  af::AscNodePtr null_node;
  std::string code;
  EXPECT_EQ(impl("TilingData", graph, null_node, code, 0U), af::SUCCESS);
  EXPECT_EQ(code, "alt-impl");
}

}  // namespace
}  // namespace att
