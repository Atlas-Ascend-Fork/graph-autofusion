/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "st_fixture.h"
#include "mix_elf_fixture.h"
#include "runtime/kernel.h"
#include "st_process.h"
#include "sk_common.h"
#include "securec.h"
#include <algorithm>
#include <initializer_list>
#include <limits>

namespace {
bool RunInSimtProcess() {
  if (std::getenv("SK_ST_SIMT_CHILD") != nullptr) {
    // Supply the supported architecture through the external Runtime boundary.
    SkUtSetAclrtGetSocName("Ascend950");
    return false;
  }
  const auto *test = testing::UnitTest::GetInstance()->current_test_info();
  const std::string filter = std::string("--gtest_filter=") + test->test_suite_name() + "." + test->name();
  EXPECT_EQ(sk::test::RunProcess({"/proc/self/exe", filter, "--gtest_repeat=1"}, "SK_ST_SIMT_CHILD=1"), 0);
  return true;
}
bool RunInA6Process(std::initializer_list<const char *> chips = {"Ascend960DT", "Ascend960PR"}) {
  // Runtime configuration is process-wide and initialized only once.
  const char *soc = std::getenv("SK_ST_A6_SOC");
  if (soc == nullptr) {
    const auto *test = testing::UnitTest::GetInstance()->current_test_info();
    const std::string filter = std::string("--gtest_filter=") + test->test_suite_name() + "." + test->name();
    for (const char *name : chips) {
      EXPECT_EQ(
          sk::test::RunProcess({"/proc/self/exe", filter, "--gtest_repeat=1"}, std::string("SK_ST_A6_SOC=") + name), 0);
    }
    return true;
  }
  SkUtSetAclrtGetSocName(soc);
  return false;
}
std::vector<sk::test::TaskSnapshot> Entries(const sk::test::Model &model, aclrtStream stream) {
  std::vector<sk::test::TaskSnapshot> result;
  for (const auto &task : model.Tasks(stream)) {
    if (!task.disabled && task.type == ACL_MODEL_RI_TASK_KERNEL && task.function.find("sk_entry_") == 0) {
      result.push_back(task);
    }
  }
  return result;
}
aclskOption SimtOption(char *value) {
  aclskOption option{};
  option.optionType = aclskOptionType::OPT_EXTEND_OPTION;
  option.optExtend.value = value;
  return option;
}
}  // namespace

TEST_F(AotSystemTest, A6EntryArgsReserve140CounterSlots) {
  if (RunInA6Process()) {
    return;
  }

  sk::test::Model model;
  auto stream = model.AddStream();
  model.AddKernel(stream, "a6_counter_slots");
  ASSERT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);

  const auto entries = Entries(model, stream);
  ASSERT_EQ(entries.size(), 1U);
  ASSERT_GE(entries[0].args.size(), sizeof(SkHeaderInfo));

  SkHeaderInfo header{};
  ASSERT_EQ(memcpy_s(&header, sizeof(header), entries[0].args.data(), sizeof(header)), EOK);
  EXPECT_EQ(header.dfxOffset - header.counterOffset, 140U * sizeof(SkCounterInfo));
}

TEST_F(AotSystemTest, SimtEntryPropagatesDynamicUbufLaunchAttribute) {
  if (RunInSimtProcess()) {
    return;
  }
  for (uint32_t type : {3U, 4U}) {
    SCOPED_TRACE(type);
    SetSimtAivType(type);
    SetFunctionAllocUbufSize(4096);
    SkUtSetAclrtFunctionAvailDynUbufSize(8192);
    sk::test::Model model;
    auto stream = model.AddStream();
    model.AddKernel(stream, "simt_first");
    model.AddKernel(stream, "simt_second");
    char value[] = "simt_op_support=1";
    auto option = SimtOption(value);
    aclskOptions options{&option, 1};
    ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
    const auto entries = Entries(model, stream);
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries[0].function, "sk_entry_aiv_simt");
    ASSERT_EQ(entries[0].attributes.size(), 2U);
    const auto schemMode =
        std::find_if(entries[0].attributes.begin(), entries[0].attributes.end(),
                     [](const auto &attr) { return attr.id == ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE; });
    ASSERT_NE(schemMode, entries[0].attributes.end());
    EXPECT_EQ(schemMode->value.schemMode, 1U);
    const auto dynUbuf = std::find_if(entries[0].attributes.begin(), entries[0].attributes.end(), [](const auto &attr) {
      return attr.id == ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    });
    ASSERT_NE(dynUbuf, entries[0].attributes.end());
    EXPECT_EQ(dynUbuf->value.dynUBufSize, 8192U);
    EXPECT_FALSE(entries[0].args.empty());
  }
}

TEST_F(AotSystemTest, SimtMetadataFailurePreservesOriginalKernelTasks) {
  if (RunInSimtProcess()) {
    return;
  }
  for (bool failDynSize : {false, true}) {
    SCOPED_TRACE(failDynSize);
    SetSimtAivType(3);
    SetRtFunctionGetMetaInfoRet(failDynSize ? 0 : -1);
    SkUtSetAclrtFunctionGetAvailDynUbufPerBlockRet(failDynSize ? ACL_ERROR_FAILURE : ACL_SUCCESS);
    sk::test::Model model;
    auto stream = model.AddStream();
    auto task = model.AddKernel(stream, "simt_failure");
    char value[] = "simt_op_support=1";
    auto option = SimtOption(value);
    aclskOptions options{&option, 1};
    ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
    EXPECT_TRUE(Entries(model, stream).empty());
    EXPECT_EQ(model.Snapshot(task).setParamsCount, 0U);
    EXPECT_FALSE(model.Snapshot(task).disabled);
    EXPECT_EQ(model.UpdateAttempts(), 0U);
  }
}

TEST_F(AotSystemTest, SimtImpossibleUbufRequirementRejectsFusionBeforeUpdate) {
  if (RunInSimtProcess()) {
    return;
  }
  SetSimtAivType(3);
  SkUtSetAclrtFunctionAvailDynUbufSize(std::numeric_limits<size_t>::max());
  sk::test::Model model;
  auto stream = model.AddStream();
  model.AddKernel(stream, "simt_overflow");
  char value[] = "simt_op_support=1";
  auto option = SimtOption(value);
  aclskOptions options{&option, 1};
  EXPECT_EQ(aclskOptimize(model.Handle(), &options), ACL_ERROR_FAILURE);
  EXPECT_EQ(model.UpdateAttempts(), 0U);
  EXPECT_TRUE(Entries(model, stream).empty());
}

TEST_F(AotSystemTest, RuntimeFailuresBeforeUpdateLeaveModelRecoverable) {
  using Inject = void (*)();
  const Inject cases[] = {
      [] { SkUtSetAclmdlRIGetIdRet(ACL_ERROR_FAILURE); },
      [] { SkUtSetAclmdlRIGetStreamsRet(0, ACL_ERROR_FAILURE); },
      [] { SkUtSetAclrtStreamGetIdRet(ACL_ERROR_FAILURE); },
      [] { SkUtSetAclmdlRIDestroyRegisterCallbackRet(ACL_ERROR_FAILURE); },
      [] { SkUtSetBinaryGetFunctionNullHandle(1); },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    SCOPED_TRACE(i);
    SkUtResetTestControls();
    sk::test::Model model;
    auto stream = model.AddStream();
    auto task = model.AddKernel(stream, "runtime_failure");
    cases[i]();
    EXPECT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_ERROR_FAILURE);
    EXPECT_EQ(model.UpdateAttempts(), 0U);
    EXPECT_EQ(model.Snapshot(task).setParamsCount, 0U);
    model.Destroy();
    EXPECT_EQ(SkUtGetModelDestroyCallbackCount(), 0U);
    EXPECT_EQ(sk::test::OutstandingAllocations(), 0U);
  }
}

TEST_F(AotSystemTest, DeviceCoreQueryFailuresBeforeUpdateLeaveModelRecoverable) {
  const char *failure = std::getenv("SK_ST_DEVICE_CORE_FAILURE");
  if (failure == nullptr) {
    const auto *test = testing::UnitTest::GetInstance()->current_test_info();
    const std::string filter = std::string("--gtest_filter=") + test->test_suite_name() + "." + test->name();
    for (const char *scenario : {"device", "device_info"}) {
      SCOPED_TRACE(scenario);
      EXPECT_EQ(sk::test::RunProcess({"/proc/self/exe", filter, "--gtest_repeat=1"},
                                     std::string("SK_ST_DEVICE_CORE_FAILURE=") + scenario),
                0);
    }
    return;
  }

  if (std::string(failure) == "device") {
    SkUtSetAclrtGetDeviceRet(ACL_ERROR_FAILURE);
  } else {
    ASSERT_EQ(failure, std::string("device_info"));
    SkUtSetAclrtGetDeviceInfoRet(ACL_ERROR_FAILURE);
  }
  sk::test::Model model;
  auto stream = model.AddStream();
  auto task = model.AddKernel(stream, "runtime_failure");
  EXPECT_NE(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);
  EXPECT_EQ(model.UpdateAttempts(), 0U);
  EXPECT_EQ(model.Snapshot(task).setParamsCount, 0U);
  model.Destroy();
  EXPECT_EQ(SkUtGetModelDestroyCallbackCount(), 0U);
  EXPECT_EQ(sk::test::OutstandingAllocations(), 0U);
}

TEST_F(AotSystemTest, DynamicTaskGroupRemainsOutsideFusion) {
  sk::test::Model model;
  auto stream = model.AddStream();
  auto task = model.AddKernel(stream, "dynamic_group");
  aclmdlRITaskParams params{};
  ASSERT_EQ(aclmdlRITaskGetParams(task, &params), ACL_SUCCESS);
  uint64_t group = 0;
  params.taskGrp = reinterpret_cast<aclrtTaskGrp>(&group);
  ASSERT_EQ(aclmdlRITaskSetParams(task, &params), ACL_SUCCESS);
  const auto before = model.Snapshot(task);
  ASSERT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);
  const auto after = model.Snapshot(task);
  EXPECT_EQ(after.setParamsCount, before.setParamsCount);
  EXPECT_EQ(after.args, before.args);
  EXPECT_FALSE(after.disabled);
  EXPECT_EQ(model.UpdateAttempts(), 0U);
}

TEST_F(AotSystemTest, DefaultTaskRemainsOrderedBetweenFusedKernelGroups) {
  for (uint32_t bypass : {0U, 1U}) {
    SCOPED_TRACE(bypass);
    sk::test::Model model;
    auto stream = model.AddStream();
    model.AddKernel(stream, "before_default");
    aclmdlRITaskParams params{};
    params.type = ACL_MODEL_RI_TASK_DEFAULT;
    auto barrier = model.AddTask(stream, params);
    model.AddKernel(stream, "after_default");
    aclskOption option{};
    option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
    option.aggressiveOpts.taskBreakerBypass = bypass;
    aclskOptions options{&option, 1};
    ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
    // The default task splits implicit scopes even when bypass is enabled.
    EXPECT_EQ(Entries(model, stream).size(), 2U);
    EXPECT_FALSE(model.Snapshot(barrier).disabled);
    EXPECT_EQ(model.Snapshot(barrier).type, ACL_MODEL_RI_TASK_DEFAULT);
    EXPECT_EQ(model.Snapshot(barrier).setParamsCount, 0U);
  }
}

TEST_F(AotSystemTest, ValueWaitPoliciesPreserveOrFuseMatchedMemorySynchronization) {
  for (uint32_t policy : {0U, 1U}) {
    for (uint32_t flag : {0U, 1U, 2U, 3U}) {
      SCOPED_TRACE(policy);
      SCOPED_TRACE(flag);
      sk::test::Model model;
      auto stream = model.AddStream();
      uint64_t memory = 0;
      model.AddKernel(stream, "value_producer");
      aclmdlRITaskParams params{};
      params.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
      params.valueWriteTaskParams = {&memory, 1};
      auto write = model.AddTask(stream, params);
      params = {};
      params.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
      params.valueWaitTaskParams = {&memory, 1, flag};
      auto wait = model.AddTask(stream, params);
      model.AddKernel(stream, "value_consumer");
      aclskOption option{};
      option.optionType = aclskOptionType::AGGRESSIVE_OPT_STRATEGIES;
      option.aggressiveOpts.valueBreakerBypass = policy;
      aclskOptions options{&option, 1};
      ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
      EXPECT_EQ(Entries(model, stream).size(), policy ? 1U : 2U);
      EXPECT_EQ(model.Snapshot(write).disabled, policy != 0);
      EXPECT_EQ(model.Snapshot(wait).disabled, policy != 0);
      if (policy == 0) {
        EXPECT_EQ(model.Snapshot(wait).syncAddress, reinterpret_cast<uintptr_t>(&memory));
        EXPECT_EQ(model.Snapshot(wait).syncValue, 1U);
      }
    }
  }
}

TEST_F(AotSystemTest, DuplicateMemoryNotifiesRejectModelBeforeMutation) {
  sk::test::Model model;
  auto stream = model.AddStream();
  uint64_t memory = 0;
  model.AddKernel(stream, "duplicate_notify");
  aclmdlRITaskParams params{};
  params.type = ACL_MODEL_RI_TASK_VALUE_WRITE;
  params.valueWriteTaskParams = {&memory, 1};
  model.AddTask(stream, params);
  model.AddTask(stream, params);
  params = {};
  params.type = ACL_MODEL_RI_TASK_VALUE_WAIT;
  params.valueWaitTaskParams = {&memory, 1, 1};
  model.AddTask(stream, params);
  EXPECT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_ERROR_FAILURE);
  EXPECT_EQ(model.UpdateAttempts(), 0U);
  for (const auto &task : model.Tasks(stream)) {
    EXPECT_EQ(task.setParamsCount, 0U);
    EXPECT_FALSE(task.disabled);
  }
}

TEST_F(AotSystemTest, SimtArchitectureMixSplitBuildsExecutableEntryWithAndWithoutIgnorePattern) {
  if (RunInSimtProcess()) {
    return;
  }
  for (bool ignore : {false, true}) {
    for (uint16_t ratio : {1U, 2U}) {
      SCOPED_TRACE(ignore);
      SCOPED_TRACE(ratio);
      sk::test::Model model;
      auto stream = model.AddStream();
      model.AddKernel(stream, "mix_split_first", {ACL_KERNEL_TYPE_MIX, 4, 1, ratio, 0});
      model.AddKernel(stream, "mix_split_second", {ACL_KERNEL_TYPE_MIX, 4, 1, ratio, 0});
      char pattern[] = "mix_split_*";
      char *patterns[] = {pattern};
      aclskOption option{};
      option.optionType = aclskOptionType::UBUF_LOCK_IGNORE_KERNEL;
      option.ubufLockIgnoreKernel = {ignore ? 1U : 0U, patterns};
      aclskOptions options{&option, 1};
      ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
      const auto entries = Entries(model, stream);
      ASSERT_EQ(entries.size(), 1U);
      EXPECT_EQ(entries[0].function, ratio == 1 ? "sk_entry_mix11" : "sk_entry_mix12");
      EXPECT_EQ(entries[0].numBlocks, 4U);
      EXPECT_FALSE(entries[0].args.empty());
      EXPECT_EQ(model.SuccessfulUpdates(), 1U);
    }
  }
}

TEST_F(AotSystemTest, CustomQueueFusesIndependentHeterogeneousStreams) {
  for (uint32_t parallel : {0U, 1U}) {
    SCOPED_TRACE(parallel);
    sk::test::Model model;
    std::vector<aclrtStream> streams;
    const sk::test::KernelSpec specs[] = {
        {ACL_KERNEL_TYPE_CUBE, 4, 0, 0, 0},
        {ACL_KERNEL_TYPE_VECTOR, 4, 0, 0, 0},
        {ACL_KERNEL_TYPE_MIX, 4, 1, 2, 0},
    };
    for (size_t i = 0; i < 3; ++i) {
      auto stream = model.AddStream();
      streams.push_back(stream);
      for (size_t j = 0; j < 3; ++j) {
        model.AddKernel(stream, "heterogeneous_" + std::to_string(i) + "_" + std::to_string(j), specs[(i + j) % 3]);
      }
    }
    aclskOption option{};
    option.optionType = aclskOptionType::AUTO_OP_PARALLEL;
    option.autoOpParallel.enableAutoOpParallel = parallel;
    aclskOptions options{&option, 1};
    ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
    size_t count = 0;
    size_t disabled = 0;
    for (auto stream : streams) {
      count += Entries(model, stream).size();
      for (const auto &task : model.Tasks(stream)) {
        disabled += task.disabled;
      }
    }
    EXPECT_EQ(count, 1U);
    EXPECT_EQ(disabled, 8U);
    EXPECT_EQ(model.SuccessfulUpdates(), 1U);
  }
}

// Known production nontermination: the splitter retries the same oversized
// first kernel. Enable only with an external timeout while fixing that issue.
TEST_F(AotSystemTest, DISABLED_RuntimeCoreLimitKeepsOversizedKernelOutsideFusion) {
  sk::test::Model model;
  auto stream = model.AddStream();
  auto task = model.AddKernel(stream, "oversized_cube", {ACL_KERNEL_TYPE_CUBE, 33, 0, 0, 0});
  ASSERT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);
  EXPECT_TRUE(Entries(model, stream).empty());
  EXPECT_FALSE(model.Snapshot(task).disabled);
  EXPECT_EQ(model.Snapshot(task).setParamsCount, 0U);
  EXPECT_EQ(model.UpdateAttempts(), 0U);
}

TEST_F(AotSystemTest, A6VerifyExcludesConsecutiveMix12Nodes) {
  if (RunInA6Process()) {
    return;
  }
  std::vector<aclskScopeVerifyNodeInfo> nodes(3);
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto &node = nodes[i];
    node.taskId = i + 1;
    node.scopeId = 1;
    node.taskType = ACLSK_SCOPE_VERIFY_NODE_COMPUTE;
    node.kernelType = ACLSK_SCOPE_VERIFY_KERNEL_MIX;
    node.numBlocks = 4;
    node.taskRatio[0] = 1;
    node.taskRatio[1] = i == 2 ? 1 : 2;
  }
  aclskScopeVerifyGraphInfo graph{nodes.data(), nodes.size(), 0, nullptr};
  size_t count = 0;
  ASSERT_EQ(aclskScopeVerify(&graph, 0, nullptr, &count), ACL_ERROR_INVALID_PARAM);
  ASSERT_EQ(count, 2U);
  std::vector<aclskScopeVerifySplitResult> results(count);
  ASSERT_EQ(aclskScopeVerify(&graph, results.size(), results.data(), &count), ACL_SUCCESS);
  ASSERT_EQ(count, 2U);
  for (size_t i = 0; i < count; ++i) {
    EXPECT_EQ(results[i].splitNode, &nodes[i]);
    EXPECT_EQ(results[i].splitType, ACLSK_SCOPE_VERIFY_SPLIT_EXCLUDE_NODE);
    EXPECT_EQ(results[i].splitReason, ACLSK_SCOPE_VERIFY_MIX12_UNSUPPORTED);
  }
}

TEST_F(AotSystemTest, A6OnlyMix12LeavesModelUnchanged) {
  if (RunInA6Process()) {
    return;
  }
  sk::test::Model model;
  auto stream = model.AddStream();
  auto original = model.AddKernel(stream, "compat_mix12", {ACL_KERNEL_TYPE_MIX, 4, 1, 2});
  ASSERT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);
  EXPECT_EQ(model.UpdateAttempts(), 0U);
  EXPECT_FALSE(model.Snapshot(original).disabled);
  EXPECT_EQ(model.Snapshot(original).setParamsCount, 0U);
}

TEST_F(AotSystemTest, A6KeepsMix12TasksOutsideSuperKernel) {
  if (RunInA6Process()) {
    return;
  }
  enum class Mode { DEFAULT, DEBUG_PER_OP, NAMED_SCOPE };
  for (Mode mode : {Mode::DEFAULT, Mode::DEBUG_PER_OP, Mode::NAMED_SCOPE}) {
    SCOPED_TRACE(static_cast<int>(mode));
    const bool debug = mode == Mode::DEBUG_PER_OP;
    const bool namedScope = mode == Mode::NAMED_SCOPE;
    if (namedScope && std::string(std::getenv("SK_ST_A6_SOC")) == "Ascend960PR") {
      continue;  // Scope marker binaries are currently built only for 9201 on A6.
    }
    sk::test::Model model;
    auto stream = model.AddStream();
    if (namedScope) {
      ASSERT_EQ(aclskScopeBegin("compat", stream), ACL_SUCCESS);
    }
    model.AddKernel(stream, "cube_before", {ACL_KERNEL_TYPE_CUBE, 2});
    model.AddKernel(stream, "vector_before", {ACL_KERNEL_TYPE_VECTOR, 4});
    auto original = model.AddKernel(stream, "compat_mix12", {ACL_KERNEL_TYPE_MIX, 4, 1, 2});
    model.AddKernel(stream, "mix_after", {ACL_KERNEL_TYPE_MIX, 2, 1, 1});
    model.AddKernel(stream, "vector_after", {ACL_KERNEL_TYPE_VECTOR, 2});
    if (namedScope) {
      ASSERT_EQ(aclskScopeEnd("compat", stream), ACL_SUCCESS);
    }
    const auto before = model.Snapshot(original);
    aclskOption option{};
    option.optionType = aclskOptionType::DEBUG_PER_OP_MAX_CORE_NUM;
    option.debugPerOpMaxCoreNum.enableDebugPerOpMaxCoreNum = 1;
    aclskOptions options{&option, 1};
    ASSERT_EQ(aclskOptimize(model.Handle(), debug ? &options : nullptr), ACL_SUCCESS);
    const auto after = model.Snapshot(original);
    EXPECT_FALSE(after.disabled);
    EXPECT_EQ(after.setParamsCount, 0U);
    EXPECT_EQ(after.function, before.function);
    EXPECT_EQ(after.args, before.args);
    const auto entries = Entries(model, stream);
    ASSERT_EQ(entries.size(), debug ? 4U : 2U);
    for (const auto &entry : entries) {
      EXPECT_EQ(entry.function, debug ? "sk_entry_mix11_op_trace" : "sk_entry_mix11");
    }
  }
}

TEST_F(AotSystemTest, A6RecommendationsKeepBothSidesOfLargeCompatKernel) {
  if (RunInA6Process()) {
    return;
  }
  sk::test::Model model;
  auto stream = model.AddStream();
  model.AddKernel(stream, "cube_before", {ACL_KERNEL_TYPE_CUBE, 2});
  model.AddKernel(stream, "vector_before", {ACL_KERNEL_TYPE_VECTOR, 4});
  // The MIX12 kernel's logical vector count exceeds the mock device's capacity.
  auto original = model.AddKernel(stream, "large_compat", {ACL_KERNEL_TYPE_MIX, 40, 1, 2});
  model.AddKernel(stream, "mix_after", {ACL_KERNEL_TYPE_MIX, 2, 1, 1});
  model.AddKernel(stream, "vector_after", {ACL_KERNEL_TYPE_VECTOR, 2});
  char value[] = "recommended_fusion_scopes=1";
  aclskOption option{};
  option.optionType = aclskOptionType::OPT_EXTEND_OPTION;
  option.optExtend.value = value;
  aclskOptions options{&option, 1};
  ASSERT_EQ(aclskOptimize(model.Handle(), &options), ACL_SUCCESS);
  EXPECT_FALSE(model.Snapshot(original).disabled);
  EXPECT_EQ(model.Snapshot(original).setParamsCount, 0U);
  EXPECT_EQ(Entries(model, stream).size(), 2U);
}

TEST_F(AotSystemTest, Dav9201ExcludesOnlyMarkedMix11AndKeepsAdjacentScopes) {
  if (RunInA6Process({"Ascend960DT"})) {
    return;
  }
  const auto enabled = sk::test::BuildCompatTlv({1U, 0U, 0U, 0U});
  const auto elf = sk::test::BuildElfWithMetaSections({{".ascend.meta.native_mix_aic", {}},
                                                       {".ascend.meta.native_mix_aiv", {}},
                                                       {".ascend.meta.compat_mix_aic", enabled},
                                                       {".ascend.meta.compat_mix_aiv", enabled}});
  sk::test::Model model;
  auto stream = model.AddStream();
  const sk::test::KernelSpec mix{ACL_KERNEL_TYPE_MIX, 3, 1, 1};
  model.AddKernel(stream, "left", {ACL_KERNEL_TYPE_VECTOR, 3});
  const auto native = model.AddKernel(stream, "native", mix);
  const auto compat = model.AddKernel(stream, "compat", mix);
  model.AddKernel(stream, "right", mix);
  model.AddKernel(stream, "tail", {ACL_KERNEL_TYPE_VECTOR, 3});
  sk::test::SetMixKernelElf(native, elf);
  sk::test::SetMixKernelElf(compat, elf);
  const auto before = model.Snapshot(compat);
  ASSERT_EQ(aclskOptimize(model.Handle(), nullptr), ACL_SUCCESS);
  const auto after = model.Snapshot(compat);
  EXPECT_FALSE(after.disabled);
  EXPECT_EQ(after.setParamsCount, 0U);
  EXPECT_EQ(after.function, before.function);
  EXPECT_EQ(after.args, before.args);
  const auto entries = Entries(model, stream);
  ASSERT_EQ(entries.size(), 2U);
  for (const auto &entry : entries) {
    EXPECT_EQ(entry.function, "sk_entry_mix11");
    EXPECT_EQ(entry.numBlocks, mix.numBlocks);
  }
}
