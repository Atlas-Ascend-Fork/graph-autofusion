/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen/pgo/pgo_capability.h"
#include "codegen/pgo/pgo_collector.h"
#include "codegen/pgo/pgo_profapi_adapter.h"
#include "codegen/pgo/pgo_runtime_track.h"
#include "codegen/pgo/pgo_task_record.h"
#include "../../depends/profiling/pgo_profiler_stub.h"

#include <array>
#include <dlfcn.h>
#include <memory>

#include <gtest/gtest.h>

namespace codegen::pgo {
namespace {

TEST(PgoCollector, NullArgumentsReturnFailure) {
  EXPECT_NE(AutofusePgoCollectorCreate(0, nullptr, nullptr), 0);
  EXPECT_NE(AutofusePgoCollectorRecordLaunch(nullptr, 0), 0);
  EXPECT_NE(AutofusePgoCollectorEnd(nullptr), 0);
  uint64_t duration = 0;
  EXPECT_NE(AutofusePgoCollectorGetDurationNs(nullptr, &duration), 0);
  AutofusePgoCollectorDestroy(nullptr);
}

TEST(PgoCollector, CreatePropagatesCapabilityStatus) {
  void *collector = nullptr;
  EXPECT_EQ(AutofusePgoCollectorCreate(0, nullptr, &collector), PGO_CAPABILITY_UNAVAILABLE);
  EXPECT_EQ(collector, nullptr);
}

class PgoCollectorWithStub : public testing::Test {
 protected:
  void SetUp() override {
    library_ = dlopen(PGO_PROFILER_STUB_PATH, RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(library_, nullptr);
    set_failure_ = reinterpret_cast<SetPgoStubFailureFn>(dlsym(library_, "SetPgoStubFailure"));
    ASSERT_NE(set_failure_, nullptr);
    set_failure_(PgoStubFailure::None);
    set_profile_ = reinterpret_cast<SetPgoStubProfileFn>(dlsym(library_, "SetPgoStubProfile"));
    ASSERT_NE(set_profile_, nullptr);
    set_profile_(kPgoStubLegacyChipVersion, nullptr, 0U);
    SetPgoProfilerStubPath(PGO_PROFILER_STUB_PATH);
  }

  void TearDown() override {
    collector_.reset();
    SetPgoProfilerStubPath(nullptr);
    if (library_ != nullptr) {
      dlclose(library_);
    }
  }

  void Create() {
    void *collector = nullptr;
    ASSERT_EQ(AutofusePgoCollectorCreate(0U, &stream_, &collector), PGO_SUCCESS);
    ASSERT_NE(collector, nullptr);
    collector_.reset(collector);
  }

  void RecordCandidate(const char *key = "candidate") {
    ASSERT_EQ(AutofusePgoCollectorBegin(collector_.get(), key), PGO_SUCCESS);
    for (uint64_t launch = 1; launch <= kPgoMeasureSamples; ++launch) {
      ASSERT_EQ(AutofusePgoCollectorRecordLaunch(collector_.get(), launch), PGO_SUCCESS);
    }
    ASSERT_EQ(AutofusePgoCollectorEnd(collector_.get()), PGO_SUCCESS);
  }

  SetPgoStubFailureFn set_failure_ = nullptr;
  SetPgoStubProfileFn set_profile_ = nullptr;
  std::unique_ptr<void, decltype(&AutofusePgoCollectorDestroy)> collector_{nullptr, &AutofusePgoCollectorDestroy};

 private:
  void *library_ = nullptr;
  int stream_ = 0;
};

struct RawStarsV6 {
  uint32_t func_type;
  uint32_t task_id;
  uint64_t timestamp;
  uint32_t reserved[4];
};
static_assert(sizeof(RawStarsV6) == 32U, "Unexpected V6 STARS record size");

TEST_F(PgoCollectorWithStub, MeasuresV6CandidatesWithGlobalTaskIds) {
  constexpr uint32_t kTaskId = 0x12340007U;
  std::array<RawStarsV6, 4U * kPgoMeasureSamples + 2U> records{};
  // An unrelated task with the same low 16 bits must be filtered out.
  records[0] = {0U, kTaskId & 0xffffU, 1U, {}};
  records[1] = {1U, kTaskId & 0xffffU, 2U, {}};
  for (size_t i = 0; i < 2U * kPgoMeasureSamples; ++i) {
    const uint64_t start = 10U * (i + 1U);
    records[2U * i + 2U] = {0U, kTaskId, start, {}};
    // The trailing log write timestamp must not contribute to kernel duration.
    records[2U * i + 3U] = {1U, kTaskId, start + (i < kPgoMeasureSamples ? 3U : 2U), {0U, 0U, 1000U, 0U}};
  }
  for (const int64_t chip_id : {15, 16, 22}) {
    SCOPED_TRACE(chip_id);
    set_profile_(chip_id << 8U, records.data(), sizeof(records));
    ASSERT_NO_FATAL_FAILURE(Create());
    constexpr char kKernelName[] = "KERNEL_AICORE";
    ASSERT_EQ(DispatchRuntimeTypeInfo(5000U, 7U, kKernelName, sizeof(kKernelName) - 1U), PGO_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(RecordCandidate("slow"));
    ASSERT_NO_FATAL_FAILURE(RecordCandidate("fast"));
    ASSERT_EQ(QueueRuntimeTrack({0U, 9U, kTaskId, 7U}), PGO_SUCCESS);
    ASSERT_EQ(AutofusePgoCollectorFinalizeBatch(collector_.get()), PGO_SUCCESS);
    uint64_t duration = 0U;
    // The stub reports 50 ticks per millisecond.
    ASSERT_EQ(AutofusePgoCollectorGetCandidateDurationNs(collector_.get(), 0U, &duration), PGO_SUCCESS);
    EXPECT_EQ(duration, 60000U);
    ASSERT_EQ(AutofusePgoCollectorGetCandidateDurationNs(collector_.get(), 1U, &duration), PGO_SUCCESS);
    EXPECT_EQ(duration, 40000U);
    collector_.reset();
  }
}

TEST_F(PgoCollectorWithStub, V6ContinuesProfilingWithFallbackFrequencyOrRawCounters) {
  std::array<RawStarsV6, 2U * kPgoMeasureSamples> records{};
  for (size_t i = 0U; i < kPgoMeasureSamples; ++i) {
    records[2U * i] = {0U, 7U, 3U * i + 1U, {}};
    records[2U * i + 1U] = {1U, 7U, 3U * i + 3U, {}};
  }
  for (const int64_t chip_id : {15, 16, 22}) {
    SCOPED_TRACE(chip_id);
    for (const auto failure :
         {PgoStubFailure::FrequencyQuery, PgoStubFailure::ZeroFrequency, PgoStubFailure::NegativeFrequency}) {
      SCOPED_TRACE(static_cast<int>(failure));
      set_profile_(chip_id << 8U, records.data(), sizeof(records));
      set_failure_(failure);
      ASSERT_NO_FATAL_FAILURE(Create());
      ASSERT_NO_FATAL_FAILURE(RecordCandidate());
      ASSERT_EQ(AutofusePgoCollectorFinalizeBatch(collector_.get()), PGO_SUCCESS);
      uint64_t duration = 0U;
      ASSERT_EQ(AutofusePgoCollectorGetCandidateDurationNs(collector_.get(), 0U, &duration), PGO_SUCCESS);
      // Two ticks at 1000 ticks/ms convert to 2000 ns. A nonpositive HAL value preserves the two raw ticks.
      EXPECT_EQ(duration, failure == PgoStubFailure::FrequencyQuery ? 2000U : 2U);
      collector_.reset();
    }
  }
}

TEST_F(PgoCollectorWithStub, V6FrequencyAnomaliesPreserveTaskTracking) {
  int stream = 0;
  for (const int64_t chip_id : {15, 16, 22}) {
    SCOPED_TRACE(chip_id);
    set_profile_(chip_id << 8U, nullptr, 0U);
    for (const auto failure :
         {PgoStubFailure::FrequencyQuery, PgoStubFailure::ZeroFrequency, PgoStubFailure::NegativeFrequency}) {
      SCOPED_TRACE(static_cast<int>(failure));
      set_failure_(failure);
      PgoCapability capability;
      ASSERT_EQ(ProbePgoCapability(&stream, &capability), PGO_SUCCESS);
      EXPECT_EQ(capability.profile_status, PGO_SUCCESS);
      EXPECT_EQ(capability.timestamp_ticks_per_ms, failure == PgoStubFailure::FrequencyQuery ? 1000U : 0U);
      EXPECT_EQ(capability.device_timestamp_supported, failure == PgoStubFailure::FrequencyQuery);
      EXPECT_TRUE(capability.stars_task_track_supported);
      EXPECT_TRUE(capability.serial_stream_supported);
    }
  }
}

TEST_F(PgoCollectorWithStub, LegacyPlatformsRetainFrequencyFallback) {
  int stream = 0;
  set_failure_(PgoStubFailure::FrequencyQuery);
  for (const int64_t chip_id : {5, 7}) {
    SCOPED_TRACE(chip_id);
    set_profile_(chip_id << 8U, nullptr, 0U);
    PgoCapability capability;
    ASSERT_EQ(ProbePgoCapability(&stream, &capability), PGO_SUCCESS);
    EXPECT_EQ(capability.timestamp_ticks_per_ms, 50U);
  }
}

TEST_F(PgoCollectorWithStub, RejectsTruncatedAscend960PRRecord) {
  // Even with all samples present, a partial trailing record invalidates the batch.
  std::array<RawStarsV6, 2U * kPgoMeasureSamples + 1U> records{};
  for (size_t i = 0; i < kPgoMeasureSamples; ++i) {
    records[2U * i] = {0U, 7U, 2U * i + 1U, {}};
    records[2U * i + 1U] = {1U, 7U, 2U * i + 2U, {}};
  }
  set_profile_(22LL << 8U, records.data(), sizeof(records) - 1U);
  ASSERT_NO_FATAL_FAILURE(Create());
  ASSERT_NO_FATAL_FAILURE(RecordCandidate());
  EXPECT_EQ(AutofusePgoCollectorFinalizeBatch(collector_.get()), PGO_DATA_UNAVAILABLE);
  uint64_t duration = 0;
  EXPECT_NE(AutofusePgoCollectorGetDurationNs(collector_.get(), &duration), PGO_SUCCESS);
}

TEST_F(PgoCollectorWithStub, AbortsIncompleteCandidateAndRejectsEmptyBatchData) {
  ASSERT_NO_FATAL_FAILURE(Create());
  ASSERT_EQ(AutofusePgoCollectorBegin(collector_.get(), "candidate"), PGO_SUCCESS);
  EXPECT_EQ(AutofusePgoCollectorEnd(collector_.get()), PGO_DATA_UNAVAILABLE);
  ASSERT_EQ(AutofusePgoCollectorAbort(collector_.get()), PGO_SUCCESS);

  ASSERT_NO_FATAL_FAILURE(RecordCandidate());
  EXPECT_EQ(AutofusePgoCollectorFinalizeBatch(collector_.get()), PGO_DATA_UNAVAILABLE);
  uint64_t duration = 0;
  EXPECT_NE(AutofusePgoCollectorGetDurationNs(collector_.get(), &duration), PGO_SUCCESS);
}

TEST_F(PgoCollectorWithStub, PropagatesStartFailure) {
  ASSERT_NO_FATAL_FAILURE(Create());
  set_failure_(PgoStubFailure::Start);
  EXPECT_EQ(AutofusePgoCollectorBegin(collector_.get(), "candidate"), PGO_PROFILING_START_FAILED);
}

TEST_F(PgoCollectorWithStub, PropagatesCollectionFailures) {
  for (const auto failure : {PgoStubFailure::Stop, PgoStubFailure::Flush, PgoStubFailure::Read}) {
    SCOPED_TRACE(static_cast<int>(failure));
    set_failure_(PgoStubFailure::None);
    ASSERT_NO_FATAL_FAILURE(Create());
    ASSERT_NO_FATAL_FAILURE(RecordCandidate());
    set_failure_(failure);
    const int expected = failure == PgoStubFailure::Stop ? PGO_PROFILING_STOP_FAILED : PGO_DATA_UNAVAILABLE;
    EXPECT_EQ(AutofusePgoCollectorFinalizeBatch(collector_.get()), expected);
    set_failure_(PgoStubFailure::None);
    collector_.reset();
  }
}

TEST(PgoProfApiAdapter, StopStatusPreservesChannelFailure) {
  EXPECT_EQ(CombinePgoStopStatus(PGO_SUCCESS, PGO_SUCCESS), PGO_SUCCESS);
  EXPECT_EQ(CombinePgoStopStatus(PGO_CHANNEL_UNAVAILABLE, PGO_SUCCESS), PGO_CHANNEL_UNAVAILABLE);
  EXPECT_EQ(CombinePgoStopStatus(PGO_SUCCESS, PGO_PROFILING_STOP_FAILED), PGO_PROFILING_STOP_FAILED);
}

TEST(PgoProfApiAdapter, PollPositiveChannelCountIsSuccess) {
  EXPECT_EQ(NormalizePgoPollStatus(0), PGO_SUCCESS);
  EXPECT_EQ(NormalizePgoPollStatus(1), PGO_SUCCESS);
  EXPECT_EQ(NormalizePgoPollStatus(-1), PGO_CHANNEL_UNAVAILABLE);
}

TEST(PgoProfApiAdapter, FlushNotSupportMatchesMsptiNoOp) {
  EXPECT_TRUE(IsPgoFlushUnsupportedStatus(static_cast<int32_t>(0xfffe)));
  EXPECT_FALSE(IsPgoFlushUnsupportedStatus(1));
}

TEST(PgoProfApiAdapter, DlopenModeKeepsProfilerLibrariesResident) {
  const int flags = PgoDlopenFlags();
  EXPECT_EQ(flags & RTLD_NOW, RTLD_NOW);
#if defined(RTLD_LOCAL) && RTLD_LOCAL != 0
  EXPECT_EQ(flags & RTLD_LOCAL, RTLD_LOCAL);
#endif
#if defined(RTLD_NODELETE)
  EXPECT_EQ(flags & RTLD_NODELETE, RTLD_NODELETE);
#endif
}

}  // namespace
}  // namespace codegen::pgo
