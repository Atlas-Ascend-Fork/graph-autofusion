# 910B Wrongly Judged as Not Supporting DataCopyPadExtend

> Status: Closed, and the fix recorded in this document **has been replaced by a more thorough approach**. The closure scope is the V2201/910B
> capability misjudgment; the two-dimensional addressing scheme is still implemented in phases S1~S5.
>
> The fix in section 5 of this document was to 're-judge `TargetFeature::DataCopyPadExtend` as
> `Available` on V2201', that is, keeping this feature tier and fixing only its value. Upstream `6dcac571` went further:
> since both supply tables provide this wrapper and both legacy sides emit it unconditionally, **this feature tier
> itself should not exist**—the feature, the second implementation branched by it (`load.gm_ub.
> data_copy_pad_extend`), and the bare `AscendC::DataCopy` fallback path when it is not selected were deleted together,
> and today `DataCopyPadExtend` is always emitted.
>
> The diagnosis part (sections 1–4) is unaffected: the root cause and evidence chain fully hold, and the comment in
> `AscendTargetProfile.cpp` saying 'there was once an item `DataCopyPadExtend` here' records the same root cause. Only the fix in section 5
> and the verification targets in section 6 were replaced. The two supporting cases from that time
> (`afir-transfer-no-pad-extend-rejected.mlir` and `Inputs/AscendNoPadExtend.ini`) also became invalid:
> they tested the fallback path, whose subject no longer exists, and they were deleted.

## 1 Conclusion First

`TargetFeature::DataCopyPadExtend` was judged `Unavailable` on V2201 (910B), **and this judgment is wrong**.

Both extension API supply tables provide this wrapper with six function arguments completely identical; the legacy `LoadApiCall` /
`StoreApiCall` emit this call unconditionally for all targets, and 910B has always run this way.

The consequence is that transfers on 910B fall back to `AscendC::DataCopy` (with only one length argument):

- **two-dimensional transfers with stride cannot be expressed**—after reduce splits the R axis, the Load tile is two-dimensional,
  and there is no usable emission form on 910B. This is a **hard blocker** for two-dimensional addressing.
- **Misaligned tails are truncated**—legacy emits `DataCopyPad` (`isPad = true`), while MLIR emits
  `DataCopy`. CPU emulation with 37 i32 values (148B) has confirmed that the two behave differently on the valid tail;
  the concrete pad fill value cannot yet be confirmed by that emulator. See section 4.

This document records the problem localization and the fix result. The 910B wrapper capability was verified by
`test_datacopy_pad_extend.cpp` in the CANN 9.2.0 `tikicpulib_ascend910B1` environment;
multi-block, non-zero-stride cases in both GM→UB and UB→GM directions passed. Then on the 910B device
`Ascend910_9362`, bidirectional non-zero strides and the misaligned tail of 37 i32 values were verified. See section 4.

## 2 Where the Judgment Is and How It Came About

### 2.1 Location

`autofuse/mlir/target/Ascend/AscendTargetProfile.cpp:113-119`:

```cpp
case TargetFeature::DataCopyPadExtend:
  // Only the reg-base family has the `DataCopyPadExtend` wrapper.
  return identity_.npuArch == NpuArch::V3510   ? FeatureState::Available
         : identity_.npuArch == NpuArch::V2201 ? FeatureState::Unavailable
                                               : FeatureState::Unknown;
```

The accompanying enum comment (`autofuse/mlir/target/Ascend/AscendTargetProfile.h:76-80`):

> The v35 reg-base DataCopyPadExtend wrapper is available on the V3510 instruction family.

This table is the **only source of this feature today**: the `ReadFeatures` of `TargetProfileLoader` reads only
`support_bf16` and `support_inf_nan`, and the profile file cannot override it.

### 2.2 History of Three Commits

| Commit | Author / date | What it did |
|---|---|---|
| `df138bc8` | liyuewei, 2026-08-29 | **Introduced the judgment**. The original comment states this is a **temporary fallback** of 'the profile does not have this field yet, so fall back by instruction family' |
| `988c9b81` | benjoe, 2026-09-17 | Extracted `getFeatureStateFromArch` and first wrote 'only the reg-base family has this wrapper' |
| `399f314c` | benjoe, 2026-09-17 | Rewrote the outer comment |

Worth pointing out separately: **the last two rewrites made the argument worse than the original**.

- `df138bc8`: 'fall back by instruction family for now'—it admitted being a fallback and asserted no fact.
- `988c9b81` (outer): '`DataCopyPadExtend = Available` means **use the extension wrapper**'
  —read as a **strategy choice**, which holds.
- `399f314c` (outer): 'one asks **whether this wrapper exists**'—turned into a **factual assertion**, and that fact is false.

The inner sentence 'only the reg-base family has it' has been unchanged since `988c9b81`. Three hands touched it, and **not once was
`autofuse/ascendc/api/datacopy.h` opened**.

## 3 Evidence

### 3.1 Both Tables Have It, Same Name and Signature

| | mem-based (the one 910B uses) | reg-based (V3510) |
|---|---|---|
| File | `autofuse/ascendc/api/datacopy.h:14` | `autofuse/v35/ascendc/api_regbase/datacopy.h:14` |
| Signature | `DataCopyPadExtend<T>(dst, src, block_count, block_len, src_stride, dst_stride)` | `DataCopyPadExtend<T, PaddingMode mode = Normal>(`**the same 6 arguments**`)` |
| Lands on | `AscendC::DataCopyPad` | `AscendC::DataCopyPad<T, mode>` |
| Overloads | 2 (UB←GM, GM←UB) | 4 (one more `LoopModeParams` overload per direction) |

The reg-based copy just has one more **template argument with a default value** and one extra overload. The call form is fully compatible.

`include_directories(${CODE_ROOT_DIR}/ascendc/api)` at `autofuse/CMakeLists.txt:69`
shows that the mem-based table is the global include path of the main build.

### 3.2 Legacy Emits This Call Unconditionally on 910B

The codegen declaration of v1 (mem-based / 910B):

```cpp
// autofuse/ascir/generator/v1_ascir_codegen_impl.h:98-108
class LoadAscIrCodegenImpl : public AscIrCodegen {
  std::string GetApiCallName() const override { return "LoadApiCall"; }
  std::vector<std::string> LoadApiHeaderFiles(bool) const override { return {"datacopy.h"}; }
```

And in `LoadApiCall::Generate`:

```cpp
// autofuse/codegen/api_call/datacopy/load_api_call.cpp:48
ss << "DataCopyPadExtend(" << ub << ", " << gm << "[" << gm_offset << " + " ...
```

**There is no arch branch at all.** The same holds for Store (`store_api_call.cpp:64`, `v1_ascir_codegen_impl.h:1632-1642`).

### 3.3 v35 Provides Both Ordinary reg Lowering and micro Lowering

The Load/Store of v35 declare two sets of paths at the same time:

- The ordinary reg lowering is `LoadRegApiCall` / `StoreRegApiCall`, with the API name
  `DataCopyPadExtend` and the extension header `datacopy_reg_base.h`. The corresponding implementations and registrations are in
  `reg_load_api_call.cpp` and `reg_store_api_call.cpp` respectively.
- The micro/vector-function lowering is `MicroLoadApiCall` / `MicroStoreApiCall`, with the API names
  `Load` / `Store`.

The existence of the micro path does not mean the ordinary reg path does not exist. The path choice and the implementation supply were previously conflated here;
the correct conclusion is that the ordinary transfer paths of both mem-based and reg-base have the `DataCopyPadExtend` wrapper.

### 3.4 The lowering matrix Is a Generated Implementation Declaration Snapshot, Not a Capability Judgment

`LoadRegApiCall` / `StoreRegApiCall` + `datacopy_reg_base.h` at
`autofuse/mlir/docs/guides/ascir_op_lowering_matrix.csv:94,161` match the current source.
That file is generated by `scan_ascir_op_lowering_matrix.py` from the `GetApiName`,
`GetApiCallName`, extension headers, tmp buffers, and scalar constraints of the v1/v2 codegen classes, and regenerating it matches the repository file exactly.
It does not participate in the runtime feature gate, nor does it describe the final selection of the normal/micro paths.

The stale record to correct is `OpDataCopy.td:117-122`: its op comment calls
`AscendC_DataCopyPadExtendOp` a
  'v35 reg-base wrapper operation' and says 'its target emitter prints the wrapper from
  api_regbase/datacopy.h'—the same misunderstanding. Moreover, the header name it declares,
  `ApiExtensionHeader<"datacopy.h">`, is **duplicated** in both tables, and the name alone cannot tell which copy is used.

## 4 Impact

### 4.1 two-dimensional Transfers Cannot Be Expressed (Certain)

Before the fix, 910B selected another implementation (`DataMovement.cpp:271-276` registered two:
`load.gm_ub` and `load.gm_ub.data_copy_pad_extend`), emitting
`ascendc.data_copy_l2` → `AscendC::DataCopy` (`OpDataCopy.td:86`) with **only one length argument**.

After reduce splits the R axis, the Load tile is `[z0t, z1t]` two-dimensional and needs four arguments:
`blockCount` / `blockLen` / two strides. On 910B there was no emission form to carry it.

**This was the hard blocker of reduce two-dimensional addressing on 910B before the fix**, and the reason this item was split out of the two-dimensional scheme
and fixed separately.

### 4.2 Misaligned Tail: Valid Data Difference and 9362 Real-Device Readback

`autofuse/ascendc/api/datacopy.h:24` passes `pad_params = {true, 0, 0, 0}`, i.e.
`isPad = true`; `AscendC::DataCopy` moves by 32B blocks and has no such semantics.

The previously registered CPU E2E case used `[128]`, where 512 bytes of f32/i32 are naturally 32B aligned.
Now a 910B tikicpu API case with 37 i32 values (148B, padded to 160B) is added:

- All 37 valid elements of `DataCopyPadExtend` match the GM input.
- Ordinary `DataCopy(dst, src, 37)` errors in tikicpu: the count must be 32B aligned;
  the diagnostic explicitly says NPU mode would not error but floor to 32B. The case uses the legal
  `DataCopy(dst, src, 32)` to verify the control path keeps only the first 32 elements, and the remaining 5 valid values
  keep the initialized sentinel. The actual hardware truncation behavior has not yet been reviewed on a real device.
- In this emulation, the 3 padded pad bits read `1` instead of the expected `0`. The generated CCE contains
  `set_mov_pad_val`, but the npuchk log marks it `unsupported`. Therefore the test only asserts
  **the 37 valid values are not lost**, and does not treat the emulator's pad fill value as hardware semantics.

On 2026-09-21, through `npussh`, the standalone AscendC case
`autofuse/tests/st/ascendc/api/datacopy_pad_extend/` was run on the real device (`Ascend910_9362`,
ACL logical device 0) with CANN 9.2.0, using the in-repo mem-based
`datacopy.h`:

- The first 37 i32 values of the GM input are `1..37` and the last 3 are `-12345`; UB is pre-filled with `-12345`.
  `DataCopyPadExtend(dst, src, 1, 37, 0, 0)` outputs `1..37` for all of the first 37.
- The legal control call `DataCopy(dst, src, 32)` outputs `1..32` for the first 32,
  and indexes 32..39 remain `-12345`. The illegal `DataCopy(dst, src, 37)` was not called directly on hardware,
  so this control cannot be described as the real-device truncation result of that call.
- The pad indexes 37..39 read back as `1` on the 9362 real device this time, consistent with the tikicpu observation,
  but this does not assert the pad fill values for all dtypes, argument combinations, or other devices. The valid-element and control assertions pass.
- The stride case in the same directory verifies GM→UB and UB→GM with 3 blocks of 8 i32 each, spaced by 3 i32;
  the contiguous-region data and the GM gap sentinels all match expectations, and the bidirectional assertions pass.

The current deployment list classifies `Ascend910_9362` as a 910B device, so the preceding results constitute 910B real-device evidence.
The exact SoC name returned by the runtime is still kept in the record, avoiding unbounded extrapolation of the conclusion to other profiles.

## 5 Fix and Known Cost

### 5.1 The Judgment Itself

```cpp
case TargetFeature::DataCopyPadExtend:
  // Both supply tables provide this wrapper, with the same six function arguments (the reg-based copy has one
  // PaddingMode template argument with a default value and one LoopModeParams overload more). The legacy LoadApiCall /
  // StoreApiCall emit this call unconditionally for all targets, and 910B has always run this way.
  return identity_.npuArch == NpuArch::V3510 || identity_.npuArch == NpuArch::V2201
             ? FeatureState::Available
             : FeatureState::Unknown;
```

Also change the comments at `AscendTargetProfile.h:76-80` and `OpDataCopy.td:117-124`.
`ascir_op_lowering_matrix.csv` is a generated artifact consistent with the source and is not modified.

### 5.2 The Wrapper Stays Unchanged: Keep the Existing Namespace Preamble

```cpp
// autofuse/ascendc/api/datacopy.h:17, 32
uint32_t align_num = ONE_BLK_SIZE / sizeof(T);
```

This header comes from the upstream of `autofuse/ascendc/api/`, and the existing convention is that the caller includes the `AscendC` namespace first.
When an extension header exists, the `AddKernelIncludes` of MLIR first emits `using namespace AscendC;` and then the
extension API inliner expands `datacopy.h`; the generated kernels have verified this order. The legacy codegen also
uses the same preamble. Therefore, whether `ONE_BLK_SIZE` is qualified is unrelated to the 910B feature gate.

The standalone API UT/ST likewise places `using namespace AscendC;` before `datacopy.h`. This round does not extend
'headers can be included independently of the existing preamble' into the feature fix, nor modify upstream sync files.

### 5.3 Extension Header Handling of the MLIR CPU E2E

The `AddKernelIncludes` of the CPU E2E first records the `datacopy.h` dependency, and the extension API inliner later embeds
the wrapper header text directly into the generated `kernel.cpp`. Therefore, the standalone target needs no extra
`${CODE_ROOT_DIR}/ascendc/api` include path. The generated code was built to verify this mechanism.

### 5.4 Tests of the Associated Changes

910B is the default target, and enabling it changes the transfer emission form as a whole:

- `autofuse/mlir/test/ut/target/AscendTargetProfileTest.cpp` has changed the V2201 expectation from
  `Unavailable` to `Available` and checks `hasFeature`.
- The lit expectations of `afir_pipeline_sync_canonical` and `afir-api-extension-include` have been updated,
  covering `data_copy_pad_extend` in the IR and `datacopy.h`/wrapper calls in the generated C++.

This size is the main reason this item was done separately from two-dimensional addressing: **failures of 'enabling the API' and 'wiring two-dimensional' should be locatable separately.**

### 5.5 Include Mechanism: No Longer Needs Handling

A historical design document (`2026-09-17-afir-op-completion-elementwise-slice-design.md:100-102`) recorded that
'`Translation.cpp:76` hard-codes `#include "datacopy.h"` when seeing `DataCopyPadExtendOp`,
and nobody parses it today'. **That record is stale**: the current `DataCopyPadExtendOp` declares its header through
`ApiExtensionOpInterface` (`OpDataCopy.td:131`), collected by
`AddKernelIncludes.cpp:79` and ordered after `kernel_operator.h`. This item needs no further change.

## 6 Fix and Verification Results

- `AscendTargetProfile` now judges both V2201 and V3510 as `Available`; unknown families remain
  `Unknown`, and the explicit profile override semantics are unchanged.
- The mem-based `datacopy.h` keeps the upstream original state, and both MLIR and the standalone cases follow its existing namespace preamble.
- The MLIR CPU E2E uses the existing extension header inlining mechanism, requiring no target include path changes.
- `OpDataCopy.td` now describes the target wrapper shared by the two API families.
- A 910B AscendC API UT was added, covering GM→UB, UB→GM, multi-block, non-zero stride, and
  the misaligned tail of 37 i32 values.
- Under CANN 9.2.0 `tikicpulib_ascend910B1`, all three API UTs pass;
  41 MLIR UTs of `TargetProfileTest.*:TargetProfileLoaderTest.*` and the two affected
  lit cases all pass.
- `check-e2e-cpu-load_add_storex128` passes, with the generated code successfully inlining the wrapper, building, and
  producing correct results on tikicpu.
- The `Ascend910_9362` real-device standalone case passes, with all 37 valid values intact, and the 32-element control path
  covers only the first 32. The three pad bits read back as `1` this time (see 4.2).

Still not covered:

- **The behavior boundary of `DataCopyPadExtend` on 910B hardware was not investigated**, such as the upper limits of
  `blockCount` / stride. The current real-device case proves basic non-zero strides and the misaligned tail, and does not cover
  extreme argument combinations.
- **The full pipeline of MLIR-generated non-zero-stride kernels is an acceptance item of two-dimensional addressing S3 and is not yet complete.**
  This does not affect closing 'the 910B capability was misjudged' itself, but the overall two-dimensional addressing task remains in implementation.

Closure basis: the capability facts, the feature inference, the two-target emission, the 910B CPU emulation, and the 910B real-device API behavior
form a closed evidence chain. The remaining items are the API extreme boundaries and the later phases of two-dimensional addressing, and no longer belong to the closure conditions of this defect.
