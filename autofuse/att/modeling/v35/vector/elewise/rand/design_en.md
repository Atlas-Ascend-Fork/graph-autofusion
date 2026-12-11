# `Rand`/`Randn` V2 Performance Model

## Scope

- Targets the v35 (V2) `ASCIR` `Rand` / `Randn` nodes. Codegen emits `RandSeedOffset`
  (including `RandSeedOffsetDense`) and `RandnSeedOffset` (including `RandnSeedOffsetDense`)
  through `RandSeedOffsetApiCall`.
- The model estimates vector instruction cost from the output element count and output dtype
  only. It does not distinguish seed/offset sources (compile-time scalar, UB scalar, tensor
  seed; dense/non-dense offset) or dense/official Philox paths and the per-element SIMT fallback.
  Those paths select different device implementations, but ATT currently models only the vector
  instruction sequence.
- Output pipe is `AIV_VEC`. Reg/UB copies and the external GE `StatelessRandom` kernel are not
  modeled.
- Single output only. `RandApi` / `RandnApi` ignore `input_shapes` and `node`; empty outputs or
  empty dims return `af::FAILED`.

## Source References

- Perf implementation: `autofuse/v35/att/api_perf_register/ascir_rand_api_perf_v2.cpp`
  `ascir_rand_v2::RandApi` / `RandnApi` / `PhiloxApi` / `AddRandnNormalCost`.
- Registration: `autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp`
  `rand_api_perf_v2` (`kRand` -> `RandV2`) and `randn_api_perf_v2` (`kRandn` -> `RandnV2`).
- Instruction parameters: `autofuse/v35/att/api_perf_register/perf_param_v2.cpp`
  `kVfInstructPerfTable`; the shared VF head cost is 20
  (`PerfParamTableV2::GetVectorFunctionHeadCost`).
- Shared accumulation: `autofuse/att/gen_model_info/api_perf_register/utils/vf_perf_utils.cpp`
  `AddVfInstructPerf` (max latency, summed throughput) and `GetVFHeadCost`.
- Codegen call: `autofuse/v35/codegen/reg_api_call/rand_seed_offset_api_call.cpp`.
- Device implementation: `autofuse/v35/ascendc/api_regbase/random.h`
  (`RandSeedOffsetDense` / `RandnSeedOffsetDense` / `RandDenseNormalCompute`); shared Philox
  code is in `random_utils.h`.
- Design notes: `docs/en/autofuse/design/features/reduce.md`, "`Rand`/`Randn` Operator Description".

## Parameter Sources and Chain

`PhiloxApi` uses only `output_shapes[0]`:

| Quantity | Source | Description |
| --- | --- | --- |
| `element_count` | `Π output_shapes[0].dims` | total output elements |
| `outputs_per_counter` | 4 for Rand / 2 for `Randn` | one Philox counter yields 4 uniforms or 2 normals |
| `counter_count` | `Ceil(element_count / outputs_per_counter)` | |
| `kRandVectorLanes` | `vector_len_size / sizeof(uint32_t)` | 256/4 = 64 on V2 |
| `vector_groups` | `Ceil(counter_count / kRandVectorLanes)` | repeat count used by every instruction |
| `output dtype` | `output_shapes[0].data_type` | affects `kStore` only |

Chain: `ASCIR` `Rand`/`Randn` node -> `FillSpecificParams` -> `NodeInfo` ->
`RandApi` / `RandnApi` -> `PhiloxApi` -> `perf_res.pipe_res[PipeType::AIV_VEC]`.

## Instruction Sequence

Per vector group (`g = vector_groups`):

- Philox body: `kPlaceholder(uint32)` x 20, `kXor(uint32)` x 40, `kAdds(uint32)` x 20,
  `kAnd(uint32)` x 1, `kOr(uint32)` x 1, `kAdds(float32)` x 1, `kInterleave(uint32)` x 1,
  `kPlaceholder(int32)` x 1, `kStore(output dtype)` x 1.
- `Randn` additionally runs the Box-Muller transform with 2 uniform/angle pairs per group. Each
  pair contains one `kAnd` / `kOr` (uint32), 2 `kAdds(float32)`, one each of `kMaxs` / `kLn` /
  `kMuls` / `kSqrt` / `kMul`, one more `kMul` (Sin/Cos approximation), and one `kGather2`
  (Scatter approximation).

## MicroAPI Counts

| Instruction | latency | throughput | Notes |
| --- | --- | --- | --- |
| kPlaceholder (uint32/int32) | 0 | 0 | Philox multiply placeholder |
| kXor (uint32) | 3 | 1 | x40 |
| kAdds (uint32) | 4 | 2 | x20 |
| kAnd (uint32) | 3 | 1 | |
| kOr (uint32) | — | — | no `kUInt32` entry, currently not counted (see gaps) |
| kAdds (float32) | 4 | 2 | |
| kInterleave (uint32) | 8 | 1 | |
| kStore (uint32/int32/float32) | 0 | 1 | |
| kStore (fp16/bf16/uint16/int16) | 0 | 5 | |
| `kMaxs` (fp32) | 3 | 1 | `Randn` only |
| kLn (fp32) | 15 | 4 | `Randn` only |
| kMuls (fp32) | 5 | 1 | `Randn` only |
| kSqrt (fp32) | 14 | 4 | `Randn` only |
| kMul (fp32) | 5 | 1 | `Randn` only, Sin/Cos approximation |
| kGather2 (fp32) | 0 | 1 | `Randn` only, Scatter approximation |

## Formula

`rt` is the per-instruction repeat count; latency is the maximum and throughput is summed:

```cpp
element_count   = Π output_dims;
counter_count   = Ceil(element_count / outputs_per_counter);   // 4 for Rand, 2 for Randn
vector_groups   = Ceil(counter_count / 64);                    // V2: 256B / sizeof(uint32_t)
latency         = max(instruct latency);
throughput      = Σ instruct throughput * repeat;
cost            = GetVFHeadCost() + latency + throughput;      // head = 20
```

Reduced forms for fp32/uint32/int32 output:

- Rand: `cost = 20 + 8 + 85 * vector_groups`
- `Randn`: `cost = 20 + 15 + 123 * vector_groups`

For fp16/bf16/uint16/int16 output only the per-group `kStore` throughput changes from 1 to 5:

- Rand: `cost = 20 + 8 + 89 * vector_groups`
- `Randn`: `cost = 20 + 15 + 127 * vector_groups`

Examples:

| Case | Elements | vector_groups | Prediction |
| --- | --- | --- | --- |
| Rand, fp32 | 129 | 1 | 113 |
| `Randn`, fp32 | 129 | 2 | 281 |
| Rand, fp32 | 1024 | 4 | 368 |
| `Randn`, fp32 | 1024 | 8 | 1019 |
| Rand, fp16 | 129 | 1 | 117 |
| `Randn`, fp16 | 129 | 2 | 289 |

## Validation

- UT: `autofuse/tests/v35/ut/att/gen_model_info/api_perf_register/test_ascir_perf_v2.cpp`
  `UTestAscirPerfV2.RandAndRandnModelVectorPhiloxCost` asserts `Rand=113` and `Randn=281` for
  129 fp32 elements; `UTestAscirPerfV2.RandAndRandnPerfRejectsEmptyOutputShapes` covers empty
  outputs.
- ST: `autofuse/tests/v35/st/att/gen_model_info/test_ascir_perf_v2.cpp`
  `StRandAndRandnVectorPhiloxCost`, `StRandAndRandnRejectEmptyOutputShapes`.
- Cases and tool: model [cases.csv](cases.csv) and
  `autofuse/tools/modeling/v35/vector/rand/` keep the same case list; the offline entry is
  `run_models.py --mode check`.
- No device samples are archived, so `results/` is not created. Error conclusions require target
  device collection.

## Known Gaps

- `kVfInstructPerfTable` registers `kOr` for `kUInt8`, `kUInt64`, `kInt16`, `kInt32`,
  `kFloat16`, `kFloat32` but not `kUInt32`, so the `kOr(uint32)` term contributes nothing.
  This archive records the current behavior instead of adding uncalibrated parameters.
- Sin/Cos use `kMul` and Scatter uses `kGather2` as approximations.
- Dense / SIMT / tensor-seed branches are not separated; the stream differences live in
  the device implementation.
- The external `StatelessRandom` kernel and data movement are excluded.

## Test Design and Acceptance

| Category | Check | Entry |
| --- | --- | --- |
| Functional | `Rand=113`, `Randn=281` for 129 fp32 elements | `att_ut --gtest_filter='UTestAscirPerfV2.RandAndRandn*'`, `att_st --gtest_filter='STestAscirPerfV2.StRandAndRandn*'` |
| Error | Empty output and empty dims return `af::FAILED` | The two `*RejectEmptyOutputShapes` cases above |
| Formula | Recompute every archived case | `python3 autofuse/tools/modeling/v35/vector/rand/run_models.py --mode check` |
| Performance | Device measurement and error analysis | Pending collector and `results/<run_id>/` |

Acceptance: both UT/ST anchors pass and every formula case reports `PASS`; device error
conclusions follow once collection is archived.

## Design Document Checks

- [x] Cross-feature impact: documentation and an offline checker only; no change to Autofuse
  optimization, codegen or runtime interfaces, so SuperKernel, packaging and Python/C++
  bindings are unaffected.
- [x] Coding red lines: no production code change, no secrets, external-input indexing, integer
  overflow or resource-lifetime changes.
- [x] Test design: existing UT/ST assertions are the formula anchors plus a new offline case
  checker; C++ tests are unchanged.
- [x] Performance: not on the compile or runtime hot path; the tool is run manually.
