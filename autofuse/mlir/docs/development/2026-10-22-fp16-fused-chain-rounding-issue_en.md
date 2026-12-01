# Semantic Difference Between the FP16 Fused Chain and eager Intermediate Rounding

> 2026-10-23: The elementwise NPU special task has been withdrawn. The commands and results below are historical records; reproduction requires the commit before withdrawal, `0706a660dee787142366e65c43c7abe409f1aa89`.

## Status

Recorded on 2026-10-22; the change is deferred. Whether to adjust the business computation semantics or the test oracle / precision standard is to be decided later.
Currently, the upcast logic, test tolerances, and failure judgments are not modified, and these failures are not re-recorded as passes.

## Symptom and Scope

With fixed input seed=0 and the original `rtol=atol=1e-3`, the NPU `elewise_matrix.py` passes 89 of 96 items, and 7 items fail numerically.
All failures come from FP16 multi-operator fused chains:

| Shape | Failed cases |
|---|---|
| `(16,32)` | `chain_diamond` and `chain_long` |
| `(16,37)` | `chain_diamond` and `chain_long` |
| `(2048,128)` | `chain_mul_add`, `chain_diamond`, and `chain_long` |

The failure lists, mismatched element counts, maximum absolute/relative errors, and report locations are identical between `c0b1acd8` before the change and `203633ac` after the scratch change.
This symptom is not a regression introduced by the current `life_time_axis_id` / `scratch_roles` changes.

## Verified Cause

The CPU eager oracle of the test produces FP16 results operator by operator, including the FP16 rounding between operators.
The device-side fusion frontend upcasts inputs to FP32, keeps FP32 intermediate computation inside the chain, and converts back to FP16 at the end.

The torch_npu implementation in the device environment can be traced to:

- `_inductor/ascendc/npu.py`: Input loading uses `upcast_dtype=True`.
- `to_dtype` in `_inductor/ascendc/asc_overrides.py`: Maps the target computation types of FP16/BF16 to FP32.
- The actual HintGraph already contains the input FP16→FP32 Cast and the output FP32→FP16 Cast. The precision policy is applied before MLIR lowering.

Additional probes cover three fused chains × three shapes, 9 items in total. All NPU outputs are element-wise identical to the CPU result of "converting the same FP16 inputs to FP32, computing the whole chain, and then converting back to FP16".
None of these 9 items is bit-identical to the per-operator FP16 eager result, and the preceding 7 items exceed the existing tolerance.
This evidence supports a difference in intermediate rounding semantics and shows no scratch reuse or transfer overwrite error.
This conclusion is limited to the verified cases. It must not be taken as proof that all FP16 differences are acceptable.

## Pending Decisions

- Whether to require the fused path to preserve the per-operator FP16 rounding semantics. If required, the corresponding rounding boundaries should be kept in the frontend.
- Whether to allow FP32 intermediate computation. If allowed, the recording standards for the oracle, tolerances, and eager deviations need to be clarified.
- Do not loosen the global tolerance directly. Determine the precision contract first, and keep the verification that can identify real numerical errors.

## Reproduction and Evidence

Run in the configured NPU test environment (reusing the original test entry):

```bash
python3 autofuse/mlir/test/e2e/npu/elewise_matrix.py \
  --group chain --dtypes f16 --mode mlir --steps 0 \
  --work-dir /tmp/fp16-chain-rounding
```

The local evidence of this round is at the following paths under the repository root. They are run artifacts not committed to the repository:

- `build/scratch-npu-203633ac/comparison/comparison.json`: Item-by-item comparison before and after the change.
- `build/scratch-npu-203633ac/comparison/before/elewise_matrix.log` and `after/elewise_matrix.log`: Original logs.
- `build/scratch-npu-203633ac/investigation/fp16_metrics.jsonl`: Upcast oracle comparison of the 9 items.
- `build/scratch-npu-203633ac/investigation/fp16_*.pt`: Inputs, actual outputs, and the two reference outputs.
- `build/scratch-npu-203633ac/investigation/frontend/`: Snapshot of the frontend source code related to the device environment.
