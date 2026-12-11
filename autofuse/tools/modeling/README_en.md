# ATT modeling tools

Tools are grouped by model family. [V1](v1/README_en.md) contains the WhereExtend tail-block adjustment script; [v35](v35/README_en.md) contains DMA, NDDMA, MTE2 fitting, GetOpHeadCost, Gather and IsInf tools. Model designs, cases and compact results are in the [model archive](../../att/modeling/README_en.md).

The six existing tool groups moved under `v35/`; `op_head_cost` moved to `v35/common/op_head_cost`. Each project remains complete, including NDDMA predictor JSON inputs. Existing CLI arguments, targets and schemas are unchanged. Update script paths; no compatibility copies or platform dispatcher are provided. Use explicit private build/output directories and the existing shared device locks. Do not copy CANN or save tensor dumps.

Paths in commands are relative to the repository root unless stated otherwise. CMake/Python defaults resolve from their source location. Runtime architecture, API header version and model family are separate experiment properties. Templates and tiling diagnostics remain in [ATT Analyze](../att_analyze/README_en.md).

## Models and reproduction

Every new model must archive an executable adjustment script, and later changes must update and reuse it. A model design should link the actual production branch, synthetic cases, collector and fitter, and record dtype, shape, stride, execution path, measurement protocol and device environment. Tool entries should link back to the design and input lists. Keep training and holdout independent; report formula, error, out-of-domain controls and the production default choice. Save raw profiling and fitting outputs in a separate run directory.

[Transpose and double-buffer DMA](v35/dma/README_en.md#rerun-dma-model) provides an executable example with model mapping, replaceable synthetic CSV and fitting terms, and environment/input fingerprints. New physical paths need a corresponding collector. Formula UT, offline recomputation and device measurements cover different scopes.

<a id="api-batch"></a>

## Batch modeling by API

| API | Entry | Registered experiments |
| --- | --- | --- |
| [v1 WhereExtend](v1/vector/where_extend/run_models.py) | [run_models.py](v1/vector/where_extend/run_models.py) | Tail formula checks, UT measurement and coefficient-free reproduction |
| [v35 NDDMA](v35/nddma/README_en.md#batch-models) | [run_models.py](v35/nddma/run_models.py) | 23: Round1–5, dense_padded_2d, padded, lanes, direct_store, same_loop_wide_group, wide_ng2, narrow_source, padded_ng2 and sparse/special ND experiments |
| [v35 Load](v35/load/README_en.md) | [run_models.py](v35/load/run_models.py) | 21: small payload, low-core single row, dense, strided, Compact, FP16 packed 2D and LoopMode |
| [v35 Store](v35/store/README_en.md) | [run_models.py](v35/store/run_models.py) | 4: small contiguous, aligned medium, aligned concurrent and short-row Compact LoopMode |
| [v35 IsInf](v35/vector/isinf/README_en.md#batch-models) | [run_models.py](v35/vector/isinf/run_models.py) | FP16/FP32 aligned repeat sweep |
| [v35 `Rand`/`Randn`](v35/vector/rand/README_en.md) | [run_models.py](v35/vector/rand/run_models.py) | Formula check with the 113/281 anchor for 129 fp32 elements; no device collection |

All support `--list`, selecting names or running all, `--mode check` for archived inputs, `--mode measure` for device collection and fitting, `--mode fit` for `--samples-dir` input, and `--dry-run` for plans. Measure and fit need a non-existing `--output`; each experiment writes `run.log` and results and the root contains `summary.json`. Failed dependencies are blocked while independent experiments continue; the runner returns nonzero. Device collection is serial and uses the shared `--device-lock`.

### Adding an experiment

Add a module under the API's `experiments/`; its file stem is the name and module docstring appears in `--list`. Underscore-prefixed modules are helpers. `commands(args, output)` returns ordered argv lists and must only construct commands for dry-run. `args.mode` and `args.samples_dir` describe mode and archived input. Declare dependencies with `REQUIRES = ("upstream",)` and read their output from `output.parent / "upstream"`; the runner schedules them. See [lanes](v35/nddma/experiments/lanes.py) and [Round2](v35/nddma/experiments/round2.py). Collectors must share the device lock; designs must link product branch, cases, entry and fitting protocol.

<a id="model-reproduction-gaps"></a>

## Reproduction coverage and gaps

| Model or path | Evidence and remaining gap |
| --- | --- |
| v35 FP32 batched-plane and lane-swap NDDMA | [Mapping and commands](v35/dma/README_en.md#rerun-dma-model) link code, design, CSV, accuracy, collection, fitting and holdout; the [end-to-end script](v35/dma/reproduce_transpose_copy.py) compares default and fixed PGO. Extend same-path CSV shapes/strides/cores; multivariate fits and new physical paths need additional support. |
| v1/A3 Load and Store | [Load](../../att/modeling/v1/mte2/load/README_en.md) and [Store](../../att/modeling/v1/mte3/store/README_en.md) contain historical evidence. Missing: synthetic cases, collectors and fit entry validated against current V1 API on A3; historical v35 Store snapshots do not calibrate V1. |
| Early v35 DMA | [DMA collection](v35/dma/README_en.md), [offline recomputation](v35/mte2/README_en.md), and [NDDMA collection](v35/nddma/README_en.md) cover many descriptors, but some original collectors and exact runtime conditions are missing. Reproduction needs matching device API, call loops, cache strategy and environment. |
| Cast, Compare, Where, IsNaN, IsFinite, Reduce | [Vector archive](../../att/modeling/v35/vector/README_en.md) includes designs, formulas or branch UTs and some measured CSVs. Independent device collection/fitting matching each archived CSV and production API is missing. |
| SIMT Gather | [Round4](../../att/modeling/v35/simt/gather/results/round4/report.md) supports error recomputation; [Gather tools](v35/vector/gather/README_en.md) collect bank/mask components. GatherSimt wrapper/real-entry collector and fit coefficients are missing; component cycles differ from full-path cycles. |
| Vector Transpose and TrueDiv/Rsqrt VF | [Transpose components](v35/vector/gather/README_en.md) and [VF instructions](v35/vector/vf/README_en.md) can be recollected. Full templates need matching shape/stride cases and collectors; existing instruction parameters are checked mainly by targeted UT. |
| IsInf | [Collector and fitter](v35/vector/isinf/README_en.md) exist; archived fitting uses placeholder samples and needs device sampling and independent holdout. |
| `Rand`/`Randn` | [Formula checker](v35/vector/rand/README_en.md) and [model design](../../att/modeling/v35/vector/elewise/rand/design_en.md), anchored by targeted UT/ST. Missing target-device collector, samples and independent holdout; dense/SIMD/SIMT/tensor-seed branches are not separated yet. |
| FP32 full-payload Softmax | [Model documentation](../../att/modeling/v35/vector/softmax/README_en.md) references private collection/evaluation; public repo has targeted UT but lacks the collector and synthetic inputs. |

To close a gap, freeze the production branch and physical device API, create matching synthetic cases and collection commands, validate the formula with independent holdout, then compare fixed fast/slow candidates against production ordering. Keep point samples, fit outputs and raw profiling in the private archive.
