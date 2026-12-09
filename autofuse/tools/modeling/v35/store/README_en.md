# v35 Store batch experiments

Run from the repository root. For new descriptors or physical call experiments, follow the scripts in [experiments/](experiments/).

```bash
runner=autofuse/tools/modeling/v35/store/run_models.py
python3 "$runner" --list
python3 "$runner" --mode check
python3 "$runner" --mode measure --build-dir /path/to/dma-build \
  --device-lock /path/to/shared-device.lock --output /path/to/new-store-run
```

Build via the [DMA project](../dma/README_en.md#build), including `att_dma_store` and `att_dma_store_compact_loop`. Fitting needs NumPy and SciPy. Select experiment names to run a subset; `--dry-run` previews commands.

| Experiment | Cases and model | Policy and measurement |
| --- | --- | --- |
| `small_payload` | [FP32 small contiguous Store](../../../../att/modeling/v35/mte3/store/cases.csv) | Separate NORMAL and DISABLE; MTE3 slope at K=4/16. DISABLE is a control. |
| `aligned_medium` | [FP32 aligned medium payload](../../../../att/modeling/v35/mte3/store/results/aligned-medium-v1/cases.csv) | NORMAL, K=4/16 MTE3 slope |
| `aligned_concurrent` | [FP32 aligned multicore concurrency](../../../../att/modeling/v35/mte3/store/cases-aligned-concurrent.csv) | NORMAL, K=4/16 MTE3 slope |
| `compact_loop` | [FP16 short-row Compact LoopMode](../../../../att/modeling/v35/mte3/store/cases-compact-loop-short-row.csv) | NORMAL, K=1/4/16; primary model uses K=1 median; one and multiple rows fitted separately |

Each window has three warmups and ten valid samples. The collector validates output and guards; the parser matches profiling by launch index, cores, case and L2 hint. Contiguous Store uses `h + bytes/(a+b/cores)`. The short-row fit uses archived one-row training and first-round multirow training. Holdout, known and control errors are reported separately. Exact historical small-payload conditions are in the [original report](../../../../att/modeling/v35/mte3/store/results/pr2921-d68/report_en.md).

`--mode fit --samples-dir /path/to/samples --output /path/to/new-fit` reads `<experiment>/normal.csv`; small payload additionally needs `small_payload/bypass.csv`. Columns are `case_id,measured_cycles`, reusable from measure `samples.csv`. Offline IDs for medium, concurrent and Compact Loop remove the call-count suffix, for example `_4`. Results are stored as per-experiment/policy `report.json` and batch `summary.json`. Adjacent-slice aggregate Store and early V1 Store still lack dedicated collection experiments.
