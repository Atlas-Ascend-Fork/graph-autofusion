# `Rand`/`Randn` Performance Model Checker

No device collector is archived for the v35 `Rand` / `Randn` ATT models. This directory contains
the offline formula checker only. See the
[`Rand`/`Randn` V2 performance model](../../../../../att/modeling/v35/vector/elewise/rand/design_en.md)
for the design, source references and known gaps.

## Formula

- `vector_groups = Ceil(Ceil(elems / outputs_per_counter) / 64)`, where
  `outputs_per_counter` is `Rand=4` and `Randn=2`.
- fp32/uint32/int32 output: `Rand = 28 + 85 * vector_groups`,
  `Randn = 35 + 123 * vector_groups`.
- fp16/bf16/uint16/int16 output: `Rand = 28 + 89 * vector_groups`,
  `Randn = 35 + 127 * vector_groups`.

The local [`cases.csv`](cases.csv) mirrors the model archive
[`cases.csv`](../../../../../att/modeling/v35/vector/elewise/rand/cases.csv) so the tool can run the
descriptor directly while the archive keeps the reference copy. `model_cycles` is derived from
the formula and `anchor` marks cases asserted by existing UT/ST. `Rand=113` and `Randn=281` for 129 fp32 elements match
`UTestAscirPerfV2.RandAndRandnModelVectorPhiloxCost` and `StRandAndRandnVectorPhiloxCost`.

## Usage

```bash
python3 autofuse/tools/modeling/v35/vector/rand/run_models.py --mode check
# or invoke the checker directly
python3 autofuse/tools/modeling/v35/vector/rand/check_formula.py
```

Each line reports `PASS/FAIL,api,dtype,elems,actual,expected`; mismatches return nonzero.

## Boundaries

- `--mode measure` / `--mode fit` are rejected because no device collector or samples are
  archived; the entry fails explicitly instead of producing results without measurements.
- The check does not replace device validation. After collection, archive
  `manifest.json`, `samples.csv` and `report.md` under
  `autofuse/att/modeling/v35/vector/elewise/rand/results/<run_id>/` and add the error analysis.
