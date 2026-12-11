# Vector Performance Models

Follow the categories in `autofuse/codegen/api_call/`: `broadcast`, `concat`, `elewise`, `gather`, `reduce`, `transpose`.
Place `cast` under `elewise/cast` and add other elementwise API models under `elewise` as needed.
`vf` records modeling additions for fused vector instructions and the shared startup cost.
Archive datacopy load/store models under mte2/mte3 respectively; `utils` contains shared utilities, not model categories.

## Archived

- `elewise/rand`: Philox instruction sequence for `Rand` / `Randn` plus the `Randn` Box-Muller
  addition; see the [`Rand`/`Randn` V2 performance model](elewise/rand/design_en.md).

## Content to Add

- Modeling methods: derive v35 expressions from AscendC API implementation logic and document underlying cost sources.
- Test case design and execution instructions.
- Validation results, error analysis, and applicability.

See the [archive conventions](../../README_en.md) for the model file structure.
