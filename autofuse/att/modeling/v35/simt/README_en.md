# SIMT Performance Models

Archive modeling methods, experiment design, and validation-only results for the default Gather SIMT path.
No usable fitted parameters are provided for ATT estimation.

## Model

- [GatherSimt `aiv_total_cycles` model](gather/README_en.md)
- [Model design](gather/design_en.md)
- [Validation samples and report](gather/results/round4/)

The model covers the default `GatherExtend -> GatherExtendDefault -> GatherSimt` path:

```text
N_simt = ceil(ub_actual_size / 2048)
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

The `GatherExtendVReg`, `GatherExtendDataCopy`, `GatherExtendShortVector`, and
`GatherSimtParamFullLoad` specializations are outside this model.

## Archive Contents

`gather/` contains the design, cases, predictions, measurements, and error report.
`gather/experiments/` records the experiment design and evidence for each round.

See the [archive conventions](../README_en.md) for the model file structure.
