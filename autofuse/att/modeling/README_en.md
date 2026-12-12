# ATT performance model archive

Archive model designs, descriptors and compact validation evidence by model family: [V1](v1/README_en.md) contains the A3 Load, Store and WhereExtend tail-block archives; [v35](v35/README_en.md) contains the A5 Store archive, existing calibrated models and [the calibration design](v35/design_en.md). `V2` is the v35 registration key, not a third platform family.

```text
modeling/
├── README.md / README_en.md
├── v1/
│   ├── README.md / README_en.md
│   ├── mte2/load/           # A3 evidence and original parameter snapshot
│   ├── mte3/store/          # A3 evidence and historical v35 parameter snapshot
│   └── vector/where_extend/ # A3 WhereExtend tail-block correction
└── v35/
    ├── design.md / design_en.md
    ├── common/op_head_cost/
    ├── mte2/{load,nddma}/
    ├── mte3/store/          # A5
    ├── vector/
    └── simt/gather/
```

Load collection archives map A3 to [v1/mte2/load](v1/mte2/load/README_en.md) and A5 to [v35/mte2/load](v35/mte2/load/README_en.md). A3/A5 paths in the original collection repository remain unchanged as evidence references.

Each model contains `design.md`, executable descriptors in `cases.csv`, and `results/<run_id>/` with version/command indexes, samples and reports. Existing summaries without a run ID remain directly under `results/`. The family is no longer repeated as `results/v35`. Run IDs such as `direct-store-v1` are experiment revisions, not the V1 platform. Placeholder categories do not prove model support.

Preserve units, sample IDs, train/holdout roles, coefficients and historical validity flags. Keep model and API versions explicit. Raw profiling, binaries and business tiling regression data are linked through versioned evidence indexes instead of copied here. Relative `case_inventory` and `reproduction` paths resolve from the manifest directory; external source roots retain their declared meaning. Collection and fitting code is in [modeling tools](../../tools/modeling/README_en.md).

## Format for future model designs

Use [v35/mte2/load/design-baseline_en.md](v35/mte2/load/design-baseline_en.md) as the format reference; the V1 example is [v1/vector/where_extend/design.md](v1/vector/where_extend/design.md). Keep each `design.md` concise and table-driven, in this order:

1. **Scope**: model/API version, platform, coverage and exclusions.
2. **Measurement methodology**: sampling, warmup, fixed variables, business gates and identity checks.
3. **Data and experiment design**: variables, entry points, evidence and purpose by stage.
4. **Formula and reproducibility**: formula skeleton with 【reproduce】/【table value】/【given】 provenance.
5. **Online parameter comparison**: original versus online or before/after values without silently changing semantics.
6. **Branches and implementation paths**: applicability, boundaries, source and test entry points.
7. **Offline reproduction and validation**: executable commands, coverage matrix and unexecuted items.

For behavior, interface or error-handling changes, also state design constraints, API/ABI compatibility, safety checks and acceptance criteria. Do not repeat the same content across sections; state “none” explicitly when no fitting, resource or interface change exists. Maintain `cases.csv` and versioned validation indexes with each model. Do not copy raw profiling, binaries or business regression data into the archive.

**An executable adjustment script is mandatory for every new model.** Later formula, coefficient or branch changes must update and reuse the archived script; editing only the design or the online formula is not allowed. The script must support `check`, `measure` and `fit`: validate archived inputs, produce compact samples, and consume archived samples respectively. If no new coefficient is needed, record `fit_required=false` instead of fabricating a fit.
