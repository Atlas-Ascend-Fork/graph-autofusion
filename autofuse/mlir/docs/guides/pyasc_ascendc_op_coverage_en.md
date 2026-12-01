# PyAsc AscendC Operator Coverage Matrix

> Document type: Capability reference

## Scope

This matrix records whether PyAsc `ascendc` / `emitasc` can express the Autofuse codegen operator families that need to be migrated in Phase 2.
The current conclusion is based on the op inventory extracted from the PyAsc TableGen `.td` source files. The specific semantics, tiling, shape,
buffer lifecycle, and code generation stability still need to be verified in subsequent vertical slices.

## Scanning Principle

`scan_pyasc_coverage.py` recursively scans the PyAsc `include/ascir/Dialect/Asc/IR/**/*.td` and
`include/ascir/Dialect/EmitAsc/IR/**/*.td`:

- For an explicit `def ... : SomeOp<"..."> { let arguments/results = ... }`, directly extract the op name, arguments, results, and TableGen type constraints.
- For a `def ... : SomeBaseOp<"...">;`, inherit `arguments/results` from the corresponding `class SomeBaseOp`.
- For the common PyAsc `defm` / `multiclass`, perform lightweight expansion that covers string concatenation such as `baseMnemonic # "_l0"`, generating ops such as `ascendc.add_l0`.
- The `constraint` / `type_hints` in the output are MLIR TableGen type constraints, which are not equivalent to the runtime dtype whitelist.

The script does not perform complete TableGen semantic interpretation. If later you encounter information that can be determined only by complex conditions, complex DAGs, or generated `.inc` files, you need to further integrate
`mlir-tblgen` generated artifacts for cross-validation.

## Initial Matrix

| Autofuse operator family | PyAsc support | Decision | Description |
|---|---|---|---|
| elewise | The current scan extracts 170 related ops | Selected as the first candidate slice | Covers the first vertical slice. The dtype, broadcast, and scalar variants still need verification |
| brc | The current scan extracts 2 related ops | Selected as the first candidate slice | Suitable for verifying the basic broadcast expression together with elewise |
| reduce | The current scan extracts 28 related ops | Deferred when the tiling/state support is incomplete | The reduce axis, workspace, tiling, and synchronization need verification |
| concat | **0**: The PyAsc dialect provides no data move / concat supply | Deferred | The 18 ops recorded previously all came from `OpVecDataMoveExt.td`. That file was never included by `Ops.td` and was deleted with L-17 on 2026-09-24. Supporting concat requires modeling in ODS first |
| gather | The current scan extracts 6 related ops | Migrate after the index/shape semantics are confirmed | Sensitive to index boundaries, mask, and dynamic shapes |
| transpose | The current scan extracts 6 related ops | Migrate after the layout expression is confirmed | Sensitive to layout, stride, continuity, and workspace |
| datacopy | The current scan extracts 22 related ops | Can serve as the memory movement verification slice | Sensitive to GM/UB address spaces, alignment, and pipeline lifecycle |
| cube | The current scan extracts 58 related ops | Not included in the first slice | Higher risks in compilation, tiling, workspace, and execution |

The current script extracts 613 PyAsc `ascendc` / `emitasc` ops in total. Among them, 292 map to the 7 supplied
Autofuse candidate families in the preceding table (none for `concat`). The other 321 are classified as `other`, meaning PyAsc ops not yet mapped to the Phase 2
first-batch candidate families.

## Scanning Commands

```bash
python3 autofuse/mlir/tools/af-mlir-tools/scan_pyasc_coverage.py
python3 autofuse/mlir/tools/af-mlir-tools/scan_pyasc_coverage.py --format json > /tmp/pyasc_ops.json
python3 autofuse/mlir/tools/af-mlir-tools/scan_pyasc_coverage.py --format csv --output autofuse/mlir/docs/guides/pyasc_ascendc_op_inventory.csv
```

`--check` compares the generated result with the in-repo snapshot. On any inconsistency, it exits with a non-zero code and prints the diff:

```bash
python3 autofuse/mlir/tools/af-mlir-tools/scan_pyasc_coverage.py \
    --format csv --check --output autofuse/mlir/docs/guides/pyasc_ascendc_op_inventory.csv
```

This command is already hooked into pre-commit (hook id `pyasc-op-inventory`): **After modifying any `.td` under `api/ascendc/`, you must regenerate
the CSV and commit it together**. Otherwise, the commit is blocked. The hook uses `always_run` instead of `files` because both the trigger source `api/ascendc/`
and the produced `.csv` are in the repository-level `exclude`. With `files`, the hook would always be Skipped. A full scan takes 0.1s.

The Markdown output contains the family summary and the complete op inventory. The CSV snapshot is saved in
`autofuse/mlir/docs/guides/pyasc_ascendc_op_inventory.csv` for easy filtering with spreadsheet tools. The JSON output targets subsequent automated consumption.
The main fields include:

- `op_name`: For example, `ascendc.data_copy_l0`, `ascendc.add_l0`, and `emitasc.call_opaque`.
- `td_symbol`: The symbol after TableGen def or defm expansion.
- `arguments` / `results`: Each item contains `name`, `constraint`, `type_hints`, and `raw`.
- `param_type_lists`: The parameter template mapping information used by the PyAsc emitter.
- `status`: `explicit-def`, `inherited-class`, `expanded-defm`, or `no-signature`.

The script output is candidate evidence and type constraints. It does not replace manual semantic review.

## Known Deviations

The snapshot is extracted from `.td` text without running TableGen. Therefore, there are three known distortions, which you need to discount when reading the numbers:

- **Loss of the `_reg` suffix**: `class UnaryRegOp` / `BinaryRegOp` / `VecScalarRegOp` pass `baseMnemonic # "_reg"`
  to `RegOp`, and the script takes only the arguments at the `def` level without following to the class base class for concatenation. As a result, `def AbsRegOp : UnaryRegOp<"abs", "Abs">`
  is recorded as `ascendc.abs`, while the real mnemonic is `ascendc.abs_reg`. 31 ops in `OpReg.td` are affected.
  Among them, `exp` / `log` / `xor` collide with the same-name real ops in `Adv/Math.td` as duplicate rows. Ops written directly as `RegOp<"...">`
  (such as `reduce_max_reg`) are not affected.
- ~~**Scanned files not included in the dialect**~~ **Disappeared (2026-09-24)**: 7 `*Ext.td` files that were never included by `Ops.td`
  were deleted with L-17. The three groups of duplicate rows they contributed (`broadcast` / `concat` / `reduce_prod`) disappeared together, and the concat
  family also dropped to zero. The exemption table of `check_ascendc_td_reachable.py` now contains only `Doc.td`. The FAMILIES table
  still references a never-existing `OpVecUnaryExt.td`, which does not affect the results.
- **`AnyType: $scalar` cannot get the name**: `VecScalarRegOp` in `Base.td` has an extra space after the colon, so the
  `:\$name` regex does not match, and the argument name is recorded as `?`. TableGen itself accepts this style, and the build is not affected.

The remaining two items are extraction-side issues, not ODS defects. Fixing them would substantially rewrite the snapshot and is left for separate handling.

There was once a fourth item, **which disappeared with the subtree split of L-17**: the `ApiExtensionHeader` added by autofuse in `Base.td`
carried a `code decl = [{ ... }]`, where the bracket balancing of the script broke, and the 35 multiclass entries after it in `Base.td`
were all unrecognized—`defm Abs : UnaryL012Op<...>` was recorded as a single line `ascendc.abs` (status
`template-instance`) instead of being expanded into `abs_l0` / `abs_l1` / `abs_l2`. Nobody noticed this item because its
symptom was 'dozens of missing lines' rather than an error. After the customized content moved into `Autofuse/`, `Base.td` returned to the upstream original state, and the snapshot
grew from 581 lines to 654 lines, with all the growth being expansion lines that should have existed (after deleting 7 dead files, it dropped back from 654 → 613). **The `code` block in `Autofuse/Base.td`
still breaks the parsing of that file. Only that file has no multiclass, so nothing is lost.**
