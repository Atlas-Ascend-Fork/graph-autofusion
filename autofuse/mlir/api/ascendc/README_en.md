# AscendC API Layer (Forked from PyAsc)

This directory contains the dialect/conversion/serialization implementations that AFIR depends on for lowering toward the AscendC APIs. The code is forked from
[PyAsc](https://gitcode.com/cann/pyasc.git), with autofuse customization changes made on top of the upstream `master`.
For which upstream commit is the current fork baseline, see the last row of the '0. Upstream sync records' table below.

AFIR will lower to multiple target APIs/ISAs in the future (AscendC APIs,
PTO-ISA, CCE intrinsics, and so on). `api/` is the unified container of these lowering targets, and `ascendc` is one specific implementation.
Future sibling directories under this directory are expected to be `api/pto_isa/`, `api/cce_intrinsic/`, and the like. For the overall architecture and the position of this directory in
the `conversion/AFIRToAscendC` lowering path, see [../../docs/README_en.md](../../docs/README_en.md)
and [Autofuse MLIR architecture refactoring design](../../docs/design/2026-08-06-autofuse-mlir-architecture-refactoring_en.md).

PyAsc is no longer introduced as a git submodule. Instead, the source code is copied directly and evolved as a fork (not automatically following the upstream), for the following reasons:

- Autofuse requires continuous customized development of the AscendC dialects/conversions (adding operators and modifying emit logic). Under the submodule + patch
  workflow, these changes need to be maintained as patch files. The number and size of patches would grow uncontrollably over time, and the conflict cost keeps increasing.
- After direct copying, these changes can be managed with regular code review and git history, without dedicated patch export/application scripts.

## 0. Upstream Sync Records

After each code sync from the upstream PyAsc, append a row to the following table (append at the end of the table, with the latest record at the bottom), recording the sync time and
the upstream commit synced to, so that the distance between the current fork baseline and the upstream is easy to see.

| Sync date | Upstream commit | Description |
|---|---|---|
| 2026-08-26 | `45f4198` | Initial fork baseline: autofuse customization changes made based on the latest commit of the upstream `master`. After that, the upstream is no longer followed as a submodule |
| 2026-09-20 | `b44c97b` | Full sync of the upstream `master`. Only `1677997` (infra upgrade: pass renames/options, Reg API, and CVGroup normalization), `3d2e2ff` (APIs required by Linear / fused infer attention), and `86c84f9` (Asc trunk changes made along with AscTile) land in `include/ lib/ bin/`. The other 8 commits touch only python/test/docs/CI and are skipped per the copy plan in section 1 |

## 1. Code Copy Plan

Copy only the parts necessary for building into the targets. Do not copy the project/community collaboration support files of PyAsc itself.

Copied (the original directory structure and file contents are kept as upstream, making it easy to compare against upstream diffs later. The few places that had to be modified in place are
listed one by one in section 4):

```
api/ascendc/
├── CMakeLists.txt      # Simplified from the PyAsc top-level CMakeLists.txt, with the python/test related parts removed
├── include/ascir/       # Dialect / API header files, copied as-is
├── lib/
│   ├── Dialect/         # Asc and EmitAsc dialect implementations
│   ├── Target/          # AscendC code serialization (Target/AscendC)
│   └── TableGen/        # Generators such as GenAPITypedefs / GenAPITypes / GenOpEmitDecls
└── bin/
    └── ascir-translate.cpp   # The only standalone executable tool actually used by autofuse
```

The ops / emitters / interfaces added by autofuse itself **are not written into any upstream file listed above**. They are concentrated in the three
`Autofuse/` subdirectories. See section 4 below.

Not copied (the project support files of PyAsc itself, which autofuse does not need):

- `python/` (`python/asc/` and `python/src/` pybind11 bindings) and `include/ascir/Extension/`
  (`PyOpBuilder.h` and `PythonExtension.h`, which directly `#include <pybind11/pybind11.h>`)—autofuse currently has
  no code that `import`s the PyAsc Python package and does not use the `libpyasc` pybind module. If you really need to manipulate the AscendC dialect from the Python side
  in the future, evaluate whether to introduce it as needed then.
- `experimental/` (the AscTile dialect and its lowering)—the upstream itself marks it as experimental, the default build switch is off,
  and it has no overlap with the AFIR lowering path.
- `test/`, `python/test/`, `python/tutorials/`, `docs/`, and `scripts/`
- `bin/ascir-opt.cpp` and `bin/ascir-lsp.cpp` (not referenced by any build/script/document in the whole repository. Only the actually used
  `ascir-translate` is kept)
- `.clang-format`, `.clang-tidy`, `.pre-commit-config.yaml`, `classify_rule.yaml`,
  `torch_npu_install.sh`, `CONTRIBUTING.md`, `SECURITY.md`, `OAT.xml`,
  `requirements-build.txt`, `requirements-runtime.txt`, `pyproject.toml`, `setup.py`, and `LICENSE`
  (the packaging, community collaboration, and compliance scanning support of PyAsc as an independent Python package/open source project, removed together with the fork,
  following the corresponding repository-level conventions of autofuse uniformly)

## 2. Code Dependency Principles

To keep this fork code as 'clean, independent, and easy to sync' as possible, the following principles are agreed:

1. **Expose only the public headers under `include/ascir/` externally**. AFIR-side code (`conversion/AFIRToAscendC`,
   `tools/af-opt`, and so on) is allowed to include only the public headers under `#include "ascir/..."`,
   and is not allowed to directly include `lib/` internal implementation headers or `.cpp` files. This boundary was already the de facto status before copying,
   and it continues to hold after copying.
2. **Couple through CMake targets instead of source paths**. The AFIR side depends only on the targets `MLIRAsc`, `MLIRAscTransforms`,
   `MLIRAscUtils`, `MLIREmitAsc`, and `MLIRTargetAsc`, and does not assume the internal
   directory/file division of `api/ascendc/`. The internals can be refactored freely. As long as these target names and their public header files remain unchanged, external code is unaffected.
3. **The internals of `api/ascendc/` do not include code from other autofuse directories** (no reverse dependency on `dialect/AFIR`,
   `conversion/`, `bridge/`, and so on). Keeping one-way dependencies avoids circular dependencies and preserves the possibility of splitting
   `api/ascendc/` into a separate repository in the future.
4. **Do not introduce build dependencies beyond what building the targets requires**. Dependencies such as Python3/pybind11 that PyAsc originally introduced for building Python
   bindings have been removed. When adding build options to `api/ascendc/` later, they likewise serve only the single goal of 'building the MLIR C++ targets' and
   do not reserve switches for hypothetical future uses.
5. **Keep the internal namespace/include paths as `ascir::` / `ascir/...` unchanged**. Do not confuse them with the autofuse-own
   `autofuse/ascir/` (`ascir_ops.h` and the like)—they are same-named but completely different code. `api/ascendc/`
   is exposed externally only through the target names mentioned in point 2 above, and there is no header path conflict.

## 3. Methods and Strategies for Syncing Updates from the Upstream PyAsc

The submodule + automatic patch application approach is no longer used. Instead, **manual on-demand syncing** is adopted:

1. When you need to refer to an improvement of the upstream PyAsc (bug fix, new operator support, and so on), clone the upstream repository to a local temporary directory.
   Based on the upstream commit recorded in the latest row of the '0. Upstream sync records' table in this README, use `git log`/`git diff` to find
   the relevant upstream commits.
2. Use commands such as `git diff <base>..<upstream_commit> -- include/ lib/` to generate a diff targeting this directory structure.
   After manual review, decide whether to manually apply it to the corresponding paths under `api/ascendc/` (because directories such as `python/` and `test/` are no longer copied,
   upstream diffs involving these paths are skipped directly).
3. After applying, note the source in the commit message of the corresponding change (for example, `sync from pyasc <commit-hash>: <upstream summary>`),
   making it easy to trace the original origin of this code later. However, patch files or automated sync scripts do not need to (and should not) be kept—
   this is a one-time manual porting action. After porting, the code is regarded as code maintained by autofuse itself.
4. If autonomous evolution different from the upstream implementation has already occurred in this directory (for example, custom operators or custom emit logic),
   syncing upstream changes must not break this autonomous evolution. On conflicts, prefer keeping the autofuse implementation, selecting only the upstream parts
   that do not conflict with the autonomous evolution and are truly valuable (such as upstream bug fixes).
5. Periodically (with no fixed cycle, depending on upstream activity and autofuse's own needs) review the upstream repository changelog once,
   and evaluate whether there is content worth syncing. Do not pursue 'staying consistent with the upstream'; pursue only 'absorbing valuable changes as needed'.
6. After each sync round, regardless of the actual change size, append a row to the '0. Upstream sync records' table, recording the sync date and
   the upstream commit synced to this time (take the latest upstream commit referenced this time; it does not have to be the upstream HEAD), making it easy to
   quickly locate the starting point in later syncs without digging through the commit history.

## 4. autofuse Customization: The `Autofuse/` Subtree and Upstream Seams

Section 1 says 'file contents are kept unchanged'. This is guarded by one convention: **ops, emitters,
interfaces, and attributes added by autofuse always go into the `Autofuse/` subtree and are not written into upstream files**. Otherwise, upstream files would be gradually turned into
autofuse files—in the previous round, 345 of the 386 lines in `Basic/OpVecBinary.td` were added by autofuse,
and one full sync required manually resolving 13 conflicts.

Three subdirectories:

```
include/ascir/Dialect/Asc/IR/Autofuse/    # ODS: ops / interfaces / attributes
├── Ops.td            # The only entry, included by the last line of the upstream ../Ops.td
├── Base.td           # ApiExtensionHeader and SrcTensorsFromSrc
├── Interfaces.td     # Autofuse_OpInterface + ApiExtensionOpInterface (its own tablegen entry)
├── Attributes.td     # The ReduceLayout enum, included by the last line of the upstream ../Core/Attributes.td
└── Op*.td            # defs of each operator family

include/ascir/Target/Asc/Autofuse/        # emitter declarations
├── Ops.h             # PrintableOpTypes + printModulePrelude, the only header included by Translation.cpp
└── *.h

lib/Target/AscendC/Autofuse/              # emitter implementations (CMake uses GLOB_RECURSE, so adding files requires no change)
└── *.cpp
```

### Seams

Adding a new op / emitter **does not need to touch upstream files**: add a def to `Autofuse/Op*.td`, and add one line each to
the include list of `Autofuse/Ops.td` and `PrintableOpTypes` in `Autofuse/Ops.h`.
The following are all the places where the subtree is wired into the upstream. The only occasion to modify them is 'the subtree gains a new kind of thing':

| Upstream file | Content | Why it must be here |
|---|---|---|
| `include/ascir/Dialect/Asc/IR/Ops.td` | `include "Autofuse/Ops.td"` | Ops must enter the same `-gen-op-decls`/`-gen-opemit-*` batch |
| `include/ascir/Dialect/Asc/IR/Core/Attributes.td` | `include "Autofuse/Attributes.td"` | Enums must enter the same `-gen-enum-decls` (this backend does not filter the main file) |
| `include/ascir/Dialect/Asc/IR/CMakeLists.txt` | 3 lines, opening a tablegen entry for `Autofuse/Interfaces.td` | `-gen-op-interface-decls` **emits only interfaces defined in the main file** (`getAllInterfaceDefinitions` in `OpInterfacesGen.cpp` explicitly filters by `getMainFileID()`), so interfaces cannot ride along through include |
| `include/ascir/Dialect/Asc/IR/Asc.h` / `lib/Dialect/Asc/IR/OpInterfaces.cpp` | 1 line each, including the `.inc` generated by the previous item | Same as above |
| `lib/Target/AscendC/Translation.cpp` | Include `Autofuse/Ops.h`; `printModulePrelude`; the second `addCases` | `addCases` can be called twice anyway, and the upstream giant tuple needs no change |
| `lib/Target/AscendC/External/Arith.cpp` | Include + 1 line changing to `getResultBitWidth` | The emitter of the upstream `MulUIExtendedOp` cannot be replaced by an overload and can only be modified in place. The rule itself lives in the subtree, shared by both sides |

### Changes That Cannot Be Moved Out and Stay in Upstream Files

- The default value of `VecScalarL2Op::isSetMask` in `IR/Base.td` (`UnitAttr` → `DefaultValuedAttr<BoolAttr, "true">`).
  TableGen cannot reopen a class, and this change modifies the ODS of **upstream ops** (`adds` / `muls` ...).
- The two `getOrCreateName` overloads in `Target/Asc/CodeEmitter.h`. They are member functions. The generated emitter
  calls them as `emitter.getOrCreateName(...)`, and external functions cannot hook in.
- `bin/ascir-translate.cpp` registers the affine and bufferization dialects.
- In-place modifications related to adapting to the upstream LLVM version (`applyPatternsAndFoldGreedily` → `applyPatternsGreedily`,
  `builder.create<X>(...)` → `X::create(builder, ...)`, one more argument for `TableGenMain`, and so on). These were never
  'customizations' in the first place. When syncing the upstream, just weigh them against the new upstream style.

### Newly Added td Files Must Be Wired into the Include Graph

`Autofuse/Ops.td` is the only entry. A new file must add one line to its include list; otherwise, none of its defs will
be expanded by tablegen—**mistakes do not error, and correct wiring still goes unused**. This is not hypothetical: the initial integration brought in 7 `*Ext.td` files that
were never included, and their 41 defs stayed dead text. When wiring `afir.where` and `afir.clip_by_value`, they were twice nearly
mistaken for ready-made supply. They were deleted on 2026-09-24. `tools/af-mlir-tools/check_ascendc_td_reachable.py` is
the gate guarding this rule.

### Formatting

This whole directory is in the repository-level pre-commit `exclude`, and so is the `Autofuse/` subtree: it is written in the upstream style
(4 spaces, 120 columns, and Allman function bodies). Staying consistent with the adjacent upstream files is more useful than staying consistent with the rest of the autofuse code.
Do not run the repository `clang-format` on this directory.
