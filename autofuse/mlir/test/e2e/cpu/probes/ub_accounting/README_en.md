# MLIR UB Accounting Chain Audit (2026-10-19)

The scope is the current workspace's scheduling resources → ATT UB constraints and tiling fields → bridge → MLIR resource materialization and lowering.
This round only collects evidence. It modifies no production implementation, common helper, or release gate. The new probes construct capacity-inconsistent scenarios from copies of existing lit inputs,
which does not mean the normal scheduler/ATT has produced such inputs, and no device kernels were executed.

## Conclusion

No measured counterexample of newly missed UB accounting on the normal ATT → MLIR path has been found. Two capacity check gaps in MLIR are confirmed.
Both problematic inputs pass not only `afir-memory-allocate` but also `afir-to-ascendc-pipeline`, each returning 0.

| Input | Resource capacity | Member demand / total allocation | memory-allocate | Full lowering |
|---|---:|---:|---:|---:|
| Normal control | queue single slot 64B | Two 16xf16 members, 64B in total | 0 | 0 |
| Insufficient single slot | queue single slot 32B | Two 16xf16 members, 64B in total | 0 | 0 |
| Total over limit | target UB 196608B | Two slots × 131072B = 262144B | 0 | 0 |
| Zero-length negative control | queue single slot 0B | Members 64B in total | 1 | 1 |

### Member ranges are not compared against the resource capacity

`conversion/AFIRToAscendC/MemoryAllocate/CanonicalMaterialization.cpp::materializeLocalMember`
accumulates offsets for queue members and checks integer addition overflow, but does not check `offset + memberBytes <= slotBytes`.
The insufficient-single-slot artifact keeps `init_queue(..., 1, 32)`, `subindex(raw, 32)`, and
`data_copy_pad_extend` for the second member. The second member's start already reaches the end of the resource, yet the lowering still succeeds.

Non-queue resources likewise have no independent view-span check: the non-queue branch of the current `materializeLocalMemberSize` returns the resource size directly,
and `materializeLocalMember` returns directly after constructing the non-queue view. This round's dynamic probes pin the queue path only.
The preceding non-queue static observation is not counted as an independent device out-of-bounds conclusion.

### The final InitBuffer total is not compared against the UB cap

`conversion/AFIRToAscendC/MemoryAllocate/CanonicalResources.cpp::createCanonicalResources`
emits `InitBuffer` per resource, each checking positivity and alignment overflow, but does not sum them and compare against the target UB capacity.
The total-over-limit input explicitly carries `#afir.target<..., ub_size = 196608>`, and the final output is still a queue of two slots of 131072B each.

The production tiling entry first deducts the 256B reserve and solves the UB constraints through ATT. That is the existing production capacity guarantee;
this probe uses direct AFIR input and deliberately bypasses ATT to check whether downstream can find the inconsistency.
Therefore the result should be stated as 'MLIR lacks cross-validation of capacity', not as 'ATT has already missed 64KB' or 'out-of-bounds necessarily occurred on the real device'.

## Cause Tracing

This section is based on the current source, `git show` / `git log -S`, and existing design records. No historical versions were built.
The historical localization explains when the checks were already missing, and does not infer the committers' subjective intent.

### Member boundaries: allocation capacity and slice demand never formed a validation relation

- In the `49e46f35` (`feat: complete AFIR canonical IR and lowering`) version,
  `AFIRMemoryAllocate.cpp::materializeLocalMember` already had only the offset addition overflow check,
  with no comparison against the owning resource's capacity. That version's `createCanonicalResources` also materialized per resource without accumulating the UB total.
- The current `createQueueResource` hands the aligned capacity to `TPipeInitQueueOp`. The member materialization side's
  `LocalSlab` carries only `raw`, `rawType`, `offset`, and `queue`, with no capacity SSA value.
  The actual span of a queue member is computed separately by the vectorized repeats/strides. The two computation chains have no comparison point,
  so even when 'no integer overflow' holds, 'the member crosses the allocation end' is still possible.
- `b9f830a0` changed the UB allocation size to read ATT's `q<ID>_size` / `b<ID>_size`, fixing the problem of allocating by the whole
  logical tensor. `3174947a` then changed it to `size_from_resource`, avoiding descriptors referencing the wrong resource field.
  These changes secure the size source and resource identity, but did not add the capacity-versus-member-demand comparison, nor are they the commits that removed such a check.
- The existing `afir_memory_allocate_shared_queue_members.mlir` was added at `b9f830a0`, covering the correct offsets of two 32B members in a
  64B slot. That positive case cannot distinguish 'offsets correct' from 'capacity also checked'.
  The exception test matrix of the architecture design `2026-09-09-afir-public-dsl-architecture-design.md` explicitly lists
  'out-of-bounds view'. Therefore this should be regarded as capacity verification not yet implemented, not as the design explicitly allowing out-of-bounds.

### UB total: the ATT-dependent budget is not cross-checked with the final lowering allocation

- The initial canonical allocator already had the per-resource materialization structure. The normal path's capacity constraint is solved on the host ATT side,
  and MLIR consumes resource sizes. The commit message of `3174947a` and the current `materializeResourceSize` comment explicitly record this division of labor.
  Direct AFIR can also construct resources with constant `size_bytes_expr`, yet there is no extra total-capacity check to cover the ATT-bypassing path.
- In `AFIRToAscendCPipeline.cpp`, MemoryAllocate runs before SelectImplementation, and later lowering
  can still generate `ConstBlockTensor`. Therefore counting only the resources at MemoryAllocate time does not equal the final total allocation.
  The current constant allocation matches the ATT reservation rules, but the two are maintained separately.
- `2026-09-17-afir-op-completion-elementwise-progress.md` has recorded this separation: ATT's extra constant budget
  and MLIR's 32B constant blocks share no assertions, with an example that adding constants without syncing ATT may miss budget.
  This supports the cause judgment of 'missing final cross-validation', and does not mean the hypothetical scenario has already occurred in the current version.

### Relation with legacy and recent changes

In the legacy default ATT path, `codegen_kernel.cpp::InitTQueBuffers` / `InitTBufBuffer` also directly consume
`t->q<ID>_size` / `t->b<ID>_size`, and `TensorAlloc` slices directly by `que_share_offset`.
These functions do not generate the preceding capacity comparisons. Therefore the two gaps cannot yet be called an MLIR budget regression relative to legacy.
The comparison here is of codegen behavior, and does not assert that the CANN SDK internals completely lack runtime checks.

`e1ec36a0` split the allocator into multiple files, with the commit message explicitly stating the method bodies were moved as-is. The missing checks existed before the split.
`42337250` later adjusted the offset handling of non-queue members, and is not the starting point of this round's queue counterexamples.
Overall judgment: the two issues are existing gaps where the resource materialization stage inherited the upstream budget-trust assumption without completing downstream capacity verification.
They were not caused by the recent ArgMax convergence changes, and there is no evidence that the normal ATT flow is currently missing accounting.

## Parts Verified Consistent

- `common/ub_expr/asc_graph_ub_expr_builder.cpp` aligns tensor byte counts to 32B and aggregates demands by resource ID,
  counting slots for queues, applying an 8192B lower bound to tmp resources, and counting extra constants and the API reserve into the UB expression.
- `att/gen_model_info/gen_model_info.cpp::RefreshCommonUbExprContext` writes that expression back into the ATT constraints and resource fields.
- `bridge/ScheduleToAfir/ScheduleToAfir.cpp::AppendTensorFacts` uses `sizeFromResource` for UB;
  `AfirBuilder.cpp::makeTmpBufferAllocation` likewise references `b<ID>_size`, without re-charging by the full logical tensor size.
- MLIR merges physical resources by space, queue/TBuf type, and buffer ID. Queue slots take the maximum, and alignment aggregates.
- The lowering-created `Rsqrt` f32 constant 1 and `LogicalNot` f16 constant 1 each occupy 32B, deduplicated by type and value,
  matching the ATT extra budget of `common/common_utils.cpp::GetApiExtractDupSet`.
  The two are maintained separately and currently match, but there is no automatic check binding the budget to the final allocation.
- Re-running the existing ArgMax same-schedule audit: the resource fields and roles of 8 cells and 12 candidates match. The sizes of the 8 selected tilings
  are all positive and 32B aligned, with the total UB allocation within budget. That coverage is in `argmax_same_schedule/README.md` of historical commit `f5efee6a`.

The previously proven small-tile real-device probe finding—that the common ArgMax helper writes past the source buffer—still holds.
Source access boundaries and the scratch/total UB budget are different check items, and the 8KB tmp lower bound cannot prove source buffer access safety.

## Reproduction and Evidence

Run in the existing development container from the repository root:

```sh
python3 autofuse/mlir/test/e2e/cpu/probes/ub_accounting/run.py
```

On Mac:

```sh
AF_CANN_VOLUME=af-cann-910 \
AF_CANN_INSTALL_PREFIX=/usr/local/Ascend/cann-9.2.0 \
bash autofuse/mlir/scripts/enter_dev_container.sh -- \
python3 autofuse/mlir/test/e2e/cpu/probes/ub_accounting/run.py
```

Artifacts are under `build/ub-accounting-20261019/`, including the four inputs, two-stage outputs, stderr, and a `summary.json` recording exit codes,
allocation amounts, input fixture hashes, and existing assertions. A script return of 0 only means the normal control and the zero-length negative control behave as expected.
The acceptance status of the other cases is per `summary.json`, and does not mean all capacity safety checks pass.

This round uses the existing `af-opt` (LLVM 21.1.8, built later than the audited resource materialization sources) and does not rebuild the implementation.
The test constructs counterexamples explicitly with constant `size_bytes_expr`. It is not equivalent to having covered dynamic shapes, all operator APIs' internal scratch,
all lifetime combinations, or all chips, and has not verified the failure manifestation through device execution.

### Code Review Check Results

- [x] Coding red lines: Read `docs/guidelines/编码红线.md`. This round focuses on sizes, offsets, overflow, and capacity boundaries. The preceding gaps are recorded.
- [x] Cross-feature impact: Read `cross_feature_check.md`, involving the Autofuse codegen/tiling/AscendC resource chain. This round only adds diagnostic probes, with no production API/ABI, SuperKernel, binding, or delivery changes.
- [x] Contribution conventions: Read `CONTRIBUTING.md`. No commits, PRs, or release artifacts were created.
- [x] Code format: Read `.clang-format`. No C++ was modified this round. The Python probe passes syntax checking.
- [x] Pre-commit: The configuration requirements are confirmed. No whole-repository automatic rewriting was executed, and `git diff --check` was run.

Also refer to the root directory and `autofuse/mlir/AGENTS.md`, the MLIR README, and the existing same-schedule verification records.
