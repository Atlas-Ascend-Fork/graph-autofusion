# Sensitivity Exploration

## Modeling Target

Identify the main variables affecting NDDMA cycles and determine whether anomalies arise from execution
order or collection. This selects variables for the contiguous baseline and noncontiguous corrections;
it does not directly fit a general formula.

## Planning Rationale

Separate data volume, access pattern, and measurement stability. A-F control individual factor classes,
G/H repeat anomalous anchors, and I/J sweep byte-volume trends. Follow anomalies with isolated repeats,
reordering, alternating execution, and larger repeat counts so sampling noise does not become a dtype/dim penalty.

## Case Design

See [sensitivity_cases.csv](sensitivity_cases.csv). A covers dtype/dim, B bytes/shape, C/D GM/UB stride,
E source/destination alignment, and F broadcast axes. G-J diagnose stability and volume effects.
The initial float16/float32/int8 coverage must be interpreted separately from the four integer dtypes
used in the subsequent models.

Disable extra stores during collection. Identify repeated configurations explicitly rather than counting
each execution as an independent sample. Record repeat/block_dim with the initial `nddma_mte2_cycles`
metric; do not mix unnormalized observations into later normalized fitting.

## Analysis and Outputs

1. Check group coverage and repeated configurations, then inspect byte-volume trends.
2. Compare stride effects separately within each dim, keeping axis numbering consistent.
3. Investigate anomalies with follow-up experiments and compare initial observations with stability results.
4. Select the contiguous baseline variables and access factors that require separate noncontiguous terms.

## Validation and Acceptance

Check relative span/CV for repeats, consistency across execution orders, and stable alignment/broadcast effects.
Coverage and actual measurement are distinct; dry-run summaries do not establish performance behavior.
Measured accuracy must be evaluated with the current parameter combination.

Shared engineering, interface, safety, performance, and test boundaries follow the
[experiment conventions](experiment_conventions_en.md); CSV fields and experiment expansion follow
the [case guide](../cases_en.md).

## Evidence Status

Only the planning rationale and modeling targets are retained. Historical coverage counts, anomaly measurements,
and performance conclusions are excluded. No current measured result is claimed.
Device model, software versions, measurement commands, and per-sample evidence are required for validation.
