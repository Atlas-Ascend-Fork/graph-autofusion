# Transpose and copy experiment index

This directory indexes cross-API cases and reproduction tools; it does not define a separate NDDMA model. Consult each API document for its formula and domain. Measurement and fitting artifacts are stored separately.

<a id="transpose-copy-tools"></a>

| Scenario | Documentation and cases | Reproduction |
| --- | --- | --- |
| FP32 3D NDDMA direct store | [Model, domain and synthetic inputs](../../mte2/nddma/multi_dimensional/fp32_transpose_direct_store_en.md); `afe9`, `af67` | [NDDMA batch runner](../../../../../tools/modeling/v35/nddma/README_en.md#batch-models), `padded`, `lanes` |
| Single-axis tile search probe | [Default search](../../../../../../docs/en/autofuse/design/features/auto_tiling.md#axis-partition-probe), `bed7` | [Reproduction script](../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py) |

The six operator chains share `reproduce_transpose_copy.py`; see the [commands and environment requirements](../../../../../tools/modeling/v35/dma/README_en.md#transpose-copy-reproduction). [Model mappings](model_recipes.json) connect code symbols, documentation, cases and protocols to `run_model.py`.
