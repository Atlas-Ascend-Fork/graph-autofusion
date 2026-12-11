# V1 ATT modeling tools

The [WhereExtend tail-block adjustment script](vector/where_extend/run_models.py) uses the shared `run_api_models.py` entry and supports `check/measure/fit`. It validates the formula and UT coverage, runs archived UTs, writes compact samples and records that no new coefficient fitting is required. `known` Host/RDV cases remain `not_measured`; UT results are not presented as device measurements.

The [v35 tools](../v35/README_en.md) use v35 APIs and calibrated formulas and must not be assumed to support other V1 models.
