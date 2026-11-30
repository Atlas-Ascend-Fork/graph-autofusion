# v35 FP32 Full-Load Softmax Performance Model

`SoftmaxV2` estimates VEC cost from row and vector counts when the FP32 input and output are two-dimensional and the reduction width is a multiple of a full vector. The reduction width must be a static value in the range 1024–4096. Other inputs retain the existing estimate. See `SoftmaxApi` in `autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp` for the implementation and applicable conditions.

The model was sampled using actual `SoftmaxARFullLoadExtend` calls and fitted with 15 training points. Its mean absolute percentage error on 32 independent holdout points is 2.49%. The target tile was held out separately, and its estimated cost differs from the measurement by 2.70%.

The collection project, fitting tools, samples, holdout set, and reproduction instructions are archived in the corresponding directories of the private AutoTilingModelSelfImproving repository, following the project's private archive convention. The targeted unit test in the product repository covers the estimate, fallback conditions, and tiling schedule configuration table.
