# Cross-Feature Impact Check

> **Purpose**: Ensure that new Graph-autofusion requirements are covered in the SuperKernel, Autofuse, build delivery, and testing scenarios, preventing missing functions, performance degradation, or delivery failures caused by verifying only a single path.

Analyze the relationship between this requirement and each of the following scenarios and fill in "Applicable/Not applicable". For applicable scenarios, provide the corresponding solution in the design chapter. For non-applicable scenarios, state the reason.

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python API | {Applicable/Not applicable} | {Whether the Python package, option parsing, pytest UT/ST, and wheel delivery are affected} |
| SuperKernel C++/AOT API | {Applicable/Not applicable} | {Whether `libascendsk.so`, AOT testing, device-side RDV, and ABI/API are affected} |
| Autofuse graph optimization | {Applicable/Not applicable} | {Whether the ASCIR graph structure, fusion passes, graph rewriting equivalence, and pass sequence are affected} |
| Autofuse Codegen/Backend | {Applicable/Not applicable} | {Whether code generation, tiling, kernel compilation, and backend E2E are affected} |
| AscendC API / Runtime interaction | {Applicable/Not applicable} | {Whether new runtime/aclrt/AscendC calls are added, and whether resource lifecycle and synchronization constraints are met} |
| Python/C++ hybrid binding | {Applicable/Not applicable} | {Whether pyautofuse, CPython extensions, Python import paths, and exception propagation are affected} |
| Build and packaging | {Applicable/Not applicable} | {Whether CMake, build.sh, third-party dependencies, run package content, and installation paths are affected} |
| Testing and coverage | {Applicable/Not applicable} | {Whether new UT/ST/RDV/pytest/gtest/coverage verification is required} |
| Performance and logging | {Applicable/Not applicable} | {Whether compilation duration, fusion benefits, execution time, log volume, and memory usage are affected} |
| Compatibility | {Applicable/Not applicable} | {Whether existing APIs/ABI, configurations, artifact layout, historical models, or script calling methods are affected} |

## Analysis Guide

- **SuperKernel Python API**: Check `super_kernel/*.py`, `super_kernel/src/`, `super_kernel/tests/ut`, and `super_kernel/tests/st`. If option parsing, exception behavior, or wheel content is modified, add pytest test cases.
- **SuperKernel C++/AOT API**: Check `super_kernel/kernel/` and `super_kernel/tests/aot/`. Evaluate ABI/API compatibility for changes to exported symbols, structures, enums, and shared library behavior.
- **Autofuse graph optimization**: Check `autofuse/optimize/`, `autofuse/ascir/`, and `autofuse/graph_metadef/`. Graph rewriting must keep data edges and control edges equivalent. For newly added passes, describe the sequence dependencies.
- **Autofuse Codegen/Backend**: Check `autofuse/codegen/`, `autofuse/backend/`, and `autofuse/tests/st/codegen/e2e/`. New codegen behavior must cover verification of the generated code, tiling, and kernel execution.
- **AscendC API / Runtime interaction**: When new `rt*`, `aclrt*`, or AscendC API calls are added, check the memory validity period, asynchronous copy synchronization, behavior when the size is 0, and error code handling.
- **Python/C++ hybrid binding**: Check `autofuse/compiler/py_module/`. Newly added APIs must be verified for both the C++ binding layer and Python usage.
- **Build and packaging**: When CMake or install/package logic is modified, confirm whether `build.sh --pkg -j 8`, `--no-autofuse`, and the modular test paths are still available.
- **Testing and coverage**: For new features, add minimal failing test cases following TDD first. Bug fixes must have reproduction test cases. Use gtest/mockcpp for C++ and pytest for Python.
- **Performance and logging**: Evaluate the performance of compile-time loops, graph traversal, string processing, logging, and runtime scheduling paths. Do not add massive logs that are enabled by default on high-frequency execution paths.
- **Compatibility**: For changes to external APIs, installation paths, script parameters, configuration items, and artifact naming, describe the compatibility strategy. If uncertain, submit an Issue for discussion first.
