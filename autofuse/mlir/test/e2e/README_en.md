# 1 Scope of Use

CPU and NPU cases use different entries. The CPU manually constructs an `AscGraph`, and after the Optimizer and MLIR codegen,
tikicpulib verifies the generated AscendC kernel. NPU constructs inputs from Inductor, enters the compilation chain, and verifies results on a real device.
Currently, only CPU cases are implemented. The NPU Inductor entry and real-device execution are not yet implemented.

The following sections describe the directory, how to run cases, how to add cases, and the verification boundary in order.

# 2 Directory

- `cpu/support/`: CPU generator entry, case function declarations, source output, and the tiling stub.
  The graph construction utilities, runtime stub, and tikicpulib are all introduced by the CPU CMake.
- `cpu/cases/<name>/`: Manual graph construction, generated code check, memory allocation, kernel invocation, numerical assertions, and CMake registration of the same CPU case.
- `npu/`: Describes the not-yet-implemented Inductor entry and real-device test boundary. It does not reuse the CPU manual graph construction or generators.

Each case has its own generator, generation directory, and test program. Even though the cases all generate a type named `AutofuseTilingData`,
they do not enter the same program. The graph construction utilities are compiled once and linked by all generators.

# 3 Running Existing Cases

Prerequisites: a Linux CANN development environment with `set_env.sh` loaded, and the project configured with
`ENABLE_AUTOFUSE_MLIR=ON` and `ENABLE_AUTOFUSE_MLIR_TESTS=ON`.
CPU E2E is enabled by default and requires CANN to provide the target specified by `AF_MLIR_E2E_CPU_TIKICPULIB_TARGET`.

Run the currently implemented commands from the repository root to build and verify the numerical results:

```bash
cmake --build build --target check-e2e-cpu -j 8
cmake --build build --target check-e2e-cpu-load_add_store_1x67x209 -j 8
```

The target name of a single case is the **registered name**, not the directory name. By convention, the registered name is 'directory name + `_` + shape suffix'
(the `load_add_store` directory registers three names: `load_add_store_1x67x209` / `load_add_store_128x23x5` /
`load_add_store_128x128x128`). When the shape changes, the registered name changes accordingly. `ctest -N` lists all current names.

After the build completes, use CTest to run only the CPU cases:

```bash
ctest --test-dir build/autofuse/mlir/test/e2e -L '^mlir_e2e_cpu$' --output-on-failure --no-tests=error -j 8
```

`check-e2e` aggregates the E2E backends. `check-mlir` and the MLIR ST scripts invoke this aggregate target.
CPU E2E is a required part of the MLIR tests and is enabled together with `ENABLE_AUTOFUSE_MLIR_TESTS=ON`.
When tikicpulib is missing, the configuration fails instead of silently skipping CPU verification.

# 4 Adding and Splitting Cases

Take the currently implemented `load_add_store` as an example:

1. `cpu/cases/load_add_store/Case.cpp` implements `BuildGraph()` and `CheckGeneratedKernel()`.
   `Case.h` defines the element counts shared by graph construction and execution code.
2. The CPU generator calls `BuildGraph()`, performs optimization and codegen, and then passes the sources to `CheckGeneratedKernel()` for checking.
3. The CPU `WriteSources()` removes the host launch and outputs the kernel and tiling header files.
4. `cpu/cases/load_add_store/KernelTest.cpp` runs the generated kernel and checks the results.

Create the directory of a new case in the same way, and add `add_subdirectory("${MLIR_CODE_ROOT_DIR}/test/e2e/cpu/cases/<name>" cases/<name>)` to `cpu/CMakeLists.txt`.
The case CMake uses the currently implemented registration function:

```cmake
add_mlir_e2e_cpu_case(load_add_store_1x67x209
    OUTPUT_SHAPE "[1, 67, 209]"
    INPUT_SHAPES "[1, 67, 209]" "[1, 67, 209]"
    GENERATOR_SOURCES ${MLIR_CODE_ROOT_DIR}/test/e2e/cpu/cases/load_add_store/Case.cpp
    TEST_SOURCES ${MLIR_CODE_ROOT_DIR}/test/e2e/cpu/cases/load_add_store/KernelTest.cpp
)
```

The shape is provided by CMake, and the case source reads it from the generated `CaseConfig.h`. Therefore, changing the shape requires no C++ changes. **Do not use
a single axis, or shapes with only powers of 2** for a new case. Otherwise, every pass count is always 32B aligned, and neither of the two criteria, 'misaligned tail block'
nor 'more than one repeat per pass', can be detected. Existing cases have 2~4 axes with a random value in [1, 512] per axis.

Both `GENERATOR_SOURCES` and `TEST_SOURCES` accept multiple files. As a case grows, graph construction, source checking, and tests for different inputs
can be split into multiple `.cpp` files by extending the corresponding lists. Each generator can have only one `BuildGraph()` and one `CheckGeneratedKernel()` definition.
The CPU generator and the execution framework require no modification.

MLIR internal headers use full paths from the `autofuse/mlir/` root directory, for example
`#include "test/e2e/cpu/support/E2eCase.h"`. Source and script paths in CMake use `${MLIR_CODE_ROOT_DIR}/...`.
Headers of external libraries follow the include rules of the owning library. `autofuse_tiling_data.h` is searched in the generation directory of the current case.

When optimization, codegen, or source checking fails, the generator returns a failure and the build does not continue to compile the kernel. A source check failure does not write new artifacts.
Omitting `TEST_SOURCES` or `GENERATOR_SOURCES` during registration reports an error at the CMake configuration stage.

# 5 Verification Boundary

The CPU tiling stub returns `false`, and currently executing cases set the tiling data manually. This chain covers optimization, MLIR codegen,
generated source compilation, and tikicpulib numerical execution. It does not cover ATT tiling computation, host launch, or real-device execution.
The CPU generator reuses the existing runtime stub so that the optimizer can query platform information on a host without an NPU. The platform data of the stub
comes from the test stub. When you modify the SoC configuration, confirm at the same time whether the stub data and the manual tiling are still applicable.

The `GenerateForInductor()` called by the CPU generator is a codegen API. This call does not mean that the test runs Inductor.

Future NPU cases should construct inputs with Inductor under `npu/`, covering Inductor integration, MLIR codegen, and real-device execution,
and provide independent switches and labels. NPU tests should use real tiling and runtime. They must not call the CPU manual `BuildGraph()`,
link the CPU runtime/tiling stub, or cut off the host launch. Currently, none of these NPU test capabilities are implemented.
