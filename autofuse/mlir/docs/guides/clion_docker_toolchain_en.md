# CLion Docker Toolchain Configuration Guide

This document is intended for developers who use CLion with a Docker Toolchain for MLIR development. The typical scenario is a macOS/Windows or other non-Linux
development machine. The prerequisite is that you have pulled the LLVM image and prepared the
CANN volume by following the Docker solution in [../../README_en.md](../../README_en.md).

> NOTE: For local or remote Linux development, configure local paths directly with the CLion Local Toolchain or Remote Toolchain. This document is not required.

In the following sections, `<SOURCE_CODE_ROOT>` denotes the root directory of the local `graph-autofusion` repository.

## Verifying Docker Service Availability

In `Settings > Build, Execution, Deployment > Docker`, confirm that the Docker server shows `Connection successful`.

> NOTE: If the source code is in the local `/Volumes` directory, add `/Volumes -> /Volumes` to the path mappings of the Docker server
>
> Description: The mapped paths in Docker are usually as follows (no configuration required):
>
> ```text
> CLion project:   <SOURCE_CODE_ROOT>
> Repo mount:      <SOURCE_CODE_ROOT> -> /tmp/graph-autofusion
> Component path:  /tmp/graph-autofusion
> ```

## Docker Toolchain Configuration

```text
Settings:  Build, Execution, Deployment > Toolchains
Name:      Docker
Server:    <Docker: Auto detected server>
Image:     autofuse-mlir-dev:arm64 (AArch64) or autofuse-mlir-dev:amd64 (x86-64)
```

The `Container settings` of the Docker Toolchain:

```text
--entrypoint=
--rm
-v cann-volume:/opt/cann:ro
-e ASCEND_HOME_PATH=/opt/cann
-e LLVM_BUILD_DIR=/opt/llvm
```

## CMake Profile

```text
Settings:         Build, Execution, Deployment > CMake
Name:             Debug-Docker
Toolchain:        Docker
Build type:       Debug
Generator:        Unix Makefiles
Build directory:  build-clion
Build options:    -j 8
CMake options:    -DENABLE_AUTOFUSE_MLIR=ON
                  -DENABLE_AUTOFUSE_MLIR_TESTS=ON
                  -DASCEND_INSTALL_PATH=/opt/cann
                  -DASCEND_3RD_LIB_PATH=/tmp/graph-autofusion/output/third_party
                  -DCANN_3RD_LIB_PATH=/tmp/graph-autofusion/output/third_party
                  -DENABLE_OPEN_SRC=True
                  -DENABLE_SYMENGINE=True
                  -DCMAKE_C_COMPILER=gcc
                  -DCMAKE_CXX_COMPILER=g++
                  -DLLVM_BUILD_DIR=/opt/llvm
                  -DLLVM_DIR=/opt/llvm/lib/cmake/llvm
                  -DMLIR_DIR=/opt/llvm/lib/cmake/mlir
```
> NOTE: The main project currently uses `Unix Makefiles` and **cannot use Ninja**, while the internal precompilation of the LLVM/MLIR image still uses Ninja.
