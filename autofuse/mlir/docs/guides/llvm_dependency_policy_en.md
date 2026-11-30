# LLVM/MLIR Dependency Policy

> Document type: Development and build guide

## Target Scenarios

1. Local development: Developers use the team-unified dev+LLVM Docker image, or point `LLVM_BUILD_DIR`
   to a locally compiled LLVM/MLIR directory.
2. Docker build verification: Inside the container, LLVM/MLIR is provided from `/opt/llvm` by default, and the environment variables are set by the image or
   `enter_dev_container.sh`.
3. Linux/NPU real testing: Use a confirmed LLVM/MLIR image or prebuilt directory. The NPU environment is not required to temporarily build
   LLVM from source.
4. CI pipelines: Pull the team image or prebuilt artifacts. Ordinary verification tasks must not implicitly download or build LLVM.


## Image Conventions

The default team image is the unified LLVM image:

```text
AF_MLIR_DEV_IMAGE=autofuse-mlir-dev:<arch>
LLVM_BUILD_DIR=/opt/llvm
LLVM_DIR=/opt/llvm/lib/cmake/llvm
MLIR_DIR=/opt/llvm/lib/cmake/mlir
```

`AF_MLIR_LLVM_IMAGE` and `AF_MLIR_LLVM_BASE_IMAGE` are kept only as compatibility aliases. New scripts, README files, and CI
configurations should prefer `AF_MLIR_DEV_IMAGE` and `AF_MLIR_DEV_BASE_IMAGE`.

## Local Directory Input

A locally compiled directory must satisfy:

```text
<llvm-root>/bin/llvm-config
<llvm-root>/bin/mlir-opt
<llvm-root>/bin/mlir-tblgen
<llvm-root>/bin/llvm-lit
<llvm-root>/lib/cmake/llvm/LLVMConfig.cmake
<llvm-root>/lib/cmake/mlir/MLIRConfig.cmake
```

You can explicitly build the LLVM image in the following way:

```bash
LLVM_BUILD_DIR=/path/to/prebuilt/llvm bash autofuse/mlir/docker/build_llvm_image.sh
```

If you explicitly build from the `llvm-project` sources, keep the build manifest:

```bash
AF_LLVM_SOURCE_DIR=/path/to/llvm-project bash autofuse/mlir/docker/build_llvm_image.sh
```

## Mandatory Verification

`validate_llvm_image.sh` is the minimum verification entry before a team image is released:

```bash
bash autofuse/mlir/docker/validate_llvm_image.sh "${AF_MLIR_DEV_IMAGE}"
```

The verification items include:

- `llvm-config`, `mlir-opt`, `mlir-tblgen`, and `llvm-lit` are executable.
- `LLVMConfig.cmake` and `MLIRConfig.cmake` exist.
- `llvm-config --cxxflags` contains `_GLIBCXX_USE_CXX11_ABI=0`.
- LLVM enables RTTI and EH and does not contain `-fno-exceptions`.
- The image does not contain `/opt/cann` or `/usr/local/Ascend/ascend-toolkit`.
- Common development tools, Python packages, and `pybind11==2.13.1` are available.
- `/opt/llvm/share/autofuse-mlir/llvm-image-manifest.json` exists.

## Recommended LLVM Build Parameters

`build_llvm_image.sh` uses the following baseline when building from source:

```text
CMAKE_BUILD_TYPE=Release
LLVM_ENABLE_PROJECTS=mlir
LLVM_TARGETS_TO_BUILD=host
LLVM_ENABLE_ASSERTIONS=ON
LLVM_ENABLE_RTTI=ON
LLVM_ENABLE_EH=ON
LLVM_INSTALL_UTILS=ON
LLVM_BUILD_TOOLS=ON
LLVM_BUILD_UTILS=ON
LLVM_BUILD_EXAMPLES=OFF
LLVM_ENABLE_LIBEDIT=OFF
MLIR_ENABLE_BINDINGS_PYTHON=ON
_GLIBCXX_USE_CXX11_ABI=0
```

This parameter set ensures that subsequent Autofuse MLIR C++ targets can link the MLIR libraries, while keeping consistent with the current Autofuse build
ABI constraints.

## Manifest

The LLVM image must embed:

```text
/opt/llvm/share/autofuse-mlir/llvm-image-manifest.json
```

The manifest records at least:

```json
{
  "image": "autofuse-mlir-dev:<arch>",
  "base_image": "autofuse-mlir-dev-base:<arch>",
  "llvm_root": "/opt/llvm",
  "llvm_version": "<llvm-config --version>",
  "source_mode": "source or prebuilt",
  "source_ref": "<llvm-project path or prebuilt path>",
  "source_commit": "<llvm-project commit when available>",
  "required_tools": ["llvm-config", "mlir-opt", "mlir-tblgen", "llvm-lit"],
  "required_cmake_configs": ["LLVMConfig.cmake", "MLIRConfig.cmake"],
  "cxx_abi": "_GLIBCXX_USE_CXX11_ABI=0",
  "llvm_enable_rtti": "YES",
  "llvm_enable_eh": "ON",
  "llvm_enable_assertions": "ON",
  "mlir_enable_bindings_python": "ON",
  "llvm_config_cxxflags": "<llvm-config --cxxflags>",
  "build_jobs": 8
}
```

When the remote image registry provides a digest, write it into the environment manifest through `AF_MLIR_DEV_IMAGE_DIGEST`. For a purely local temporary image
without a RepoDigest, recording the image id is sufficient.

## Later Integration Principles

- When `ENABLE_AUTOFUSE_MLIR=OFF`, LLVM/MLIR must not be discovered or depended on.
- After `ENABLE_AUTOFUSE_MLIR=ON`, CMake reads only the explicitly passed `LLVM_BUILD_DIR`,
   `LLVM_DIR`, or `MLIR_DIR`.
- When LLVM/MLIR cannot be found, report a clear error. Do not download automatically or build from source.
