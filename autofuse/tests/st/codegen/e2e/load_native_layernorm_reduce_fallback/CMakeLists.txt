add_codegen_e2e_st_test(load_native_layernorm_reduce_fallback
    TILING load_native_layernorm_reduce_fallback_codegen_tiling.cpp
    CODEGEN load_native_layernorm_reduce_fallback_codegen.cpp
    KERNEL_SRC
        load_native_layernorm_reduce_fallback_kernel.cpp
        load_native_layernorm_reduce_fallback_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_load_native_layernorm_reduce_fallback_kernel.cpp)
