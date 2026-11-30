add_codegen_e2e_st_test(load_native_layernorm_reduce_store
    TILING load_native_layernorm_reduce_store_codegen_tiling.cpp
    CODEGEN load_native_layernorm_reduce_store_codegen.cpp
    KERNEL_SRC
        load_native_layernorm_reduce_store_small_kernel.cpp
        load_native_layernorm_reduce_store_kernel.cpp
        load_native_layernorm_reduce_store_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_load_native_layernorm_reduce_store_kernel.cpp)
