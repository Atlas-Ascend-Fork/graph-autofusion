set(case_workdir ${CMAKE_CURRENT_BINARY_DIR}/bool_select_cast_any_store_test)
file(MAKE_DIRECTORY ${case_workdir})
do_backend_e2e_st_test(bool_select_cast_any_store_test
    WORKDIR ${case_workdir}
    CODEGEN bool_select_cast_any_backend_generate.cpp
    KERNEL_SRC
        bool_select_cast_any_store_test_kernel.cpp
        bool_select_cast_any_store_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC ../reduce_any_dtype_store_test/test_e2e_reduce_any_dtype_store_kernel.cpp)
target_compile_definitions(bool_select_cast_any_store_test_e2e_v2 PRIVATE
    KERNEL_NAME=load_logical_reduce_store_test
    ELEMENT_TYPE=uint8_t)
