backend_e2e_st_test(compare_scalar_where_bit_mask_test
        CODEGEN compare_scalar_where_bit_mask_test_backend_generate.cpp
        KERNEL_SRC
            compare_scalar_where_bit_mask_test_kernel.cpp
            compare_scalar_where_bit_mask_test_tiling.cpp
            autofuse_tiling_data.h
        TEST_SRC test_e2e_compare_scalar_where_bit_mask_expect_kernel.cpp)
