backend_e2e_st_test(ne_scalar_where_float_padded_test
        CODEGEN ne_scalar_where_float_padded_test_backend_generate.cpp
        KERNEL_SRC
            ne_scalar_where_float_padded_test_kernel.cpp
            ne_scalar_where_float_padded_test_tiling.cpp
            autofuse_tiling_data.h
        TEST_SRC test_e2e_ne_scalar_where_float_padded_expect_kernel.cpp)
