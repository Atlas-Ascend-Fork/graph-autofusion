backend_e2e_st_test(elu_float_test
    CODEGEN elu_float_backend_generator.cpp
    KERNEL_SRC
        elu_float_test_kernel.cpp
        elu_float_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_elu_float_expect_kernel.cpp)
