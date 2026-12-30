backend_e2e_st_test(cyclic_external_lift_test
    CODEGEN cyclic_external_lift_backend_generate.cpp
    KERNEL_SRC
        cyclic_external_lift_test_kernel.cpp
        cyclic_external_lift_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_cyclic_external_lift_expect_kernel.cpp)
