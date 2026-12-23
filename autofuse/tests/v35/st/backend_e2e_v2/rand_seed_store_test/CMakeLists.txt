foreach(dtype_suffix IN ITEMS u32 i32 fp16 bf16 fp32)
    backend_e2e_st_test(rand_seed_store_test
        SUFFIX _${dtype_suffix}
    CODEGEN rand_seed_store_backend_generator.cpp
    KERNEL_SRC
        rand_seed_store_test_${dtype_suffix}_kernel.cpp
        rand_seed_store_test_${dtype_suffix}_tiling.cpp
        autofuse_tiling_data.h
        TEST_SRC test_e2e_rand_seed_store_kernel.cpp)
    string(TOUPPER ${dtype_suffix} dtype_macro)
    target_compile_definitions(rand_seed_store_test_${dtype_suffix}_codegen_v2 PRIVATE RAND_E2E_DTYPE_${dtype_macro}=1)
    target_compile_definitions(rand_seed_store_test_${dtype_suffix}_e2e_v2 PRIVATE RAND_E2E_DTYPE_${dtype_macro}=1)
    target_include_directories(rand_seed_store_test_${dtype_suffix}_e2e_v2 PRIVATE ${CODE_ROOT_DIR}/v35/ascendc/api_regbase)
endforeach()

# 非 dense 的标量 seed Rand 向量回退路径: step=2 的 Arange 让 dense 准入拒绝,
# 设备端必须按每个元素的绝对 offset 推导 counter/word；16 位复用同一 word 生成器 + b16 cast。
# 生成的 kernel/tiling 导出固定符号, 不能与 step=1 的 dense 用例链接进同一二进制,
# 因此用独立 SUFFIX 建一套目标。
foreach(dtype_suffix IN ITEMS fp32 u32 i32 fp16 bf16)
    backend_e2e_st_test(rand_seed_store_test
        SUFFIX _strided_${dtype_suffix}
    CODEGEN rand_seed_store_backend_generator.cpp
    KERNEL_SRC
        rand_seed_store_test_strided_${dtype_suffix}_kernel.cpp
        rand_seed_store_test_strided_${dtype_suffix}_tiling.cpp
        autofuse_tiling_data.h
        TEST_SRC test_e2e_rand_seed_store_kernel.cpp)
    string(TOUPPER ${dtype_suffix} dtype_macro)
    target_compile_definitions(rand_seed_store_test_strided_${dtype_suffix}_codegen_v2 PRIVATE
        RAND_E2E_DTYPE_${dtype_macro}=1 RAND_STRIDED_OFFSET_ST=1)
    target_compile_definitions(rand_seed_store_test_strided_${dtype_suffix}_e2e_v2 PRIVATE
        RAND_E2E_DTYPE_${dtype_macro}=1 RAND_STRIDED_OFFSET_ST=1)
    target_include_directories(rand_seed_store_test_strided_${dtype_suffix}_e2e_v2 PRIVATE
        ${CODE_ROOT_DIR}/v35/ascendc/api_regbase)
endforeach()
