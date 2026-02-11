include(FetchContent)
FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.0
)
FetchContent_MakeAvailable(Catch2)

add_executable(test_q4_0 test_q4_0.cpp)
target_link_libraries(test_q4_0 PRIVATE Catch2::Catch2WithMain)
target_compile_features(test_q4_0 PRIVATE cxx_std_20)

add_executable(test_gpu test_gpu.cpp ../src/vk_backend.cpp ../src/ops.cpp)
add_dependencies(test_gpu shaders)
target_include_directories(test_gpu PRIVATE ../src)
target_link_libraries(test_gpu PRIVATE Catch2::Catch2WithMain Vulkan::Vulkan)
target_compile_features(test_gpu PRIVATE cxx_std_23)

if(TL_USE_CUDA)
    add_executable(test_cuda test_cuda.cpp ../src/cu_backend.cpp ../src/ops.cpp)
    add_dependencies(test_cuda cuda_shaders)
    target_include_directories(test_cuda PRIVATE ../src)
    target_link_libraries(test_cuda PRIVATE Catch2::Catch2WithMain CUDA::cuda_driver)
    target_compile_features(test_cuda PRIVATE cxx_std_23)
endif()
