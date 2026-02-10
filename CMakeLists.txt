cmake_minimum_required(VERSION 3.20)
project(TinyLama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan REQUIRED)

option(TL_USE_CUDA "Enable CUDA backend" OFF)
if(TL_USE_CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

find_program(SLANGC slangc HINTS ENV PATH)
if(NOT SLANGC)
    message(WARNING "slangc not found, shaders must be pre-compiled")
endif()

set(SHADER_SOURCES
    add mul silu rms_norm softmax temp_softmax mat_vec mat_vec_q4_0 mat_vec_q6_k rope dequant_q4_0
    get_rows copy_row attn_score attn_output argmax
)

foreach(shader ${SHADER_SOURCES})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${shader}.slang)
    set(spv ${CMAKE_SOURCE_DIR}/shaders/${shader}.spv)
    if(SLANGC)
        add_custom_command(
            OUTPUT ${spv}
            COMMAND ${SLANGC} -profile glsl_450 -target spirv -stage compute -entry main -o ${spv} ${src}
            DEPENDS ${src}
            COMMENT "Compiling ${shader}.slang"
        )
    endif()
    list(APPEND SHADER_OUTPUTS ${spv})
endforeach()

add_custom_target(shaders DEPENDS ${SHADER_OUTPUTS})

# CUDA PTX compilation
if(TL_USE_CUDA)
    set(CUDA_SHADERS
        add mul silu rms_norm softmax temp_softmax mat_vec rope
        dequant_q4_0 get_rows copy_row attn_score attn_output argmax
        mat_vec_q4_0 mat_vec_q6_k
    )
    foreach(shader ${CUDA_SHADERS})
        set(cu_src ${CMAKE_SOURCE_DIR}/shaders/cuda/${shader}.cu)
        set(ptx ${CMAKE_SOURCE_DIR}/shaders/${shader}.ptx)
        add_custom_command(
            OUTPUT ${ptx}
            COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -ptx -arch=sm_75 -o ${ptx} ${cu_src}
            DEPENDS ${cu_src}
            COMMENT "Compiling ${shader}.cu to PTX"
        )
        list(APPEND PTX_OUTPUTS ${ptx})
    endforeach()
    add_custom_target(cuda_shaders DEPENDS ${PTX_OUTPUTS})
endif()

set(TINYLAMA_SOURCES
    src/main.cpp
    src/vk_backend.cpp
    src/ops.cpp
    src/graph.cpp
    src/model/llama.cpp
)

if(TL_USE_CUDA)
    list(APPEND TINYLAMA_SOURCES src/cu_backend.cpp)
endif()

add_executable(tinylama ${TINYLAMA_SOURCES})
add_dependencies(tinylama shaders)
target_include_directories(tinylama PRIVATE src)
target_link_libraries(tinylama PRIVATE Vulkan::Vulkan)

if(TL_USE_CUDA)
    add_dependencies(tinylama cuda_shaders)
    target_link_libraries(tinylama PRIVATE CUDA::cuda_driver)
    target_compile_definitions(tinylama PRIVATE TL_USE_CUDA)
endif()

target_compile_options(tinylama PRIVATE
    -Wall -Wextra -Wpedantic
    -Werror
    -Wshadow
    -Wconversion
    -Wsign-conversion
    -Wnull-dereference
    -Wdouble-promotion
    -Wformat=2
    -Wimplicit-fallthrough
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
    -Wnon-virtual-dtor
    -Wold-style-cast
)

add_subdirectory(test)
