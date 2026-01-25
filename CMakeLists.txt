cmake_minimum_required(VERSION 3.20)
project(TinyLama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan REQUIRED)

add_executable(tinylama src/main.cpp src/vk_backend.cpp)
target_include_directories(tinylama PRIVATE src)
target_link_libraries(tinylama PRIVATE Vulkan::Vulkan)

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
