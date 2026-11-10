# The llama.cpp runner of the measurement harness (plan step 14).
#
# Built by `make llamacpp` into build/llamacpp/llamacpp-runner against the
# llama.cpp checkout under bench/vendor/llama.cpp, which bench/tools/build_llamacpp.sh
# clones at the pinned commit, builds in release mode with Metal and installs
# into bench/vendor/llama.cpp/install. Nothing here is linked into the runtime.
#
#   cmake -S bench/llamacpp -B build/llamacpp -DLLAMACPP_SOURCE_DIR=<checkout> -DLLAMACPP_INSTALL_DIR=<install prefix>
#   cmake --build build/llamacpp

cmake_minimum_required(VERSION 3.21)
project(llamacpp-runner LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMACPP_SOURCE_DIR "" CACHE PATH "the llama.cpp checkout; its vendored nlohmann/json.hpp is used for the wire format")
set(LLAMACPP_INSTALL_DIR "" CACHE PATH "the install prefix of the llama.cpp build (libllama, libggml and their CMake package files)")
if(NOT IS_DIRECTORY "${LLAMACPP_SOURCE_DIR}" OR NOT IS_DIRECTORY "${LLAMACPP_INSTALL_DIR}")
    message(FATAL_ERROR "LLAMACPP_SOURCE_DIR and LLAMACPP_INSTALL_DIR must name the checkout and its install prefix; run bench/tools/build_llamacpp.sh first")
endif()

list(APPEND CMAKE_PREFIX_PATH "${LLAMACPP_INSTALL_DIR}")
find_package(llama REQUIRED)

# The commit of the checkout goes into the runner's record of itself.
execute_process(
    COMMAND git -C "${LLAMACPP_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE LLAMACPP_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE LLAMACPP_COMMIT_RESULT)
if(NOT LLAMACPP_COMMIT_RESULT EQUAL 0)
    message(FATAL_ERROR "git rev-parse HEAD failed in ${LLAMACPP_SOURCE_DIR}")
endif()

add_executable(llamacpp-runner runner.cpp)
target_include_directories(llamacpp-runner PRIVATE "${LLAMACPP_SOURCE_DIR}/vendor")
target_compile_definitions(llamacpp-runner PRIVATE LLAMACPP_COMMIT="${LLAMACPP_COMMIT}")
target_compile_options(llamacpp-runner PRIVATE -Wall -Wextra)
target_link_libraries(llamacpp-runner PRIVATE llama)
