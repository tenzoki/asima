# The llama.cpp runner of the measurement harness (plan steps 14 and 15).
#
# Built by `make llamacpp` into build/llamacpp/llamacpp-runner against the
# llama.cpp checkout under bench/vendor/llama.cpp, which bench/tools/build_llamacpp.sh
# clones at the pinned commit, builds in release mode with Metal and installs
# into bench/vendor/llama.cpp/install. The generative part renders chat
# templates through llama.cpp's own `common` library (common/chat.cpp and its
# jinja engine), which the script builds into the checkout's build tree
# beside the quantiser and which is linked from there, together with the two
# static libraries it depends on. Nothing here is linked into the runtime.
#
#   cmake -S bench/llamacpp -B build/llamacpp -DLLAMACPP_SOURCE_DIR=<checkout> -DLLAMACPP_INSTALL_DIR=<install prefix> [-DLLAMACPP_BUILD_DIR=<build tree>]
#   cmake --build build/llamacpp

cmake_minimum_required(VERSION 3.21)
project(llamacpp-runner LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMACPP_SOURCE_DIR "" CACHE PATH "the llama.cpp checkout; its vendored nlohmann/json.hpp is used for the wire format and its common/ headers for the chat templates")
set(LLAMACPP_INSTALL_DIR "" CACHE PATH "the install prefix of the llama.cpp build (libllama, libggml and their CMake package files)")
set(LLAMACPP_BUILD_DIR "" CACHE PATH "the build tree of the checkout, which holds libllama-common; defaults to <checkout>/build")
if(NOT IS_DIRECTORY "${LLAMACPP_SOURCE_DIR}" OR NOT IS_DIRECTORY "${LLAMACPP_INSTALL_DIR}")
    message(FATAL_ERROR "LLAMACPP_SOURCE_DIR and LLAMACPP_INSTALL_DIR must name the checkout and its install prefix; run bench/tools/build_llamacpp.sh first")
endif()
if(LLAMACPP_BUILD_DIR STREQUAL "")
    set(LLAMACPP_BUILD_DIR "${LLAMACPP_SOURCE_DIR}/build")
endif()
set(LLAMACPP_COMMON_LIBRARIES
    "${LLAMACPP_BUILD_DIR}/common/libllama-common.a"
    "${LLAMACPP_BUILD_DIR}/common/libllama-common-base.a"
    "${LLAMACPP_BUILD_DIR}/vendor/cpp-httplib/libcpp-httplib.a")
foreach(library IN LISTS LLAMACPP_COMMON_LIBRARIES)
    if(NOT EXISTS "${library}")
        message(FATAL_ERROR "${library} is missing; bench/tools/build_llamacpp.sh builds llama.cpp's common library and the quantiser into the checkout's build tree")
    endif()
endforeach()

list(APPEND CMAKE_PREFIX_PATH "${LLAMACPP_INSTALL_DIR}")
find_package(llama REQUIRED)
find_package(Threads REQUIRED)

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
target_include_directories(llamacpp-runner PRIVATE "${LLAMACPP_SOURCE_DIR}/vendor" "${LLAMACPP_SOURCE_DIR}/common")
target_compile_definitions(llamacpp-runner PRIVATE LLAMACPP_COMMIT="${LLAMACPP_COMMIT}")
target_compile_options(llamacpp-runner PRIVATE -Wall -Wextra)
# The static common libraries come before llama, which they call into.
target_link_libraries(llamacpp-runner PRIVATE ${LLAMACPP_COMMON_LIBRARIES} llama Threads::Threads)
