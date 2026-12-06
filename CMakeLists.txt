cmake_minimum_required(VERSION 3.20)
project(numkit_stats CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)
option(NUMKIT_BUILD_TESTS "Build tests" OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_NUMKIT_TOP_BUILD_TESTS ${NUMKIT_BUILD_TESTS})
    set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
endif()

include(FetchContent)

# Fast-path: reuse prebuilt foundation libraries from ../numkit/build when available
set(_numkit_prebuilt_dir "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build")
find_library(_numkit_lib_value NAMES numkit_value PATHS "${_numkit_prebuilt_dir}/_deps/numkit_value" "${_numkit_prebuilt_dir}/_deps/numkit_value/Release" NO_DEFAULT_PATH)
find_library(_numkit_lib_sys   NAMES numkit_sys   PATHS "${_numkit_prebuilt_dir}/_deps/numkit_sys"   "${_numkit_prebuilt_dir}/_deps/numkit_sys/Release"   NO_DEFAULT_PATH)
find_library(_numkit_lib_ops   NAMES numkit_ops   PATHS "${_numkit_prebuilt_dir}/_deps/numkit_ops"   "${_numkit_prebuilt_dir}/_deps/numkit_ops/Release"   NO_DEFAULT_PATH)
find_library(_numkit_lib_hwy   NAMES hwy          PATHS "${_numkit_prebuilt_dir}/_deps/highway-build" "${_numkit_prebuilt_dir}/_deps/highway-build/Release" NO_DEFAULT_PATH)
find_library(_numkit_lib_hwy_c NAMES hwy_contrib  PATHS "${_numkit_prebuilt_dir}/_deps/highway-build" "${_numkit_prebuilt_dir}/_deps/highway-build/Release" NO_DEFAULT_PATH)

if(NOT TARGET numkit_value AND _numkit_lib_value AND _numkit_lib_sys AND _numkit_lib_ops AND _numkit_lib_hwy AND _numkit_lib_hwy_c AND EXISTS "${_numkit_prebuilt_dir}/_deps/highway-src/hwy/highway.h")
    message(STATUS "Using prebuilt foundation libraries from ${_numkit_prebuilt_dir}")
    find_package(Threads REQUIRED)
    add_library(numkit_value STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_value PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_value}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../value/include"
    )
    add_library(numkit::value ALIAS numkit_value)

    add_library(numkit_sys STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_sys PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_sys}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../sys/include"
        INTERFACE_LINK_LIBRARIES "numkit_value"
    )
    add_library(numkit::sys ALIAS numkit_sys)

    add_library(hwy STATIC IMPORTED GLOBAL)
    set_target_properties(hwy PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_hwy}"
        INTERFACE_INCLUDE_DIRECTORIES "${_numkit_prebuilt_dir}/_deps/highway-src"
    )
    add_library(hwy_contrib STATIC IMPORTED GLOBAL)
    set_target_properties(hwy_contrib PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_hwy_c}"
        INTERFACE_INCLUDE_DIRECTORIES "${_numkit_prebuilt_dir}/_deps/highway-src"
        INTERFACE_LINK_LIBRARIES "hwy"
    )

    add_library(numkit_ops STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_ops PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_ops}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../ops/include"
        INTERFACE_COMPILE_DEFINITIONS "NUMKIT_WITH_SIMD=1;NUMKIT_WITH_THREADS=1"
        INTERFACE_LINK_LIBRARIES "numkit_value;hwy;hwy_contrib;Threads::Threads"
    )
    add_library(numkit::ops ALIAS numkit_ops)
endif()

# Dependency: numkit/value
if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        message(STATUS "Using local numkit/value from ${CMAKE_CURRENT_SOURCE_DIR}/../value")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET numkit_value_c AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/src/c_api.cpp")
    add_library(numkit_value_c SHARED "${CMAKE_CURRENT_SOURCE_DIR}/../value/src/c_api.cpp")
    add_library(numkit::value_c ALIAS numkit_value_c)
    target_compile_definitions(numkit_value_c PRIVATE NUMKIT_VALUE_C_BUILD=1)
    target_link_libraries(numkit_value_c PUBLIC numkit_value)
endif()

# Dependency: numkit/sys
if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        message(STATUS "Using local numkit/sys from ${CMAKE_CURRENT_SOURCE_DIR}/../sys")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

# Dependency: numkit/ops
if(NOT TARGET numkit_ops)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../ops/CMakeLists.txt")
        message(STATUS "Using local numkit/ops from ${CMAKE_CURRENT_SOURCE_DIR}/../ops")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ops" _deps/numkit_ops)
    else()
        FetchContent_Declare(
            numkit_ops
            GIT_REPOSITORY https://github.com/numkit/ops.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_ops)
    endif()
endif()

# Dependency: numkit/linalg
if(NOT TARGET numkit_linalg)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../linalg/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../linalg" _deps/numkit_linalg)
    else()
        FetchContent_Declare(
            numkit_linalg
            GIT_REPOSITORY https://github.com/numkit/linalg.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_linalg)
    endif()
endif()

# Dependency: stem::stats
if(NOT TARGET stem::stats)
    find_package(stem_stats QUIET CONFIG)
    if(TARGET stem::stem_stats AND NOT TARGET stem::stats)
        add_library(stem::stats ALIAS stem::stem_stats)
    endif()
endif()
if(NOT TARGET stem::stats)
    set(STEM_STATS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_STATS)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/stats/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_STATS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/stats" CACHE PATH "Local stem_stats checkout")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/stats/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_STATS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/stats" CACHE PATH "Local stem_stats checkout")
        endif()
    endif()
    FetchContent_Declare(
        stem_stats
        GIT_REPOSITORY https://github.com/stemcpp/stats.git
        GIT_TAG        58dcc5c9c6ad39ca9467d9c9ed25aeee7186d225
    )
    FetchContent_MakeAvailable(stem_stats)
endif()

file(GLOB_RECURSE STATS_COMPUTE_SOURCES CONFIGURE_DEPENDS
    "src/anova/*.cpp"
    "src/cluster/*.cpp"
    "src/copulas/*.cpp"
    "src/descriptive/*.cpp"
    "src/dim/*.cpp"
    "src/distributions/*.cpp"
    "src/fit/*.cpp"
    "src/lda/*.cpp"
    "src/moments/*.cpp"
    "src/moving/*.cpp"
    "src/mvdist/*.cpp"
    "src/nan_aware/*.cpp"
    "src/qmc/*.cpp"
    "src/regress/*.cpp"
    "src/resample/*.cpp"
    "src/sampling/*.cpp"
    "src/spline/*.cpp"
    "src/test/*.cpp"
)

file(GLOB_RECURSE STATS_PLUGIN_SOURCES CONFIGURE_DEPENDS
    "src/register/*.cpp"
    "src/module.cpp"
    "src/c_api.cpp"
)

if(NOT NUMKIT_WITH_SIMD)
    list(FILTER STATS_COMPUTE_SOURCES EXCLUDE REGEX ".*_highway\\.cpp$")
else()
    list(FILTER STATS_COMPUTE_SOURCES EXCLUDE REGEX ".*_portable\\.cpp$")
endif()

add_library(numkit_stats_core STATIC ${STATS_COMPUTE_SOURCES})
add_library(numkit::stats_core ALIAS numkit_stats_core)
set_target_properties(numkit_stats_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(numkit_stats_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_stats_core PUBLIC numkit_value numkit_sys numkit_ops numkit_linalg stem::stats)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_stats_core PUBLIC NUMKIT_WITH_SIMD=1)
    target_link_libraries(numkit_stats_core PRIVATE hwy hwy_contrib)
endif()

if(MSVC)
    target_compile_options(numkit_stats_core PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_stats_core PRIVATE -Wall -Wextra -fPIC)
endif()

# Shared plugin module
add_library(numkit_stats SHARED ${STATS_PLUGIN_SOURCES})
add_library(numkit::stats ALIAS numkit_stats)

target_compile_definitions(numkit_stats PRIVATE NUMKIT_PLUGIN_BUILD=1)

target_include_directories(numkit_stats
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/register
)

target_link_libraries(numkit_stats PUBLIC numkit_stats_core numkit_value_c)
if(APPLE)
    set_target_properties(numkit_stats PROPERTIES
        BUILD_RPATH "@loader_path;@loader_path/..;@loader_path/../../lib;@loader_path/../../../lib"
        INSTALL_RPATH "@loader_path;@loader_path/../lib"
    )
elseif(UNIX)
    set_target_properties(numkit_stats PROPERTIES
        BUILD_RPATH "$ORIGIN;$ORIGIN/..;$ORIGIN/../../lib;$ORIGIN/../../../lib"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
    )
endif()

if(MSVC)
    target_compile_options(numkit_stats PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_stats PRIVATE -Wall -Wextra -fPIC)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(NUMKIT_BUILD_TESTS ${_NUMKIT_TOP_BUILD_TESTS} CACHE BOOL "" FORCE)
endif()

if(NUMKIT_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    if(NOT TARGET numkit)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/Release/numkit.lib")
            add_library(numkit STATIC IMPORTED)
            set_target_properties(numkit PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/Release/numkit.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/include"
                INTERFACE_LINK_LIBRARIES "numkit_value;numkit_sys;numkit_ops"
            )
        else()
            set(NUMKIT_BUILD_CLI OFF CACHE BOOL "" FORCE)
            set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/CMakeLists.txt")
                add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../numkit" _deps/numkit)
            else()
                FetchContent_Declare(
                    numkit_core
                    GIT_REPOSITORY https://github.com/numkit/numkit.git
                    GIT_TAG main
                )
                FetchContent_MakeAvailable(numkit_core)
            endif()
            set(NUMKIT_BUILD_TESTS ON CACHE BOOL "" FORCE)
        endif()
    endif()

    if(NOT TARGET GTest::gtest_main)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib")
            add_library(GTest::gtest STATIC IMPORTED)
            set_target_properties(GTest::gtest PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/_deps/googletest-src/googletest/include"
            )
            add_library(GTest::gtest_main STATIC IMPORTED)
            set_target_properties(GTest::gtest_main PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib"
                INTERFACE_LINK_LIBRARIES "GTest::gtest"
            )
        else()
            set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
            set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
            set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/_deps/googletest-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/_deps/googletest-src" CACHE PATH "" FORCE)
            endif()
            FetchContent_Declare(
                googletest
                GIT_REPOSITORY https://github.com/google/googletest.git
                GIT_TAG v1.14.0
            )
            FetchContent_MakeAvailable(googletest)
        endif()
    endif()

    file(GLOB STATS_TEST_SOURCES "tests/*_test.cpp")
    add_executable(numkit_stats_test ${STATS_TEST_SOURCES})
    target_include_directories(numkit_stats_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(numkit_stats_test PRIVATE
        numkit_stats_core
        numkit
        GTest::gtest_main
    )
    if(NUMKIT_WITH_SIMD)
        target_link_libraries(numkit_stats_test PRIVATE hwy hwy_contrib)
    endif()
    add_dependencies(numkit_stats_test numkit_stats)
    if(MSVC)
        target_compile_options(numkit_stats_test PRIVATE /W3 /MP /bigobj)
    endif()
    add_test(NAME numkit_stats_test COMMAND numkit_stats_test)
endif()

if(NUMKIT_BUILD_C_TESTS OR NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()
    add_executable(numkit_stats_c_test tests/c_api/stats_c_api.cpp)
    target_link_libraries(numkit_stats_c_test PRIVATE numkit_stats GTest::gtest_main)
    add_test(NAME numkit_stats_c_test COMMAND numkit_stats_c_test)
endif()
