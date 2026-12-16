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
find_library(_numkit_lib_value NAMES numkit_value PATHS "${_numkit_prebuilt_dir}/_deps/engine_value" "${_numkit_prebuilt_dir}/_deps/engine_value/Release" NO_DEFAULT_PATH)
find_library(_numkit_lib_sys   NAMES numkit_sys   PATHS "${_numkit_prebuilt_dir}/_deps/engine_sys"   "${_numkit_prebuilt_dir}/_deps/engine_sys/Release"   NO_DEFAULT_PATH)
find_library(_numkit_lib_hwy   NAMES hwy          PATHS "${_numkit_prebuilt_dir}/_deps/highway-build" "${_numkit_prebuilt_dir}/_deps/highway-build/Release" NO_DEFAULT_PATH)

if(NOT TARGET numkit_value AND _numkit_lib_value AND _numkit_lib_sys AND _numkit_lib_hwy AND EXISTS "${_numkit_prebuilt_dir}/_deps/highway-src/hwy/highway.h")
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
endif()

# Dependency: numkit/value
if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        message(STATUS "Using local numkit/value from ${CMAKE_CURRENT_SOURCE_DIR}/../value")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/engine_value)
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
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/engine_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

# Dependency: numkit/linalg
if(NOT TARGET numkit_linalg)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../linalg/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../linalg" _deps/engine_linalg)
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
    option(STEM_STATS_BUILD_TESTS "Build stem_stats tests" OFF)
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
        GIT_TAG        28e95a8d69a75a2da4daf74210507f58f2ebb4d3
    )
    FetchContent_MakeAvailable(stem_stats)
endif()

# Dependency: stem::interp
if(NOT TARGET stem::interp)
    find_package(stem_interp QUIET CONFIG)
    if(TARGET stem::stem_interp AND NOT TARGET stem::interp)
        add_library(stem::interp ALIAS stem::stem_interp)
    endif()
endif()
if(NOT TARGET stem::interp)
    set(STEM_INTERP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_INTERP)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/interp/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_INTERP "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/interp" CACHE PATH "Local stem_interp checkout")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/interp/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_INTERP "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/interp" CACHE PATH "Local stem_interp checkout")
        endif()
    endif()
    FetchContent_Declare(
        stem_interp
        GIT_REPOSITORY https://github.com/stemcpp/interp.git
        GIT_TAG        7c402b44b29d431872cdf1a98f3b4bcb702f0a60
    )
    FetchContent_MakeAvailable(stem_interp)
endif()

set(STATS_SOURCES
    src/anova.cpp
    src/c_api.cpp
    src/cleaning_missing.cpp
    src/cleaning_detrend.cpp
    src/cleaning_outliers.cpp
    src/cluster_dist_part.cpp
    src/cluster_hier_search.cpp
    src/cluster_part.cpp
    src/descriptive_core.cpp
    src/descriptive_cov.cpp
    src/descriptive_corr_norm.cpp
    src/descriptive_group.cpp
    src/descriptive_group_kde.cpp
    src/descriptive_metrics.cpp
    src/descriptive_ts_cov.cpp
    src/dist_beta_gamma_exp.cpp
    src/dist_discrete.cpp
    src/dist_extreme_radio.cpp
    src/dist_multivariate.cpp
    src/dist_norm_t_f.cpp
    src/dist_objects.cpp
    src/fcm.cpp
    src/fit_likelihood_mle.cpp
    src/fit_parametric.cpp
    src/hypothesis_nonparam.cpp
    src/hypothesis_normality.cpp
    src/hypothesis_param.cpp
    src/module.cpp
    src/moving.cpp
    src/nan_aware.cpp
    src/pca_lda_qmc_lhs.cpp
    src/regress.cpp
    src/regress_glm_lasso.cpp
    src/regress_nl_lm.cpp
    src/resample.cpp
    src/resample_cv.cpp
    src/splines.cpp
    src/splines_eval.cpp
)

# Shared plugin module (single target, no intermediate *_core archive)
add_library(numkit_stats SHARED ${STATS_SOURCES})
add_library(numkit::stats ALIAS numkit_stats)

target_compile_definitions(numkit_stats PRIVATE NUMKIT_PLUGIN_BUILD=1)

target_include_directories(numkit_stats
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_stats
    PUBLIC numkit_value numkit_sys numkit_linalg numkit_value_c
    PRIVATE stem::stats stem::interp
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_stats PUBLIC NUMKIT_WITH_SIMD=1)
endif()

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
                INTERFACE_LINK_LIBRARIES "numkit_value;numkit_sys"
            )
        else()
            set(NUMKIT_BUILD_CLI OFF CACHE BOOL "" FORCE)
            set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/CMakeLists.txt")
                add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../engine" _deps/engine)
            else()
                FetchContent_Declare(
                    numkit_engine
                    GIT_REPOSITORY https://github.com/numkit/engine.git
                    GIT_TAG main
                )
                FetchContent_MakeAvailable(numkit_engine)
            endif()
            set(NUMKIT_BUILD_TESTS ON CACHE BOOL "" FORCE)
        endif()
    endif()

    if(NOT TARGET GTest::gtest_main)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib")
            add_library(GTest::gtest STATIC IMPORTED)
            set_target_properties(GTest::gtest PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/_deps/googletest-src/googletest/include"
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
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/_deps/googletest-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/_deps/googletest-src" CACHE PATH "" FORCE)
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
        numkit_stats
        numkit
        GTest::gtest_main
    )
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
