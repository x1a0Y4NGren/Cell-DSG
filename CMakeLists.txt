cmake_minimum_required(VERSION 3.16)
project(CellDSG VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Setting build type to 'Release' as none was specified.")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

add_library(hnswlib_headers INTERFACE)
target_include_directories(hnswlib_headers SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/hnswlib/include
)

# Allow opting into -O3/-march=native even for Debug builds (useful for
# profiling fast paths while keeping symbols).
option(DSG_DEBUG_OPTIMIZED "Enable -O3/-march=native for Debug configuration" ON)

function(dsg_apply_common_compile_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4
            $<$<CONFIG:Release>:/O2>
        )
    else()
        target_compile_options(${target} PRIVATE
            -Wall
            -msse4.2
            -ftree-vectorize
            $<$<CONFIG:Release>:-Ofast>
            $<$<CONFIG:Release>:-march=native>
            $<$<CONFIG:MinSizeRel>:-march=native>
            $<$<CONFIG:RelWithDebInfo>:-O3>
            $<$<CONFIG:RelWithDebInfo>:-march=native>
            $<$<CONFIG:RelWithDebInfo>:-g>
            $<$<OR:$<CONFIG:Debug>,$<CONFIG:RelWithDebInfo>>:-fno-omit-frame-pointer>
            $<$<AND:$<CONFIG:Debug>,$<NOT:$<BOOL:${DSG_DEBUG_OPTIMIZED}>>>:-O0>
            $<$<AND:$<CONFIG:Debug>,$<BOOL:${DSG_DEBUG_OPTIMIZED}>>:-O3>
            $<$<AND:$<CONFIG:Debug>,$<BOOL:${DSG_DEBUG_OPTIMIZED}>>:-march=native>
            $<$<CONFIG:Debug>:-g>
        )
    endif()

    target_compile_definitions(${target} PRIVATE
        $<$<OR:$<CONFIG:Debug>,$<CONFIG:RelWithDebInfo>>:DSG_DEBUG_BUILD>
    )
endfunction()

add_subdirectory(src/utils)
add_subdirectory(src/multi_attr)

include(CTest)

add_library(dsg_core STATIC src/dsg.cc)
target_include_directories(dsg_core PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
    ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(dsg_core PUBLIC hnswlib_headers)
target_link_libraries(dsg_core PRIVATE UTIL OpenMP::OpenMP_CXX)
dsg_apply_common_compile_options(dsg_core)

add_library(cell_dsg_core STATIC src/multi_attr/cell_dsg.cc)
target_include_directories(cell_dsg_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
target_link_libraries(cell_dsg_core PUBLIC
    dsg_core multi_attr_core UTIL OpenMP::OpenMP_CXX)
dsg_apply_common_compile_options(cell_dsg_core)

add_library(online_dynamic_backend_core STATIC
    src/multi_attr/online_dynamic_backend.cc)
target_include_directories(online_dynamic_backend_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
target_link_libraries(online_dynamic_backend_core PUBLIC
    cell_dsg_core dsg_core multi_attr_core UTIL OpenMP::OpenMP_CXX)
dsg_apply_common_compile_options(online_dynamic_backend_core)

add_library(online_winfilter_backend_core STATIC
    src/multi_attr/online_winfilter_backend.cc)
target_include_directories(online_winfilter_backend_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
target_link_libraries(online_winfilter_backend_core PUBLIC
    online_dynamic_backend_core multi_attr_core UTIL OpenMP::OpenMP_CXX)
dsg_apply_common_compile_options(online_winfilter_backend_core)

if(BUILD_TESTING)
    add_library(cell_dsg_core_test STATIC src/multi_attr/cell_dsg.cc)
    target_include_directories(cell_dsg_core_test PUBLIC
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/include/utils
        ${PROJECT_SOURCE_DIR}/include/multi_attr
    )
    target_include_directories(cell_dsg_core_test PRIVATE
        ${PROJECT_SOURCE_DIR}/src/multi_attr
    )
    target_compile_definitions(cell_dsg_core_test PRIVATE
        CELL_DSG_ENABLE_TEST_HOOKS)
    target_link_libraries(cell_dsg_core_test PUBLIC
        dsg_core multi_attr_core UTIL OpenMP::OpenMP_CXX)
    dsg_apply_common_compile_options(cell_dsg_core_test)
endif()

add_subdirectory(apps)

if(BUILD_TESTING)
    add_subdirectory(tests/multi_attr)
endif()

