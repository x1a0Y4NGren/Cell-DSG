add_library(UTIL STATIC
    data_wrapper.cc
    reader.cc
    utils.cc
)
target_include_directories(UTIL PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
)
target_link_libraries(UTIL PUBLIC OpenMP::OpenMP_CXX)
dsg_apply_common_compile_options(UTIL)
