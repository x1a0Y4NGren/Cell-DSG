add_library(multi_attr_core STATIC
    attribute_range_index.cc
    attribute_store.cc
    cell_dsg_metadata.cc
    cell_partition_layout.cc
    candidate_filter.cc
    dynamic_label_split.cc
    dynamic_attribute_range_index.cc
    multi_attribute_workload.cc
    online_dynamic.cc
    online_dynamic_workload.cc
    remaining_labels.cc
    segment_tree_layout.cc
    sha256.cc
    winfilter_style_metadata.cc
    winfilter_style_index.cc
)
target_include_directories(multi_attr_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
target_link_libraries(multi_attr_core PUBLIC
    hnswlib_headers UTIL OpenMP::OpenMP_CXX)
dsg_apply_common_compile_options(multi_attr_core)
