set(CMAKE_CXX_STANDARD 17)

function(add_dsg_app TARGET_NAME SOURCE_FILE)
    add_executable(${TARGET_NAME} ${SOURCE_FILE})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/include/utils
        ${PROJECT_SOURCE_DIR}/src
    )
    target_link_libraries(${TARGET_NAME} PRIVATE dsg_core UTIL OpenMP::OpenMP_CXX)
    dsg_apply_common_compile_options(${TARGET_NAME})
endfunction()

add_dsg_app(generate_groundtruth_static static/generate_groundtruth_static.cc)
add_dsg_app(generate_dynamic_label_split multi_attr/generate_dynamic_label_split.cc)
target_link_libraries(generate_dynamic_label_split PRIVATE multi_attr_core)
target_include_directories(generate_dynamic_label_split PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(generate_online_dynamic_workload
            multi_attr/generate_online_dynamic_workload.cc)
target_link_libraries(generate_online_dynamic_workload PRIVATE multi_attr_core)
target_include_directories(generate_online_dynamic_workload PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(audit_distribution_preflight
            multi_attr/audit_distribution_preflight.cc)
target_link_libraries(audit_distribution_preflight PRIVATE multi_attr_core)
target_include_directories(audit_distribution_preflight PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(run_online_dynamic_method
            multi_attr/run_online_dynamic_method.cc)
target_link_libraries(run_online_dynamic_method PRIVATE
    online_dynamic_backend_core online_winfilter_backend_core)
add_dsg_app(benchmark_cell_dsg_promotion
            multi_attr/benchmark_cell_dsg_promotion.cc)
target_link_libraries(benchmark_cell_dsg_promotion PRIVATE cell_dsg_core)
target_include_directories(benchmark_cell_dsg_promotion PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(tune_online_dynamic_method
            multi_attr/tune_online_dynamic_method.cc)
target_link_libraries(tune_online_dynamic_method PRIVATE
    online_dynamic_backend_core online_winfilter_backend_core)
add_dsg_app(generate_groundtruth_multi_attr multi_attr/generate_groundtruth_multi_attr.cc)
target_link_libraries(generate_groundtruth_multi_attr PRIVATE multi_attr_core)
target_include_directories(generate_groundtruth_multi_attr PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(query_multi_attr_prefilter multi_attr/query_multi_attr_prefilter.cc)
target_link_libraries(query_multi_attr_prefilter PRIVATE multi_attr_core)
target_include_directories(query_multi_attr_prefilter PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(query_multi_attr_prefilter_indexed multi_attr/query_multi_attr_prefilter_indexed.cc)
target_link_libraries(query_multi_attr_prefilter_indexed PRIVATE multi_attr_core)
target_include_directories(query_multi_attr_prefilter_indexed PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(query_multi_attr_primary_dsg multi_attr/query_multi_attr_primary_dsg.cc)
target_link_libraries(query_multi_attr_primary_dsg PRIVATE multi_attr_core)
target_include_directories(query_multi_attr_primary_dsg PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_multi_attr_hnsw_index multi_attr/build_multi_attr_hnsw_index.cc)
add_dsg_app(query_multi_attr_postfilter_hnsw multi_attr/query_multi_attr_postfilter_hnsw.cc)
target_link_libraries(query_multi_attr_postfilter_hnsw PRIVATE multi_attr_core)
target_include_directories(query_multi_attr_postfilter_hnsw PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_winfilter_style_index multi_attr/build_winfilter_style_index.cc)
target_link_libraries(build_winfilter_style_index PRIVATE multi_attr_core)
target_include_directories(build_winfilter_style_index PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(query_winfilter_style_index multi_attr/query_winfilter_style_index.cc)
target_link_libraries(query_winfilter_style_index PRIVATE multi_attr_core)
target_include_directories(query_winfilter_style_index PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_cell_dsg_index multi_attr/build_cell_dsg_index.cc)
target_link_libraries(build_cell_dsg_index PRIVATE cell_dsg_core)
target_include_directories(build_cell_dsg_index PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
if(BUILD_TESTING)
    add_dsg_app(build_cell_dsg_index_test multi_attr/build_cell_dsg_index.cc)
    target_link_libraries(build_cell_dsg_index_test PRIVATE cell_dsg_core_test)
    target_include_directories(build_cell_dsg_index_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include/multi_attr
        ${PROJECT_SOURCE_DIR}/src/multi_attr
    )
    target_compile_definitions(build_cell_dsg_index_test PRIVATE
        CELL_DSG_ENABLE_TEST_HOOKS)
endif()
add_dsg_app(query_cell_dsg_index multi_attr/query_cell_dsg_index.cc)
target_link_libraries(query_cell_dsg_index PRIVATE cell_dsg_core)
target_include_directories(query_cell_dsg_index PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_dynamic_cell_dsg_index
            multi_attr/build_dynamic_cell_dsg_index.cc)
target_link_libraries(build_dynamic_cell_dsg_index PRIVATE cell_dsg_core)
target_include_directories(build_dynamic_cell_dsg_index PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(insert_and_query_dynamic_cell_dsg_index
            multi_attr/insert_and_query_dynamic_cell_dsg_index.cc)
target_link_libraries(insert_and_query_dynamic_cell_dsg_index PRIVATE
    cell_dsg_core)
target_include_directories(insert_and_query_dynamic_cell_dsg_index PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(insert_and_query_dynamic_exact_scan
            multi_attr/insert_and_query_dynamic_exact_scan.cc)
target_link_libraries(insert_and_query_dynamic_exact_scan PRIVATE
    multi_attr_core)
target_include_directories(insert_and_query_dynamic_exact_scan PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_dynamic_hnsw_baseline
            multi_attr/build_dynamic_hnsw_baseline.cc)
target_link_libraries(build_dynamic_hnsw_baseline PRIVATE multi_attr_core)
target_include_directories(build_dynamic_hnsw_baseline PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(insert_and_query_dynamic_hnsw_postfilter
            multi_attr/insert_and_query_dynamic_hnsw_postfilter.cc)
target_link_libraries(insert_and_query_dynamic_hnsw_postfilter PRIVATE
    multi_attr_core)
target_include_directories(insert_and_query_dynamic_hnsw_postfilter PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_dynamic_prefilter_indexed
            multi_attr/build_dynamic_prefilter_indexed.cc)
target_link_libraries(build_dynamic_prefilter_indexed PRIVATE multi_attr_core)
add_dsg_app(insert_and_query_dynamic_prefilter_indexed
            multi_attr/insert_and_query_dynamic_prefilter_indexed.cc)
target_link_libraries(insert_and_query_dynamic_prefilter_indexed PRIVATE multi_attr_core)
add_dsg_app(build_rebuild_winfilter_style_baseline
            multi_attr/build_rebuild_winfilter_style_baseline.cc)
target_link_libraries(build_rebuild_winfilter_style_baseline PRIVATE multi_attr_core)
if(BUILD_TESTING)
    add_dsg_app(build_rebuild_winfilter_style_baseline_test
                multi_attr/build_rebuild_winfilter_style_baseline.cc)
    target_link_libraries(build_rebuild_winfilter_style_baseline_test PRIVATE multi_attr_core)
    target_compile_definitions(build_rebuild_winfilter_style_baseline_test PRIVATE
        REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
endif()
add_dsg_app(rebuild_and_query_winfilter_style_baseline
            multi_attr/rebuild_and_query_winfilter_style_baseline.cc)
target_link_libraries(rebuild_and_query_winfilter_style_baseline PRIVATE multi_attr_core)
if(BUILD_TESTING)
    add_dsg_app(rebuild_and_query_winfilter_style_baseline_test
                multi_attr/rebuild_and_query_winfilter_style_baseline.cc)
    target_link_libraries(rebuild_and_query_winfilter_style_baseline_test PRIVATE multi_attr_core)
    target_compile_definitions(rebuild_and_query_winfilter_style_baseline_test PRIVATE
        REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
endif()
add_dsg_app(build_dynamic_primary_dsg_baseline
            multi_attr/build_dynamic_primary_dsg_baseline.cc)
target_link_libraries(build_dynamic_primary_dsg_baseline PRIVATE multi_attr_core)
target_include_directories(build_dynamic_primary_dsg_baseline PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(insert_and_query_dynamic_primary_dsg
            multi_attr/insert_and_query_dynamic_primary_dsg.cc)
target_link_libraries(insert_and_query_dynamic_primary_dsg PRIVATE
    multi_attr_core)
target_include_directories(insert_and_query_dynamic_primary_dsg PRIVATE
    ${PROJECT_SOURCE_DIR}/include/multi_attr
)
add_dsg_app(build_static_index static/build_static_index.cc)
add_dsg_app(query_static_index static/query_static_index.cc)

