if(NOT TARGET multi_attr_core)
    message(FATAL_ERROR "multi_attr_core target is required")
endif()

add_executable(test_attribute_store test_attribute_store.cc)
target_link_libraries(test_attribute_store PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_attribute_store)
target_compile_options(test_attribute_store PRIVATE -UNDEBUG)
add_test(NAME multi_attr_attribute_store COMMAND test_attribute_store)

add_executable(test_multi_attribute_workload test_multi_attribute_workload.cc)
target_link_libraries(test_multi_attribute_workload PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_multi_attribute_workload)
target_compile_options(test_multi_attribute_workload PRIVATE -UNDEBUG)
add_test(NAME multi_attr_workload COMMAND test_multi_attribute_workload)

add_executable(test_candidate_filter test_candidate_filter.cc)
target_link_libraries(test_candidate_filter PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_candidate_filter)
target_compile_options(test_candidate_filter PRIVATE -UNDEBUG)
add_test(NAME multi_attr_candidate_filter COMMAND test_candidate_filter)

add_executable(test_attribute_range_index test_attribute_range_index.cc)
target_link_libraries(test_attribute_range_index PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_attribute_range_index)
target_compile_options(test_attribute_range_index PRIVATE -UNDEBUG)
add_test(NAME multi_attr_attribute_range_index COMMAND test_attribute_range_index)

add_library(dynamic_attribute_range_index_test_support STATIC
    ${PROJECT_SOURCE_DIR}/src/multi_attr/dynamic_attribute_range_index.cc)
target_include_directories(dynamic_attribute_range_index_test_support PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/utils
    ${PROJECT_SOURCE_DIR}/include/multi_attr
    ${PROJECT_SOURCE_DIR}/src/multi_attr)
target_compile_definitions(dynamic_attribute_range_index_test_support PRIVATE
    DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
dsg_apply_common_compile_options(dynamic_attribute_range_index_test_support)

add_executable(test_dynamic_attribute_range_index
    test_dynamic_attribute_range_index.cc)
target_include_directories(test_dynamic_attribute_range_index PRIVATE
    ${PROJECT_SOURCE_DIR}/src/multi_attr)
target_compile_definitions(test_dynamic_attribute_range_index PRIVATE
    DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
target_link_libraries(test_dynamic_attribute_range_index PRIVATE
    dynamic_attribute_range_index_test_support multi_attr_core)
dsg_apply_common_compile_options(test_dynamic_attribute_range_index)
target_compile_options(test_dynamic_attribute_range_index PRIVATE -UNDEBUG)
add_test(NAME multi_attr_dynamic_attribute_range_index
         COMMAND test_dynamic_attribute_range_index)

add_executable(test_segment_tree_layout test_segment_tree_layout.cc)
target_link_libraries(test_segment_tree_layout PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_segment_tree_layout)
target_compile_options(test_segment_tree_layout PRIVATE -UNDEBUG)
add_test(NAME multi_attr_segment_tree_layout COMMAND test_segment_tree_layout)

add_executable(test_winfilter_style_metadata test_winfilter_style_metadata.cc)
target_link_libraries(test_winfilter_style_metadata PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_winfilter_style_metadata)
target_compile_options(test_winfilter_style_metadata PRIVATE -UNDEBUG)
add_test(NAME multi_attr_winfilter_style_metadata COMMAND test_winfilter_style_metadata)

add_executable(test_winfilter_style_index test_winfilter_style_index.cc)
target_link_libraries(test_winfilter_style_index PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_winfilter_style_index)
target_compile_options(test_winfilter_style_index PRIVATE -UNDEBUG)
add_test(NAME multi_attr_winfilter_style_index COMMAND test_winfilter_style_index)

add_executable(test_cell_partition_layout test_cell_partition_layout.cc)
target_link_libraries(test_cell_partition_layout PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_cell_partition_layout)
target_compile_options(test_cell_partition_layout PRIVATE -UNDEBUG)
add_test(NAME multi_attr_cell_partition_layout COMMAND test_cell_partition_layout)

add_executable(test_cell_dsg_metadata test_cell_dsg_metadata.cc)
target_link_libraries(test_cell_dsg_metadata PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_cell_dsg_metadata)
target_compile_options(test_cell_dsg_metadata PRIVATE -UNDEBUG)
add_test(NAME multi_attr_cell_dsg_metadata COMMAND test_cell_dsg_metadata)

add_executable(test_dynamic_cell_dsg test_dynamic_cell_dsg.cc)
target_link_libraries(test_dynamic_cell_dsg PRIVATE cell_dsg_core_test)
target_include_directories(test_dynamic_cell_dsg PRIVATE
    ${PROJECT_SOURCE_DIR}/src/multi_attr)
target_compile_definitions(test_dynamic_cell_dsg PRIVATE CELL_DSG_ENABLE_TEST_HOOKS)
dsg_apply_common_compile_options(test_dynamic_cell_dsg)
target_compile_options(test_dynamic_cell_dsg PRIVATE -UNDEBUG)
add_test(NAME multi_attr_dynamic_cell_dsg COMMAND test_dynamic_cell_dsg)

add_executable(test_dynamic_cell_dsg_cli_helpers
    test_dynamic_cell_dsg_cli_helpers.cc)
target_include_directories(test_dynamic_cell_dsg_cli_helpers PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/multi_attr)
dsg_apply_common_compile_options(test_dynamic_cell_dsg_cli_helpers)
target_compile_options(test_dynamic_cell_dsg_cli_helpers PRIVATE -UNDEBUG)
add_test(NAME multi_attr_dynamic_cell_dsg_cli_helpers
    COMMAND test_dynamic_cell_dsg_cli_helpers)

add_executable(test_cell_dsg test_cell_dsg.cc)
target_link_libraries(test_cell_dsg PRIVATE cell_dsg_core_test)
target_include_directories(test_cell_dsg PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(test_cell_dsg PRIVATE CELL_DSG_ENABLE_TEST_HOOKS)
dsg_apply_common_compile_options(test_cell_dsg)
target_compile_options(test_cell_dsg PRIVATE -UNDEBUG)
add_test(NAME multi_attr_cell_dsg COMMAND test_cell_dsg)

add_executable(test_dynamic_label_split test_dynamic_label_split.cc)
target_link_libraries(test_dynamic_label_split PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_dynamic_label_split)
target_compile_options(test_dynamic_label_split PRIVATE -UNDEBUG)
add_test(NAME multi_attr_dynamic_label_split COMMAND test_dynamic_label_split)

add_executable(test_online_dynamic_schedule test_online_dynamic_schedule.cc)
target_link_libraries(test_online_dynamic_schedule PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_online_dynamic_schedule)
target_compile_options(test_online_dynamic_schedule PRIVATE -UNDEBUG)
add_test(NAME multi_attr_online_dynamic_schedule
         COMMAND test_online_dynamic_schedule)

add_executable(test_online_dynamic_metrics test_online_dynamic_metrics.cc)
target_link_libraries(test_online_dynamic_metrics PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_online_dynamic_metrics)
target_compile_options(test_online_dynamic_metrics PRIVATE -UNDEBUG)
add_test(NAME multi_attr_online_dynamic_metrics
         COMMAND test_online_dynamic_metrics)

add_executable(test_online_dynamic_workload
    test_online_dynamic_workload.cc)
target_link_libraries(test_online_dynamic_workload PRIVATE multi_attr_core)
dsg_apply_common_compile_options(test_online_dynamic_workload)
target_compile_options(test_online_dynamic_workload PRIVATE -UNDEBUG)
add_test(NAME multi_attr_online_dynamic_workload
         COMMAND test_online_dynamic_workload)

add_executable(test_online_dynamic_backends
    test_online_dynamic_backends.cc)
target_link_libraries(test_online_dynamic_backends PRIVATE
    online_dynamic_backend_core)
dsg_apply_common_compile_options(test_online_dynamic_backends)
target_compile_options(test_online_dynamic_backends PRIVATE -UNDEBUG)
add_test(NAME multi_attr_online_dynamic_backends
         COMMAND test_online_dynamic_backends)

add_executable(test_online_winfilter_backend
               test_online_winfilter_backend.cc)
target_link_libraries(test_online_winfilter_backend PRIVATE
                      online_winfilter_backend_core)
add_test(NAME multi_attr_online_winfilter_backend
         COMMAND test_online_winfilter_backend)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME multi_attr_phase61_workload_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase61_workload_cli.py
            --generator $<TARGET_FILE:generate_online_dynamic_workload>
            --groundtruth-generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --attribute-generator
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
            --python ${Python3_EXECUTABLE}
            --method-runner $<TARGET_FILE:run_online_dynamic_method>
            --tune-runner $<TARGET_FILE:tune_online_dynamic_method>
            --unified-runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase61_online_dynamic.sh
)

add_test(
    NAME multi_attr_phase61_tuner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase61_tuner.py
            --tuner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/tune_phase61_online_dynamic.py
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_phase61_online_collector
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase61_online_collector.py
            --collector
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/collect_phase61_online_dynamic.py
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_phase61_resource_gate
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase61_resource_gate.py
            --checker
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/check_phase61_resources.py
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_phase61_analysis
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase61_analysis.py
            --aggregator
            ${PROJECT_SOURCE_DIR}/analysis/phase61/aggregate_online_dynamic.py
            --evidence
            ${PROJECT_SOURCE_DIR}/analysis/phase61/build_online_evidence.py
            --plot-metrics
            ${PROJECT_SOURCE_DIR}/analysis/phase61/plot_metrics.py
)
add_test(
    NAME multi_attr_dynamic_split_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_dynamic_split_cli.py
            --generator $<TARGET_FILE:generate_dynamic_label_split>
)

add_test(
    NAME multi_attr_phase51_dynamic_baselines_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase51_dynamic_baselines_cli.py
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --cell-builder $<TARGET_FILE:build_dynamic_cell_dsg_index>
            --cell-query $<TARGET_FILE:insert_and_query_dynamic_cell_dsg_index>
            --exact-scan $<TARGET_FILE:insert_and_query_dynamic_exact_scan>
            --hnsw-builder $<TARGET_FILE:build_dynamic_hnsw_baseline>
            --hnsw-query $<TARGET_FILE:insert_and_query_dynamic_hnsw_postfilter>
            --primary-dsg-builder $<TARGET_FILE:build_dynamic_primary_dsg_baseline>
            --primary-dsg-query $<TARGET_FILE:insert_and_query_dynamic_primary_dsg>
)

add_test(
    NAME multi_attr_phase52_dynamic_baselines_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase52_dynamic_baselines_cli.py
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --prefilter-builder $<TARGET_FILE:build_dynamic_prefilter_indexed>
            --prefilter-query $<TARGET_FILE:insert_and_query_dynamic_prefilter_indexed>
            --winfilter-builder $<TARGET_FILE:build_rebuild_winfilter_style_baseline_test>
            --winfilter-query $<TARGET_FILE:rebuild_and_query_winfilter_style_baseline_test>
)

add_test(
    NAME multi_attr_dynamic_all_methods_collector
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_dynamic_all_methods_collector.py
            --collector
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/collect_dynamic_all_methods_results.py
)

add_test(
    NAME multi_attr_dynamic_all_methods_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_dynamic_all_methods_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_dynamic_all_methods.sh
)

add_test(
    NAME multi_attr_static_results_collector
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_static_results_collector.py
            --collector
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/collect_static_results.py
)

add_test(
    NAME multi_attr_static_experiment_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_static_experiment_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_static_all_methods.sh
            --collector
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/collect_static_results.py
            --attribute-generator
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
)

add_test(
    NAME multi_attr_dynamic_results_collector
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_dynamic_results_collector.py
            --collector
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/collect_dynamic_results.py
)

add_test(
    NAME multi_attr_dynamic_experiment_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_dynamic_experiment_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_dynamic_cell_dsg.sh
            --collector
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/collect_dynamic_results.py
            --attribute-generator
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
)
set_tests_properties(multi_attr_dynamic_experiment_runner PROPERTIES TIMEOUT 180)

add_test(
    NAME multi_attr_phase1_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase1_cli.py
            --generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --prefilter $<TARGET_FILE:query_multi_attr_prefilter>
)

add_test(
    NAME multi_attr_phase2_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase2_cli.py
            --generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --dsg-builder $<TARGET_FILE:build_static_index>
            --primary-dsg $<TARGET_FILE:query_multi_attr_primary_dsg>
            --hnsw-builder $<TARGET_FILE:build_multi_attr_hnsw_index>
            --hnsw-query $<TARGET_FILE:query_multi_attr_postfilter_hnsw>
            --runner ${PROJECT_SOURCE_DIR}/scripts/multi_attr/run_phase2_toy.sh
)

add_test(
    NAME multi_attr_phase25_prefilter_indexed_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase25_prefilter_indexed_cli.py
            --generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --indexed-prefilter $<TARGET_FILE:query_multi_attr_prefilter_indexed>
)

add_test(
    NAME multi_attr_phase25_winfilter_style_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase25_winfilter_style_cli.py
            --generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --builder $<TARGET_FILE:build_winfilter_style_index>
            --query $<TARGET_FILE:query_winfilter_style_index>
)

set(DSG_TOY_ROOT "${CMAKE_CURRENT_BINARY_DIR}/toy-data" CACHE PATH
    "Directory containing generated test data.bin and query.bin")
add_test(
    NAME cell_dsg_generate_toy_vectors
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/scripts/generate_toy_data.py
            --output-dir ${DSG_TOY_ROOT}
            --points 64 --queries 8 --dimension 16 --seed 2025
)
set_tests_properties(cell_dsg_generate_toy_vectors PROPERTIES
    FIXTURES_SETUP cell_dsg_toy_vectors)
add_test(
    NAME multi_attr_phase3_cell_dsg_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase3_cell_dsg_cli.py
            --generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --attribute-generator ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
            --builder $<TARGET_FILE:build_cell_dsg_index_test>
            --production-builder $<TARGET_FILE:build_cell_dsg_index>
            --query $<TARGET_FILE:query_cell_dsg_index>
            --runner ${PROJECT_SOURCE_DIR}/scripts/multi_attr/run_phase3_toy.sh
            --toy-data ${DSG_TOY_ROOT}/data.bin
            --toy-query ${DSG_TOY_ROOT}/query.bin
)
set_tests_properties(multi_attr_phase3_cell_dsg_cli PROPERTIES
    TIMEOUT 180
    FIXTURES_REQUIRED cell_dsg_toy_vectors)

add_test(
    NAME multi_attr_phase4_dynamic_cell_dsg_cli
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase4_dynamic_cell_dsg_cli.py
            --builder $<TARGET_FILE:build_dynamic_cell_dsg_index>
            --static-builder $<TARGET_FILE:build_cell_dsg_index>
            --query $<TARGET_FILE:insert_and_query_dynamic_cell_dsg_index>
            --runner ${PROJECT_SOURCE_DIR}/scripts/multi_attr/run_phase4_dynamic_cell_dsg_toy.sh
            --generator $<TARGET_FILE:generate_groundtruth_multi_attr>
            --attribute-generator ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
)
set_tests_properties(multi_attr_phase4_dynamic_cell_dsg_cli PROPERTIES TIMEOUT 180)

add_test(
    NAME multi_attr_dynamic_results_analyzer
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_dynamic_results_analyzer.py
            --analyzer
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/analyze_dynamic_results.py
)
set_tests_properties(multi_attr_dynamic_results_analyzer PROPERTIES TIMEOUT 120)

add_test(
    NAME multi_attr_python_generator
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_attribute_generator.py
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
)

add_test(
    NAME multi_attr_phase8_distribution_audit
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_distribution_audit.py
            --auditor $<TARGET_FILE:audit_distribution_preflight>
            --attribute-generator
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_phase8_preflight_driver
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_preflight_driver.py
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase8_distribution_preflight.py
)

add_test(
    NAME multi_attr_phase8_distribution_formal_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_distribution_formal_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase8_distribution_formal.py
)

add_test(
    NAME multi_attr_phase8_distribution_formal_analysis
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_distribution_formal_analysis.py
            --aggregator
            ${PROJECT_SOURCE_DIR}/analysis/phase8/aggregate_distribution_formal.py
)

add_test(NAME multi_attr_generate_external
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
            --N 8 --attr-dim 3 --seed 2025 --value-max 99
            --output ${CMAKE_CURRENT_BINARY_DIR}/python_attrs.bin)
set_tests_properties(multi_attr_generate_external PROPERTIES FIXTURES_SETUP python_attrs)

add_test(NAME multi_attr_load_external
    COMMAND test_attribute_store --external ${CMAKE_CURRENT_BINARY_DIR}/python_attrs.bin)
set_tests_properties(multi_attr_load_external PROPERTIES FIXTURES_REQUIRED python_attrs)

add_test(
    NAME cell_dsg_release_toy_generator
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/release/test_generate_toy_data.py
)
add_test(
    NAME cell_dsg_release_smoke_contract
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/release/test_smoke_script_contract.py
)

add_test(
    NAME multi_attr_phase7_method_resource_gate
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_method_resource_gate.py
            --checker
            ${CMAKE_SOURCE_DIR}/scripts/multi_attr/experiments/check_phase7_method_resources.py
)

add_test(
    NAME multi_attr_phase7_formal_monitor
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_formal_monitor.py
            --monitor
            ${CMAKE_SOURCE_DIR}/scripts/multi_attr/experiments/monitor_phase7_formal_process.py
)

add_test(
    NAME multi_attr_texmex_source_catalog
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_texmex_source_catalog.py
            --catalog
            ${PROJECT_SOURCE_DIR}/scripts/datasets/texmex_sources.json
)

add_test(
    NAME multi_attr_texmex_download
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_texmex_download.py
            --downloader
            ${PROJECT_SOURCE_DIR}/scripts/datasets/download_texmex_dataset.py
            --catalog
            ${PROJECT_SOURCE_DIR}/scripts/datasets/texmex_sources.json
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_prepare_texmex_dataset
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_prepare_texmex_dataset.py
            --converter
            ${PROJECT_SOURCE_DIR}/scripts/datasets/prepare_texmex_dataset.py
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_prepare_multidataset_pilot
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_prepare_multidataset_pilot.py
            --preparer
            ${PROJECT_SOURCE_DIR}/scripts/datasets/prepare_multidataset_pilot.py
            --attribute-generator
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/generate_synthetic_attrs.py
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_phase7_analysis
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_analysis.py
            --aggregator
            ${PROJECT_SOURCE_DIR}/analysis/phase7/aggregate_multidataset_pilot.py
            --plotter
            ${PROJECT_SOURCE_DIR}/analysis/phase7/plot_multidataset_pilot.py
)

add_test(
    NAME multi_attr_phase7_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase7_multidataset_pilot.sh
)

add_test(
    NAME multi_attr_phase7_formal_analysis
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_formal_analysis.py
            --aggregator
            ${PROJECT_SOURCE_DIR}/analysis/phase7/aggregate_multidataset_formal.py
            --plotter
            ${PROJECT_SOURCE_DIR}/analysis/phase7/plot_multidataset_formal.py
)

add_test(
    NAME multi_attr_phase7_formal_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_formal_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase7_multidataset_formal.sh
)

add_test(
    NAME multi_attr_phase7_formal_data_validation
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase7_formal_data_validation.py
            --validator
            ${PROJECT_SOURCE_DIR}/scripts/datasets/validate_multidataset_formal.py
)

add_test(
    NAME multi_attr_phase8_scalability_common
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_scalability_common.py
            --module
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/phase8_scalability_common.py
)

add_test(
    NAME multi_attr_prepare_sift_scalability
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_prepare_sift_scalability.py
            --preparer
            ${PROJECT_SOURCE_DIR}/scripts/datasets/prepare_sift_scalability.py
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --python ${Python3_EXECUTABLE}
)

add_test(
    NAME multi_attr_phase8_scalability_workloads
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_scalability_workloads.py
            --preparer
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/prepare_phase8_scalability_workloads.py
            --auditor $<TARGET_FILE:audit_distribution_preflight>
            --generator $<TARGET_FILE:generate_online_dynamic_workload>
            --split-generator $<TARGET_FILE:generate_dynamic_label_split>
            --python ${Python3_EXECUTABLE}
)
set_tests_properties(multi_attr_phase8_scalability_workloads PROPERTIES TIMEOUT 180)

add_test(
    NAME multi_attr_phase8_scalability_monitor
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_scalability_monitor.py
            --monitor
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/monitor_phase8_scalability_process.py
)

add_test(
    NAME multi_attr_phase8_scalability_runner
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_scalability_runner.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase8_scalability_formal.py
)

add_test(
    NAME multi_attr_phase8_scalability_analysis
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_scalability_analysis.py
            --aggregator
            ${PROJECT_SOURCE_DIR}/analysis/phase8/aggregate_scalability_formal.py
            --plotter
            ${PROJECT_SOURCE_DIR}/analysis/phase8/plot_scalability_formal.py
            --note-builder
            ${PROJECT_SOURCE_DIR}/analysis/phase8/build_scalability_complexity_notes.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase8_scalability_formal.py
            --source-root ${PROJECT_SOURCE_DIR}
)

add_test(
    NAME multi_attr_phase8_step4_reviewer_experiments
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_phase8_step4_reviewer_experiments.py
            --runner
            ${PROJECT_SOURCE_DIR}/scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.py
            --aggregator
            ${PROJECT_SOURCE_DIR}/analysis/phase8/aggregate_step4_reviewer_experiments.py
            --plotter
            ${PROJECT_SOURCE_DIR}/analysis/phase8/plot_step4_reviewer_experiments.py
            --method-app $<TARGET_FILE:run_online_dynamic_method>
            --promotion-app $<TARGET_FILE:benchmark_cell_dsg_promotion>
)
