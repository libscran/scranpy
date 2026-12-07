cmake_minimum_required(VERSION 3.24)

project(scranpy
    VERSION 1.0.0
    DESCRIPTION "Building the scranpy shared library"
    LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_lib_scranpy
    lib/adt_quality_control.cpp
    lib/rna_quality_control.cpp
    lib/crispr_quality_control.cpp
    lib/normalize_counts.cpp
    lib/center_size_factors.cpp
    lib/sanitize_size_factors.cpp
    lib/compute_clrm1_factors.cpp
    lib/choose_pseudo_count.cpp
    lib/model_gene_variances.cpp
    lib/fit_variance_trend.cpp
    lib/choose_highly_variable_genes.cpp
    lib/run_pca.cpp
    lib/run_tsne.cpp
    lib/run_umap.cpp
    lib/build_snn_graph.cpp
    lib/cluster_graph.cpp
    lib/cluster_kmeans.cpp
    lib/score_markers.cpp
    lib/summarize_effects.cpp
    lib/aggregate_across_cells.cpp
    lib/aggregate_across_genes.cpp
    lib/combine_factors.cpp
    lib/correct_mnn.cpp
    lib/subsample_by_neighbors.cpp
    lib/scale_by_neighbors.cpp
    lib/score_gene_set.cpp
    lib/test_enrichment.cpp
    lib/init.cpp
)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import assorthead; print(assorthead.includes())"
    OUTPUT_VARIABLE ASSORTHEAD_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_scranpy PRIVATE "${ASSORTHEAD_INCLUDE_DIR}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import mattress; print(mattress.includes())"
    OUTPUT_VARIABLE MATTRESS_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_scranpy PRIVATE "${MATTRESS_INCLUDE_DIR}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import knncolle; print(knncolle.includes())"
    OUTPUT_VARIABLE KNNCOLLE_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_scranpy PRIVATE "${KNNCOLLE_INCLUDE_DIR}")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_lib_scranpy PRIVATE -Wall -Wpedantic -Wextra)
endif()

execute_process(
    COMMAND ${Python_EXECUTABLE} scripts/install_igraph.py
    OUTPUT_VARIABLE IGRAPH_INSTALL_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(${IGRAPH_INSTALL_DIR})
set(igraph_DIR ${IGRAPH_INSTALL_DIR})
find_package(igraph CONFIG REQUIRED PATHS ${IGRAPH_INSTALL_DIR} NO_DEFAULT_PATH)
target_link_libraries(_lib_scranpy PRIVATE igraph::igraph)

set_property(TARGET _lib_scranpy PROPERTY CXX_STANDARD 17)
install(TARGETS _lib_scranpy LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
