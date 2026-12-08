#include <vector>
#include <stdexcept>
#include <string>
#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_graph_cluster/scran_graph_cluster.hpp"
#include "tatami/tatami.hpp"

#include "utils.h"
#include "neighbors.h"
#include "knncolle_py.h"

pybind11::tuple build_snn_graph(pybind11::array neighbors, std::optional<std::string> weight_scheme, std::optional<int> num_threads) {
    const auto iinfo = check_neighbor_matrix<knncolle_py::Index>(neighbors);
    const auto ncells = iinfo.nrow, nneighbors = iinfo.ncol;

    scran_graph_cluster::BuildSnnGraphOptions opt;
    set_optional(opt.num_threads, num_threads);
    if (weight_scheme.has_value()) {
        if (*weight_scheme == "ranked") {
            opt.weighting_scheme = scran_graph_cluster::SnnWeightScheme::RANKED;
        } else if (*weight_scheme == "number") {
            opt.weighting_scheme = scran_graph_cluster::SnnWeightScheme::NUMBER;
        } else if (*weight_scheme == "jaccard") {
            opt.weighting_scheme = scran_graph_cluster::SnnWeightScheme::JACCARD;
        } else {
            throw std::runtime_error("unknown weighting scheme '" + *weight_scheme + "'");
        }
    }

    scran_graph_cluster::BuildSnnGraphResults<igraph_int_t, igraph_real_t> raw;
    scran_graph_cluster::build_snn_graph(
        ncells,
        [&](I<decltype(ncells)> i) -> tatami::ArrayView<knncolle_py::Index> {
            return tatami::ArrayView<knncolle_py::Index>(iinfo.ptr + sanisizer::product_unsafe<std::size_t>(nneighbors, i), nneighbors);
        },
        [](knncolle_py::Index i) -> knncolle_py::Index { return i; },
        opt,
        raw 
    );

    pybind11::tuple output(3);
    output[0] = ncells;
    output[1] = create_numpy_vector<igraph_int_t>(raw.edges.size(), raw.edges.data());
    output[2] = create_numpy_vector<igraph_real_t>(raw.weights.size(), raw.weights.data());
    return output;
}

pybind11::dict build_snn_graph_defaults() {
    pybind11::dict output;
    scran_graph_cluster::BuildSnnGraphOptions opt;
    output["num_neighbors"] = opt.num_neighbors;
    output["num_threads"] = opt.num_threads;
    if (opt.weighting_scheme != scran_graph_cluster::SnnWeightScheme::RANKED) {
        throw std::runtime_error("unexpected default for 'weighting_scheme'");
    } else {
        output["weight_scheme"] = "ranked";
    }
    return output;
}

void init_build_snn_graph(pybind11::module& m) {
    m.def("build_snn_graph", &build_snn_graph);
    m.def("build_snn_graph_defaults", &build_snn_graph_defaults);
}
