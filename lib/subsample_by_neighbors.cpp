#include <vector>
#include <stdexcept>
#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "nenesub/nenesub.hpp"
#include "tatami/tatami.hpp"

#include "neighbors.h"
#include "utils.h"

pybind11::array subsample_by_neighbors(pybind11::array indices, pybind11::array distances, std::optional<int> min_remaining) {
    const auto iinfo = check_neighbor_matrix<knncolle_py::Index>(indices);
    const auto nobs = iinfo.nrow;
    const auto nneighbors = iinfo.ncol;

    const auto dinfo = check_neighbor_matrix<knncolle_py::Distance>(distances);
    if (!sanisizer::is_equal(nobs, dinfo.nrow) || !sanisizer::is_equal(nneighbors, dinfo.ncol)) {
        throw std::runtime_error("neighbor indices and distances should have the same shape");
    }

    nenesub::Options opt;
    set_optional(opt.min_remaining, min_remaining);
    if (sanisizer::is_greater_than(opt.min_remaining, nneighbors)) {
        throw std::runtime_error("'min_remaining' should not be greater than the number of neighbors");
    }

    std::vector<knncolle_py::Index> selected;
    nenesub::compute(
        sanisizer::cast<knncolle_py::Index>(nobs),
        /* get_neighbors = */ [&](knncolle_py::Index i) -> tatami::ArrayView<knncolle_py::Index> {
            return tatami::ArrayView<knncolle_py::Index>(iinfo.ptr + sanisizer::product_unsafe<std::size_t>(nneighbors, i), nneighbors);
        },
        /* get_index = */ [](const tatami::ArrayView<knncolle_py::Index>& neighbors, I<decltype(nneighbors)> i) -> knncolle_py::Index {
            return neighbors[i];
        },
        /* get_max_distance = */ [&](knncolle_py::Index i) -> double {
            return dinfo.ptr[sanisizer::nd_offset<std::size_t>(nneighbors - 1, nneighbors, i)];
        },
        opt, 
        selected
    );

    return create_numpy_vector<knncolle_py::Index>(selected.size(), selected.data());
}

pybind11::dict subsample_by_neighbors_defaults() {
    nenesub::Options opt;
    pybind11::dict output;
    output["min_remaining"] = opt.min_remaining;
    output["num_neighbors"] = opt.num_neighbors;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_subsample_by_neighbors(pybind11::module& m) {
    m.def("subsample_by_neighbors", &subsample_by_neighbors);
    m.def("subsample_by_neighbors_defaults", &subsample_by_neighbors_defaults);
}
