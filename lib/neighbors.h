#ifndef UTILS_NEIGHBORS_H
#define UTILS_NEIGHBORS_H

#include <vector>
#include <stdexcept>
#include <cstdint>
#include <type_traits>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"

#include "knncolle_py.h"
#include "utils.h"

template<typename Expected_>
MatrixInfo<Expected_> check_neighbor_matrix(const pybind11::array& x) {
    if (!x.dtype().is(pybind11::dtype::of<Expected_>())) {
        throw std::runtime_error("unexpected dtype for a NumPy matrix of neighbor statistics");
    }
    if (!(x.flags() & pybind11::array::c_style)) {
        throw std::runtime_error("expected row-major layout for a NumPy matrix of neighbor statistics");
    }

    auto req = x.request();
    if (req.shape.size() != 2) {
        throw std::runtime_error("expected a 2-dimensional NumPy array of neighbor statistics");
    }

    MatrixInfo<Expected_> output;
    output.ptr = static_cast<const Expected_*>(req.ptr);
    output.nrow = req.shape[0];
    output.ncol = req.shape[1];
    return output;
}

template<typename Index_, class Distance_>
std::vector<std::vector<std::pair<Index_, Distance_> > > unpack_neighbors(const pybind11::array& nnidx, const pybind11::array& nndist) {
    const auto iinfo = check_neighbor_matrix<knncolle_py::Index>(nnidx);
    const auto nobs = iinfo.nrow;
    const auto nneighbors = iinfo.ncol;

    const auto dinfo = check_neighbor_matrix<knncolle_py::Distance>(nndist);
    if (!sanisizer::is_equal(nobs, dinfo.nrow) || !sanisizer::is_equal(nneighbors, dinfo.ncol)) {
        throw std::runtime_error("neighbor indices and distances should have the same shape");
    }

    auto neighbors = sanisizer::create<std::vector<std::vector<std::pair<Index_, Distance_> > > >(nobs);
    for (I<decltype(nobs)> i = 0; i < nobs; ++ i) {
        auto& current = neighbors[i];
        current.reserve(nneighbors);
        for (I<decltype(nneighbors)> k = 0; k < nneighbors; ++k) {
            const auto offset = sanisizer::nd_offset<std::size_t>(k, nneighbors, i);
            current.emplace_back(iinfo.ptr[offset], dinfo.ptr[offset]);
        }
    }

    return neighbors;
}

#endif
