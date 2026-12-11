#include <vector>
#include <cstdint>
#include <stdexcept>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/numpy.h"

#include "mnncorrect/mnncorrect.hpp"

#include "knncolle_py.h"
#include "block.h"
#include "utils.h"

pybind11::dict correct_mnn(
    pybind11::array x,
    pybind11::array block,
    Block num_blocks,
    std::optional<int> num_neighbors, 
    std::optional<int> num_steps, 
    std::optional<int> num_threads,
    std::optional<std::string> merge_policy, 
    std::uintptr_t builder_ptr
) {
    mnncorrect::Options<knncolle_py::Index, knncolle_py::Data> opts;
    set_optional(opts.num_neighbors, num_neighbors);
    set_optional(opts.num_steps, num_steps);
    set_optional(opts.num_threads, num_threads);

    if (merge_policy.has_value()) {
        if (*merge_policy == "input") {
            opts.merge_policy = mnncorrect::MergePolicy::INPUT;
        } else if (*merge_policy == "max-variance" || *merge_policy == "variance") {
            opts.merge_policy = mnncorrect::MergePolicy::VARIANCE;
        } else if (*merge_policy == "max-rss" || *merge_policy == "rss") {
            opts.merge_policy = mnncorrect::MergePolicy::RSS;
        } else if (*merge_policy == "max-size" || *merge_policy == "size") {
            opts.merge_policy = mnncorrect::MergePolicy::SIZE;
        } else {
            throw std::runtime_error("unknown merge policy");
        }
    }

    const auto& builder = knncolle_py::cast_builder(builder_ptr)->ptr;
    typedef std::shared_ptr<knncolle::Builder<knncolle_py::Index, knncolle_py::Data, knncolle_py::Distance> > BuilderPointer;
    opts.builder = BuilderPointer(BuilderPointer{}, builder.get()); // make a no-op shared pointer.

    auto xinfo = check_column_major_matrix<double>(x);
    const auto ndim = sanisizer::cast<std::size_t>(xinfo.nrow);
    const auto nobs = sanisizer::cast<knncolle_py::Index>(xinfo.ncol);
    if (!sanisizer::is_equal(nobs, block.size())) {
        throw std::runtime_error("length of 'block' should equal the number of columns in 'x'");
    }

    auto corrected = create_numpy_matrix<double>(ndim, nobs);
    auto cptr = static_cast<double*>(corrected.request().ptr);
    std::copy_n(xinfo.ptr, sanisizer::product<std::size_t>(ndim, nobs), cptr);
    mnncorrect::compute(
        ndim,
        nobs,
        cptr,
        check_numpy_vector<Block>(block),
        num_blocks,
        opts
    );

    pybind11::dict output;
    output["corrected"] = std::move(corrected);
    return output;
}

pybind11::dict correct_mnn_defaults() {
    pybind11::dict output;
    mnncorrect::Options<knncolle_py::Index, knncolle_py::Data> opts;
    output["num_neighbors"] = opts.num_neighbors;
    output["num_steps"] = opts.num_steps;
    output["num_threads"] = opts.num_threads;
    return output;
}

void init_correct_mnn(pybind11::module& m) {
    m.def("correct_mnn", &correct_mnn);
    m.def("correct_mnn_defaults", &correct_mnn_defaults);
}
