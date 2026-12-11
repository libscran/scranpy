#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cstddef>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "scran_aggregate/aggregate_across_genes.hpp"

#include "mattress.h"
#include "utils.h"

pybind11::array aggregate_across_genes(std::uintptr_t x, pybind11::list sets, std::optional<bool> average, std::optional<int> nthreads) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto NC = mat->ncol();

    const auto nsets = sets.size();
    std::vector<scran_aggregate::AggregateAcrossGenesSet<mattress::Index, double> > converted_sets;
    converted_sets.reserve(nsets);

    // Hold arrays here so that pointers to the buffers remain valid if a forcecast was required. 
    std::vector<pybind11::array> collected_indices;
    sanisizer::reserve(collected_indices, nsets);
    std::vector<pybind11::array> collected_weights;
    sanisizer::reserve(collected_weights, nsets);

    for (I<decltype(nsets)> s = 0; s < nsets; ++s) {
        const auto& current = sets[s];

        if (pybind11::isinstance<pybind11::array>(current)) {
            collected_indices.emplace_back(current.template cast<pybind11::array>());
            converted_sets.emplace_back(
                collected_indices.back().size(),
                check_numpy_vector<mattress::Index>(collected_indices.back()),
                static_cast<double*>(NULL)
            );

        } else if (pybind11::isinstance<pybind11::tuple>(current)) {
            const auto weighted = current.template cast<pybind11::tuple>();
            if (weighted.size() != 2) {
                throw std::runtime_error("tuple entries of 'sets' should be of length 2");
            }

            collected_indices.emplace_back(weighted[0].template cast<pybind11::array>());
            collected_weights.emplace_back(weighted[1].template cast<pybind11::array>());
            if (!sanisizer::is_equal(collected_indices.back().size(), collected_weights.back().size())) {
                throw std::runtime_error("tuple entries of 'sets' should have vectors of equal length");
            }

            converted_sets.emplace_back(
                collected_indices.back().size(),
                check_numpy_vector<mattress::Index>(collected_indices.back()),
                check_numpy_vector<double>(collected_weights.back())
            );

        } else {
            throw std::runtime_error("unsupported type of 'sets' entry");
        }
    }


    typedef pybind11::array_t<double, pybind11::array::c_style> Matrix;
    typedef I<decltype(std::declval<Matrix>().size())> Size;
    Matrix output({ sanisizer::cast<Size>(nsets), sanisizer::cast<Size>(NC) });
    scran_aggregate::AggregateAcrossGenesBuffers<double> buffers;
    {
        buffers.sum.reserve(nsets);
        auto optr = static_cast<double*>(output.request().ptr);
        sanisizer::product<std::size_t>(nsets, NC); // make sure the products inside the loop are safe.
        for (I<decltype(nsets)> s = 0; s < nsets; ++s) {
            buffers.sum.push_back(optr + sanisizer::product_unsafe<std::size_t>(s, NC));
        }
    }

    scran_aggregate::AggregateAcrossGenesOptions opt;
    set_optional(opt.average, average);
    set_optional(opt.num_threads, nthreads);
    scran_aggregate::aggregate_across_genes(*mat, converted_sets, buffers, opt);

    return output;
}

pybind11::dict aggregate_across_genes_defaults() {
    pybind11::dict output;
    scran_aggregate::AggregateAcrossGenesOptions opt;
    output["average"] = opt.average;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_aggregate_across_genes(pybind11::module& m) {
    m.def("aggregate_across_genes", &aggregate_across_genes);
    m.def("aggregate_across_genes_defaults", &aggregate_across_genes_defaults);
}
