#include <stdexcept>
#include <cstdint>
#include <cstddef>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "scran_aggregate/scran_aggregate.hpp"

#include "mattress.h"
#include "utils.h"

typedef std::uint32_t Group;

pybind11::tuple aggregate_across_cells(std::uintptr_t x, pybind11::array groups, Group num_groups, std::optional<int> num_threads) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto NC = mat->ncol();
    const auto NR = mat->nrow();
    if (!sanisizer::is_equal(groups.size(), NC)) {
        throw std::runtime_error("length of 'groups' should be equal to the number of columns in 'x'");
    }

    const auto gptr = check_numpy_vector<Group>(groups);
    auto sums = create_numpy_matrix<double>(NR, num_groups);
    auto detected = create_numpy_matrix<mattress::Index>(NR, num_groups);

    scran_aggregate::AggregateAcrossCellsBuffers<double, mattress::Index, double> buffers;
    {
        buffers.sum.reserve(num_groups);
        buffers.detected.reserve(num_groups);
        auto osum = static_cast<double*>(sums.request().ptr);
        auto odet = static_cast<mattress::Index*>(detected.request().ptr);
        for (I<decltype(num_groups)> i = 0; i < num_groups; ++i) {
            const auto offset = sanisizer::product_unsafe<std::size_t>(NR, i);
            buffers.sum.push_back(osum + offset);
            buffers.detected.push_back(odet + offset);
        }
    }

    scran_aggregate::AggregateAcrossCellsOptions opt;
    set_optional(opt.num_threads, num_threads);
    scran_aggregate::aggregate_across_cells(*mat, gptr, num_groups, buffers, opt);

    pybind11::tuple output(2);
    output[0] = std::move(sums);
    output[1] = std::move(detected);
    return output;
}

pybind11::dict aggregate_across_cells_defaults() {
    pybind11::dict output;
    scran_aggregate::AggregateAcrossCellsOptions opt;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_aggregate_across_cells(pybind11::module& m) {
    m.def("aggregate_across_cells", &aggregate_across_cells);
    m.def("aggregate_across_cells_defaults", &aggregate_across_cells_defaults);
}
