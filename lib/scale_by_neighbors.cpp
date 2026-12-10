#include <vector>
#include <stdexcept>
#include <string>
#include <optional>
#include <cstdint>
#include <cstddef>
#include <memory>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "mumosa/mumosa.hpp"
#include "knncolle_py.h"

#include "utils.h"
#include "block.h"

pybind11::array scale_by_neighbors(
    knncolle_py::Index num_cells,
    pybind11::list embedding,
    std::optional<int> num_neighbors,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<int> num_threads,
    std::uintptr_t nn_builder
) {
    const auto nmod = embedding.size();
    std::vector<std::pair<double, double> > values;
    values.reserve(nmod);
    const auto& builder = knncolle_py::cast_builder(nn_builder)->ptr;
    sanisizer::cast<knncolle_py::Index>(num_cells);

    if (maybe_block.has_value()) {
        mumosa::BlockedOptions opt;
        set_optional(opt.num_neighbors, num_neighbors);
        set_block_weight_policy(opt.block_weight_policy, block_weight_policy);
        set_variable_block_weight(opt.variable_block_weight_parameters, variable_block_weight);
        set_optional(opt.num_threads, num_threads);

        if (!sanisizer::is_equal(num_cells, maybe_block->size())) {
            throw std::runtime_error("length of 'block' should equal the number of cells");
        }
        const auto ptr = check_numpy_vector<Block>(*maybe_block);

        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks should be provided if 'block' is specified");
        }

        auto buff = sanisizer::create<std::vector<double> >(num_cells);
        for (I<decltype(nmod)> x = 0; x < nmod; ++x) {
            auto curembed = embedding[x].template cast<pybind11::array>();
            const auto einfo = check_column_major_matrix<double>(curembed);
            values.push_back(
                mumosa::compute_distance_blocked(
                    sanisizer::cast<std::size_t>(einfo.nrow),
                    sanisizer::cast<knncolle_py::Index>(einfo.ncol),
                    einfo.ptr,
                    ptr,
                    *maybe_num_blocks,
                    *builder,
                    buff.data(),
                    opt
                )
            );
        }

    } else {
        mumosa::Options opt;
        set_optional(opt.num_neighbors, num_neighbors);
        set_optional(opt.num_threads, num_threads);

        auto buff = sanisizer::create<std::vector<double> >(num_cells); 
        for (I<decltype(nmod)> x = 0; x < nmod; ++x) {
            auto curembed = embedding[x].template cast<pybind11::array>();
            const auto einfo = check_column_major_matrix<double>(curembed);
            values.push_back(
                mumosa::compute_distance(
                    sanisizer::cast<std::size_t>(einfo.nrow),
                    sanisizer::cast<knncolle_py::Index>(einfo.ncol),
                    einfo.ptr,
                    *builder,
                    buff.data(),
                    opt
                )
            );
        }
    }

    auto output = mumosa::compute_scale<double>(values);
    return create_numpy_vector<double>(output.size(), output.data());
}

pybind11::dict scale_by_neighbors_defaults() {
    mumosa::BlockedOptions opt;
    pybind11::dict output;
    output["num_neighbors"] = opt.num_neighbors; 
    output["block_weight_policy"] = report_block_weight_policy(opt.block_weight_policy);
    output["variable_block_weight"] = report_variable_block_weight(opt.variable_block_weight_parameters);
    output["num_threads"] = opt.num_threads; 
    return output;
}

void init_scale_by_neighbors(pybind11::module& m) {
    m.def("scale_by_neighbors", &scale_by_neighbors);
    m.def("scale_by_neighbors_defaults", &scale_by_neighbors_defaults);
}
