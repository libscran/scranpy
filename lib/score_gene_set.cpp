#include <vector>
#include <stdexcept>
#include <cstdint>
#include <string>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "gsdecon/gsdecon.hpp"
#include "mattress.h"

#include "utils.h"
#include "block.h"

pybind11::tuple score_gene_set(
    std::uintptr_t x,
    std::optional<int> rank,
    std::optional<bool> scale,
    std::optional<int> irlba_work,
    std::optional<int> irlba_iterations,
    std::optional<int> irlba_seed,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<bool> realized,
    std::optional<int> num_threads
) {
    const auto& matrix = *(mattress::cast(x)->ptr);

    gsdecon::Options opt;
    set_optional(opt.rank, rank);
    set_optional(opt.scale, scale);
    set_optional(opt.irlba_options.extra_work, irlba_work);
    set_optional(opt.irlba_options.max_iterations, irlba_iterations);
    set_optional(opt.irlba_options.seed, irlba_seed);
    set_block_weight_policy(opt.block_weight_policy, block_weight_policy);
    set_variable_block_weight(opt.variable_block_weight_parameters, variable_block_weight);
    set_optional(opt.realize_matrix, realized);
    set_optional(opt.num_threads, num_threads);

    const auto NR = matrix.nrow();
    const auto NC = matrix.ncol();
    auto scores = sanisizer::create<pybind11::array_t<double> >(NC);
    auto weights = sanisizer::create<pybind11::array_t<double> >(NR);
    gsdecon::Buffers<double> buffers;
    buffers.scores = static_cast<double*>(scores.request().ptr);
    buffers.weights = static_cast<double*>(weights.request().ptr);

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (static_cast<size_t>(block.size()) != NC) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        gsdecon::compute_blocked(matrix, check_numpy_vector<Block>(block), *maybe_num_blocks, opt, buffers);
    } else {
        gsdecon::compute(matrix, opt, buffers);
    }

    pybind11::tuple output(2);
    output[0] = scores;
    output[1] = weights;
    return output;
}

pybind11::dict score_gene_set_defaults() {
    gsdecon::Options opt;
    pybind11::dict output;
    output["rank"] = opt.rank;
    output["scale"] = opt.scale;
    output["extra_work"] = opt.irlba_options.extra_work;
    output["iterations"] = opt.irlba_options.max_iterations;
    output["seed"] = opt.irlba_options.seed;
    output["block_weight_policy"] = report_block_weight_policy(opt.block_weight_policy);
    output["variable_block_weight"] = report_variable_block_weight(opt.variable_block_weight_parameters);
    output["realized"] = opt.realize_matrix;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_score_gene_set(pybind11::module& m) {
    m.def("score_gene_set", &score_gene_set);
    m.def("score_gene_set_defaults", &score_gene_set_defaults);
}
