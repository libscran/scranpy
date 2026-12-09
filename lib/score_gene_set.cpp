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

    if (block_weight_policy.has_value()) {
        opt.block_weight_policy = parse_block_weight_policy(*block_weight_policy);
    }
    if (variable_block_weight.has_value()) {
        opt.variable_block_weight_parameters = parse_variable_block_weight(*variable_block_weight);
    }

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

    if (opt.block_weight_policy != scran_blocks::WeightPolicy::VARIABLE) {
        throw std::runtime_error("unexpected default for 'block_weight_policy'");
    } else {
        output["block_weight_policy"] = "variable";
    }

    pybind11::tuple varweight(2);
    varweight[0] = opt.variable_block_weight_parameters.lower_bound;
    varweight[1] = opt.variable_block_weight_parameters.upper_bound;
    output["variable_block_weight"] = varweight;

    output["realized"] = opt.realize_matrix;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_score_gene_set(pybind11::module& m) {
    m.def("score_gene_set", &score_gene_set);
    m.def("score_gene_set_defaults", &score_gene_set_defaults);
}
