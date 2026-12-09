#include <vector>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_pca/scran_pca.hpp"
#include "Eigen/Dense"
#include "tatami/tatami.hpp"

#include "mattress.h"
#include "utils.h"
#include "block.h"

static pybind11::array transfer(const Eigen::MatrixXd& x) {
    auto output = create_numpy_matrix<double>(x.rows(), x.cols());
    std::copy_n(x.data(), output.size(), static_cast<double*>(output.request().ptr));
    return output;
}

static pybind11::array transfer(const Eigen::VectorXd& x) {
    return create_numpy_vector<double>(x.size(), x.data());
}

pybind11::dict run_pca(
    std::uintptr_t x,
    std::optional<pybind11::array> maybe_block, 
    std::optional<Block> maybe_num_blocks, 
    std::optional<pybind11::array> subset,
    std::optional<int> number,
    std::optional<bool> scale,
    std::optional<int> irlba_work,
    std::optional<int> irlba_iterations,
    std::optional<int> irlba_seed,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<bool> center_scores_by_block,
    std::optional<bool> realized,
    std::optional<int> num_threads
) {
    const auto& mat = mattress::cast(x)->ptr;

    const auto fill_common_options = [&](auto& opt) -> void {
        set_optional(opt.number, number);
        set_optional(opt.scale, scale);
        set_optional(opt.irlba_options.extra_work, irlba_work);
        set_optional(opt.irlba_options.max_iterations, irlba_iterations);
        set_optional(opt.irlba_options.seed, irlba_seed);
        opt.irlba_options.cap_number = true;
        set_optional(opt.realize_matrix, realized);
        set_optional(opt.num_threads, num_threads);
    };

    pybind11::dict output;
    const auto deposit_outputs = [&](const auto& out) -> pybind11::dict {
        pybind11::dict output;
        output["components"] = transfer(out.components);
        output["rotation"] = transfer(out.rotation);
        output["variance_explained"] = transfer(out.variance_explained);
        output["total_variance"] = out.total_variance;
        output["center"] = transfer(out.center);
        if (out.scale.has_value()) {
            output["scale"] = transfer(*(out.scale));
        }
        return output;
    };

    if (maybe_block.has_value()) {
        if (!sanisizer::is_equal(maybe_block->size(), mat->ncol())) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        const auto ptr = check_numpy_vector<Block>(*maybe_block);
        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks should be provided if 'block' is specified");
        }

        const auto fill_block_options = [&](auto& opt) -> void {
            fill_common_options(opt);
            if (block_weight_policy.has_value()) {
                opt.block_weight_policy = parse_block_weight_policy(*block_weight_policy);
            }
            if (variable_block_weight.has_value()) {
                opt.variable_block_weight_parameters = parse_variable_block_weight(*variable_block_weight);
            }
            set_optional(opt.center_scores_by_block, center_scores_by_block);
        };

        if (!subset.has_value()) {
            scran_pca::BlockedPcaOptions opt;
            fill_block_options(opt);
            auto res = scran_pca::blocked_pca(*mat, ptr, *maybe_num_blocks, opt);
            output = deposit_outputs(res);

        } else {
            scran_pca::SubsetPcaBlockedOptions opt;
            fill_block_options(opt);
            const auto subptr = check_numpy_vector<mattress::Index>(*subset);
            const auto subsize = subset->size();
            auto res = scran_pca::subset_pca_blocked(*mat, tatami::ArrayView<mattress::Index>(subptr, subsize), ptr, *maybe_num_blocks, opt);
            output = deposit_outputs(res);
        }

    } else {
        if (!subset.has_value()) {
            scran_pca::SimplePcaOptions opt;
            fill_common_options(opt);
            auto res = scran_pca::simple_pca(*mat, opt);
            output = deposit_outputs(res);

        } else {
            scran_pca::SubsetPcaOptions opt;
            fill_common_options(opt);
            const auto subptr = check_numpy_vector<mattress::Index>(*subset);
            const auto subsize = subset->size();
            auto res = scran_pca::subset_pca(*mat, tatami::ArrayView<mattress::Index>(subptr, subsize), opt);
            output = deposit_outputs(res);
        }
    }

    return output;
}

pybind11::dict run_pca_defaults() {
    pybind11::dict output;
    scran_pca::BlockedPcaOptions opt; // Common options should have the same defaults between blocked and unblocked.
    output["number"] = opt.number;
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

    output["center_scores_by_block"] = opt.center_scores_by_block;
    output["realized"] = opt.realize_matrix;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_run_pca(pybind11::module& m) {
    m.def("run_pca", &run_pca);
    m.def("run_pca_defaults", &run_pca_defaults);
}
