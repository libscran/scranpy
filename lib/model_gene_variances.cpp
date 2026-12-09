#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cstddef>
#include <optional>
#include <string>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "scran_variances/scran_variances.hpp"
#include "sanisizer/sanisizer.hpp"
#include "tatami/tatami.hpp"

#include "mattress.h"
#include "utils.h"
#include "block.h"

pybind11::dict model_gene_variances(
    std::uintptr_t x,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> block_average_policy,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<double> block_quantile,
    std::optional<bool> mean_filter,
    std::optional<double> min_mean,
    std::optional<bool> transform,
    std::optional<double> span,
    std::optional<bool> use_min_width,
    std::optional<double> min_width,
    std::optional<int> min_window_count,
    std::optional<int> num_threads
) {
    scran_variances::ModelGeneVariancesOptions opt;
    set_optional(opt.num_threads, num_threads);

    set_optional(opt.fit_variance_trend_options.mean_filter, mean_filter);
    set_optional(opt.fit_variance_trend_options.minimum_mean, min_mean);
    set_optional(opt.fit_variance_trend_options.transform, transform);
    set_optional(opt.fit_variance_trend_options.span, span);
    set_optional(opt.fit_variance_trend_options.use_minimum_width, use_min_width);
    set_optional(opt.fit_variance_trend_options.minimum_width, min_width);
    set_optional(opt.fit_variance_trend_options.minimum_window_count, min_window_count);

    if (block_average_policy.has_value()) {
        if (*block_average_policy == "mean") {
            opt.block_average_policy = scran_variances::BlockAveragePolicy::MEAN;
        } else if (*block_average_policy == "quantile") {
            opt.block_average_policy = scran_variances::BlockAveragePolicy::QUANTILE;
        } else {
            throw std::runtime_error("block average policy should be either 'mean' or 'quantile'");
        }
    }

    if (block_weight_policy.has_value()) {
        opt.block_weight_policy = parse_block_weight_policy(*block_weight_policy);
    }
    if (variable_block_weight.has_value()) {
        opt.variable_block_weight_parameters = parse_variable_block_weight(*variable_block_weight);
    }
    set_optional(opt.block_quantile, block_quantile);

    const auto& mat = mattress::cast(x)->ptr;
    const auto nc = mat->ncol();
    const auto nr = mat->nrow();

    auto means = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nr);
    auto variances = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nr);
    auto fitted = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nr);
    auto residuals = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nr);
    scran_variances::ModelGeneVariancesBuffers<double> buffers;
    buffers.mean = static_cast<double*>(means.request().ptr);
    buffers.variance = static_cast<double*>(variances.request().ptr);
    buffers.fitted = static_cast<double*>(fitted.request().ptr);
    buffers.residual = static_cast<double*>(residuals.request().ptr);

    pybind11::dict output;

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (!sanisizer::is_equal(block.size(), nc)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(block);

        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks must be provided if 'blocks' is specified");
        }
        const auto nblocks = *maybe_num_blocks;

        scran_variances::ModelGeneVariancesBlockedBuffers<double> bbuffers;
        bbuffers.average = buffers;
        sanisizer::resize(bbuffers.per_block, nblocks);

        std::vector<pybind11::array_t<double> > block_mean, block_var, block_fit, block_res;
        block_mean.reserve(nblocks);
        block_var.reserve(nblocks);
        block_fit.reserve(nblocks);
        block_res.reserve(nblocks);

        tatami::can_cast_Index_to_container_size<pybind11::array_t<double> >(nr);
        for (I<decltype(nblocks)> b = 0; b < nblocks; ++b) {
            block_mean.emplace_back(nr);
            bbuffers.per_block[b].mean = static_cast<double*>(block_mean.back().request().ptr);
            block_var.emplace_back(nr);
            bbuffers.per_block[b].variance = static_cast<double*>(block_var.back().request().ptr);
            block_fit.emplace_back(nr);
            bbuffers.per_block[b].fitted = static_cast<double*>(block_fit.back().request().ptr);
            block_res.emplace_back(nr);
            bbuffers.per_block[b].residual = static_cast<double*>(block_res.back().request().ptr);
        }

        scran_variances::model_gene_variances_blocked(*mat, bptr, nblocks, bbuffers, opt);

        auto pb = sanisizer::create<pybind11::tuple>(nblocks);
        for (I<decltype(nblocks)> b = 0; b < nblocks; ++b) {
            pybind11::tuple current(4);
            current[0] = std::move(block_mean[b]);
            current[1] = std::move(block_var[b]);
            current[2] = std::move(block_fit[b]);
            current[3] = std::move(block_res[b]);
            pb[b] = current;
        }
        output["per_block"] = std::move(pb);

    } else {
        scran_variances::model_gene_variances(*mat, buffers, opt);
    }

    pybind11::dict averaged;
    averaged["mean"] = std::move(means);
    averaged["variance"] = std::move(variances);
    averaged["fitted"] = std::move(fitted);
    averaged["residual"] = std::move(residuals);

    output["statistics"] = std::move(averaged);
    return output;
}

pybind11::dict model_gene_variances_defaults() {
    scran_variances::ModelGeneVariancesOptions opt;
    pybind11::dict output;
    output["num_threads"] = opt.num_threads;

    output["mean_filter"] = opt.fit_variance_trend_options.mean_filter;
    output["min_mean"] = opt.fit_variance_trend_options.minimum_mean;
    output["transform"] = opt.fit_variance_trend_options.transform;
    output["span"] = opt.fit_variance_trend_options.span; 
    output["use_min_width"] = opt.fit_variance_trend_options.use_minimum_width;
    output["min_width"] = opt.fit_variance_trend_options.minimum_width;
    output["min_window_count"] = opt.fit_variance_trend_options.minimum_window_count;

    if (opt.block_average_policy != scran_variances::BlockAveragePolicy::MEAN) {
        throw std::runtime_error("unexpected default for 'block_average_policy'");
    } else {
        output["block_average_policy"] = "mean";
    }

    if (opt.block_weight_policy != scran_blocks::WeightPolicy::VARIABLE) {
        throw std::runtime_error("unexpected default for 'block_weight_policy'");
    } else {
        output["block_weight_policy"] = "variable";
    }

    pybind11::tuple varweight(2);
    varweight[0] = opt.variable_block_weight_parameters.lower_bound;
    varweight[1] = opt.variable_block_weight_parameters.upper_bound;
    output["variable_block_weight"] = varweight;

    output["block_quantile"] = opt.block_quantile;
    return output;
}

void init_model_gene_variances(pybind11::module& m) {
    m.def("model_gene_variances", &model_gene_variances);
    m.def("model_gene_variances_defaults", &model_gene_variances_defaults);
}
