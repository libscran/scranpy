#include <vector>
#include <stdexcept>
#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/numpy.h"
#include "scran_markers/scran_markers.hpp"
#include "mattress.h"

#include "utils.h"
#include "block.h"
#include "markers.h"

static void configure_group_vectors(
    pybind11::array_t<double, pybind11::array::f_style>& store,
    std::vector<double*>& ptrs,
    mattress::Index NR,
    Group num_groups
) { 
    store = create_numpy_matrix<double>(NR, num_groups);
    ptrs.reserve(num_groups);
    auto ptr = static_cast<double*>(store.request().ptr);
    for (I<decltype(num_groups)> g = 0; g < num_groups; ++g) {
        ptrs.emplace_back(ptr + sanisizer::product_unsafe<std::size_t>(g, NR));
    }
}

static void process_average_policy(scran_markers::BlockAveragePolicy& val, const std::optional<std::string>& block_average_policy) {
    if (block_average_policy.has_value()) {
        if (*block_average_policy == "mean") {
            val = scran_markers::BlockAveragePolicy::MEAN;
        } else if (*block_average_policy == "quantile") {
            val = scran_markers::BlockAveragePolicy::QUANTILE;
        } else {
            throw std::runtime_error("block average policy should be either 'mean' or 'quantile'");
        }
    }
}

pybind11::dict score_markers_summary(
    std::uintptr_t x,
    pybind11::array groups,
    Group num_groups,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> block_average_policy,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<double> block_quantile,
    std::optional<double> threshold,
    std::optional<int> num_threads,
    std::optional<bool> compute_group_mean_raw,
    std::optional<bool> compute_group_detected_raw,
    std::optional<bool> compute_cohens_d_raw,
    std::optional<bool> compute_auc_raw,
    std::optional<bool> compute_delta_mean_raw,
    std::optional<bool> compute_delta_detected_raw,
    std::optional<bool> compute_summary_min_raw,
    std::optional<bool> compute_summary_mean_raw,
    std::optional<bool> compute_summary_median_raw,
    std::optional<bool> compute_summary_max_raw,
    std::optional<pybind11::array> compute_summary_quantiles,
    std::optional<bool> compute_summary_min_rank_raw,
    std::optional<int> min_rank_limit
) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto NC = mat->ncol();
    const auto NR = mat->nrow();
    if (!sanisizer::is_equal(groups.size(), NC)) {
        throw std::runtime_error("'groups' must have length equal to the number of cells");
    }

    scran_markers::ScoreMarkersSummaryOptions opt;
    set_optional(opt.threshold, threshold);
    set_optional(opt.num_threads, num_threads);

    process_average_policy(opt.block_average_policy, block_average_policy);
    if (block_weight_policy.has_value()) {
        opt.block_weight_policy = parse_block_weight_policy(*block_weight_policy);
    }
    if (variable_block_weight.has_value()) {
        opt.variable_block_weight_parameters = parse_variable_block_weight(*variable_block_weight);
    }
    set_optional(opt.block_quantile, block_quantile);

    // None of these options are actually used but we set it for consistency nonetheless.
    set_optional(opt.compute_group_mean, compute_group_mean_raw);
    set_optional(opt.compute_group_detected, compute_group_detected_raw);
    set_optional(opt.compute_cohens_d, compute_cohens_d_raw);
    set_optional(opt.compute_auc, compute_auc_raw);
    set_optional(opt.compute_delta_mean, compute_delta_mean_raw);
    set_optional(opt.compute_delta_detected, compute_delta_detected_raw);
    set_optional(opt.compute_summary_min, compute_summary_min_raw);
    set_optional(opt.compute_summary_max, compute_summary_max_raw);
    set_optional(opt.compute_summary_mean, compute_summary_mean_raw);
    set_optional(opt.compute_summary_median, compute_summary_median_raw);
    set_optional(opt.compute_summary_min_rank, compute_summary_min_rank_raw);

    const std::size_t num_quantiles = setup_quantile_options(compute_summary_quantiles, opt.compute_summary_quantiles);
    set_optional(opt.min_rank_limit, min_rank_limit);

    scran_markers::ScoreMarkersSummaryBuffers<double, mattress::Index> buffers;
    pybind11::array_t<double, pybind11::array::f_style> means, detected;
    if (opt.compute_group_mean) {
       configure_group_vectors(means, buffers.mean, NR, num_groups);
    }
    if (opt.compute_group_detected) {
        configure_group_vectors(detected, buffers.detected, NR, num_groups);
    }

    std::vector<pybind11::array_t<double> > cohens_min, cohens_mean, cohens_median, cohens_max;
    std::vector<pybind11::array_t<double> > auc_min, auc_mean, auc_median, auc_max;
    std::vector<pybind11::array_t<double> > dm_min, dm_mean, dm_median, dm_max;
    std::vector<pybind11::array_t<double> > dd_min, dd_mean, dd_median, dd_max;
    std::vector<std::vector<pybind11::array_t<double> > > cohens_quant, auc_quant, dm_quant, dd_quant;
    std::vector<pybind11::array_t<mattress::Index> > cohens_mr, auc_mr, dm_mr, dd_mr;

    if (opt.compute_cohens_d) {
        initialize_summary_buffers(
            num_groups,
            NR,
            buffers.cohens_d,
            opt.compute_summary_min,
            cohens_min,
            opt.compute_summary_mean,
            cohens_mean,
            opt.compute_summary_median,
            cohens_median,
            opt.compute_summary_max,
            cohens_max,
            num_quantiles,
            cohens_quant,
            opt.compute_summary_min_rank,
            cohens_mr
        );
    }

    if (opt.compute_auc) {
        initialize_summary_buffers(
            num_groups,
            NR,
            buffers.auc,
            opt.compute_summary_min,
            auc_min,
            opt.compute_summary_mean,
            auc_mean,
            opt.compute_summary_median,
            auc_median,
            opt.compute_summary_max,
            auc_max,
            num_quantiles,
            auc_quant,
            opt.compute_summary_min_rank,
            auc_mr
        );
    }

    if (opt.compute_delta_mean) {
        initialize_summary_buffers(
            num_groups,
            NR,
            buffers.delta_mean,
            opt.compute_summary_min,
            dm_min,
            opt.compute_summary_mean,
            dm_mean,
            opt.compute_summary_median,
            dm_median,
            opt.compute_summary_max,
            dm_max,
            num_quantiles,
            dm_quant,
            opt.compute_summary_min_rank,
            dm_mr
        );
    }

    if (opt.compute_delta_detected) {
        initialize_summary_buffers(
            num_groups,
            NR,
            buffers.delta_detected,
            opt.compute_summary_min,
            dd_min,
            opt.compute_summary_mean,
            dd_mean,
            opt.compute_summary_median,
            dd_median,
            opt.compute_summary_max,
            dd_max,
            num_quantiles,
            dd_quant,
            opt.compute_summary_min_rank,
            dd_mr
        );
    }

    auto gptr = check_numpy_vector<Group>(groups);
    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (block.size() != NC) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(block);
        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks must be provided if 'block' is specified");
        }
        scran_markers::score_markers_summary_blocked(*mat, gptr, num_groups, bptr, *maybe_num_blocks, opt, buffers);
    } else {
        scran_markers::score_markers_summary(*mat, gptr, num_groups, opt, buffers);
    }

    pybind11::dict output;
    if (opt.compute_group_mean) {
        output["mean"] = std::move(means);
    }
    if (opt.compute_group_detected) {
        output["detected"] = std::move(detected);
    }

    if (opt.compute_cohens_d) {
        output["cohens_d"] = format_summary_output(
            num_groups,
            opt.compute_summary_min,
            cohens_min,
            opt.compute_summary_mean,
            cohens_mean,
            opt.compute_summary_median,
            cohens_median,
            opt.compute_summary_max,
            cohens_max,
            opt.compute_summary_quantiles.has_value(),
            cohens_quant,
            opt.compute_summary_min_rank,
            cohens_mr
        );
    }

    if (opt.compute_auc) {
        output["auc"] = format_summary_output(
            num_groups,
            opt.compute_summary_min,
            auc_min,
            opt.compute_summary_mean,
            auc_mean,
            opt.compute_summary_median,
            auc_median,
            opt.compute_summary_max,
            auc_max,
            opt.compute_summary_quantiles.has_value(),
            auc_quant, 
            opt.compute_summary_min_rank,
            auc_mr
        );
    }

    if (opt.compute_delta_mean) {
        output["delta_mean"] = format_summary_output(
            num_groups,
            opt.compute_summary_min,
            dm_min,
            opt.compute_summary_mean,
            dm_mean,
            opt.compute_summary_median,
            dm_median,
            opt.compute_summary_max,
            dm_max,
            opt.compute_summary_quantiles.has_value(),
            dm_quant,
            opt.compute_summary_min_rank,
            dm_mr
        );
    }

    if (opt.compute_delta_detected) {
        output["delta_detected"] = format_summary_output(
            num_groups,
            opt.compute_summary_min,
            dd_min,
            opt.compute_summary_mean,
            dd_mean,
            opt.compute_summary_median,
            dd_median,
            opt.compute_summary_max,
            dd_max,
            opt.compute_summary_quantiles.has_value(),
            dd_quant,
            opt.compute_summary_min_rank,
            dd_mr
        );
    }

    return output;
}

template<typename Output_, typename D1_, typename D2_, typename D3_>
static pybind11::array_t<Output_, pybind11::array::f_style> create_numpy_array(D1_ d1, D2_ d2, D3_ d3) {
    typedef pybind11::array_t<Output_, pybind11::array::f_style> Array;
    typedef I<decltype(std::declval<Array>().size())> Size;
    return Array({
        sanisizer::cast<Size>(d1),
        sanisizer::cast<Size>(d2),
        sanisizer::cast<Size>(d3)
    });
}

pybind11::dict score_markers_pairwise(
    std::uintptr_t x,
    pybind11::array groups,
    Group num_groups,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> block_average_policy,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<double> block_quantile,
    std::optional<double> threshold,
    std::optional<int> num_threads,
    std::optional<bool> compute_group_mean_raw,
    std::optional<bool> compute_group_detected_raw,
    std::optional<bool> compute_cohens_d_raw,
    std::optional<bool> compute_auc_raw,
    std::optional<bool> compute_delta_mean_raw,
    std::optional<bool> compute_delta_detected_raw
) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto NC = mat->ncol();
    const auto NR = mat->nrow();
    if (!sanisizer::is_equal(NC, groups.size())) {
        throw std::runtime_error("'groups' must have length equal to the number of cells");
    }

    scran_markers::ScoreMarkersPairwiseOptions opt;

    process_average_policy(opt.block_average_policy, block_average_policy);
    if (block_weight_policy.has_value()) {
        opt.block_weight_policy = parse_block_weight_policy(*block_weight_policy);
    }
    if (variable_block_weight.has_value()) {
        opt.variable_block_weight_parameters = parse_variable_block_weight(*variable_block_weight);
    }
    set_optional(opt.block_quantile, block_quantile);
    set_optional(opt.threshold, threshold);
    set_optional(opt.num_threads, num_threads);

    // None of these options are actually used but we set it for consistency nonetheless.
    set_optional(opt.compute_group_mean, compute_group_mean_raw);
    set_optional(opt.compute_group_detected, compute_group_detected_raw);
    set_optional(opt.compute_cohens_d, compute_cohens_d_raw);
    set_optional(opt.compute_auc, compute_auc_raw);
    set_optional(opt.compute_delta_mean, compute_delta_mean_raw);
    set_optional(opt.compute_delta_detected, compute_delta_detected_raw);

    scran_markers::ScoreMarkersPairwiseBuffers<double> buffers;
    pybind11::array_t<double, pybind11::array::f_style> means, detected;
    if (opt.compute_group_mean) {
        configure_group_vectors(means, buffers.mean, NR, num_groups);
    }
    if (opt.compute_group_detected) {
        configure_group_vectors(detected, buffers.detected, NR, num_groups);
    }

    pybind11::array_t<double, pybind11::array::f_style> cohen, auc, delta_mean, delta_detected;
    if (opt.compute_cohens_d) {
        cohen = create_numpy_array<double>(num_groups, num_groups, NR);
        buffers.cohens_d = static_cast<double*>(cohen.request().ptr);
    }
    if (opt.compute_auc) {
        auc = create_numpy_array<double>(num_groups, num_groups, NR);
        buffers.auc = static_cast<double*>(auc.request().ptr);
    }
    if (opt.compute_delta_mean) {
        delta_mean = create_numpy_array<double>(num_groups, num_groups, NR);
        buffers.delta_mean = static_cast<double*>(delta_mean.request().ptr);
    }
    if (opt.compute_delta_detected) {
        delta_detected = create_numpy_array<double>(num_groups, num_groups, NR);
        buffers.delta_detected = static_cast<double*>(delta_detected.request().ptr);
    }

    auto gptr = check_numpy_vector<Group>(groups);
    if (maybe_block.has_value()) {
        if (!sanisizer::is_equal(maybe_block->size(), NC)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(*maybe_block);
        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks must be provided if 'block' is specified");
        }
        scran_markers::score_markers_pairwise_blocked(*mat, gptr, num_groups, bptr, *maybe_num_blocks, opt, buffers);
    } else {
        scran_markers::score_markers_pairwise(*mat, gptr, num_groups, opt, buffers);
    }

    pybind11::dict output;
    if (opt.compute_group_mean) {
        output["mean"] = std::move(means);
    }
    if (opt.compute_group_detected) {
        output["detected"] = std::move(detected);
    }
    if (opt.compute_cohens_d) {
        output["cohens_d"] = std::move(cohen);
    }
    if (opt.compute_auc) {
        output["auc"] = std::move(auc);
    }
    if (opt.compute_delta_mean) {
        output["delta_mean"] = std::move(delta_mean);
    }
    if (opt.compute_delta_detected) {
        output["delta_detected"] = std::move(delta_detected);
    }

    return output;
}

pybind11::dict score_markers_best(
    std::uintptr_t x,
    pybind11::array groups,
    Group num_groups,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> block_average_policy,
    std::optional<std::string> block_weight_policy,
    std::optional<pybind11::tuple> variable_block_weight,
    std::optional<double> block_quantile,
    std::optional<double> threshold,
    std::optional<int> num_threads,
    std::optional<bool> compute_group_mean_raw,
    std::optional<bool> compute_group_detected_raw,
    std::optional<bool> compute_cohens_d_raw,
    std::optional<bool> compute_auc_raw,
    std::optional<bool> compute_delta_mean_raw,
    std::optional<bool> compute_delta_detected_raw,
    mattress::Index top
) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto NC = mat->ncol();
    const auto NR = mat->nrow();
    if (!sanisizer::is_equal(groups.size(), NC)) {
        throw std::runtime_error("'groups' must have length equal to the number of cells");
    }

    scran_markers::ScoreMarkersBestOptions opt;

    process_average_policy(opt.block_average_policy, block_average_policy);
    if (block_weight_policy.has_value()) {
        opt.block_weight_policy = parse_block_weight_policy(*block_weight_policy);
    }
    if (variable_block_weight.has_value()) {
        opt.variable_block_weight_parameters = parse_variable_block_weight(*variable_block_weight);
    }

    set_optional(opt.block_quantile, block_quantile);
    set_optional(opt.threshold, threshold);
    set_optional(opt.num_threads, num_threads);
    set_optional(opt.compute_group_mean, compute_group_mean_raw);
    set_optional(opt.compute_group_detected, compute_group_detected_raw);
    set_optional(opt.compute_cohens_d, compute_cohens_d_raw);
    set_optional(opt.compute_auc, compute_auc_raw);
    set_optional(opt.compute_delta_mean, compute_delta_mean_raw);
    set_optional(opt.compute_delta_detected, compute_delta_detected_raw);

    auto gptr = check_numpy_vector<Group>(groups);
    scran_markers::ScoreMarkersBestResults<double, mattress::Index> res;
    if (maybe_block.has_value()) {
        if (!sanisizer::is_equal(maybe_block->size(), NC)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(*maybe_block);
        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks must be provided if 'block' is specified");
        }
        res = scran_markers::score_markers_best_blocked<double>(*mat, gptr, num_groups, bptr, *maybe_num_blocks, top, opt);
    } else {
        res = scran_markers::score_markers_best<double>(*mat, gptr, num_groups, top, opt);
    }

    const auto transfer_groupwise = [&](pybind11::array_t<double, pybind11::array::f_style>& store, std::vector<std::vector<double> >& vecs) -> void {
        store = create_numpy_matrix<double>(NR, num_groups);
        auto sptr = static_cast<double*>(store.request().ptr); 
        for (I<decltype(num_groups)> g = 0; g < num_groups; ++g) {
            std::copy(vecs[g].begin(), vecs[g].end(), sptr + sanisizer::product_unsafe<std::size_t>(g, NR));
        }
    };

    pybind11::array_t<double, pybind11::array::f_style> means, detected;
    if (opt.compute_group_mean) {
        transfer_groupwise(means, res.mean);
    }
    if (opt.compute_group_detected) {
        transfer_groupwise(detected, res.detected);
    }

    const auto transfer_effects = [&](pybind11::list& store, auto& queues) -> void {
        store = sanisizer::create<pybind11::list>(num_groups);
        for (I<decltype(num_groups)> g = 0; g < num_groups; ++g) {
            auto current = sanisizer::create<pybind11::list>(num_groups);
            for (I<decltype(num_groups)> g2 = 0; g2 < num_groups; ++g2) {
                if (g == g2) {
                    current[g2] = pybind11::none();
                    continue;
                }

                auto& curtop = queues[g][g2];
                const auto numtop = curtop.size();

                auto indices = sanisizer::create<pybind11::array_t<mattress::Index> >(numtop);
                auto iptr = static_cast<mattress::Index*>(indices.request().ptr);
                auto effects = sanisizer::create<pybind11::array_t<double> >(numtop);
                auto eptr = static_cast<double*>(effects.request().ptr);

                for (I<decltype(numtop)> t = 0; t < numtop; ++t) {
                    const auto& next = curtop.top();
                    eptr[numtop - t - 1] = next.first;
                    iptr[numtop - t - 1] = next.second;
                    curtop.pop();
                }

                pybind11::dict paired;
                paired["index"] = std::move(indices);
                paired["effect"] = std::move(effects);
                current[g2] = std::move(paired);
            }

            store[g] = std::move(current);
        }
    };

    pybind11::list cohens_d, auc, delta_mean, delta_detected;
    if (opt.compute_cohens_d) {
        transfer_effects(cohens_d, res.cohens_d);
    }
    if (opt.compute_auc) {
        transfer_effects(auc, res.auc);
    }
    if (opt.compute_delta_mean) {
        transfer_effects(delta_mean, res.delta_mean);
    }
    if (opt.compute_delta_detected) {
        transfer_effects(delta_detected, res.delta_detected);
    }

    pybind11::dict output;
    if (opt.compute_group_mean) {
        output["mean"] = std::move(means);
    }
    if (opt.compute_group_detected) {
        output["detected"] = std::move(detected);
    }
    if (opt.compute_cohens_d) {
        output["cohens_d"] = std::move(cohens_d);
    }
    if (opt.compute_auc) {
        output["auc"] = std::move(auc);
    }
    if (opt.compute_delta_mean) {
        output["delta_mean"] = std::move(delta_mean);
    }
    if (opt.compute_delta_detected) {
        output["delta_detected"] = std::move(delta_detected);
    }

    return output;
}

pybind11::dict score_markers_defaults() {
    pybind11::dict output;

    scran_markers::ScoreMarkersSummaryOptions opt;

    if (opt.block_average_policy != scran_markers::BlockAveragePolicy::MEAN) {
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
    output["threshold"] = opt.threshold;

    output["compute_group_mean"] = opt.compute_group_mean;
    output["compute_group_detected"] = opt.compute_group_detected;
    output["compute_cohens_d"] = opt.compute_cohens_d;
    output["compute_auc"] = opt.compute_auc;
    output["compute_delta_mean"] = opt.compute_delta_mean;
    output["compute_delta_detected"] = opt.compute_delta_detected;

    output["compute_summary_min"] = opt.compute_summary_min;
    output["compute_summary_mean"] = opt.compute_summary_mean;
    output["compute_summary_median"] = opt.compute_summary_median;
    output["compute_summary_max"] = opt.compute_summary_max;

    if (opt.compute_summary_quantiles.has_value()) {
        throw std::runtime_error("unexpected default for 'compute_summary_quantiles'");
    } else {
        output["compute_summary_quantiles"] = pybind11::none();
    }
    output["compute_summary_min_rank"] = opt.compute_summary_min_rank;

    output["min_rank_limit"] = opt.min_rank_limit;
    output["num_threads"] = opt.num_threads;

    return output;
}

void init_score_markers(pybind11::module& m) {
    m.def("score_markers_summary", &score_markers_summary);
    m.def("score_markers_pairwise", &score_markers_pairwise);
    m.def("score_markers_best", &score_markers_best);
    m.def("score_markers_defaults", &score_markers_defaults);
}
