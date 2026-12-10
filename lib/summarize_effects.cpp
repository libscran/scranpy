#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cstddef>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_markers/scran_markers.hpp"

#include "utils.h"
#include "markers.h"

pybind11::list summarize_effects(
    pybind11::array effects,
    std::optional<bool> compute_min_raw,
    std::optional<bool> compute_mean_raw,
    std::optional<bool> compute_median_raw,
    std::optional<bool> compute_max_raw,
    std::optional<pybind11::array> compute_quantiles,
    std::optional<bool> compute_min_rank_raw,
    std::optional<int> num_threads
) {
    if (!effects.dtype().is(pybind11::dtype::of<double>())) {
        throw std::runtime_error("unexpected dtype for the effects array");
    }
    if (!(effects.flags() & pybind11::array::f_style)) {
        throw std::runtime_error("expected column-major layout for the effects array");
    }
    auto ebuffer = effects.request();
    if (ebuffer.shape.size() != 3) {
        throw std::runtime_error("expected a 3-dimensional array for the effects");
    }
    const auto num_groups = ebuffer.shape[0];
    if (!sanisizer::is_equal(num_groups, ebuffer.shape[1])) {
        throw std::runtime_error("first two dimensions of the effects array should have the same extent");
    }
    const auto num_genes = ebuffer.shape[2];
    const auto eptr = static_cast<const double*>(ebuffer.ptr);

    scran_markers::SummarizeEffectsOptions opt;
    set_optional(opt.compute_min, compute_min_raw);
    set_optional(opt.compute_mean, compute_mean_raw);
    set_optional(opt.compute_median, compute_median_raw);
    set_optional(opt.compute_max, compute_max_raw);
    const std::size_t num_quantiles = setup_quantile_options(compute_quantiles, opt.compute_quantiles);
    set_optional(opt.compute_min_rank, compute_min_rank_raw);
    set_optional(opt.num_threads, num_threads);

    std::vector<pybind11::array_t<double> > min, mean, median, max;
    std::vector<std::vector<pybind11::array_t<double> > > quantiles;
    std::vector<pybind11::array_t<mattress::Index> > min_rank;

    std::vector<scran_markers::SummaryBuffers<double, mattress::Index> > groupwise;
    initialize_summary_buffers(
        num_groups,
        num_genes,
        groupwise,
        opt.compute_min,
        min,
        opt.compute_mean,
        mean,
        opt.compute_median,
        median,
        opt.compute_max,
        max,
        num_quantiles,
        quantiles,
        opt.compute_min_rank,
        min_rank 
    );

    scran_markers::summarize_effects(num_genes, num_groups, eptr, groupwise, opt);

    return format_summary_output(
        num_groups,
        opt.compute_min,
        min,
        opt.compute_mean,
        mean,
        opt.compute_median,
        median,
        opt.compute_max,
        max,
        opt.compute_quantiles.has_value(),
        quantiles,
        opt.compute_min_rank,
        min_rank
    );
}

pybind11::dict summarize_effects_defaults() {
    pybind11::dict output;

    scran_markers::SummarizeEffectsOptions opt;
    output["compute_min"] = opt.compute_min;
    output["compute_mean"] = opt.compute_mean;
    output["compute_median"] = opt.compute_median;
    output["compute_max"] = opt.compute_max;

    if (opt.compute_quantiles.has_value()) {
        throw std::runtime_error("unexpected default for 'compute_quantiles'");
    } else {
        output["compute_quantiles"] = pybind11::none();
    }
    output["compute_min_rank"] = opt.compute_min_rank;
    output["num_threads"] = opt.num_threads;

    return output;
}

void init_summarize_effects(pybind11::module& m) {
    m.def("summarize_effects", &summarize_effects);
    m.def("summarize_effects_defaults", &summarize_effects_defaults);
}
