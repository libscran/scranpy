#include <vector>
#include <stdexcept>
#include <cstdint>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "scran_qc/scran_qc.hpp"
#include "sanisizer/sanisizer.hpp"
#include "tatami/tatami.hpp"

#include "mattress.h"
#include "utils.h"
#include "block.h"
#include "qc.h"

pybind11::tuple compute_adt_qc_metrics(std::uintptr_t x, pybind11::list subsets, std::optional<int> num_threads) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto nc = mat->ncol();
    const auto nr = mat->nrow();

    const auto nsub = subsets.size();
    const auto in_subsets = configure_qc_subsets(nr, subsets);
    std::vector<const bool*> subptrs;
    subptrs.reserve(nsub);
    for (const auto& sub : in_subsets) {
        subptrs.push_back(check_numpy_vector<bool>(sub));
    }

    // Creating output containers.
    scran_qc::ComputeAdtQcMetricsBuffers<double, mattress::Index> buffers;
    auto sum = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nc);
    buffers.sum = static_cast<double*>(sum.request().ptr);
    auto detected = tatami::create_container_of_Index_size<pybind11::array_t<mattress::Index> >(nc);
    buffers.detected = static_cast<mattress::Index*>(detected.request().ptr);
    pybind11::list out_subsets = prepare_subset_metrics(nc, nsub, buffers.subset_sum);

    // Running QC code.
    scran_qc::ComputeAdtQcMetricsOptions opt;
    set_optional(opt.num_threads, num_threads);
    scran_qc::compute_adt_qc_metrics(*mat, subptrs, buffers, opt);

    pybind11::tuple output(3);
    output[0] = std::move(sum);
    output[1] = std::move(detected);
    output[2] = std::move(out_subsets);
    return output;
}

pybind11::dict compute_adt_qc_metrics_defaults() {
    scran_qc::ComputeAdtQcMetricsOptions opt;
    pybind11::dict output;
    output["num_threads"] = opt.num_threads;
    return output;
}

class ConvertedAdtQcMetrics {
public:
    ConvertedAdtQcMetrics(pybind11::tuple metrics) {
        if (metrics.size() != 3) {
            throw std::runtime_error("'metrics' should have the same format as the output of 'compute_adt_qc_metrics'");
        }

        sum = metrics[0].template cast<I<decltype(sum)> >();
        const auto ncells = sum.size();

        detected = metrics[1].template cast<I<decltype(detected)> >();
        if (!sanisizer::is_equal(ncells, detected.size())) {
            throw std::runtime_error("all 'metrics' vectors should have the same length");
        }

        auto tmp = metrics[2].template cast<pybind11::list>();
        check_subset_metrics(ncells, tmp, subsets);
    }

private:
    pybind11::array sum;
    pybind11::array detected;
    std::vector<pybind11::array> subsets;

public:
    auto size() const {
        return sum.size();
    }

    auto num_subsets() const {
        return subsets.size();
    }

    auto to_buffer() const {
        scran_qc::ComputeAdtQcMetricsBuffers<const double, const mattress::Index> buffers;
        buffers.sum = check_numpy_vector<double>(sum);
        buffers.detected = check_numpy_vector<mattress::Index>(detected);
        buffers.subset_sum.reserve(subsets.size());
        for (auto& s : subsets) {
            buffers.subset_sum.push_back(check_numpy_vector<double>(s));
        }
        return buffers;
    }
};

pybind11::tuple suggest_adt_qc_thresholds(
    pybind11::tuple metrics,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<double> detected_min_drop,
    std::optional<double> detected_num_mads,
    std::optional<double> subset_sum_num_mads
) {
    ConvertedAdtQcMetrics all_metrics(metrics);
    auto buffers = all_metrics.to_buffer();
    const auto ncells = all_metrics.size();

    scran_qc::ComputeAdtQcFiltersOptions opt;
    set_optional(opt.detected_min_drop, detected_min_drop);
    set_optional(opt.detected_num_mads, detected_num_mads);
    set_optional(opt.subset_sum_num_mads, subset_sum_num_mads);

    pybind11::tuple output(2);

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (!sanisizer::is_equal(block.size(), ncells)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(block);

        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks should be provided if 'block' is specified");
        }

        auto filt = scran_qc::compute_adt_qc_filters_blocked(ncells, buffers, bptr, *maybe_num_blocks, opt);
        const auto& dout = filt.get_detected();
        output[0] = create_numpy_vector<double>(dout.size(), dout.data());
        const auto& ssout = filt.get_subset_sum();
        output[1] = create_subset_filters(ssout);

    } else {
        auto filt = scran_qc::compute_adt_qc_filters(ncells, buffers, opt);
        output[0] = filt.get_detected();
        const auto& ssout = filt.get_subset_sum();
        output[1] = create_numpy_vector<double>(ssout.size(), ssout.data());
    }

    return output;
}

pybind11::dict suggest_adt_qc_thresholds_defaults() {
    scran_qc::ComputeAdtQcFiltersOptions opt;
    pybind11::dict output;
    output["detected_num_mads"] = opt.detected_num_mads;
    output["subset_sum_num_mads"] = opt.subset_sum_num_mads;
    output["detected_min_drop"] = opt.detected_min_drop;
    return output;
}

pybind11::array filter_adt_qc_metrics(
    pybind11::tuple filters,
    pybind11::tuple metrics,
    std::optional<pybind11::array> maybe_block
) {
    ConvertedAdtQcMetrics all_metrics(metrics);
    auto mbuffers = all_metrics.to_buffer();
    const auto ncells = all_metrics.size();
    const auto nsubs = all_metrics.num_subsets();

    if (filters.size() != 2) {
        throw std::runtime_error("'filters' should have the same format as the output of 'suggest_adt_qc_filters'");
    }

    auto keep = sanisizer::create<pybind11::array_t<bool> >(ncells);
    bool* kptr = static_cast<bool*>(keep.request().ptr);

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (!sanisizer::is_equal(block.size(), ncells)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(block);

        scran_qc::AdtQcBlockedFilters filt;
        std::optional<Block> nblocks;
        const auto detected = filters[0].template cast<pybind11::array>();
        copy_filters_blocked(nblocks, detected, filt.get_detected());
        const auto subsets = filters[1].template cast<pybind11::list>();
        copy_subset_filters_blocked(nsubs, nblocks, subsets, filt.get_subset_sum());

        filt.filter(ncells, mbuffers, bptr, kptr);

    } else {
        scran_qc::AdtQcFilters filt;
        filt.get_detected() = filters[0].template cast<double>();
        const auto subsets = filters[1].template cast<pybind11::array>();
        copy_subset_filters_unblocked(nsubs, subsets, filt.get_subset_sum());
        filt.filter(ncells, mbuffers, kptr);
    }

    return keep;
}

void init_adt_quality_control(pybind11::module& m) {
    m.def("compute_adt_qc_metrics", &compute_adt_qc_metrics);
    m.def("compute_adt_qc_metrics_defaults", &compute_adt_qc_metrics_defaults);
    m.def("suggest_adt_qc_thresholds", &suggest_adt_qc_thresholds);
    m.def("suggest_adt_qc_thresholds_defaults", &suggest_adt_qc_thresholds_defaults);
    m.def("filter_adt_qc_metrics", &filter_adt_qc_metrics);
}
