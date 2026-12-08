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
#include "block.h"
#include "utils.h"
#include "qc.h"

pybind11::tuple compute_crispr_qc_metrics(std::uintptr_t x, std::optional<int> num_threads) {
    const auto& mat = mattress::cast(x)->ptr;
    const auto nc = mat->ncol();

    // Creating output containers.
    scran_qc::ComputeCrisprQcMetricsBuffers<double, mattress::Index, double, mattress::Index> buffers;
    auto sum = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nc);
    buffers.sum = static_cast<double*>(sum.request().ptr);
    auto detected = tatami::create_container_of_Index_size<pybind11::array_t<mattress::Index> >(nc);
    buffers.detected = static_cast<mattress::Index*>(detected.request().ptr);
    auto max_value = tatami::create_container_of_Index_size<pybind11::array_t<double> >(nc);
    buffers.max_value = static_cast<double*>(max_value.request().ptr);
    auto max_index = tatami::create_container_of_Index_size<pybind11::array_t<mattress::Index> >(nc);
    buffers.max_index = static_cast<mattress::Index*>(max_index.request().ptr);

    // Running QC code.
    scran_qc::ComputeCrisprQcMetricsOptions opt;
    set_optional(opt.num_threads, num_threads);
    scran_qc::compute_crispr_qc_metrics(*mat, buffers, opt);

    pybind11::tuple output(4);
    output[0] = std::move(sum);
    output[1] = std::move(detected);
    output[2] = std::move(max_value);
    output[3] = std::move(max_index);
    return output;
}

pybind11::dict compute_crispr_qc_metrics_defaults() {
    pybind11::dict output;
    scran_qc::ComputeCrisprQcMetricsOptions opt;
    output["num_threads"] = opt.num_threads; 
    return output;
}

class ConvertedCrisprQcMetrics {
public:
    ConvertedCrisprQcMetrics(pybind11::tuple metrics) {
        if (metrics.size() != 4) {
            throw std::runtime_error("'metrics' should have the same format as the output of 'compute_crispr_qc_metrics'");
        }

        sum = metrics[0].template cast<I<decltype(sum)> >();
        const auto ncells = sum.size();

        detected = metrics[1].template cast<I<decltype(detected)> >();
        if (!sanisizer::is_equal(ncells, detected.size())) {
            throw std::runtime_error("all 'metrics' vectors should have the same length");
        }

        max_value = metrics[2].template cast<I<decltype(max_value)> >();
        if (!sanisizer::is_equal(ncells, max_value.size())) {
            throw std::runtime_error("all 'metrics' vectors should have the same length");
        }

        max_index = metrics[3].template cast<I<decltype(max_index)> >();
        if (!sanisizer::is_equal(ncells, max_index.size())) {
            throw std::runtime_error("all 'metrics' vectors should have the same length");
        }
    }

private:
    pybind11::array sum;
    pybind11::array detected;
    pybind11::array max_value;
    pybind11::array max_index;

public:
    auto size() const {
        return sum.size();
    }

    auto to_buffer() const {
        scran_qc::ComputeCrisprQcMetricsBuffers<const double, const mattress::Index, const double, const mattress::Index> buffers;
        buffers.sum = check_numpy_vector<double>(sum);
        buffers.detected = check_numpy_vector<mattress::Index>(detected);
        buffers.max_value = check_numpy_vector<double>(max_value);
        buffers.max_index = check_numpy_vector<mattress::Index>(max_index);
        return buffers;
    }
};

pybind11::tuple suggest_crispr_qc_thresholds(
    pybind11::tuple metrics,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<double> max_value_num_mads
) {
    ConvertedCrisprQcMetrics all_metrics(metrics);
    auto buffers = all_metrics.to_buffer();
    const auto ncells = all_metrics.size();

    scran_qc::ComputeCrisprQcFiltersOptions opt;
    set_optional(opt.max_value_num_mads, max_value_num_mads);

    pybind11::tuple output(1);

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (!sanisizer::is_equal(block.size(), ncells)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        const auto bptr = check_numpy_vector<Block>(block);

        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks should be specified if 'block' is provided");
        }

        auto filt = scran_qc::compute_crispr_qc_filters_blocked(ncells, buffers, bptr, *maybe_num_blocks, opt);
        const auto& mout = filt.get_max_value();
        output[0] = create_numpy_vector<double>(mout.size(), mout.data());

    } else {
        auto filt = scran_qc::compute_crispr_qc_filters(ncells, buffers, opt);
        output[0] = filt.get_max_value();
    }

    return output;
}

pybind11::dict suggest_crispr_qc_thresholds_defaults() {
    pybind11::dict output;
    scran_qc::ComputeCrisprQcFiltersOptions opt;
    output["max_value_num_mads"] = opt.max_value_num_mads;
    return output;
}

pybind11::array filter_crispr_qc_metrics(
    pybind11::tuple filters,
    pybind11::tuple metrics,
    std::optional<pybind11::array> maybe_block
) {
    ConvertedCrisprQcMetrics all_metrics(metrics);
    auto mbuffers = all_metrics.to_buffer();
    const auto ncells = all_metrics.size();

    if (filters.size() != 1) {
        throw std::runtime_error("'filters' should have the same format as the output of 'suggest_crispr_qc_thresholds'");
    }

    auto keep = sanisizer::create<pybind11::array_t<bool> >(ncells);
    bool* kptr = static_cast<bool*>(keep.request().ptr);

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (!sanisizer::is_equal(block.size(), ncells)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(block);

        scran_qc::CrisprQcBlockedFilters filt;
        std::optional<Block> nblocks;
        const auto max_value = filters[0].template cast<pybind11::array>();
        copy_filters_blocked(nblocks, max_value, filt.get_max_value());

        filt.filter(ncells, mbuffers, bptr, kptr);

    } else {
        scran_qc::CrisprQcFilters filt;
        filt.get_max_value() = filters[0].template cast<double>();
        filt.filter(ncells, mbuffers, kptr);
    }

    return keep;
}

void init_crispr_quality_control(pybind11::module& m) {
    m.def("compute_crispr_qc_metrics", &compute_crispr_qc_metrics);
    m.def("compute_crispr_qc_metrics_defaults", &compute_crispr_qc_metrics_defaults);
    m.def("suggest_crispr_qc_thresholds", &suggest_crispr_qc_thresholds);
    m.def("suggest_crispr_qc_thresholds_defaults", &suggest_crispr_qc_thresholds_defaults);
    m.def("filter_crispr_qc_metrics", &filter_crispr_qc_metrics);
}
