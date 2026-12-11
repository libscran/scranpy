#include <stdexcept>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_variances/scran_variances.hpp"
#include "sanisizer/sanisizer.hpp"

#include "utils.h"

pybind11::dict fit_variance_trend(
    pybind11::array means,
    pybind11::array variances,
    std::optional<bool> mean_filter,
    std::optional<double> min_mean,
    std::optional<bool> transform,
    std::optional<double> span,
    std::optional<bool> use_min_width,
    std::optional<double> min_width,
    std::optional<int> min_window_count,
    std::optional<int> num_threads
) {
    scran_variances::FitVarianceTrendOptions opt;
    set_optional(opt.mean_filter, mean_filter);
    set_optional(opt.minimum_mean, min_mean);
    set_optional(opt.transform, transform);
    set_optional(opt.span, span);
    set_optional(opt.use_minimum_width, use_min_width);
    set_optional(opt.minimum_width, min_width);
    set_optional(opt.minimum_window_count, min_window_count);
    set_optional(opt.num_threads, num_threads);

    const auto ngenes = means.size();
    if (!sanisizer::is_equal(ngenes, variances.size())) {
        throw std::runtime_error("'means' and 'variances' should have the same length");
    }

    auto fitted = sanisizer::create<pybind11::array_t<double> >(ngenes);
    auto residuals = sanisizer::create<pybind11::array_t<double> >(ngenes);
    scran_variances::FitVarianceTrendWorkspace<double> wrk; 
    scran_variances::fit_variance_trend(
        ngenes,
        check_numpy_vector<double>(means),
        check_numpy_vector<double>(variances),
        static_cast<double*>(fitted.request().ptr),
        static_cast<double*>(residuals.request().ptr),
        wrk,
        opt
    );

    pybind11::dict output;
    output["fitted"] = std::move(fitted);
    output["residual"] = std::move(residuals);
    return output;
}

pybind11::dict fit_variance_trend_defaults() {
    scran_variances::FitVarianceTrendOptions opt;
    pybind11::dict output;
    output["mean_filter"] = opt.mean_filter;
    output["min_mean"] = opt.minimum_mean;
    output["transform"] = opt.transform;
    output["span"] = opt.span;
    output["use_min_width"] = opt.use_minimum_width;
    output["min_width"] = opt.minimum_width;
    output["min_window_count"] = opt.minimum_window_count;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_fit_variance_trend(pybind11::module& m) {
    m.def("fit_variance_trend", &fit_variance_trend);
    m.def("fit_variance_trend_defaults", &fit_variance_trend_defaults);
}
