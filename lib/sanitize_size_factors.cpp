#include <vector>
#include <string>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_norm/scran_norm.hpp"

#include "utils.h"

static void set_sanitize_option(scran_norm::SanitizeAction& target, const std::optional<std::string>& val) {
    if (!val.has_value()) {
        return;
    }
    if (*val == "sanitize") {
        target = scran_norm::SanitizeAction::SANITIZE;
    } else if (*val == "error") {
        target = scran_norm::SanitizeAction::ERROR;
    } else if (*val == "ignore") {
        target = scran_norm::SanitizeAction::IGNORE;
    } else {
        throw std::runtime_error("unknown option '" + *val + "' for 'sanitize_size_factors()'");
    }
}

void sanitize_size_factors(
    pybind11::array size_factors,
    std::optional<std::string> handle_zero,
    std::optional<std::string> handle_negative,
    std::optional<std::string> handle_nan,
    std::optional<std::string> handle_infinite
) {
    scran_norm::SanitizeSizeFactorsOptions opt;
    set_sanitize_option(opt.handle_zero, handle_zero);
    set_sanitize_option(opt.handle_negative, handle_negative);
    set_sanitize_option(opt.handle_infinite, handle_infinite);
    set_sanitize_option(opt.handle_nan, handle_nan);

    const auto ncells = size_factors.size();
    double* iptr = const_cast<double*>(check_numpy_vector<double>(size_factors));
    scran_norm::sanitize_size_factors(ncells, iptr, opt);
    return; 
}

pybind11::dict sanitize_size_factors_defaults() {
    pybind11::dict output;
    scran_norm::SanitizeSizeFactorsOptions opt;

    if (opt.handle_zero != scran_norm::SanitizeAction::SANITIZE) {
        throw std::runtime_error("unexpected default for 'handle_zero'");
    }
    output["handle_zero"] = "sanitize";

    if (opt.handle_negative != scran_norm::SanitizeAction::SANITIZE) {
        throw std::runtime_error("unexpected default for 'handle_negative'");
    }
    output["handle_negative"] = "sanitize";

    if (opt.handle_infinite != scran_norm::SanitizeAction::SANITIZE) {
        throw std::runtime_error("unexpected default for 'handle_infinite'");
    }
    output["handle_infinite"] = "sanitize";

    if (opt.handle_nan != scran_norm::SanitizeAction::SANITIZE) {
        throw std::runtime_error("unexpected default for 'handle_nan'");
    }
    output["handle_nan"] = "sanitize";

    return output;
}

void init_sanitize_size_factors(pybind11::module& m) {
    m.def("sanitize_size_factors", &sanitize_size_factors);
    m.def("sanitize_size_factors_defaults", &sanitize_size_factors_defaults);
}
