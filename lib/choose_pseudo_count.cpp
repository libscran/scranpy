#include <vector>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_norm/scran_norm.hpp"

#include "utils.h"

double choose_pseudo_count(
    pybind11::array size_factors,
    std::optional<double> quantile,
    std::optional<double> max_bias,
    std::optional<double> min_value
) {
    scran_norm::ChoosePseudoCountOptions opt;
    set_optional(opt.quantile, quantile);
    set_optional(opt.max_bias, max_bias);
    set_optional(opt.min_value, min_value);
    return scran_norm::choose_pseudo_count(size_factors.size(), check_numpy_vector<double>(size_factors), opt);
}

pybind11::dict choose_pseudo_count_defaults() {
    scran_norm::ChoosePseudoCountOptions opt;
    pybind11::dict output;
    output["quantile"] = opt.quantile;
    output["max_bias"] = opt.max_bias;
    output["min_value"] = opt.min_value;
    return output;
}

void init_choose_pseudo_count(pybind11::module& m) {
    m.def("choose_pseudo_count", &choose_pseudo_count);
    m.def("choose_pseudo_count_defaults", &choose_pseudo_count_defaults);
}
