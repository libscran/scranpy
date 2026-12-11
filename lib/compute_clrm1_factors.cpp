#include <vector>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "clrm1/clrm1.hpp"
#include "tatami/tatami.hpp"

#include "mattress.h"
#include "utils.h"

pybind11::array compute_clrm1_factors(std::uintptr_t x, std::optional<int> num_threads) {
    const auto& mat = mattress::cast(x)->ptr;
    auto output = tatami::create_container_of_Index_size<pybind11::array_t<double> >(mat->ncol());

    clrm1::Options opt;
    set_optional(opt.num_threads, num_threads);
    clrm1::compute(*mat, opt, static_cast<double*>(output.request().ptr));
    return output;
}

pybind11::dict compute_clrm1_factors_defaults() {
    pybind11::dict output;
    clrm1::Options opt;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_compute_clrm1_factors(pybind11::module& m) {
    m.def("compute_clrm1_factors", &compute_clrm1_factors);
    m.def("compute_clrm1_factors_defaults", &compute_clrm1_factors_defaults);
}
