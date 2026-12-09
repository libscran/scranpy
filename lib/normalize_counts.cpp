#include <memory>
#include <cstdint>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "scran_norm/scran_norm.hpp"

#include "mattress.h"
#include "utils.h"

std::uintptr_t normalize_counts(
    std::uintptr_t x,
    pybind11::array size_factors,
    std::optional<bool> log,
    std::optional<double> pseudo_count,
    std::optional<double> log_base,
    std::optional<bool> preserve_sparsity
) {
    scran_norm::NormalizeCountsOptions opt;
    set_optional(opt.log, log);
    set_optional(opt.pseudo_count, pseudo_count);
    set_optional(opt.log_base, log_base);
    set_optional(opt.preserve_sparsity, preserve_sparsity);

    auto ptr = mattress::cast(x);
    const auto sfptr = check_numpy_vector<double>(size_factors);
    auto tmp = std::make_unique<mattress::BoundMatrix>();
    tmp->ptr = scran_norm::normalize_counts(ptr->ptr, std::vector<double>(sfptr, sfptr + size_factors.size()), opt);
    tmp->original = ptr->original;
    return mattress::cast(tmp.release());
}

pybind11::dict normalize_counts_defaults() {
    pybind11::dict output;
    scran_norm::NormalizeCountsOptions opt;
    output["log"] = opt.log;
    output["pseudo_count"] = opt.pseudo_count;
    output["log_base"] = opt.log_base;
    output["preserve_sparsity"] = opt.preserve_sparsity;
    return output;
}

void init_normalize_counts(pybind11::module& m) {
    m.def("normalize_counts", &normalize_counts);
    m.def("normalize_counts_defaults", &normalize_counts_defaults);
}
