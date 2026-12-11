#include <cstdint>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "scran_variances/scran_variances.hpp"

#include "utils.h"

pybind11::array choose_highly_variable_genes(
    pybind11::array stats,
    std::optional<int> top,
    std::optional<bool> larger,
    std::optional<bool> keep_ties,
    std::optional<bool> use_bound,
    std::optional<double> bound
) {
    scran_variances::ChooseHighlyVariableGenesOptions opt;
    set_optional(opt.top, top);
    set_optional(opt.larger, larger);
    set_optional(opt.keep_ties, keep_ties);
    set_optional(opt.use_bound, use_bound);
    set_optional(opt.bound, bound);

    auto res = scran_variances::choose_highly_variable_genes_index<mattress::Index>(
        stats.size(),
        check_numpy_vector<double>(stats),
        opt
    );
    return create_numpy_vector<mattress::Index>(res.size(), res.data());
}

pybind11::dict choose_highly_variable_genes_defaults() {
    pybind11::dict output;
    scran_variances::ChooseHighlyVariableGenesOptions opt;
    output["top"] = opt.top;
    output["larger"] = opt.larger;
    output["keep_ties"] = opt.keep_ties;
    output["use_bound"] = opt.use_bound;
    output["bound"] = opt.bound;
    return output;
}

void init_choose_highly_variable_genes(pybind11::module& m) {
    m.def("choose_highly_variable_genes", &choose_highly_variable_genes);
    m.def("choose_highly_variable_genes_defaults", &choose_highly_variable_genes_defaults);
}
