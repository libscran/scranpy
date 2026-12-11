#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "qdtsne/qdtsne.hpp"

#include "neighbors.h"

pybind11::array run_tsne(
    pybind11::array nnidx,
    pybind11::array nndist,
    std::optional<double> perplexity,
    std::optional<double> theta,
    std::optional<int> early_exaggeration_iterations,
    std::optional<double> exaggeration_factor,
    std::optional<int> momentum_switch_iterations,
    std::optional<double> start_momentum,
    std::optional<double> final_momentum,
    std::optional<double> eta,
    std::optional<int> max_depth,
    std::optional<bool> leaf_approx,
    std::optional<int> max_iter,
    std::optional<int> num_threads,
    int seed
) {
    qdtsne::Options opt;
    set_optional(opt.perplexity, perplexity);
    opt.precomputed_perplexity_policy = qdtsne::PrecomputedPerplexityPolicy::CHECK;
    set_optional(opt.theta, theta);
    set_optional(opt.early_exaggeration_iterations, early_exaggeration_iterations);
    set_optional(opt.exaggeration_factor, exaggeration_factor);
    set_optional(opt.momentum_switch_iterations, momentum_switch_iterations);
    set_optional(opt.start_momentum, start_momentum);
    set_optional(opt.final_momentum, final_momentum);
    set_optional(opt.eta, eta);
    set_optional(opt.leaf_approximation, leaf_approx);
    set_optional(opt.max_depth, max_depth);
    set_optional(opt.max_iterations, max_iter);
    set_optional(opt.num_threads, num_threads);

    auto neighbors = unpack_neighbors<knncolle_py::Index, double>(nnidx, nndist);
    const auto nobs = neighbors.size();
    auto status = qdtsne::initialize<2>(std::move(neighbors), opt);

    auto output = create_numpy_matrix<double>(2, nobs);
    auto optr = static_cast<double*>(output.request().ptr);
    qdtsne::initialize_random<2>(optr, nobs, seed);
    status.run(optr);

    return output;
}

int perplexity_to_neighbors(double p) {
    return qdtsne::perplexity_to_k(p);
}

pybind11::dict run_tsne_defaults() {
    pybind11::dict output;
    qdtsne::Options opt;
    output["perplexity"] = opt.perplexity;
    output["theta"] = opt.theta;
    output["early_exaggeration_iterations"] = opt.early_exaggeration_iterations;
    output["exaggeration_factor"] = opt.exaggeration_factor;
    output["momentum_switch_iterations"] = opt.momentum_switch_iterations;
    output["start_momentum"] = opt.start_momentum;
    output["final_momentum"] = opt.final_momentum;
    output["eta"] = opt.eta;
    output["max_depth"] = opt.max_depth;
    output["leaf_approximation"] = opt.leaf_approximation;
    output["max_iterations"] = opt.max_iterations;
    output["num_threads"] = opt.num_threads;
    return output;
}

void init_run_tsne(pybind11::module& m) {
    m.def("run_tsne", &run_tsne);
    m.def("perplexity_to_neighbors", &perplexity_to_neighbors);
    m.def("run_tsne_defaults", &run_tsne_defaults);
}
