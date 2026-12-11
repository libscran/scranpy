#include <optional>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <algorithm>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "umappp/umappp.hpp"

#include "neighbors.h"

pybind11::array run_umap(
    pybind11::array nnidx,
    pybind11::array nndist,
    int ndim,
    std::optional<double> local_connectivity,
    std::optional<double> bandwidth,
    std::optional<double> mix_ratio,
    std::optional<double> spread,
    std::optional<double> min_dist,
    std::optional<double> a,
    std::optional<double> b,
    std::optional<double> repulsion_strength,
    std::optional<std::string> initialize_method,
    std::optional<pybind11::array> initial_coordinates,
    std::optional<bool> initialize_random_on_spectral_fail,
    std::optional<double> initialize_spectral_scale,
    std::optional<bool> initialize_spectral_jitter,
    std::optional<double> initialize_spectral_jitter_sd,
    std::optional<double> initialize_random_scale,
    std::optional<I<decltype(std::declval<umappp::Options>().initialize_seed)> > initialize_seed,
    std::optional<int> num_epochs,
    std::optional<double> learning_rate,
    std::optional<double> negative_sample_rate,
    std::optional<I<decltype(std::declval<umappp::Options>().optimize_seed)> > optimize_seed,
    std::optional<int> num_threads,
    std::optional<int> num_threads_optimize
) {
    auto neighbors = unpack_neighbors<knncolle_py::Index, float>(nnidx, nndist); // using floats for speed.
    const auto nobs = neighbors.size();

    umappp::Options opt;
    set_optional(opt.local_connectivity, local_connectivity);
    set_optional(opt.bandwidth, bandwidth);
    set_optional(opt.mix_ratio, mix_ratio);
    set_optional(opt.spread, spread);
    set_optional(opt.min_dist, min_dist);
    set_optional(opt.a, a);
    set_optional(opt.b, b);
    set_optional(opt.repulsion_strength, repulsion_strength);

    if (initialize_method.has_value()) {
        if (*initialize_method == "spectral") {
            opt.initialize_method = umappp::InitializeMethod::SPECTRAL;
        } else if (*initialize_method == "random") {
            opt.initialize_method = umappp::InitializeMethod::RANDOM;
        } else if (*initialize_method == "none") {
            opt.initialize_method = umappp::InitializeMethod::NONE;
        } else {
            throw std::runtime_error("unknown value for 'initialize_method'");
        }
    }

    set_optional(opt.initialize_random_on_spectral_fail, initialize_random_on_spectral_fail);
    set_optional(opt.initialize_spectral_scale, initialize_spectral_scale);
    set_optional(opt.initialize_spectral_jitter, initialize_spectral_jitter);
    set_optional(opt.initialize_spectral_jitter_sd, initialize_spectral_jitter_sd);
    set_optional(opt.initialize_random_scale, initialize_random_scale);
    set_optional(opt.initialize_seed, initialize_seed);

    std::vector<float> embedding(sanisizer::product<typename std::vector<float>::size_type>(ndim, nobs));
    if (initial_coordinates.has_value()) {
        auto iinfo = check_column_major_matrix<double>(*initial_coordinates);
        if (!sanisizer::is_equal(iinfo.nrow, ndim) || !sanisizer::is_equal(iinfo.ncol, nobs)) {
            throw std::runtime_error("shape of the initial coordinates is not consistent with that of the output embeddings");
        }
        std::copy_n(iinfo.ptr, embedding.size(), embedding.data());
    } else if (opt.initialize_method == umappp::InitializeMethod::NONE || !opt.initialize_random_on_spectral_fail) {
        throw std::runtime_error("expected initial coordinates to be supplied");
    }

    set_optional(opt.num_epochs, num_epochs);
    set_optional(opt.learning_rate, learning_rate);
    set_optional(opt.negative_sample_rate, negative_sample_rate);
    set_optional(opt.optimize_seed, optimize_seed);
    set_optional(opt.num_threads, num_threads);
    set_optional(opt.num_threads_optimize, num_threads_optimize);

    auto status = umappp::initialize(std::move(neighbors), ndim, embedding.data(), opt);
    status.run(embedding.data());

    auto output = create_numpy_matrix<double>(ndim, nobs);
    std::copy(embedding.begin(), embedding.end(), static_cast<double*>(output.request().ptr));
    return output;
}

pybind11::dict run_umap_defaults() {
    pybind11::dict output;
    umappp::Options opt;
    output["local_connectivity"] = opt.local_connectivity;
    output["bandwidth"] = opt.bandwidth;
    output["mix_ratio"] = opt.mix_ratio;
    output["spread"] = opt.spread;
    output["min_dist"] = opt.min_dist;
    output["a"] = opt.a;
    output["b"] = opt.b;
    output["repulsion_strength"] = opt.repulsion_strength;

    if (opt.initialize_method != umappp::InitializeMethod::SPECTRAL) {
        throw std::runtime_error("unexpected default for 'initialize_method'");
    } else {
        output["initialize_method"] = "spectral";
    }

    output["initialize_random_on_spectral_fail"] = opt.initialize_random_on_spectral_fail	;;
    output["initialize_spectral_scale"] = opt.initialize_spectral_scale;
    output["initialize_spectral_jitter"] = opt.initialize_spectral_jitter;
    output["initialize_spectral_jitter_sd"] = opt.initialize_spectral_jitter_sd;
    output["initialize_random_scale"] = opt.initialize_random_scale;
    output["initialize_seed"] = opt.initialize_seed;
    output["num_epochs"] = opt.num_epochs;

    output["learning_rate"] = opt.learning_rate;
    output["negative_sample_rate"] = opt.negative_sample_rate;
    output["optimize_seed"] = opt.optimize_seed;
    output["num_threads"] = opt.num_threads;
    output["num_threads_optimize"] = opt.num_threads_optimize;

    output["num_neighbors"] = opt.num_neighbors;
    return output;
}

void init_run_umap(pybind11::module& m) {
    m.def("run_umap", &run_umap);
    m.def("run_umap_defaults", &run_umap_defaults);
}
