#include <vector>
#include <stdexcept>
#include <memory>
#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "kmeans/kmeans.hpp"
#include "kmeans_tatami/kmeans_tatami.hpp"

#include "utils.h"

typedef std::uint32_t KmeansIndex;
typedef std::uint32_t KmeansCluster;

pybind11::dict cluster_kmeans(
    pybind11::object raw_data,
    KmeansCluster num_clusters,
    std::string init_method,
    std::string refine_method,
    std::optional<int> random_seed,
    std::optional<int> kmeanspp_seed,
    std::optional<bool> var_part_optimize_partition,
    std::optional<double> var_part_size_adjustment,
    std::optional<int> lloyd_iterations,
    std::optional<int> hartigan_wong_iterations,
    std::optional<int> hartigan_wong_quick_transfer_iterations,
    std::optional<bool> hartigan_wong_quit_quick_transfer_failure,
    std::optional<int> nthreads
) {
    std::unique_ptr<kmeans::Matrix<KmeansIndex, double> > mptr;
    if (pybind11::isinstance<pybind11::array>(raw_data)) {
        auto data = raw_data.template cast<pybind11::array>();
        const auto dinfo = check_column_major_matrix<double>(data);
        const auto ndims = sanisizer::cast<std::size_t>(dinfo.nrow);
        const auto nobs = sanisizer::cast<KmeansIndex>(dinfo.ncol);
        mptr.reset(new kmeans::SimpleMatrix<KmeansIndex, double>(ndims, nobs, dinfo.ptr));
    } else if (pybind11::isinstance<pybind11::int_>(raw_data)) {
        auto data = raw_data.template cast<std::uintptr_t>();
        const auto& ptr = mattress::cast(data)->ptr;
        mptr.reset(new kmeans_tatami::Matrix<KmeansIndex, double, mattress::Value, mattress::Index>(ptr));
    } else {
        throw std::runtime_error("unsupported type for the input matrix");
    }

    const auto ndims = mptr->num_dimensions();
    const auto nobs = mptr->num_observations();
    auto centers = create_numpy_matrix<double>(ndims, num_clusters);
    auto clusters = sanisizer::create<pybind11::array_t<KmeansCluster> >(nobs);
    auto center_ptr = static_cast<double*>(centers.request().ptr);
    auto cluster_ptr = static_cast<KmeansCluster*>(clusters.request().ptr);

    std::unique_ptr<kmeans::Initialize<KmeansIndex, double, KmeansCluster, double> > iptr;
    if (init_method == "random") {
        auto ptr = new kmeans::InitializeRandom<KmeansIndex, double, KmeansCluster, double>;
        set_optional(ptr->get_options().seed, random_seed);
        iptr.reset(ptr);
    } else if (init_method == "kmeans++") {
        auto ptr = new kmeans::InitializeKmeanspp<KmeansIndex, double, KmeansCluster, double>;
        set_optional(ptr->get_options().seed, kmeanspp_seed);
        set_optional(ptr->get_options().num_threads, nthreads);
        iptr.reset(ptr);;
    } else if (init_method == "var-part") {
        auto ptr = new kmeans::InitializeVariancePartition<KmeansIndex, double, KmeansCluster, double>;
        set_optional(ptr->get_options().optimize_partition, var_part_optimize_partition);
        set_optional(ptr->get_options().size_adjustment, var_part_size_adjustment);
        iptr.reset(ptr);
    } else {
        throw std::runtime_error("unknown init_method '" + init_method + "'");
    }

    std::unique_ptr<kmeans::Refine<KmeansIndex, double, KmeansCluster, double> > rptr;
    if (refine_method == "lloyd") {
        auto ptr = new kmeans::RefineLloyd<KmeansIndex, double, KmeansCluster, double>;
        set_optional(ptr->get_options().max_iterations, lloyd_iterations);
        set_optional(ptr->get_options().num_threads, nthreads);
        rptr.reset(ptr);
    } else if (refine_method == "hartigan-wong") {
        auto ptr = new kmeans::RefineHartiganWong<KmeansIndex, double, KmeansCluster, double>;
        set_optional(ptr->get_options().max_iterations, hartigan_wong_iterations);
        set_optional(ptr->get_options().max_quick_transfer_iterations, hartigan_wong_quick_transfer_iterations);
        set_optional(ptr->get_options().quit_on_quick_transfer_convergence_failure, hartigan_wong_quit_quick_transfer_failure);
        set_optional(ptr->get_options().num_threads, nthreads);
        rptr.reset(ptr);
    }

    auto out = kmeans::compute(
        *mptr,
        *iptr,
        *rptr,
        num_clusters,
        center_ptr,
        cluster_ptr
    );

    const auto actual_k = kmeans::remove_unused_centers(ndims, nobs, cluster_ptr, num_clusters, center_ptr, out.sizes);
    if (!sanisizer::is_equal(actual_k, num_clusters)) {
        auto new_centers = create_numpy_matrix<double>(ndims, actual_k);
        std::copy_n(
            static_cast<const double*>(centers.request().ptr),
            new_centers.size(),
            static_cast<double*>(new_centers.request().ptr)
        );
        centers = std::move(new_centers);
    }

    pybind11::dict output;
    output["clusters"] = std::move(clusters);
    output["centers"] = std::move(centers);
    output["iterations"] = out.iterations;
    output["status"] = out.status;

    return output;
}

pybind11::dict cluster_kmeans_defaults() {
    pybind11::dict output;

    {
        kmeans::InitializeRandomOptions opt;
        output["random_seed"] = opt.seed;
    }

    {
        kmeans::InitializeKmeansppOptions opt;
        output["num_threads"] = opt.num_threads; // just use this value as the representative, it should be 1 for everything anyway.
        output["kmeanspp_seed"] = opt.seed;
    }

    {
        kmeans::InitializeVariancePartitionOptions opt;
        output["var_part_optimize_partition"] = opt.optimize_partition;
        output["var_part_size_adjustment"] = opt.size_adjustment;
    }

    {
        kmeans::RefineLloydOptions opt;
        output["lloyd_iterations"] = opt.max_iterations;
    }

    {
        kmeans::RefineHartiganWongOptions opt;
        output["hartigan_wong_iterations"] = opt.max_iterations;
        output["hartigan_wong_quick_transfer_iterations"] = opt.max_quick_transfer_iterations;
        output["hartigan_wong_quit_quick_transfer_failure"] = opt.quit_on_quick_transfer_convergence_failure;
    }

    return output;
}

void init_cluster_kmeans(pybind11::module& m) {
    m.def("cluster_kmeans", &cluster_kmeans);
    m.def("cluster_kmeans_defaults", &cluster_kmeans_defaults);
}
