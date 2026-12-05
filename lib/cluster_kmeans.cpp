#include <vector>
#include <stdexcept>
#include <memory>
#include <cstdint>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "kmeans/kmeans.hpp"

#include "utils.h"

typedef std::uint32_t KmeansIndex;
typedef std::uint32_t KmeansCluster;

pybind11::dict cluster_kmeans(
    pybind11::array data,
    KmeansCluster num_clusters,
    std::string init_method,
    std::string refine_method,
    bool var_part_optimize_partition,
    double var_part_size_adjustment,
    int lloyd_iterations,
    int hartigan_wong_iterations,
    int hartigan_wong_quick_transfer_iterations,
    bool hartigan_wong_quit_quick_transfer_failure,
    int seed,
    int nthreads
) {
    const auto dinfo = check_column_major_matrix<double>(data);
    const auto ndims = sanisizer::cast<std::size_t>(dinfo.nrow);
    const auto nobs = sanisizer::cast<KmeansIndex>(dinfo.ncol);

    auto centers = create_numpy_matrix<double>(ndims, num_clusters);
    auto clusters = sanisizer::create<pybind11::array_t<KmeansCluster> >(nobs);
    auto center_ptr = static_cast<double*>(centers.request().ptr);
    auto cluster_ptr = static_cast<KmeansCluster*>(clusters.request().ptr);

    std::unique_ptr<kmeans::Initialize<KmeansIndex, double, KmeansCluster, double> > iptr;
    if (init_method == "random") {
        auto ptr = new kmeans::InitializeRandom<KmeansIndex, double, KmeansCluster, double>;
        ptr->get_options().seed = seed;
        iptr.reset(ptr);
    } else if (init_method == "kmeans++") {
        auto ptr = new kmeans::InitializeKmeanspp<KmeansIndex, double, KmeansCluster, double>;
        ptr->get_options().num_threads = nthreads;
        ptr->get_options().seed = seed;
        iptr.reset(ptr);;
    } else if (init_method == "var-part") {
        auto ptr = new kmeans::InitializeVariancePartition<KmeansIndex, double, KmeansCluster, double>;
        ptr->get_options().optimize_partition = var_part_optimize_partition;
        ptr->get_options().size_adjustment = var_part_size_adjustment;
        iptr.reset(ptr);
    } else {
        throw std::runtime_error("unknown init_method '" + init_method + "'");
    }

    std::unique_ptr<kmeans::Refine<KmeansIndex, double, KmeansCluster, double> > rptr;
    if (refine_method == "lloyd") {
        auto ptr = new kmeans::RefineLloyd<KmeansIndex, double, KmeansCluster, double>;
        ptr->get_options().max_iterations = lloyd_iterations;
        ptr->get_options().num_threads = nthreads;
        rptr.reset(ptr);
    } else if (refine_method == "hartigan-wong") {
        auto ptr = new kmeans::RefineHartiganWong<KmeansIndex, double, KmeansCluster, double>;
        ptr->get_options().max_iterations = hartigan_wong_iterations;
        ptr->get_options().max_quick_transfer_iterations = hartigan_wong_quick_transfer_iterations;
        ptr->get_options().quit_on_quick_transfer_convergence_failure = hartigan_wong_quit_quick_transfer_failure;
        ptr->get_options().num_threads = nthreads;
        rptr.reset(ptr);
    }

    auto out = kmeans::compute(
        kmeans::SimpleMatrix<KmeansIndex, double>(ndims, nobs, dinfo.ptr),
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

void init_cluster_kmeans(pybind11::module& m) {
    m.def("cluster_kmeans", &cluster_kmeans);
}
