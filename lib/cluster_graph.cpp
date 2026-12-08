#include <vector>
#include <stdexcept>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "scran_graph_cluster/scran_graph_cluster.hpp"
#include "sanisizer/sanisizer.hpp"
#include "igraph.h"
#include "raiigraph/raiigraph.hpp"

#include "utils.h"

static const igraph_int_t* check_edge_array(const pybind11::array& x) {
    if (!x.dtype().is(pybind11::dtype::of<igraph_int_t>())) {
        throw std::runtime_error("unexpected dtype for NumPy array");
    }

    auto req = x.request();
    if (req.shape.size() == 1) {
        if (req.shape[0] % 2) {
            throw std::runtime_error("expected vector of edges to be of an even length");
        }
    } else if (req.shape.size() == 2) {
        const auto flag = x.flags();
        if (flag & pybind11::array::c_style) {
            if (req.shape[1] != 2) {
                throw std::runtime_error("expected row-major matrix of edges to have two columns");
            }
        } else if (flag & pybind11::array::f_style) {
            if (req.shape[0] != 2) {
                throw std::runtime_error("expected column-major matrix of edges to have two columns");
            }
        }
    } else {
        throw std::runtime_error("edges should be either a vector or matrix");
    }

    return static_cast<const igraph_int_t*>(req.ptr);
}

static std::pair<raiigraph::Graph, std::optional<igraph_vector_t> > formulate_graph(const pybind11::tuple& graph) {
    if (graph.size() != 3) {
        throw std::runtime_error("graph should be represented by a 3-tuple");
    }
    const auto num_vertices = graph[0].template cast<igraph_int_t>();
    const auto edges = graph[1].template cast<pybind11::array>();

    std::optional<igraph_vector_t> weight_view;
    if (!pybind11::isinstance<pybind11::none>(graph[2])) {
        auto weight_buffer = graph[2].template cast<pybind11::array>();
        weight_view = igraph_vector_view(
            check_numpy_vector<igraph_real_t>(weight_buffer),
            sanisizer::cast<igraph_int_t>(weight_buffer.size())
        );
    }

    return std::make_pair(
        scran_graph_cluster::edges_to_graph(edges.size(), check_edge_array(edges), num_vertices, false),
        std::move(weight_view)
    );
}

static const igraph_vector_t* get_weight_ptr(const std::optional<igraph_vector_t>& x) {
    if (x.has_value()) {
        return &(*x);
    } else {
        return NULL;
    }
}

pybind11::dict cluster_multilevel(pybind11::tuple graph, std::optional<double> resolution, std::optional<int> seed) {
    raiigraph::initialize();
    auto gpair = formulate_graph(graph);

    scran_graph_cluster::ClusterMultilevelOptions opt;
    set_optional(opt.resolution, resolution);
    set_optional(opt.seed, seed);
    scran_graph_cluster::ClusterMultilevelResults res;
    scran_graph_cluster::cluster_multilevel(gpair.first.get(), get_weight_ptr(gpair.second), opt, res);

    const auto nlevels = res.levels.nrow();
    pybind11::list levels(nlevels);
    for (I<decltype(nlevels)> l = 0; l < nlevels; ++l) {
        auto incol = res.levels.row(l);
        auto current = sanisizer::create<pybind11::array_t<igraph_int_t> >(incol.size());
        std::copy(incol.begin(), incol.end(), static_cast<igraph_int_t*>(current.request().ptr));
        levels[l] = std::move(current);
    }

    pybind11::dict output;
    output["membership"] = create_numpy_vector<igraph_int_t>(res.membership.size(), res.membership.data());
    output["levels"] = std::move(levels);
    output["modularity"] = create_numpy_vector<igraph_real_t>(res.modularity.size(), res.modularity.data());

    return output;
}

pybind11::dict cluster_leiden(pybind11::tuple graph, std::optional<double> resolution, std::optional<std::string> objective, std::optional<int> seed) {
    raiigraph::initialize();
    auto gpair = formulate_graph(graph);

    scran_graph_cluster::ClusterLeidenOptions opt;
    set_optional(opt.resolution, resolution);
    set_optional(opt.seed, seed);
    opt.report_quality = true;

    if (objective.has_value()) {
        if (*objective == "modularity") {
            opt.objective = IGRAPH_LEIDEN_OBJECTIVE_MODULARITY;
        } else if (*objective == "cpm") {
            opt.objective = IGRAPH_LEIDEN_OBJECTIVE_CPM;
        } else if (*objective == "er") {
            opt.objective = IGRAPH_LEIDEN_OBJECTIVE_ER;
        } else {
            throw std::runtime_error("unknown Leiden objective '" + *objective + "'");
        }
    }

    scran_graph_cluster::ClusterLeidenResults res;
    scran_graph_cluster::cluster_leiden(gpair.first.get(), get_weight_ptr(gpair.second), opt, res);

    pybind11::dict output;
    output["membership"] = create_numpy_vector<igraph_int_t>(res.membership.size(), res.membership.data());
    output["quality"] = res.quality;

    return output;
}

pybind11::dict cluster_walktrap(pybind11::tuple graph, std::optional<int> steps) {
    raiigraph::initialize();
    auto gpair = formulate_graph(graph);

    scran_graph_cluster::ClusterWalktrapOptions opt;
    set_optional(opt.steps, steps);
    scran_graph_cluster::ClusterWalktrapResults res;
    scran_graph_cluster::cluster_walktrap(gpair.first.get(), get_weight_ptr(gpair.second), opt, res);

    const auto merge_nrow = res.merges.nrow(), merge_ncol = res.merges.ncol();
    auto merges = create_numpy_matrix<igraph_int_t>(merge_nrow, merge_ncol);
    for (I<decltype(merge_ncol)> m = 0; m < merge_ncol; ++m) {
        auto incol = res.merges.column(m);
        auto outptr = static_cast<igraph_int_t*>(merges.request().ptr) + sanisizer::product_unsafe<std::size_t>(m, merge_nrow);
        std::copy(incol.begin(), incol.end(), outptr);
    }

    pybind11::dict output;
    output["membership"] = create_numpy_vector<igraph_int_t>(res.membership.size(), res.membership.data());
    output["merges"] = std::move(merges);
    output["modularity"] = create_numpy_vector<igraph_real_t>(res.modularity.size(), res.modularity.data());

    return output;
}

pybind11::dict cluster_graph_defaults() {
    pybind11::dict output;
    {
        scran_graph_cluster::ClusterMultilevelOptions opt;
        output["multilevel_resolution"] = opt.resolution;
        output["multilevel_seed"] = opt.seed; 
    }
    {
        scran_graph_cluster::ClusterLeidenOptions opt;
        output["leiden_resolution"] = opt.resolution;
        output["leiden_seed"] = opt.seed; 
    }
    {
        scran_graph_cluster::ClusterWalktrapOptions opt;
        output["walktrap_steps"] = opt.steps; 
    }
    return output;
}

void init_cluster_graph(pybind11::module& m) {
    m.def("cluster_multilevel", &cluster_multilevel);
    m.def("cluster_leiden", &cluster_leiden);
    m.def("cluster_walktrap", &cluster_walktrap);
    m.def("cluster_graph_defaults", &cluster_graph_defaults);
}
