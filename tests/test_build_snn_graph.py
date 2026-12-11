import scranpy
import numpy
import knncolle


def _check_same_graph(x, y):
    assert x["vertices"] == y["vertices"]
    assert (x["edges"] == y["edges"]).all()
    assert (x["weights"] == y["weights"]).all()


def test_build_snn_graph():
    data = numpy.random.rand(10, 1000)
    out = scranpy.build_snn_graph(data)
    assert out["vertices"] == 1000
    assert len(out["edges"]) == 2 * len(out["weights"])
    assert (out["weights"] > 0).all()
    assert numpy.logical_and(out["edges"] >= 0, out["edges"] < 1000).all()

    # Same results when given an index, plus some parallelization.
    idx = knncolle.build_index(knncolle.AnnoyParameters(), data.T)
    out2 = scranpy.build_snn_graph(idx, num_threads = 2)
    _check_same_graph(out, out2)

    # Same results when given precomputed search results.
    res = knncolle.find_knn(idx, num_neighbors=10, get_distance=False)
    out2 = scranpy.build_snn_graph(res)
    _check_same_graph(out, out2)

    # Same results from default parameters.
    out2 = scranpy.build_snn_graph(data, **scranpy.build_snn_graph_defaults())
    _check_same_graph(out, out2)

    # Trying a different number of neighbors.
    out2 = scranpy.build_snn_graph(data, num_neighbors = 5)
    assert out["vertices"] == out2["vertices"]
    assert len(out["edges"]) > len(out2["edges"])

