import scranpy
import numpy
import knncolle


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
    assert out["vertices"] == out2["vertices"]
    assert (out["edges"] == out2["edges"]).all()
    assert (out["weights"] == out2["weights"]).all()

    # Same results when given precomputed search results.
    res = knncolle.find_knn(idx, num_neighbors=10, get_distance=False)
    out2 = scranpy.build_snn_graph(res)
    assert out["vertices"] == out2["vertices"]
    assert (out["edges"] == out2["edges"]).all()
    assert (out["weights"] == out2["weights"]).all()

    # Trying a different number of neighbors.
    out2 = scranpy.build_snn_graph(data, num_neighbors = 5)
    assert out["vertices"] == out2["vertices"]
    assert len(out["edges"]) > len(out2["edges"])
