import scranpy
import numpy


def test_cluster_kmeans_basic():
    x = numpy.random.randn(20, 1000)
    clustering = scranpy.cluster_kmeans(x, 10)
    assert len(clustering["clusters"]) == 1000
    assert len(set(clustering["clusters"])) == 10
    assert clustering["centers"].shape == (20, 10)

    # Randomness should be fully controlled.
    again = scranpy.cluster_kmeans(x, 10)
    assert (again["clusters"] == clustering["clusters"]).all()
    assert (again["centers"] == clustering["centers"]).all()

    # Same results with defaults.
    defs = scranpy.cluster_kmeans(x, 10, **scranpy.cluster_kmeans_defaults())
    assert (again["clusters"] == clustering["clusters"]).all()
    assert (again["centers"] == clustering["centers"]).all()


def test_cluster_kmeans_alt():
    x = numpy.random.randn(20, 1000)
    clustering = scranpy.cluster_kmeans(x, 8, init_method="random")
    assert len(clustering["clusters"]) == 1000
    assert len(set(clustering["clusters"])) == 8 
    assert clustering["centers"].shape == (20, 8)

    clustering = scranpy.cluster_kmeans(x, 5, init_method="kmeans++", refine_method="lloyd")
    assert len(clustering["clusters"]) == 1000
    assert len(set(clustering["clusters"])) == 5 
    assert clustering["centers"].shape == (20, 5)


def test_cluster_kmeans_seed():
    x = numpy.random.randn(20, 1000)
    clustering = scranpy.cluster_kmeans(x, 8, init_method="random", seed=99)
    assert (clustering["clusters"] == scranpy.cluster_kmeans(x, 8, init_method="random", random_seed=99)["clusters"]).all()

    kclustering = scranpy.cluster_kmeans(x, 8, init_method="kmeans++", seed=99)
    assert (kclustering["clusters"] == scranpy.cluster_kmeans(x, 8, init_method="kmeans++", kmeanspp_seed=99)["clusters"]).all()


def test_cluster_kmeans_tatami():
    x = numpy.random.randn(20, 1000)
    ref = clustering = scranpy.cluster_kmeans(x * 2, 7)

    # delayedarray should already be installed as it is a requirement for mattress.
    # We throw in a delayed operation just to make things exciting.
    import delayedarray
    mat = delayedarray.DelayedArray(x) * 2
    res = clustering = scranpy.cluster_kmeans(mat, 7)

    assert (res["clusters"] == ref["clusters"]).all()
    assert (res["centers"] == ref["centers"]).all()
