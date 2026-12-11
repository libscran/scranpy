import numpy
import scranpy
import knncolle
import pytest


def test_subsample_by_neighbors():
    numpy.random.seed(10000)
    x = numpy.asfortranarray(numpy.random.randn(10, 1000))

    res = scranpy.subsample_by_neighbors(x)
    assert len(res) < x.shape[1]
    assert res.min() >= 0
    assert res.max() < x.shape[1]

    par = scranpy.subsample_by_neighbors(x, num_threads = 2)
    assert (res == par).all()

    defs = scranpy.subsample_by_neighbors(x, **scranpy.subsample_by_neighbors_defaults())
    assert (res == defs).all()

    # Check that number of neighbors has an effect.
    keep = scranpy.subsample_by_neighbors(x, num_neighbors=5, min_remaining=2)
    keep2 = scranpy.subsample_by_neighbors(x, num_neighbors=10, min_remaining=2)
    assert len(keep2) < len(keep)
    assert keep.min() >= 0
    assert keep.max() < x.shape[1]

    # Same results when given some nearest neighbor results.
    idx = knncolle.build_index(knncolle.AnnoyParameters(), x.T)
    res = knncolle.find_knn(idx, num_neighbors=10)
    keep_alt = scranpy.subsample_by_neighbors(res, num_neighbors=10, min_remaining=2)
    assert (keep2 == keep_alt).all()

    with pytest.raises(Exception, match="should not be greater"):
        scranpy.subsample_by_neighbors(x, num_neighbors=10, min_remaining=1000)
