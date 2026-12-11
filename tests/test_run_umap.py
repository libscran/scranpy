import numpy
import knncolle
import scranpy
import warnings
import pytest


def test_run_umap():
    x = numpy.random.rand(10, 500)

    embed = scranpy.run_umap(x)
    assert embed.shape == (500, 2)

    again = scranpy.run_umap(x, num_threads=2)
    assert (embed == again).all() # check that it's reproducible.

    alt = scranpy.run_umap(x, num_neighbors=20)
    assert alt.shape == (500, 2)
    assert (alt != embed).any() # check that the number of neighbors has an effect.

    idx = knncolle.build_index(knncolle.AnnoyParameters(), x.T)
    res = knncolle.find_knn(idx, num_neighbors=15)
    nnin = scranpy.run_umap(res)
    assert (nnin == embed).all()

    defs = scranpy.run_umap(x, **scranpy.run_umap_defaults())
    assert (defs == embed).all()


def test_run_umap_initialize():
    x = numpy.random.rand(10, 500)
    ref = scranpy.run_umap(x)

    # If no initialization is requested, then initial coordinates had better be available.
    with pytest.raises(Exception, match="initial coordinates"):
        scranpy.run_umap(x, initialize_method="none")
    init = numpy.random.rand(500, 2)
    alt = scranpy.run_umap(x, initialize_method="none", initial_coordinates=init)
    assert ref.shape == alt.shape
    assert not (alt == ref).all()

    alt = scranpy.run_umap(x, initialize_method="random")
    assert ref.shape == alt.shape
    assert not (alt == ref).all()
