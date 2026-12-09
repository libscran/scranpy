import numpy
import knncolle
import scranpy
import warnings
import pytest


def test_run_tsne():
    x = numpy.random.rand(10, 500)

    embed = scranpy.run_tsne(x)
    assert embed.shape == (500, 2)

    again = scranpy.run_tsne(x, num_threads=2)
    assert (embed == again).all() # check that it's reproducible.

    alt = scranpy.run_tsne(x, perplexity=20)
    assert alt.shape == (500, 2)
    assert (alt != embed).any() # check that perplexity has an effect.

    idx = knncolle.build_index(knncolle.AnnoyParameters(), x.T)
    res = knncolle.find_knn(idx, num_neighbors=scranpy.tsne_perplexity_to_neighbors(30))
    nnin = scranpy.run_tsne(res)
    assert (nnin == embed).all()

    res = knncolle.find_knn(idx, num_neighbors=30)
    with pytest.raises(match="unexpected number of neighbors"):
        scranpy.run_tsne(res)
    scranpy.run_tsne(res, perplexity=10) # no error raised here.

    # Same results with most defaults.
    defs = scranpy.run_tsne_defaults()
    defs["max_depth"] = 7
    check = scranpy.run_tsne(x, **defs)
    assert (check == embed).all()
