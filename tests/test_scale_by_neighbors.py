import scranpy
import numpy
import knncolle


def test_scale_by_neighbors():
    numpy.random.seed(200)
    embeddings = [
        numpy.random.randn(50, 200), 
        numpy.random.randn(5, 200) * 3, 
        numpy.random.randn(10, 200) * 5
    ]

    out = scranpy.scale_by_neighbors(embeddings, nn_parameters=knncolle.VptreeParameters())
    assert len(out["scaling"]) == 3
    assert out["combined"].shape == (65, 200)

    # Trying with all defaults.
    defs = scranpy.scale_by_neighbors(embeddings, nn_parameters=knncolle.VptreeParameters(), **scranpy.scale_by_neighbors_defaults())
    assert (out["scaling"] == defs["scaling"]).all()
    assert (out["combined"] == defs["combined"]).all()

    # Comparing it to a reference calculation.
    manual_knn_dist = []
    k = 20
    for embed in embeddings:
        distances = []
        for i in range(embed.shape[1]):
            chosen = embed[:,i]
            curdist = numpy.sqrt(((embed.T - chosen)**2).sum(axis=1))
            distances.append(sorted(curdist)[k]) # zero-indexed, so should be 'k - 1'; but we use 'k' to skip the distance of zero to itself.
        manual_knn_dist.append(numpy.median(distances))
    assert numpy.allclose(out["scaling"], manual_knn_dist[0]/manual_knn_dist) # first embedding is the reference.


def test_scale_by_neighbors_blocked():
    numpy.random.seed(200)
    embeddings = [
        numpy.random.randn(50, 200), 
        numpy.random.randn(5, 200) * 3, 
        numpy.random.randn(10, 200) * 5
    ]

    block = ["A"] * 100 + ["B"] * 60 + ["C"] * 40
    out = scranpy.scale_by_neighbors(embeddings, block=block, nn_parameters=knncolle.VptreeParameters())
    assert len(out["scaling"]) == 3
    assert out["combined"].shape == (65, 200)

    # Trying with all defaults.
    defs = scranpy.scale_by_neighbors(embeddings, block=block, nn_parameters=knncolle.VptreeParameters(), **scranpy.scale_by_neighbors_defaults())
    assert (out["scaling"] == defs["scaling"]).all()
    assert (out["combined"] == defs["combined"]).all()


def test_scale_by_neighbors_custom():
    embeddings = [
        numpy.random.randn(50, 200),
        numpy.random.randn(5, 200) * 3,
        numpy.random.randn(10, 200) * 5
    ]

    copy = [
        embeddings[0] / 3,
        embeddings[1] / 2,
        embeddings[2]
    ]
    out = scranpy.scale_by_neighbors(copy, nn_parameters=knncolle.VptreeParameters())

    # Weights are interpreted as scaling factors on the variances,
    # so we need to square them to match the scaling of the raw distances.
    ref = scranpy.scale_by_neighbors(embeddings, modality_weights = [9, 4, 1], nn_parameters=knncolle.VptreeParameters())

    comp = ref["scaling"] / ref["scaling"][0]
    assert numpy.allclose(comp, out["scaling"])
