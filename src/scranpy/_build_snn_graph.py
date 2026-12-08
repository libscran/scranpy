from typing import Optional, Union, Literal

import knncolle
import biocutils
import numpy

from . import _lib_scranpy as lib


def build_snn_graph(
    x: Union[numpy.ndarray, knncolle.FindKnnResults, knncolle.Index],
    num_neighbors: Optional[int] = None,
    weight_scheme: Optional[str] = None,
    num_threads: Optional[int] = None, 
    nn_parameters: knncolle.Parameters = knncolle.AnnoyParameters()
) -> biocutils.NamedList:
    """
    Build a shared nearest neighbor (SNN) graph where each node is a cell.
    Edges are formed between cells that share one or more nearest neighbors, weighted by the number or importance of those shared neighbors.

    Args:
        x: 
            Numeric matrix where rows are dimensions and columns are cells,
            typically containing a low-dimensional representation from, e.g., :py:func:`~scranpy.run_pca`.

            Alternatively, a :py:class:`~knncolle.find_knn.FindKnnResults` object containing existing neighbor search results.

            Alternatively, a :py:class:`~knncolle.classes.Index` object.

        num_neighbors:
            Number of neighbors in the nearest-neighbor graph.
            Larger values generally result in broader clusters during community detection.
            If ``None``, the default value from :py:func:`~build_snn_graph_defaults` is used.

            Ignored if ``x`` is a :py:class:`~knncolle.FindKnnResults` object. 

        weight_scheme:
            Weighting scheme to use for the edges of the SNN graph.
            This should be one of ``"ranked"``, ``"number"`` or ``"jaccard"``, based on the number or ranking of the shared nearest neighbors between two cells.
            If ``None``, the default value from :py:func:`~build_snn_graph_defaults` is used.

        num_threads:
            Number of threads to use.
            If ``None``, the default value from :py:func:`~build_snn_graph_defaults` is used.

        nn_parameters:
            The algorithm to use for the nearest-neighbor search.
            Only used if ``x`` is not a pre-built nearest-neighbor search index or a list of existing nearest-neighbor search results.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the components of a (possibly weighted) graph.

        - ``vertices``: integer specifying the number of vertices (i.e., cells) in the graph.
        - ``edges``: integer NumPy array containing the graph edges.
          Pairs of values represent the endpoints of an (undirected) edge, i.e., ``edges[0:2]`` form the first edge, ``edges[2:4]`` form the second edge and so on.
        - ``weights``: double-precision NumPy array of edge weights.
          This has length equal to half the length of ``edges``; the first weight corresponds to the first edge, and so on.

    References:
        The ``build_snn_graph`` function in the `scran_graph_cluster <https://libscran.github.io/scran_graph_cluster>`_ C++ library. 

    Examples:
        >>> import numpy
        >>> pcs = numpy.random.rand(10, 200)
        >>> import scranpy
        >>> graph = scranpy.build_snn_graph(pcs)
        >>> print(graph.get_names()) 
    """

    if isinstance(x, knncolle.FindKnnResults):
        nnidx = numpy.array(x.index, order="C", dtype=numpy.uint32, copy=None)
    else:
        defs = build_snn_graph_defaults()
        if num_threads is None:
            num_threads = defs["num_threads"]
        if num_neighbors is None:
            num_neighbors = defs["num_neighbors"]
        if not isinstance(x, knncolle.Index):
            x = knncolle.build_index(nn_parameters, x.T)
        x = knncolle.find_knn(x, num_neighbors=num_neighbors, num_threads=num_threads)
        nnidx = x.index

    ncells, edges, weights = lib.build_snn_graph(nnidx, weight_scheme, num_threads)
    return biocutils.NamedList.from_dict({
        "vertices": ncells,
        "edges": edges,
        "weights": weights
    })


def build_snn_graph_defaults() -> dict:
    """
    Returns:
        Dictionary of default parameter values for :py:func:`~build_snn_graph`.

    Examples:
        >>> import scranpy
        >>> scranpy.build_snn_graph_defaults()
    """
    return lib.build_snn_graph_defaults()
