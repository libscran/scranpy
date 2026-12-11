from typing import Literal, Optional, Union

import numpy
import biocutils

from . import _lib_scranpy as lib
from ._build_snn_graph import build_snn_graph


def cluster_graph(
    x: biocutils.NamedList,
    method: Literal["multilevel", "leiden", "walktrap"] = "multilevel",
    seed: Optional[int] = None,
    multilevel_resolution: Optional[float] = None, 
    multilevel_seed: Optional[int] = None,
    leiden_resolution: Optional[float] = None, 
    leiden_objective: Optional[str] = None,
    leiden_seed: Optional[int] = None,
    walktrap_steps: Optional[int] = 4
) -> biocutils.NamedList:
    """
    Identify clusters of cells using a variety of community detection methods from a graph where similar cells are connected.

    Args:
        x:
            Components of the graph to be clustered, typically produced by :py:func:`~build_snn_graph.build_snn_graph`.
            Each node of the graph should be a cell.

        method:
            Community detection algorithm to use.

        seed:
            Random seed to use for ``method = "multilevel"`` or ``"leiden"``.
            If provided, this is used to set ``multilevel_seed`` and ``leiden_seed``.

        multilevel_resolution:
            Resolution of the clustering when ``method = "multilevel"``.
            Larger values result in finer clusters.
            If ``None``, the default value in :py:func:`~cluster_graph_defaults` is used.

        multilevel_seed:
            Random seed to use for ``method = "multilevel"``.
            If ``None``, the default value in :py:func:`~cluster_graph_defaults` is used;
            unless ``seed`` is provided, in which case it is set to that value.

        leiden_resolution:
            Resolution of the clustering when ``method = "leiden"``.
            Larger values result in finer clusters.
            If ``None``, the default value in :py:func:`~cluster_graph_defaults` is used.

        leiden_objective:
            Objective function to use when ``method = "leiden"``.
            This should be one of ``"modularity"``, ``"cpm"`` or ``"er"``.
            If ``None``, the default value in :py:func:`~cluster_graph_defaults` is used.

        leiden_seed:
            Random seed to use for ``method = "leiden"``.
            If ``None``, the default value in :py:func:`~cluster_graph_defaults` is used;
            unless ``seed`` is provided, in which case it is set to that value.

        walktrap_steps:
            Number of steps to use when ``method = "walktrap"``.
            If ``None``, the default value in :py:func:`~cluster_graph_defaults` is used.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the following entries.

        - ``membership``: an integer NumPy array containing the cluster assignment for each vertex, i.e., cell.
          All values are in [0, N) where N is the total number of clusters.

        For ``method = "multilevel"``, the output also contains:

        - ``levels``: a list containing the clustering at each level of the algorithm.
          Each entry corresponds to one level and is an integer NumPy array that contains the cluster assignment for each cell at that level.
        - ``modularity``: a double-precision NumPy array containing the modularity at each level.
          This has length equal to that of ``levels``, and the largest value corresponds to the assignments reported in ``membership``.

        For ``method = "walktrap"``, the output also contains:

        - ``merges``: an integer NumPy matrix with two columns.
          Each row  corresponds to a merge step and specifies the pair of cells or clusters that were merged at that step.
        - ``modularity``: a double-precision NumPy array that contains the modularity score at each merge step.

        For ``method = "leiden"``, the output also contains:

        - ``quality``: quality of the clustering.
          This is the same as the modularity if ``leiden_objective = "modularity"``.

    References:
        https://igraph.org/c/html/latest/igraph-Community.html, for the underlying implementation of each clustering method.

        The various ``cluster_*`` functions in the `scran_graph_cluster <https://libscran.github.io/scran_graph_cluster>`_ C++ library. 

    Examples:
        >>> import numpy
        >>> pcs = numpy.random.rand(10, 200)
        >>> import scranpy
        >>> graph = scranpy.build_snn_graph(pcs)
        >>> clust = scranpy.cluster_graph(graph)
        >>> import biocutils
        >>> print(biocutils.table(clust["membership"]))
    """
    
    if seed is not None:
        multilevel_seed = seed
        leiden_seed = seed

    graph = (x["vertices"], x["edges"], x["weights"])

    if method == "multilevel":
        out = lib.cluster_multilevel(graph, multilevel_resolution, multilevel_seed)
        return biocutils.NamedList.from_dict(out)

    elif method == "leiden":
        out = lib.cluster_leiden(graph, leiden_resolution, leiden_objective, leiden_seed)
        return biocutils.NamedList.from_dict(out)

    elif method == "walktrap":
        out = lib.cluster_walktrap(graph, walktrap_steps)
        return biocutils.NamedList.from_dict(out)

    else:
        raise NotImplementedError("unsupported community detection method '" + method + "'")


def cluster_graph_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~cluster_graph`.

    Examples:
        >>> import scranpy
        >>> scranpy.cluster_graph_defaults()
    """
    return lib.cluster_graph_defaults()
