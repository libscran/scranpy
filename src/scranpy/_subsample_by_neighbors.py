from typing import Union, Optional

import knncolle
import numpy

from . import _lib_scranpy as lib


def subsample_by_neighbors(
    x: Union[numpy.ndarray, knncolle.FindKnnResults, knncolle.Index],
    num_neighbors: Optional[int] = None,
    min_remaining: Optional[int] = None,
    nn_parameters: knncolle.Parameters = knncolle.AnnoyParameters(),
    num_threads: Optional[int] = None
) -> numpy.ndarray:
    """Subsample a dataset by selecting cells to represent all of their nearest neighbors.

    Args:
        x:
            Numeric matrix where rows are dimensions and columns are cells, typically containing a low-dimensional representation from, e.g., :py:func:`~scranpy.run_pca`.

            Alternatively, a :py:class:`~knncolle.classes.Index` object containing a pre-built search index for a dataset.

            Alternatively, a :py:class:`~knncolle.find_knn.FindKnnResults` object containing pre-computed search results for a dataset.

        num_neighbors:
            Number of neighbors to use.
            Larger values result in greater downsampling.
            If ``None``, the default value from :py:func:`~subsample_by_neighbors_defaults` is used.

            Ignored if ``x`` is a :py:class:`~knncolle.find_knn.FindKnnResults` object.

        nn_parameters:
            Neighbor search algorithm to use.
            Only used if ``x`` does not contain existing neighbor search results.

        min_remaining:
            Minimum number of remaining (i.e., unselected) neighbors that a cell must have in order to be considered for selection.
            This should be less than or equal to ``num_neighbors``.
            If ``None``, the default value from :py:func:`~subsample_by_neighbors_defaults` is used.

        num_threads:
            Number of threads to use for the nearest-neighbor search.
            If ``None``, the default value from :py:func:`~subsample_by_neighbors_defaults` is used.

            Only used if ``x`` does not contain existing neighbor search results.

    Returns:
        Integer NumPy array containing the indices of the cells selected to be in the subsample.

    References:
        https://libscran.github.io/nenesub, for the rationale behind this approach.

    Examples:
        >>> import numpy
        >>> pcs = numpy.random.rand(20, 500)
        >>> import scranpy
        >>> keep = scranpy.subsample_by_neighbors(pcs)
        >>> print(keep)
    """

    if isinstance(x, knncolle.FindKnnResults):
        nnidx = numpy.array(x.index, copy=None, order="C", dtype=numpy.uint32)
        nndist = numpy.array(x.distance, copy=None, order="C", dtype=numpy.float64)
    else:
        if not isinstance(x, knncolle.Index):
            x = knncolle.build_index(nn_parameters, x.T)

        defs = subsample_by_neighbors_defaults()
        if num_neighbors is None:
            num_neighbors = defs["num_neighbors"]
        if num_threads is None:
            num_threads = defs["num_threads"]

        x = knncolle.find_knn(x, num_neighbors=num_neighbors, num_threads=num_threads)
        nnidx = x.index
        nndist = x.distance

    return lib.subsample_by_neighbors(
        nnidx,
        nndist,
        min_remaining
    )


def subsample_by_neighbors_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~subsample_by_neighbors`.

    Examples:
        >>> import scranpy
        >>> scranpy.subsample_by_neighbors_defaults()
    """
    return lib.subsample_by_neighbors_defaults()
