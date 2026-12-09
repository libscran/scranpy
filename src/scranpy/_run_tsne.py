from typing import Optional, Union

import knncolle
import numpy
import warnings

from . import _lib_scranpy as lib


def run_tsne(
    x: Union[numpy.ndarray, knncolle.FindKnnResults, knncolle.Index],
    perplexity: Optional[float] = None,
    theta: Optional[float] = None,
    early_exaggeration_iterations: Optional[int] = None,
    exaggeration_factor: Optional[float] = None,
    momentum_switch_iterations: Optional[int] = None,
    start_momentum: Optional[float] = None,
    final_momentum: Optional[float] = None,
    eta: Optional[float] = None,
    max_depth: Optional[int] = 7,
    leaf_approximation: Optional[bool] = None,
    max_iterations: Optional[int] = None,
    num_threads: Optional[int] = None, 
    seed: int = 42,
    nn_parameters: knncolle.Parameters = knncolle.AnnoyParameters()
) -> numpy.ndarray:
    """
    Compute t-SNE coordinates to visualize similarities between cells.

    Args:
        x: 
            Numeric matrix where rows are dimensions and columns are cells, typically containing a low-dimensional representation from, e.g., :py:func:`~scranpy.run_pca`.

            Alternatively, a :py:class:`~knncolle.find_knn.FindKnnResults` object containing existing neighbor search results.

            Alternatively, a :py:class:`~knncolle.Index.Index` object.

        perplexity:
            Perplexity to use in the t-SNE algorithm.
            Larger values cause the embedding to focus on global structure.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        theta:
            Approximation level for the Barnes-Hut calculation of repulsive forces.
            Lower values increase accuracy at the cost of computational time.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        early_exaggeration_iterations:
            Number of iterations of the early exaggeration phase, where the conditional probabilities are multiplied by ``exaggeration_factor``.
            In this phase, the empty space between clusters is increased so that clusters can easily relocate to find a good global organization.
            Larger values improve convergence within this phase at the cost of reducing the remaining iterations in ``max_iterations``.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        exaggeration_factor:
            Exaggeration factor to scale the probabilities during the early exaggeration phase (see ``early_exaggeration_iterations``).
            Larger values increase the attraction between nearest neighbors to favor local structure during this phase.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        momentum_switch_iterations:
            Number of iterations to perform before switching from the starting momentum (``start_momentum``) to the final momentum (``final_momentum``).
            Greater momentum can improve convergence by increasing the step size and smoothing over local oscillations, at the risk of potentially skipping over relevant minima.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        start_momentum:
            Starting momentum in [0, 1) to be used in the iterations before the momentum switch at ``momentum_switch_iterations``.
            This is usually lower than ``final_momentum`` to avoid skipping over suitable local minima.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        final_momentum:
            Final momentum in [0, 1) to be used in the iterations after the momentum switch at ``momentum_switch_iterations``.
            This is usually higher than ``start_momentum`` to accelerate convergence to the local minima once the observations are moderately well-organized.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        eta:
            The learning rate, used to scale the updates to the coordinates at each iteration.
            Larger values can speed up convergence at the cost of potentially skipping over local minima.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        max_depth:
            Maximum depth of the Barnes-Hut quadtree.
            If neighboring observations cannot be separated before the maximum depth is reached, they will be assigned to the same leaf node.
            This effectively approximates each observation's coordinates with the center of mass of its leaf node.
            Smaller values (7-10) improve speed at the cost of accuracy.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        leaf_approximation:
            Whether to use the "leaf approximation" approach, which sacrifices some accuracy for greater speed.
            This replaces a observation with the center of mass of its leaf node when computing the repulsive forces to all other observations.
            Only effective when ``max_depth`` is small enough for multiple cells to be assigned to the same leaf node of the quadtree.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        max_iterations:
            Maximum number of iterations to perform.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        seed:
            Random seed to use for generating the initial coordinates.

        num_threads:
            Number of threads to use.
            If ``None``, the default value in :py:func:`~run_tsne_defaults` is used.

        nn_parameters:
            The algorithm to use for the nearest-neighbor search.
            Only used if ``x`` is not a pre-built nearest-neighbor search index or a list of existing nearest-neighbor search results.

    Returns:
        Double-precision NumPy matrix containing the coordinates of each cell in a 2-dimensional embedding.
        Each row corresponds to a cell and each column corresponds to a dimension. 

    References:
        https://libscran.github.io/qdtsne, for some more details on the approximations.

    Examples:
        >>> import numpy
        >>> pcs = numpy.random.rand(20, 500)
        >>> import scranpy
        >>> tout = scranpy.run_tsne(pcs)
        >>> print(tout[:5,:])
    """

    if isinstance(x, knncolle.FindKnnResults):
        nnidx = numpy.array(x.index, copy=None, dtype=numpy.uint32, order="C")
        nndist = numpy.array(x.distance, copy=None, dtype=numpy.float64, order="C")
    else:
        if not isinstance(x, knncolle.Index):
            x = knncolle.build_index(nn_parameters, x.T)

        defs = run_tsne_defaults()
        if perplexity is None:
            perplexity = defs["perplexity"]
        if num_threads is None:
            num_threads = defs["num_threads"]

        num_neighbors = tsne_perplexity_to_neighbors(perplexity)
        x = knncolle.find_knn(x, num_neighbors=num_neighbors, num_threads=num_threads)
        nnidx = x.index
        nndist = x.distance

    out = lib.run_tsne(
        nnidx,
        nndist,
        perplexity,
        theta,
        early_exaggeration_iterations,
        exaggeration_factor,
        momentum_switch_iterations,
        start_momentum,
        final_momentum,
        eta,
        max_depth,
        leaf_approximation,
        max_iterations,
        num_threads,
        seed
    )

    return out.transpose()


def tsne_perplexity_to_neighbors(perplexity: float) -> int:
    """
    Determine the number of nearest neighbors required to support a given perplexity in the t-SNE algorithm.

    Args:
        perplexity:
            Perplexity to use in :py:func:`~run_tsne`.

    Returns:
        The corresponding number of nearest neighbors.

    Examples:
        >>> import scranpy
        >>> scranpy.tsne_perplexity_to_neighbors(10)
        >>> scranpy.tsne_perplexity_to_neighbors(30)
        >>> scranpy.tsne_perplexity_to_neighbors(50)
    """
    return lib.perplexity_to_neighbors(perplexity)


def run_tsne_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~run_tsne`.

    Examples:
        >>> import scranpy
        >>> scranpy.run_tsne_defaults()
    """
    return lib.run_tsne_defaults()
