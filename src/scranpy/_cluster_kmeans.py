from typing import Any, Literal, Optional

import numpy
import biocutils
import mattress

from . import _lib_scranpy as lib


def cluster_kmeans(
    x: Any,
    k: int,
    init_method: Literal["var-part", "kmeans++", "random"] = "var-part",
    refine_method: Literal["hartigan-wong", "lloyd"] = "hartigan-wong",
    warn: bool = True,
    seed: Optional[int] = None,
    random_seed: Optional[int] = None,
    kmeanspp_seed: Optional[int] = None,
    var_part_optimize_partition: Optional[bool] = None,
    var_part_size_adjustment: Optional[float] = None,
    lloyd_iterations: Optional[int] = None,
    hartigan_wong_iterations: Optional[int] = None,
    hartigan_wong_quick_transfer_iterations: Optional[int] = None,
    hartigan_wong_quit_quick_transfer_failure: Optional[bool] = None,
    num_threads: Optional[int] = None
) -> biocutils.NamedList:
    """
    Perform k-means clustering with a variety of different initialization and refinement algorithms.

    Args:
        x: 
            A matrix-like object where rows correspond to dimensions and columns correspond to observations (e.g., cells).
            This is most typically a low-dimensional representation from, e.g., :py:func:`~scranpy.run_pca`.
            However, it may also be a log-expression matrix filtered to relevant (e.g., highly variable) genes.

        k: 
            Number of clusters.

        init_method:
            Initialization method for defining the initial centroid coordinates.
            Choices are variance partitioning (``"var-part"``), kmeans++ (``"kmeans++"``) or random initialization (``"random"``).

        refine_method:
            Method to use to refine the cluster assignments and centroid coordinates.
            Choices are Lloyd's algorithm (``"lloyd"``) or the Hartigan-Wong algorithm (``"hartigan-wong"``).

        warn:
            Whether a warning should be emitted if the k-means algorithm failed to converge.

        seed:
            Seed to use for random or kmeans++ initialization.
            If provided, this is used to set ``random_seed`` and ``kmeanspp_seed``.

        random_seed:
            Seed to use for random initialization.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``init_method = "random"``.

        kmeanspp_seed:
            Seed to use for kmeans++ initialization.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``init_method = "kmeans++"``.

        var_part_optimize_partition:
            Whether each partition boundary should be optimized to reduce the sum of squares in the child partitions.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``init_method = "var-part"``.

        var_part_size_adjustment:
            Floating-point value between 0 and 1, specifying the adjustment to the cluster size when prioritizing the next cluster to partition.
            Setting this to 0 will ignore the cluster size while setting this to 1 will generally favor larger clusters.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``init_method = "var-part"``.

        lloyd_iterations:
            Maximum number of iterations for the Lloyd algorithm.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``refine_method = "lloyd"``.

        hartigan_wong_iterations:
            Maximum number of iterations for the Hartigan-Wong algorithm.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``refine_method = "hartigan-wong"``.

        hartigan_wong_quick_transfer_iterations:
            Maximum number of quick transfer iterations for the Hartigan-Wong algorithm.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``refine_method = "hartigan-wong"``.

        hartigan_wong_quit_quick_transfer_failure
            Whether to quit the Hartigan-Wong algorithm upon convergence failure during quick transfer iterations.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

            Only used if ``refine_method = "hartigan-wong"``.

        num_threads:
            Number of threads to use.
            If ``None``, the default value from :py:func:`~cluster_kmeans_defaults` is used.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the following entries.

        - ``clusters``: an integer NumPy array containing the cluster assignment for each cell.
          Values are integers in [0, N) where N is the total number of clusters.
        - ``centers``: a double-precision NumPy matrix containing the coordinates of the cluster centroids.
          Dimensions are in the rows while centers are in the columns.
        - ``iterations``: integer specifying the number of refinement iterations that were performed.
        - ``status``: convergence status.
          Any non-zero value indicates a convergence failure though the exact meaning depends on the choice of ``refine_method``.

          - For Lloyd, a value of 2 indicates convergence failure.
          - For Hartigan-Wong, a value of 2 indicates convergence failure in the optimal transfer iterations.
            A value of 4 indicates convergence failure in the quick transfer iterations when ``hartigan_wong_quit_quick_transfer_failure = True``.

    References:
        https://libscran.github.io/kmeans, which describes the various initialization and refinement algorithms in more detail.

    Examples:
        >>> import numpy
        >>> pcs = numpy.random.rand(10, 200)
        >>> import scranpy
        >>> clust = scranpy.cluster_kmeans(pcs, k=3)
        >>> import biocutils
        >>> print(biocutils.table(clust["clusters"]))
    """

    if seed is not None:
        random_seed = seed
        kmeanspp_seed = seed

    if isinstance(x, numpy.ndarray):
        x = numpy.array(x, copy=None, dtype=numpy.float64, order="F")
    else:
        mat = mattress.initialize(x) # hold onto this to avoid premature GC.
        x = mat.ptr

    out = lib.cluster_kmeans(
        x,
        k,
        init_method,
        refine_method,
        random_seed,
        kmeanspp_seed,
        var_part_optimize_partition,
        var_part_size_adjustment,
        lloyd_iterations,
        hartigan_wong_iterations,
        hartigan_wong_quick_transfer_iterations,
        hartigan_wong_quit_quick_transfer_failure,
        num_threads
    )

    if out["status"] != 0 and warn:
        import warnings
        warnings.warn("convergence failure for k-means")

    return biocutils.NamedList.from_dict(out)


def cluster_kmeans_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~cluster_kmeans`.

    Examples:
        >>> import scranpy
        >>> scranpy.cluster_kmeans_defaults()
    """
    return lib.cluster_kmeans_defaults()
