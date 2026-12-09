from typing import Optional, Any, Sequence, Literal, Tuple

import biocutils
import mattress
import biocframe
import numpy

from . import _lib_scranpy as lib


def model_gene_variances(
    x: Any,
    block: Optional[Sequence] = None,
    block_average_policy: Optional[str] = None,
    block_weight_policy: Optional[str] = None,
    variable_block_weight: Optional[Tuple] = None,
    block_quantile: Optional[float] = None,
    mean_filter: Optional[bool] = None,
    min_mean: Optional[float] = None,
    transform: Optional[bool] = None,
    span: Optional[float] = None,
    use_min_width: Optional[bool] = None,
    min_width: Optional[float] = None,
    min_window_count: Optional[int] = None,
    num_threads: Optional[int] = None
) -> biocframe.BiocFrame:
    """
    Compute the variance in (log-)expression values for each gene, and model the trend in the variances with respect to the mean.

    Args:
        x:
            A matrix-like object where rows correspond to genes or genomic features and columns correspond to cells.
            It is typically expected to contain log-expression values, e.g., from :py:func:`~scranpy.normalize_counts`.

        block:
            Array of length equal to the number of columns of ``x``, containing the block of origin (e.g., batch, sample) for each cell.
            Alternatively ``None``, if all cells are from the same block.

        block_average_policy:
            Policy for averaging statistics across blocks.
            This can either use the ``"mean"`` (default) or ``"quantile"``.
            If ``None``, the default value from :py:func:`~model_gene_variances_defaults` is used.

            Only used if ``block`` is provided. 

        block_weight_policy:
            Policy for weighting different blocks when computing the weighted mean across blocks for each statistic.
            This should be one of ``"variable"``, ``"equal"`` or ``"none"``.
            If ``None``, the default value from :py:func:`~model_gene_variances_defaults` is used.

            Only used if ``block`` is provided and ``block_average_policy = "mean"``.

        variable_block_weight:
            Parameters for variable block weighting.
            This should be a tuple of length 2 where the first and second values are used as the lower and upper bounds, respectively, for the variable weight calculation.
            If ``None``, the default value from :py:func:`~model_gene_variances_defaults` is used.

            Only used if ``block`` is provided, ``block_average_policy = "mean"``, and ``block_weight_policy = "variable"``.

        block_quantile:
            Probability for computing the quantile across blocks.
            Defaults to 0.5, i.e., the median of per-block statistics.
            If ``None``, the default value from :py:func:`~model_gene_variances_defaults` is used.

            Only used if ``block`` is provided and ``block_average_policy = "quantile"``.

        mean_filter:
            Whether to filter on the means before trend fitting,
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        min_mean:
            The minimum mean of genes to use in trend fitting,
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        transform:
            Whether a quarter-root transformation should be applied before trend fitting,
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        span:
            Span of the LOWESS smoother for trend fitting,
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        use_min_width:
            Whether a minimum width constraint should be applied during trend fitting,
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        min_width:
            Minimum width of the smoothing window for trend fitting,
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        min_window_count:
            Minimum number of observations in each smoothing window for trend fitting, 
            see the argument of the same name in :py:func:`~scranpy.fit_variance_trend`.

        num_threads:
            Number of threads to use.
            If ``None``, the default value from :py:func:`~model_gene_variances_defaults` is used.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing ``statistics``.
        This is a :py:class:`~biocframe.BiocFrame.BiocFrame` with one row per gene and the following columns:

        - ``mean``: a double-precision NumPy array containing the mean (log-)expression for each gene.
        - ``variance``: a double-precision NumPy array containing the mean (log-)expression for each gene.
        - ``fitted``: a double-precision NumPy array containing the fitted value of the mean-variance trend for each gene.
        - ``residual``: a double-precision NumPy array containing the residual from the mean-variance trend for each gene.

        If ``block`` is supplied, the ``NamedList`` will also contain:

        - ``per_block``: a :py:class:`~biocutils.NamedList.NamedList` containing the per-block statistics.
          Each entry is a ``BiocFrame`` that contains the ``mean``, ``variance``, ``fitted`` and ``residual`` for each block.
        - ``block_ids``: a list containing the identities of the blocks.
          This corresponds to the entries of ``per_block``.

    References:
        The ``model_gene_variances`` function in the `scran_variances <https://libscran.github.io/scran_variances>`_ C++ library. 

    Examples:
        >>> import numpy
        >>> # mock up some log-normalized data with an interesting mean-variance relationship.
        >>> mu = numpy.random.rand(200) * 5
        >>> normed = numpy.ndarray((200, 10))
        >>> for c in range(10):
        >>>     normed[:,c] = numpy.log1p(numpy.random.poisson(lam=mu, size=200)) / numpy.log(2)
        >>> 
        >>> import scranpy
        >>> res = scranpy.model_gene_variances(normed)
        >>> print(res["statistics"])
    """

    if block is not None:
        blocklev, blockind = biocutils.factorize(block, sort_levels=True, dtype=numpy.uint32, fail_missing=True)
        nblocks = len(blocklev)
    else:
        blockind = None
        nblocks = None 

    ptr = mattress.initialize(x)
    res = lib.model_gene_variances(
        ptr.ptr,
        blockind,
        nblocks,
        block_average_policy,
        block_weight_policy,
        variable_block_weight,
        block_quantile,
        mean_filter,
        min_mean,
        transform,
        span,
        use_min_width,
        min_width,
        min_window_count,
        num_threads
    )

    output = biocutils.NamedList([ biocframe.BiocFrame(res["statistics"]) ], [ "statistics" ])

    if block is not None:
        pb = biocutils.NamedList()
        for b, binfo in enumerate(res["per_block"]):
            bdf = biocframe.BiocFrame({ "mean": binfo[0], "variance": binfo[1], "fitted": binfo[2], "residual": binfo[3] })
            pb[str(blocklev[b])] = bdf
        output["per_block"] = pb
        output["block_ids"] = blocklev

    return output


def model_gene_variances_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~model_gene_variances`.

    Examples:
        >>> import scranpy
        >>> scranpy.model_gene_variances_defaults()
    """
    return lib.model_gene_variances_defaults()
