from typing import Optional
import numpy
import biocutils

from . import _lib_scranpy as lib


def fit_variance_trend(
    mean: numpy.ndarray,
    variance: numpy.ndarray,
    mean_filter: Optional[bool] = None,
    min_mean: Optional[float] = None,
    transform: Optional[bool] = None,
    span: Optional[float] = None,
    use_min_width: Optional[bool] = None,
    min_width: Optional[float] = None,
    min_window_count: Optional[int] = None,
    num_threads: Optional[int] = None
) -> biocutils.NamedList:
    """
    Fit a trend to the per-gene variances with respect to the mean.

    Args:
        mean:
            Array containing the mean (log-)expression for each gene.

        variance:
            Array containing the variance in the (log-)expression for each gene.
            This should have length equal to ``mean``.

        mean_filter:
            Whether to filter on the means before trend fitting.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

        min_mean:
            The minimum mean of genes to use in trend fitting.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

            Only used if ``mean_filter = True``.

        transform:
            Whether a quarter-root transformation should be applied before trend fitting.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

        span:
            Span of the LOWESS smoother.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

            Ignored if ``use_min_width = True``.

        use_min_width:
            Whether a minimum width constraint should be applied to the LOWESS smoother.
            This is useful to avoid overfitting in high-density intervals.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

        min_width:
            Minimum width of the window to use when ``use_min_width = True``.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

        min_window_count:
            Minimum number of observations in each window.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

            Only used if ``use_min_width = True``.

        num_threads:
            Number of threads to use.
            If ``None``, the default value from :py:func:`~fit_variance_trend_defaults` is used.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the following entries.

        - ``fitted``: a double-precision NumPy array of length equal to ``mean``, containing the fitted value of the trend for each gene.
        - ``residual``: a double-precision NumPy array of length equal to ``mean``, containing the residual from the trend for each gene.

    References:
        The ``fit_variance_trend`` function in the `scran_variances <https://libscran.github.io/scran_variances>`_ C++ library, for the underlying implementation.

    Examples:
        >>> import numpy
        >>> # Mock up a typical mean-variance relationship for count data.
        >>> mean = numpy.random.exponential(size=1000)
        >>> variance = mean / (1 + mean**2) * 2**(numpy.random.normal(size=len(mean)) / 10)
        >>> 
        >>> import scranpy
        >>> fit = scranpy.fit_variance_trend(mean, variance)
        >>> print(fit["fitted"])
        >>> print(fit["residual"])
    """

    local_m = numpy.array(mean, dtype=numpy.float64, copy=None)
    local_v = numpy.array(variance, dtype=numpy.float64, copy=None)
    out = lib.fit_variance_trend(
        local_m,
        local_v,
        mean_filter,
        min_mean,
        transform,
        span,
        use_min_width,
        min_width,
        min_window_count,
        num_threads
    )

    return biocutils.NamedList.from_dict(out);


def fit_variance_trend_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~fit_variance_trend`.

    Examples:
        >>> import scranpy
        >>> scranpy.fit_variance_trend_defaults()
    """
    return lib.fit_variance_trend_defaults()
