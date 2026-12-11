from typing import Optional
import numpy

from . import _lib_scranpy as lib


def choose_pseudo_count(
    size_factors: numpy.ndarray,
    quantile: Optional[float] = None, 
    max_bias: Optional[float] = None,
    min_value: Optional[float] = None 
) -> float:
    """
    Choose a suitable pseudo-count to control the bias introduced by log-transformation of normalized counts.

    Args:
        size_factors:
            Floating-point array of size factors for all cells.

        quantile:
            Quantile to use for defining extreme size factors.
            If ``None``, the default value from :py:func:`~choose_pseudo_count_defaults` is used.

        max_bias:
            Maximum allowed bias in the log-fold changes between cells.
            If ``None``, the default value from :py:func:`~choose_pseudo_count_defaults` is used.

        min_value: 
            Minimum value for the pseudo-count.
            If ``None``, the default value from :py:func:`~choose_pseudo_count_defaults` is used.

    Returns:
        Choice of pseudo-count, for use in :py:func:`~scranpy.normalize_counts`.

    References:
        The ``choose_pseudo_count`` function in the `scran_norm <https://libscran.github.io/scran_norm>`_ C++ library, which describes the rationale behind the choice of pseudo-count.

    Examples:
        >>> import numpy
        >>> sf = numpy.random.rand(1000)
        >>> import scranpy
        >>> sf = scranpy.center_size_factors(sf)
        >>> pseudo = scranpy.choose_pseudo_count(sf)
        >>> print(pseudo)
    """

    local_sf = numpy.array(size_factors, dtype=numpy.float64, copy=None)
    return lib.choose_pseudo_count(local_sf, quantile, max_bias, min_value)


def choose_pseudo_count_defaults() -> dict:
    """
    Returns:
        Dictionary of default parameter values to use in :py:func:`~choose_pseudo_count`.

    Examples:
        >>> import scranpy
        >>> scranpy.choose_pseudo_count_defaults()
    """
    return lib.choose_pseudo_count_defaults()
