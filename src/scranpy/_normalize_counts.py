from typing import Sequence, Any, Union, Optional

import delayedarray
import mattress
import numpy

from . import _lib_scranpy as lib

__author__ = "ltla, jkanche"
__copyright__ = "ltla, jkanche"
__license__ = "MIT"


def normalize_counts(
    x: Any,
    size_factors: Sequence,
    log: Optional[bool] = None,
    pseudo_count: Optional[float] = None,
    log_base: Optional[float] = None,
    preserve_sparsity: Optional[bool] = None,
    delayed: bool = True
) -> Union[delayedarray.DelayedArray, mattress.InitializedMatrix]:
    """
    Create a matrix of (log-transformed) normalized expression values.
    The normalization removes uninteresting per-cell differences due to sequencing efficiency and library size.
    The log-transformation ensures that any differences represent log-fold changes in downstream analysis steps; such relative changes in expression are more relevant than absolute changes.

    Args:
        x:
            Matrix-like object containing cells in columns and features in rows, typically with count data.

            Alternatively, a :py:class:`~mattress.InitializedMatrix.InitializedMatrix` representing a count matrix, typically created by :py:func:`~mattress.initialize.initialize`.

        size_factors:
            Size factor for each cell. This should have length equal to the number of columns in ``x``.
    
        log: 
            Whether log-transformation should be performed.
            If ``None``, the default value from :py:func:`~normalize_counts_defaults` is used.

        pseudo_count:
            Positive pseudo-count to add before log-transformation.
            If ``None``, the default value from :py:func:`~normalize_counts_defaults` is used.

            Ignored if ``log = False``.

        log_base:
            Base of the log-transformation.
            If ``None``, the default value from :py:func:`~normalize_counts_defaults` is used.

            Ignored if ``log = False``.

        preserve_sparsity:
            Whether to preserve sparsity when ``pseudo_count != 1``.
            If ``True``, users should manually add ``log(pseudo_count, log_base)`` to the returned matrix to obtain the desired log-transformed expression values.
            If ``None``, the default value from :py:func:`~normalize_counts_defaults` is used.

            Ignored if ``log = False`` or ``pseudo_count = 1``.

        delayed:
            Whether operations on a matrix-like ``x`` should be delayed.
            This improves memory efficiency at the cost of some speed in downstream operations.

    Returns:
        If ``x`` is a matrix-like object and ``delayed = True``, a :py:class:`~delayedarray.DelayedArray.DelayedArray` is returned containing the (log-transformed) normalized expression matrix.
        If ``delayed = False``, the type of the (log-)normalized matrix will depend on the operations applied to ``x``.

        If ``x`` is an ``InitializedMatrix``, a new ``InitializedMatrix`` is returned containing the normalized expression matrix.

    References:
        The ``normalize_counts`` function in the `scran_norm <https://libscran.github.io/scran_norm>`_ C++ library, for the rationale behind normalization and log-transformation.

    Examples:
        >>> import numpy
        >>> counts = numpy.random.poisson(lam=2, size=1000).reshape(50, 20)
        >>> import scranpy
        >>> sf = scranpy.center_size_factors(counts.sum(axis=0))
        >>> normed = scranpy.normalize_counts(counts, sf)
        >>> print(normed)
    """

    size_factors = numpy.array(size_factors, dtype=numpy.float64, copy=None)

    if isinstance(x, mattress.InitializedMatrix):
        return mattress.InitializedMatrix(
            lib.normalize_counts(
                x.ptr,
                size_factors,
                log,
                pseudo_count,
                log_base,
                preserve_sparsity
            )
        )

    defs = normalize_counts_defaults()
    if log is None:
        log = defs["log"]
    if log_base is None:
        log_base = defs["log_base"]
    if pseudo_count is None:
        pseudo_count = defs["pseudo_count"]
    if preserve_sparsity is None:
        preserve_sparsity = defs["preserve_sparsity"]

    if log and pseudo_count != 1 and preserve_sparsity:
        size_factors = size_factors * pseudo_count # don't use *= as this might modify in place.
        pseudo_count = 1

    if delayed:
        x = delayedarray.DelayedArray(x)

    normalized = x / size_factors
    if not log:
        return normalized

    if pseudo_count == 1:
        return numpy.log1p(normalized) / numpy.log(log_base)

    return numpy.log(normalized + pseudo_count) / numpy.log(log_base)


def normalize_counts_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~normalize_counts`.

    Examples:
        >>> import scranpy
        >>> scranpy.normalize_counts_defaults()
    """
    return lib.normalize_counts_defaults()

