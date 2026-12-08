from typing import Optional, Sequence, Literal

import numpy
import biocutils

from . import _lib_scranpy as lib

__author__ = "ltla, jkanche"
__copyright__ = "ltla, jkanche"
__license__ = "MIT"


def center_size_factors(
    size_factors: numpy.ndarray,
    block: Optional[Sequence] = None,
    mode: Optional[str] = None,
    in_place: bool = False,
) -> numpy.ndarray:
    """
    Center size factors before computing normalized values from the count matrix.
    This ensures that the normalized values are on the same scale as the original counts for easier interpretation.

    Args:
        size_factors:
            Floating-point array containing size factors for all cells.

        block:
            Block assignment for each cell.
            If provided, this should have length equal to the number of cells, where cells have the same value if and only if they are in the same block.
            Defaults to ``None``, where all cells are treated as being part of the same block.

        mode: 
            How to scale size factors across blocks.
            This should be either ``"lowest"``, which will scale all size factors by the lowest per-block average;
            or ``"per-block"``, which will center the size factors in each block separately.
            If ``None``, the default value in :py:func:`~center_size_factors_defaults` is used.

            Only used if ``block`` is provided.

        in_place:
            Whether to modify ``size_factors`` in place.
            If ``False``, a new array is returned.

            Only used if ``size_factors`` is double-precision, otherwise a new array is always returned.

    Returns:
        Double-precision NumPy array containing centered size factors.
        If ``in_place = True``, this is a reference to ``size_factors``.

    References:
        The ``center_size_factors`` and ``center_size_factors_blocked`` functions in the `scran_norm <https://libscran.github.io/scran_norm>`_ C++ library,
        which describes the rationale behind centering.

    Examples:
        >>> import numpy
        >>> sf = numpy.random.rand(100)
        >>> import scranpy
        >>> sf2 = scranpy.center_size_factors(sf)
        >>> sf2.mean()
    """

    if in_place:
        do_copy = None
    else:
        do_copy = True
    local_sf = numpy.array(size_factors, dtype=numpy.float64, copy=do_copy)

    if block is not None:
        blocklev, blockind = biocutils.factorize(block, sort_levels=True, dtype=numpy.uint32, fail_missing=True)
        nblocks = len(blocklev)
    else:
        blockind = None
        nblocks = None

    lib.center_size_factors(
        local_sf, 
        blockind,
        nblocks,
        mode == "lowest"
    )

    return local_sf


def center_size_factors_defaults() -> dict:
    """
    Returns:
        Dictionary of default parameter values for :py:func:`~center_size_factors`.

    Examples:
        >>> import scranpy
        >>> scranpy.center_size_factors_defaults()
    """
    return lib.center_size_factors_defaults()
