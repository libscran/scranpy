from typing import Optional
import numpy

from . import _lib_scranpy as lib


def sanitize_size_factors(
    size_factors: numpy.ndarray,
    handle_zero: Optional[str] = None,
    handle_negative: Optional[str] = None,
    handle_infinite: Optional[str] = None,
    handle_nan: Optional[str] = None,
    in_place: bool = False
) -> numpy.ndarray:
    """
    Sanitize invalid size factors, i.e., zero, negative, infinite or NaNs.

    Args:
        size_factors:
            Floating-point array containing size factors for all cells.

        handle_zero:
            How to handle size factors of zero.
            This should be one of:

            - `"sanitize"`: zero size factors are replaced with the lowest positive factor in ``size_factors``.
              This ensures that the normalized values will be large to reflect the extremity of the scaling, but still finite for sensible downstream processing.
            - `"error": an error is raised upon encountering a size factor of zero.
            - `"ignore"`: no action is taken.

            If ``None``, the default value in :py:func:`~sanitize_size_factors_defaults` is used.

        handle_negative:
            How to handle negative size factors.
            This should be one of:

            - `"sanitize"`: negative size factors are replaced with the lowest positive factor in \code{size.factors}.
              This ensures that the normalized values will be large to reflect the extremity of the scaling, but still finite for sensible downstream processing. 
            - `"error"`: an error is raised upon encountering a negative size factor. 
            - `"ignore"`: no action is taken.
             
            If ``None``, the default value in :py:func:`~sanitize_size_factors_defaults` is used.

        handle_infinite:
            How to handle infinite size factors.
            This should be one of:

            - `"sanitize"`: infinite size factors are replaced with the largest positive factor in \code{size.factors}.
              This ensures that any normalized values will be, at least, finite; the choice of a relatively large replacement value reflects the extremity of the scaling.
            - `"error"`: an error is raised upon encountering an infinite size factor. 
            - `"ignore"`: no action is taken.

            If ``None``, the default value in :py:func:`~sanitize_size_factors_defaults` is used.

        handle_nan:
            How to handle NaN size factors.
            This should be one of:

            - `"sanitize"`: NaN size factors are replaced with unity, e.g., scaling normalization is a no-op.
            - `"error"`: an error is raised upon encountering an NaN size factor. 
            - `"ignore"`: no action is taken.

            If ``None``, the default value in :py:func:`~sanitize_size_factors_defaults` is used.

        in_place:
            Whether to modify ``size_factors`` in place.
            If ``False``, a new array is returned.
            This argument only used if ``size_factors`` is double-precision, otherwise a new array is always returned.

    Returns:
        Double-precision NumPy array containing sanitized size factors.
        If ``in_place = True``, this is a reference to ``size_factors``.

    References:
        The ``sanitize_size_factors`` function in the `scran_norm <https://libscran.github.io/scran_norm>`_ C++ library, which provides the underlying implementation.

    Examples:
        >>> import numpy
        >>> sf = numpy.random.rand(1000)
        >>> sf[:4] = [0, -1, numpy.inf, numpy.nan]
        >>> import scranpy
        >>> san = scranpy.sanitize_size_factors(sf)
        >>> san[:4]
    """

    local_sf = numpy.array(size_factors, dtype=numpy.float64, copy=not in_place)
    lib.sanitize_size_factors(
        local_sf,
        handle_zero,
        handle_negative,
        handle_infinite,
        handle_nan
    )
    return local_sf


def sanitize_size_factors_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~sanitize_size_factors`.

    Examples:
        >>> import scranpy
        >>> scranpy.sanitize_size_factors_defaults()
    """
    return lib.sanitize_size_factors_defaults()
