from typing import Optional

import numpy

from . import _lib_scranpy as lib


def choose_highly_variable_genes(
    stats: numpy.ndarray,
    top: Optional[int] = None,
    larger: Optional[bool] = None,
    keep_ties: Optional[bool] = None,
    use_bound: Optional[bool] = None,
    bound: Optional[float] = None
) -> numpy.ndarray:
    """Choose highly variable genes (HVGs), typically based on a variance-related statistic.

    Args:
        stats:
            Array of variances (or a related statistic) across all genes.
            Typically the residuals from :py:func:`~scranpy.model_gene_variances` used here.

        top:
            Number of top genes to retain.
            Note that the actual number of retained genes may not be equal to ``top``, depending on the other options.

        larger:
            Whether larger values of ``stats`` represent more variable genes.
            If true, HVGs are defined from the largest values of ``stats``.
            If ``None``, the default value from :py:func:`~choose_highly_variable_genes` is used.

        keep_ties: 
            Whether to keep ties at the ``top``-th most variable gene.
            This avoids arbitrary breaking of tied values.
            If ``None``, the default value from :py:func:`~choose_highly_variable_genes` is used.

        use_bound:
            Whether to set a lower bound (if ``larger = True``) or upper bound (otherwise) on the HVGs chosen from ``stats``.
            The value of this bound is defined by ``bound``.
            If ``None``, the default value from :py:func:`~choose_highly_variable_genes_default` is used.

        bound:
            The lower bound (if ``larger = True``) or upper bound (otherwise) to be applied to ``stats``.
            Genes are not considered to be HVGs if they do not pass this bound, even if they are within the ``top`` genes.
            If ``None``, the default value from :py:func:`~choose_highly_variable_genes_default` is used.

            Only used if ``use_bound = True``.

    Returns:
        Integer NumPy array containing the indices of genes in ``stats`` that are considered to be highly variable.

    References:
        The ``choose_highly_variable_genes`` function from the `scran_variances <https://libscran.github.io/scran_variances>`_ library,
        which provides the underlying implementation.

    Examples:
        >>> import numpy
        >>> resids = numpy.random.rand(1000)
        >>> import scranpy
        >>> chosen = scranpy.choose_highly_variable_genes(resids, top=100)
        >>> chosen
    """

    if top is not None:
        top = min(top, len(stats)) # protect against top=Inf when casting to 'int' in pybind11.
    if bound is not None and use_bound is None:
        import warnings
        warnings.warn("set 'use_bound=True' to enforce a bound with 'bound='", category=FutureWarning)
        use_bound = True # for back-compatibility.

    local_s = numpy.array(stats, dtype=numpy.float64, copy=None)
    return lib.choose_highly_variable_genes(
        local_s,
        top,
        larger,
        keep_ties,
        use_bound,
        bound
    )


def choose_highly_variable_genes_defaults() -> dict:
    """
    Returns:
        Dictionary of default parameter values for :py:func:`~choose_highly_variable_genes`.

    Examples:
        >>> import scranpy
        >>> scranpy.choose_highly_variable_genes_defaults()
    """
    return lib.choose_highly_variable_genes_defaults()
