from typing import Optional, Sequence, Literal, Tuple, Any

import numpy
import biocutils
import mattress

from . import _lib_scranpy as lib


def run_pca(
    x: Any,
    block: Optional[Sequence] = None, 
    subset: Optional[Sequence] = None,
    number: Optional[int] = None,
    scale: Optional[bool] = None,
    extra_work: Optional[int] = None,
    iterations: Optional[int] = None,
    seed: Optional[int] = None,
    block_weight_policy: Optional[str] = None,
    variable_block_weight: Optional[Tuple] = None,
    center_scores_by_block: Optional[bool] = None,
    realized: Optional[bool] = None,
    num_threads: Optional[int] = None
) -> biocutils.NamedList:
    """
    Run a PCA on the gene-by-cell log-expression matrix to obtain a low-dimensional representation for downstream analyses.

    Args:
        x:
            A matrix-like object where rows correspond to genes or genomic features and columns correspond to cells.
            Typically, the matrix is expected to contain log-expression values, and the rows should be filtered to relevant (e.g., highly variable) genes.

        block:
           Array of length equal to the number of columns of ``x``, containing the block of origin (e.g., batch, sample) for each cell.
           Alternatively ``None``, if all cells are from the same block.

        subset:
           Array containing the row indices of the subset of genes to use in the PCA.
           This is different from just providing ``x[subset,:]`` as all genes will still be reported in the rotation matrix, including those not in the subset.
           Alternatively ``None``, if all genes are to be used.

        number:
            Number of PCs to retain.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

        scale:
            Whether to scale all genes to have the same variance.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

        extra_work:
            Number of extra dimensions for the IRLBA workspace.
            If ``None``, it defaults to ``number``.

        iterations:
            Maximum number of restart iterations for IRLBA.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

        seed:
            Seed for the initial random vector in IRLBA.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

        block_weight_policy:
            Policy to use for weighting different blocks when computing the average for each statistic.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

            Only used if ``block`` is provided.

        variable_block_weight:
            Parameters for variable block weighting.
            This should be a tuple of length 2 where the first and second values are used as the lower and upper bounds, respectively, for the variable weight calculation.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

            Only used if ``block`` is provided and ``block_weight_policy = "variable"``.

        center_scores_by_block:
            Whether to center the PC scores in each block to remove systematic differences.
            This assumes that all blocks have the same subpopulation composition and the inter-block differences are consistent for all cell subpopulations.
            If ``False``, the centroid of all cells is shifted to the origin, and no attempt is made to explicitly remove any differences between blocks.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

            Only used if ``block`` is provided.

        realized:
            Whether to realize ``x`` into an optimal memory layout for IRLBA.
            This speeds up computation at the cost of increased memory usage.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

        num_threads:
            Number of threads to use.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the following entries.

        - ``components``: a double-precision NumPy matrix of principal component (PC) scores.
          Rows are dimensions (i.e., PCs) and columns are cells.
        - ``rotation``: a double-precision NumPy matrix containing the rotation vectors.
          Rows are genes and columns are dimensions (i.e., PCs).
        - ``variance_explained``: a double-precision NumPy array containing the variance explained by each successive PC.
        - ``total_variance``: total variance in the input data.
          Guaranteed to be greater than the sum of ``variance_explained``.
        - ``center``: a double-precision NumPy array containing the mean for each gene across all cells.
          If ``block`` was supplied, this is instead a matrix containing the mean for each gene (column) in each block of cells (row).
        - ``block_ids``: list containing the levels of the blocking factor corresponding to each row of ``center``.
          Only reported if ``block`` was supplied.
        - ``scale``: a double-precision NumPy arrary containing the scaling for each gene. 
          Only reported if ``scale = True`` in the function call. 

    References:
        https://libscran.github.io/scran_pca, which describes the approach in more detail.
        In particular, the documentation for the ``blocked_pca`` function explains the blocking strategy.

    Examples:
        >>> import numpy
        >>> normed = numpy.random.rand(500, 100)
        >>> import scranpy
        >>> res = scranpy.run_pca(normed)
        >>> print(res["variance_explained"] / res["total_variance"])
    """

    if block is not None:
        blocklev, blockind = biocutils.factorize(block, sort_levels=True, dtype=numpy.uint32, fail_missing=True)
        nblocks = len(blocklev)
    else:
        blockind = None
        nblocks = None

    if subset is not None:
        subset = numpy.array(subset, dtype=numpy.dtype("uint32"))

    mat = mattress.initialize(x)
    output = lib.run_pca(
        mat.ptr,
        blockind,
        nblocks,
        subset,
        number,
        scale,
        extra_work,
        iterations,
        seed,
        block_weight_policy,
        variable_block_weight,
        center_scores_by_block,
        realized,
        num_threads
    )

    if block is not None:
        output["block_ids"] = blocklev

    return biocutils.NamedList.from_dict(output)


def run_pca_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~run_pca`.

    Examples:
        >>> import scranpy
        >>> scranpy.run_pca_defaults()
    """
    return lib.run_pca_defaults()
