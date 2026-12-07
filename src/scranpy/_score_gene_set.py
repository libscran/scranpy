from typing import Any, Sequence, Optional, Literal, Tuple

import mattress
import biocutils
import numpy
import delayedarray

from . import _lib_scranpy as lib
from ._aggregate_across_genes import _sanitize_gene_set


def score_gene_set(
    x: Any,
    set: Sequence,
    row_names: Optional[Sequence] = None,
    rank: int = 1, 
    scale: bool = False,
    block: Optional[Sequence] = None, 
    block_weight_policy: Literal["variable", "equal", "none"] = "variable",
    variable_block_weight: Tuple = (0, 1000),
    extra_work: int = 7,
    iterations: int = 1000,
    seed: int = 5489,
    realized: bool = True,
    num_threads: int =1
) -> biocutils.NamedList:
    """Compute per-cell scores for a gene set, defined as the column sums of a rank-1 approximation to the submatrix for the feature set.
    This uses the same approach implemented in the GSDecon package by Jason Hackney.

    Args:
        x: 
            A matrix-like object where rows correspond to genes or genomic features and columns correspond to cells.
            The matrix is expected to contain log-expression values.

        set:
            Array of integer indices specifying the rows of ``x`` belonging to the gene set.

            Alternatively, an array of strings containing the row names of ``x`` belonging to the gene set.
            If any strings are present, ``row_names`` should also be supplied.

            Alternatively, a sequence of boolean values of length equal to the number of rows, where truthy elements indicate that the corresponding row belongs to the gene set.

        row_names:
            Sequence of strings of length equal to the number of rows of ``x``, containing the name of each gene.
            Duplicate names are allowed but only the first occurrence will be used.
            If ``None``, rows are assumed to be unnamed.

        rank:
            Rank of the approximation.

        scale:
            Whether to scale all genes to have the same variance.

        block:
           Array of length equal to the number of columns of ``x``, containing the block of origin (e.g., batch, sample) for each cell.
           Alternatively ``None``, if all cells are from the same block.

        block_weight_policy:
            Policy to use for weighting different blocks when computing the average for each statistic.
            Only used if ``block`` is provided.

        variable_block_weight:
            Parameters for variable block weighting.
            This should be a tuple of length 2 where the first and second values are used as the lower and upper bounds, respectively, for the variable weight calculation.
            Only used if ``block`` is provided and ``block_weight_policy = "variable"``.

        extra_work:
            Number of extra dimensions for the IRLBA workspace.

        iterations:
            Maximum number of restart iterations for IRLBA.

        seed:
            Seed for the initial random vector in IRLBA.

        realized:
            Whether to realize ``x`` into an optimal memory layout for IRLBA.
            This speeds up computation at the cost of increased memory usage.

        num_threads:
            Number of threads to use.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the following entries.

        - ``scores``: a double-precision NumPy array containing the gene set score for each cell.
        - ``weights``: a double-precision NumPy array containing containing the weight of each gene in ``set``.
          A larger weight indicates that the corresponding gene in ``set`` has more influence on ``scores``.

    References:
        https://libscran.github.io/gsdecon, which describes the approach in more detail.
        In particular, the documentation for the ``compute_blocked`` function explains the blocking strategy.

    Examples: 
        >>> import numpy
        >>> normed = numpy.random.rand(200, 100)
        >>> import scranpy
        >>> res = scranpy.score_gene_set(normed, set=range(20))
        >>> print(res)
    """

    if block is not None:
        blocklev, blockind = biocutils.factorize(block, sort_levels=True, dtype=numpy.uint32, fail_missing=True)
        nblocks = len(blocklev)
    else:
        blockind = None
        nblocks = None

    set = _sanitize_gene_set(set, mapping={}, row_names=row_names, nrow=x.shape[0], weights=None)
    x = delayedarray.DelayedArray(x)[set,:]
    mat = mattress.initialize(x)

    scores, weights = lib.score_gene_set(
        mat.ptr,
        rank,
        blockind,
        nblocks,
        block_weight_policy,
        variable_block_weight,
        scale,
        realized,
        extra_work,
        iterations,
        seed,
        num_threads
    )

    return biocutils.NamedList([scores, weights], ["scores", "weights"])
