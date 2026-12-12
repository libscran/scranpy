from typing import Sequence, Optional, Literal, Tuple

import knncolle
import numpy
import biocutils

from . import _lib_scranpy as lib


def scale_by_neighbors(
    x: Sequence,
    num_neighbors: Optional[int] = None,
    block: Optional[Sequence] = None,
    block_weight_policy: Optional[str] = None,
    variable_block_weight: Optional[Tuple] = None,
    num_threads: Optional[int] = None,
    modality_weights: Optional[Sequence] = None,
    nn_parameters: knncolle.Parameters = knncolle.AnnoyParameters()
) -> biocutils.NamedList:
    """
    Scale multiple embeddings (usually derived from different modalities across the same set of cells) so that their within-population variances are comparable.
    Then, combine them into a single embedding matrix for combined downstream analysis.

    Args:
        x: 
            Sequence of of numeric matrices of principal components or other embeddings, one for each modality.
            For each entry, rows are dimensions and columns are cells.
            All entries should have the same number of columns but may have different numbers of rows.

        num_neighbors:
            Number of neighbors to use to define the scaling factor.

        block:
           Array of length equal to the number of columns of ``x``, containing the block of origin (e.g., batch, sample) for each cell.
           Alternatively ``None``, if all cells are from the same block.

        block_weight_policy:
            Policy to use for weighting different blocks when computing the average for each statistic.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

            Only used if ``block`` is provided.

        variable_block_weight:
            Parameters for variable block weighting.
            This should be a tuple of length 2 where the first and second values are used as the lower and upper bounds, respectively, for the variable weight calculation.
            If ``None``, the default value in :py:func:`~run_pca_defaults` is used.

            Only used if ``block`` is provided and ``block_weight_policy = "variable"``.

        num_threads
            Number of threads to use.

        modality_weights:
            Array of length equal to ``x``, specifying the weights to apply to each modality.
            Each value represents a multiplier of the within-population variance of its modality, i.e., larger values increase the contribution of that modality in the combined output matrix.
            The default of ``None`` is equivalent to an all-1 vector, i.e., all modalities are scaled to have the same within-population variance.

        nn_parameters:
            Algorithm for the nearest-neighbor search.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing the following entries.

        - ``scaling``: a double-precision NumPy array containing the scaling factor to be applied to each embedding in ``x``.
        - ``combined``: a double-precision NumPy matrix of scaled and concatenated embeddings.
          This is formed by scaling each embedding in ``x`` by its corresponding entry of ``scaling``, and then concatenating them together by row.
          Each row corresponds to a dimension and each column corresponds to a cell.

    References:
        https://libscran.github.io/mumosa, for the basis and caveats of this approach.

    Examples:
        >>> import numpy
        >>> rna_pcs = numpy.random.rand(25, 200)
        >>> adt_pcs = numpy.random.rand(15, 200)
        >>> other_pcs = numpy.random.rand(10, 200)
        >>> import scranpy
        >>> res = scranpy.scale_by_neighbors([rna_pcs, adt_pcs, other_pcs])
        >>> print(res["scaling"])
    """

    builder, _ = knncolle.define_builder(nn_parameters)

    if block is not None:
        blocklev, blockind = biocutils.factorize(block, fail_missing=True, dtype=numpy.uint32)
        nblocks = len(blocklev)
    else: 
        blockind = None
        nblocks = None 

    embeddings = [] 
    for y in x:
        embeddings.append(numpy.array(y, copy=None, order="F", dtype=numpy.float64))

    scaling = lib.scale_by_neighbors(
        embeddings[0].shape[1],
        embeddings,
        num_neighbors,
        blockind,
        nblocks,
        block_weight_policy,
        variable_block_weight,
        num_threads,
        builder.ptr
    )

    if modality_weights is not None:
        if len(modality_weights) != len(x):
            raise ValueError("'modality_weights' should have the same length as 'x'")
        import math
        for i, w in enumerate(modality_weights):
            scaling[i] *= math.sqrt(w)

    copies = []
    for i, m in enumerate(x):
        copies.append(m * scaling[i])
    combined = numpy.concatenate(copies, axis=0)

    return biocutils.NamedList([scaling, combined], ["scaling", "combined"])


def scale_by_neighbors_defaults() -> dict:
    """
    Returns:
        Dictionary of default values for optional arguments in :py:func:`~scale_by_neighbors`.

    Examples:
        >>> import scranpy
        >>> scranpy.scale_by_neighbors_defaults()
    """
    return lib.scale_by_neighbors_defaults()
