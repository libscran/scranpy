from typing import Union, Sequence, Mapping, Optional

import biocutils
import summarizedexperiment

from ._adt_quality_control import *
from . import _utils_se as seutils
from . import _utils_qc as _qcutils
from . import _utils_general as gutils


def quick_adt_qc_se(
    x: summarizedexperiment.SummarizedExperiment,
    subsets: Union[Mapping, Sequence],
    num_threads: int = 1,
    thresholds: Optional[Union[dict, biocutils.NamedList]] = None,
    more_suggest_args: dict = {},
    block: Optional[Sequence] = None,
    assay_type: Union[int, str] = "counts",
    output_prefix: Optional[str] = None, 
    meta_name: Optional[str] = "qc",
    flatten: bool = True
) -> summarizedexperiment.SummarizedExperiment: 
    """
    Quickly compute quality control (QC) metrics, thresholds and filters from ADT data in a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.
    This calls :py:func:`~scranpy.compute_adt_qc_metrics`, :py:func:`~scranpy.suggest_adt_qc_thresholds`, and :py:func:`~scranpy.filter_adt_qc_metrics`.

    Args:
        x:
            A :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` or one of its subclasses.
            Rows correspond to antibody-derived tags (ADTs) and columns correspond to cells.

        subsets:
            List of subsets of control features, passed to :py:func:`~scranpy.compute_adt_qc_metrics`.

        num_threads:
            Number of threads, passed to :py:func:`~scranpy.compute_adt_qc_metrics`.

        thresholds:
            Dictionary or :py:class:`~biocutils.NamedList.NamedList` of pre-defined thresholds for each QC metric.
            This should contain zero, one or more of:

            - ``detected``, a number specifying the lower bound on the number of detected tags. 
            - ``subset_sum``, a dictionary or ``NamedList`` of numbers specifying the upper bound on the sum of counts in each control subset. 

            If any element is missing, it will be filled in using the corresponding value from :py:func:`~scranpy.suggest_adt_qc_thresholds`.
            Additional dictionary keys or list elements with different names will be ignored.

            If ``block`` is provided, the thresholds for each metric may be represented by:

            - A dictionary or a named :py:class:`~biocutils.NamedList`.
              Each dictionary key or element of the ``NamedList`` should be named after a block and specifies the threshold to be used in that block.
              For any block that is not present in this dictionary or ``NamedList``, its threshold will be computed by :py:func:`~scranpy.suggest_adt_qc_thresholds`.
            - A single number, which will be used as the threshold for all blocks.

            If ``None``, thresholds for all metrics are computed by :py:func:`~suggest_adt_qc_thresholds`.

            If ``thresholds`` is a ``NamedList`` with a ``verbatim`` attribute, it will be used verbatim. 
            Thus, it should have the same structure as the return value of :py:func:`~scranpy.suggest_adt_qc_thresholds`.

        more_suggest_args:
            Additional arguments to pass to :py:func:`~scranpy.suggest_adt_qc_thresholds`.

        block:
            Blocking factor specifying the block of origin (e.g., batch, sample) for each cell in ``metrics``.
            If supplied, a separate threshold is computed from the cells in each block.
            Alternatively ``None``, if all cells are from the same block.

        assay_type:
            Index or name of the assay of ``x`` containing the ADT count matrix.

        output_prefix:
            Prefix to add to the column names of the column data containing the output QC statistics.
            If ``None``, no prefix is added.

        meta_name:
            Name of the metadata entry in which to store additional outputs like the filtering thresholds.
            If ``None``, additional outputs are not reported.

        flatten:
            Whether to flatten the subset proportions into separate columns of the column data.
            If ``False``, the subset proportions are stored in a nested :py:class:`~biocframe.BiocFrame.BiocFrame`.

    Returns:
        A copy of ``x`` with additional columns added to its column data.
        Each column contains per-cell values for one of the ADT-related QC metrics, see :py:func:`~scranpy.compute_adt_qc_metrics` for details.
        The suggested thresholds are stored as a list in the metadata.
        The column data also contains a ``keep`` column, specifying which cells are to be retained.

    Examples:
        >>> import scranpy
        >>> sce = scranpy.get_test_adt_data_se().get_alternative_experiment("ADT")
        >>> is_igg = list(y.find("IgG") >= 0 for y in sce.get_row_names())
        >>> sce = scranpy.quick_adt_qc_se(sce, subsets={ "igg": is_igg })
        >>> print(sce.get_column_data()[:,["sum", "detected", "subset_sum_igg"]])
        >>> print(sce.get_metadata()["qc"]["thresholds"])
        >>> import biocutils 
        >>> print(biocutils.table(sce.get_column_data()["keep"]))
    """

    metrics = compute_adt_qc_metrics(x.get_assay(assay_type), subsets, row_names=x.get_row_names(), num_threads=num_threads)

    if not hasattr(thresholds, "verbatim"):
        defaults = suggest_adt_qc_thresholds(metrics, block=block, **more_suggest_args)
        thresholds = _qcutils._reconcile_thresholds(defaults, thresholds)

    keep = filter_adt_qc_metrics(thresholds, metrics, block=block)

    df = format_compute_adt_qc_metrics_result(metrics, flatten=flatten)
    df.set_column("keep", keep, in_place=True)
    if output_prefix is not None:
        df.set_column_names([output_prefix + n for n in df.get_column_names()], in_place=True)

    x = x.set_column_data(biocutils.combine_columns(x.get_column_data(), df))
    if meta_name is not None:
        new_meta = x.get_metadata().set_value(meta_name, { "thresholds": thresholds })
        x = x.set_metadata(new_meta)

    return x


def format_compute_adt_qc_metrics_result(df: biocframe.BiocFrame, flatten: bool = True) -> biocframe.BiocFrame:
    """
    Pretty-format the results of :py:func:`~scranpy.compute_adt_qc_metrics`.

    Args:
        df:
            Result of :py:func:`~scranpy.compute_adt_qc_metrics`.

        flatten:
            Whether to flatten the nested ``BiocFrame`` of subset sums.

    Returns:
        A ``BiocFrame`` containing per-cell QC statistics.
        If ``flatten = True``, the subset sums are stored as top-level columns with name ``subset_sum_<SUBSET>`` where ``<SUBSET>`` is the name of the subset.

    Examples:
        >>> import scranpy
        >>> sce = scranpy.get_test_adt_data_se().get_alternative_experiment("ADT")
        >>> is_igg = list(y.find("IgG") >= 0 for y in sce.get_row_names())
        >>> qc = scranpy.compute_adt_qc_metrics(sce.get_assay(0), subsets={ "igg": is_igg })
        >>> print(scranpy.format_compute_adt_qc_metrics_result(qc))
    """

    if not flatten:
        return df

    field = "subset_sum"
    values = df.get_column(field)
    values = values.set_column_names([field + "_" + n for n in values.get_column_names()])
    return biocutils.combine_columns(df.remove_column(field), values)
