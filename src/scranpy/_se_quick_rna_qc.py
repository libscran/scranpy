from typing import Union, Sequence, Mapping, Optional

import biocutils
import summarizedexperiment

from ._rna_quality_control import *
from . import _utils_se as _seutils
from . import _utils_qc as _qcutils


def compute_rna_qc_metrics_with_altexps(
    x: summarizedexperiment.SummarizedExperiment,
    subsets: Union[Mapping, Sequence],
    altexp_proportions: Optional[Union[str, int, dict, Sequence, biocutils.NamedList]] = None,
    num_threads: int = 1,
    assay_type: Union[int, str] = "counts"
) -> biocutils.NamedList:
    """
    Compute RNA-related QC metrics for the main and alternative experiments of a :py:class:`~singlecellexperiment.SingleCellExperiment.SingleCellExperiment`.
    This calls :py:func:`~scranpy.compute_rna_qc_metrics` on each experiment.

    Args:
        x:
            A :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` object or one of its subclasses.
            Rows correspond to genes and columns correspond to cells.

        subsets:
            List of subsets of control genes, passed to :py:func:`~scranpy.compute_rna_qc_metrics` for the main experiment.

        altexp_proportions:
            Indices or names of alternative experiments for which to compute QC metrics.
            This is typically used to refer to alternative experiments holding spike-in data.
            An additional proportion is computed for each alternative experiment relative to the main experiment, 
            i.e., X/(X+Y) where X is the alternative experiment's total and Y is the main experiment's total.
            These proportions will be used for filtering in the same manner as the proportions computed from ``subsets``.

            If a list or unnamed :py:class:`~biocutils.NamedList.NamedList` is supplied,
            it should contain the indices/names of alternative experiments for which to compute QC metrics.
            The assay to use from each alternative experiment is determined by ``assay_type``.

            If a string or integer is supplied, it is assumed to be a name/index of one alternative experiment for which to compute QC metrics.
            Again, the assay to use from each alternative experiment is determined by ``assay_type``.

            If a dictionary or named :py:class:`~biocutils.NamedList.NamedList` is supplied,
            each key is a string specifying the name of an alternative experiment for which to compute QC metrics,
            while each value is an integer/string specifying the index/name of the assay to use from that experiment.

            This option is only relevant if ``x`` is a :py:class:`~singlecellexperiment.SingleCellExperiment.SingleCellExperiment`.

        num_threads:
            Number of threads, passed to :py:func:`~scranpy.compute_rna_qc_metrics`.

        assay_type:
            Index or name of the assay of ``x`` containing the ADT count matrix.

    Returns:
        A :py:class:`~biocutils.NamedList.NamedList` containing:

        - ``main``: a :py:class:`~biocframe.BiocFrame.BiocFrame` containing QC statistics for the main experiment,
          see :py:func:`~scranpy.compute_rna_qc_metrics` for details.
          The proportion of counts for each alternative experiment in ``altexp_proportions`` is stored in the ``subset_proportions`` column.
        - ``altexps``: a ``NamedList`` with one entry per alternative experiment listed in ``altexp_proportions``.
          Each entry is named after its corresponding alternative experiment and is a ``BiocFrame`` of QC statistics for that experiment.

    Examples:
        >>> import scranpy
        >>> sce = scranpy.get_test_rna_data_se()
        >>> is_mito = list(y.startswith("mt-") for y in sce.get_row_names())
        >>> res = scranpy.compute_rna_qc_metrics_with_altexps(sce, subsets={ "mito": is_mito }, altexp_proportions="ERCC")
        >>> print(res["main"])
        >>> print(res["main"]["subset_proportion"])
        >>> print(res["altexps"][0])
    """

    metrics = compute_rna_qc_metrics(x.get_assay(assay_type), subsets, row_names=x.get_row_names(), num_threads=num_threads)

    altexp_collected = biocutils.NamedList()
    if altexp_proportions is not None:
        altexp_proportions = _seutils.sanitize_altexp_assays(altexp_proportions, x.get_alternative_experiment_names(), default_assay_type=assay_type)
        total_sum = metrics["sum"]

        for ae_name, ae_assay_type in altexp_proportions.items():
            ae_se = x.get_alternative_experiment(ae_name)
            ae_assay = ae_se.get_assay(ae_assay_type)
            ae_metrics = compute_rna_qc_metrics(ae_assay, subsets=[], row_names=ae_se.get_row_names(), num_threads=num_threads)
            altexp_collected[ae_name] = ae_metrics
            ae_sum = ae_metrics["sum"]
            metrics["subset_proportion"].set_column(ae_name, ae_sum / (total_sum + ae_sum), in_place=True)

    return biocutils.NamedList([metrics, altexp_collected], ["main", "altexps"])


def quick_rna_qc_se(
    x: summarizedexperiment.SummarizedExperiment,
    subsets: Union[Mapping, Sequence],
    altexp_proportions: Optional[Union[str, int, dict, Sequence, biocutils.NamedList]] = None,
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
    Quickly compute quality control (QC) metrics, thresholds and filters from RNA data in a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.
    This calls :py:func:`~scranpy.compute_rna_qc_metrics`, :py:func:`~scranpy.suggest_rna_qc_thresholds`, and :py:func:`~scranpy.filter_rna_qc_metrics`.

    Args:
        x:
            A :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` or one of its subclasses.
            Rows correspond to genes and columns correspond to cells.

        subsets:
            List of subsets of control genes, passed to :py:func:`~compute_rna_qc_metrics_with_altexps`.

        altexp_proportions:
            Indices or names of alternative experiments for which to compute QC metrics, see :py:func:`~compute_rna_qc_metrics_with_altexps` for details.

        num_threads:
            Number of threads, passed to :py:func:`~compute_rna_qc_metrics_with_altexps`.

        thresholds:
            Dictionary or named :py:class:`~biocutils.NamedList` containing pre-defined thresholds for each QC metric.
            This should contain zero, one or more of:

            - ``sum``, a number specifying the lower bound on the sum.
            - ``detected``, a number specifying the lower bound on the number of detected genes. 
            - ``subset_proportion``, a dictionary or ``NamedList`` of numbers containing the upper bound on the proportion of counts in each feature subset. 
              Each entry should be named after its subset in ``subsets`` and specifies the threshold for that subset.

            If any element is missing, it will be filled in using the corresponding value from :py:func:`~scranpy.suggest_rna_qc_thresholds`.
            Additional dictionary keys or list elements with different names will be ignored.

            If ``block`` is provided, the thresholds for each metric may be represented by:

            - A dictionary or a named :py:class:`~biocutils.NamedList`.
              Each dictionary key or element of the ``NamedList`` should be named after a block and specifies the threshold to be used in that block.
              For any block that is not present in this dictionary or ``NamedList``, its threshold will be computed by :py:func:`~scranpy.suggest_rna_qc_thresholds`.
            - A single number, which will be used as the threshold for all blocks.

            If ``None``, thresholds for all metrics are computed by :py:func:`~suggest_rna_qc_thresholds`.

            If ``thresholds`` is a ``NamedList`` with a ``verbatim`` attribute, it will be used verbatim. 
            Thus, it should have the same structure as the return value of :py:func:`~scranpy.suggest_rna_qc_thresholds`.

        more_suggest_args:
            Additional arguments to pass to :py:func:`~scranpy.suggest_rna_qc_thresholds`.

        block:
            Blocking factor specifying the block of origin (e.g., batch, sample) for each cell in ``metrics``.
            If supplied, a separate threshold is computed from the cells in each block.
            Alternatively ``None``, if all cells are from the same block.

        assay_type:
            Index or name of the assay of ``x`` containing the RNA count matrix.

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
        Each column contains per-cell values for one of the RNA-related QC metrics, see :py:func:`~scranpy.compute_rna_qc_metrics` for details.
        The suggested thresholds are stored as a list in the metadata.
        The column data also contains a ``keep`` column, specifying which cells are to be retained.

    Examples:
        >>> import scranpy
        >>> sce = scranpy.get_test_rna_data_se()
        >>> is_mito = list(y.startswith("mt-") for y in sce.get_row_names())
        >>> sce = scranpy.quick_rna_qc_se(sce, subsets={ "mito": is_mito })
        >>> print(sce.get_column_data()[:,["sum", "detected", "subset_proportion_mito"]])
        >>> print(sce.get_metadata()["qc"]["thresholds"])
        >>> import biocutils
        >>> print(biocutils.table(sce.get_column_data()["keep"]))
        >>> 
        >>> # Computing spike-in proportions, if available.
        >>> sce = scranpy.get_test_rna_data_se()
        >>> sce = scranpy.quick_rna_qc_se(sce, subsets={ "mito": is_mito }, altexp_proportions=["ERCC"])
        >>> print(sce.get_column_data()[:,["sum", "detected", "subset_proportion_mito", "subset_proportion_ERCC"]])
        >>> print(sce.get_alternative_experiment("ERCC").get_column_data()[:,["sum", "detected"]])
    """

    metrics = compute_rna_qc_metrics_with_altexps(x, subsets, altexp_proportions=altexp_proportions, num_threads=num_threads, assay_type=assay_type)
    main_metrics = metrics["main"]

    if not hasattr(thresholds, "verbatim"):
        defaults = suggest_rna_qc_thresholds(main_metrics, block=block, **more_suggest_args)
        thresholds = _qcutils._reconcile_thresholds(defaults, thresholds)

    keep = filter_rna_qc_metrics(thresholds, main_metrics, block=block)

    df = format_compute_rna_qc_metrics_result(main_metrics, flatten=flatten)
    df.set_column("keep", keep, in_place=True)
    if output_prefix is not None:
        df.set_column_names([output_prefix + n for n in df.get_column_names()], in_place=True)
    x = x.set_column_data(biocutils.combine_columns(x.get_column_data(), df))

    ae_metrics = metrics["altexps"]
    if len(ae_metrics) > 0:
        for ae_name in ae_metrics.get_names():
            ae_df = format_compute_rna_qc_metrics_result(ae_metrics[ae_name], flatten=flatten)
            if output_prefix is not None:
                ae_df.set_column_names([output_prefix + n for n in ae_df.get_column_names()], in_place=True)
            ae_se = x.get_alternative_experiment(ae_name)
            ae_se = ae_se.set_column_data(biocutils.combine_columns(ae_se.get_column_data(), ae_df))
            x = x.set_alternative_experiment(ae_name, ae_se)

    if meta_name is not None:
        new_meta = x.get_metadata().set_value(meta_name, { "thresholds": thresholds })
        x = x.set_metadata(new_meta)

    return x


def format_compute_rna_qc_metrics_result(df: biocframe.BiocFrame, flatten: bool = True) -> biocframe.BiocFrame:
    """
    Pretty-format the results of :py:func:`~scranpy.compute_rna_qc_metrics`.

    Args:
        df:
            Result of :py:func:`~scranpy.compute_rna_qc_metrics`.

        flatten:
            Whether to flatten the nested ``BiocFrame`` of subset proportions.

    Returns:
        A ``BiocFrame`` containing per-cell QC statistics.
        If ``flatten = True``, the subset proportions are stored as top-level columns with name ``subset_proportion_<SUBSET>`` where ``<SUBSET>`` is the name of the subset.

    Examples:
        >>> import scranpy
        >>> sce = scranpy.get_test_rna_data_se()
        >>> is_mito = list(y.startswith("mt-") for y in sce.get_row_names())
        >>> qc = scranpy.compute_rna_qc_metrics(sce.get_assay(0), subsets={ "mito": is_mito })
        >>> print(scranpy.format_compute_rna_qc_metrics_result(qc))
    """

    if not flatten:
        return df

    field = "subset_proportion"
    values = df.get_column(field)
    values = values.set_column_names([field + "_" + n for n in values.get_column_names()])
    return biocutils.combine_columns(df.remove_column(field), values)
