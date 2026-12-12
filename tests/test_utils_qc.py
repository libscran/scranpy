import numpy
import pytest
import biocutils
import scranpy._utils_qc as qcutils


def test_to_logical_slice():
    out = qcutils._to_logical(slice(5, 8), 10, cached_mapping={}, row_names=None)
    assert (out == numpy.array([False] * 5 + [True] * 3 + [False] * 2)).all()

    out = qcutils._to_logical(range(0, 5), 10, cached_mapping={}, row_names=None)
    assert (out == numpy.array([True] * 5 + [False] * 5)).all()


def test_to_logical_numpy():
    y = numpy.array([False, True, False, True])
    out = qcutils._to_logical(y, 4, cached_mapping={}, row_names=None)
    assert (out == y).all()
    with pytest.raises(Exception, match="length of 'selection'"):
        out = qcutils._to_logical(y, 5, cached_mapping={}, row_names=None)

    y = numpy.array([2, 4, 8, 0, 6])
    out = qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)
    assert (out == numpy.array([True, False] * 5)).all()

    out = qcutils._to_logical([], 10, cached_mapping={}, row_names=None)
    assert len(out) == 10
    assert not out.any()

    # Works with NumPy strings.
    y = numpy.array(["GENE_1", "GENE_3", "GENE_5", "GENE_7", "GENE_9"])
    with pytest.raises(Exception, match="mapping names"):
        qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)

    mapping = {}
    names = ["GENE_" + str(i) for i in range(10)]
    out = qcutils._to_logical(y, 10, cached_mapping=mapping, row_names=names)
    assert (out == numpy.array([False, True] * 5)).all()
    assert "realized" in mapping

    y2 = numpy.array(["FOO"] + list(y) + ["BAR"]) # just ignores missing names.
    out2 = qcutils._to_logical(y2, 10, cached_mapping=mapping, row_names=names)
    assert (out == out2).all()


def test_to_logical_bool_list():
    y = [True, False] * 5
    out = qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)
    assert (out == numpy.array([True, False] * 5)).all()

    y = [True, 1, 2]
    with pytest.raises(Exception, match="should only contain"):
        qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)
    y = [True]
    with pytest.raises(Exception, match="length of 'selection'"):
        qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)

    y2 = [numpy.bool(True), numpy.bool(False)] * 5 # still works with a list of NumPy scalars.
    out2 = qcutils._to_logical(y2, 10, cached_mapping={}, row_names=None)
    assert (out == out2).all()


def test_to_logical_int_list():
    y = [2, 4, 8, 0, 6]
    out = qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)
    assert (out == numpy.array([True, False] * 5)).all()

    y2 = [numpy.int32(x) for x in y] # still works with a list of NumPy scalars.
    out2 = qcutils._to_logical(y2, 10, cached_mapping={}, row_names=None)
    assert (out == out2).all()


def test_to_logical_str_list():
    y = ["GENE_1", "GENE_3", "GENE_5", "GENE_7", "GENE_9"]
    with pytest.raises(Exception, match="mapping names"):
        qcutils._to_logical(y, 10, cached_mapping={}, row_names=None)

    mapping = {}
    names = ["GENE_" + str(i) for i in range(10)]
    out = qcutils._to_logical(y, 10, cached_mapping=mapping, row_names=names)
    assert (out == numpy.array([False, True] * 5)).all()
    assert "realized" in mapping

    y2 = ["FOO"] + y + ["BAR"] # just ignores missing names.
    out2 = qcutils._to_logical(y, 10, cached_mapping=mapping, row_names=names)
    assert (out == out2).all()

    y2 = [numpy.str_(x) for x in y] # still works with a list of NumPy scalars.
    out2 = qcutils._to_logical(y2, 10, cached_mapping=mapping, row_names=names)
    assert (out == out2).all()


def test_reconcile_thresholds_unblocked():
    x = biocutils.NamedList.from_dict({ "sum": 1, "detected": 2, "subset_proportion": biocutils.NamedList.from_dict({ "mito": 3, "spike": 4 }) })

    # Partial replacement.
    out = qcutils._reconcile_thresholds(x, { "sum": 10, "subset_proportion": { "spike": 40 } })
    assert out["sum"] == 10
    assert out["detected"] == 2
    assert out["subset_proportion"]["mito"] == 3
    assert out["subset_proportion"]["spike"] == 40

    out = qcutils._reconcile_thresholds(x, biocutils.NamedList.from_dict({ "detected": 20 }))
    assert out["sum"] == 1
    assert out["detected"] == 20
    assert out["subset_proportion"]["mito"] == 3
    assert out["subset_proportion"]["spike"] == 4

    alt = biocutils.NamedList.from_dict({ "subset_proportion": biocutils.NamedList.from_dict({ "mito": 20, "spike": 30, "foobar": 50 }), "other": None })
    out = qcutils._reconcile_thresholds(x, alt)
    assert out["sum"] == 1
    assert out["detected"] == 2
    assert out["subset_proportion"]["mito"] == 20
    assert out["subset_proportion"]["spike"] == 30

    # Full replacement, out of order.
    y = biocutils.NamedList.from_dict({ "detected": 20, "subset_proportion": biocutils.NamedList.from_dict({ "mito": 30, "spike": 40 }), "sum": 10 })
    out = qcutils._reconcile_thresholds(x, y)
    assert out == y[["sum", "detected", "subset_proportion"]]

    # No-op.
    out = qcutils._reconcile_thresholds(x, None)
    assert out == x


def test_reconcile_thresholds_blocked():
    x = biocutils.NamedList.from_dict({ 
        "detected": biocutils.FloatList.from_dict({ "alpha": 1, "bravo": 2 }),
        "subset_sum": biocutils.NamedList.from_dict({
            "IgG": biocutils.FloatList.from_dict({ "alpha": 3, "bravo": 4 })
        }) 
    })

    # Partial replacement with single values.
    out = qcutils._reconcile_thresholds(x, { "detected": 10 })
    assert out["detected"] == biocutils.FloatList([10, 10], ["alpha", "bravo"])
    assert out["subset_sum"]["IgG"] == x["subset_sum"]["IgG"]

    out = qcutils._reconcile_thresholds(x, { "detected": 15.0 })
    assert out["detected"] == biocutils.FloatList([15, 15], ["alpha", "bravo"])
    assert out["subset_sum"]["IgG"] == x["subset_sum"]["IgG"]

    out = qcutils._reconcile_thresholds(x, biocutils.NamedList.from_dict({ "subset_sum": biocutils.NamedList.from_dict({ "IgG": numpy.int32(10) }) }))
    assert out["detected"] == x["detected"]
    assert out["subset_sum"]["IgG"] == biocutils.FloatList([10, 10], ["alpha", "bravo"])

    out = qcutils._reconcile_thresholds(x, biocutils.NamedList.from_dict({ "subset_sum": biocutils.NamedList.from_dict({ "IgG": numpy.float32(10) }) }))
    assert out["detected"] == x["detected"]
    assert out["subset_sum"]["IgG"] == biocutils.FloatList([10, 10], ["alpha", "bravo"])

    # Partial replacement with arrays.
    out = qcutils._reconcile_thresholds(x, { "subset_sum": { "IgG": { "bravo": 10, "alpha": 20, "charlie": 30 } } })
    assert out["detected"] == x["detected"]
    assert out["subset_sum"]["IgG"] == biocutils.FloatList([20, 10], ["alpha", "bravo"])

    out = qcutils._reconcile_thresholds(x, { "detected": { "bravo": 10, "delta": 30 }})
    assert out["detected"] == biocutils.FloatList([1, 10], ["alpha", "bravo"])
    assert out["subset_sum"]["IgG"] == x["subset_sum"]["IgG"]

    # Full replacement, out of order.
    y = biocutils.NamedList.from_dict({ 
        "subset_sum": biocutils.NamedList.from_dict({
            "IgG": biocutils.FloatList.from_dict({ "bravo": 50, "alpha": 40 })
        }),
        "detected": biocutils.FloatList.from_dict({ "bravo": 20, "alpha": 30 })
    })
    out = qcutils._reconcile_thresholds(x, y)
    assert out["detected"] == biocutils.FloatList([30, 20], ["alpha", "bravo"])
    assert out["subset_sum"]["IgG"] == biocutils.FloatList([40, 50], ["alpha", "bravo"])
