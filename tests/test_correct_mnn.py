import scranpy
import numpy
import pytest


def test_correct_mnn_simple():
    numpy.random.seed(696969)
    x = numpy.asfortranarray(numpy.random.randn(10, 1000))
    block = ["A"] * 200 + ["B"] * 300 + ["C"] * 500
    x[:,[i == "B" for i in block]] += 3
    x[:,[i == "C" for i in block]] += 5

    # Checking that we actually introduced some differences.
    Ameans = x[:,[i == "A" for i in block]].mean()
    Bmeans = x[:,[i == "B" for i in block]].mean()
    Cmeans = x[:,[i == "C" for i in block]].mean()
    assert Bmeans > Ameans + 2
    assert Cmeans > Bmeans + 1

    # Checking that the aforementioned differences were removed.
    res = scranpy.correct_mnn(x, block)
    assert res["corrected"].shape == (10, 1000)

    Ameans = res["corrected"][:,[i == "A" for i in block]].mean()
    Bmeans = res["corrected"][:,[i == "B" for i in block]].mean()
    Cmeans = res["corrected"][:,[i == "C" for i in block]].mean()
    assert abs(Bmeans - Ameans) < 0.5
    assert abs(Cmeans - Bmeans) < 0.5

    # Checking the default options.
    defs = scranpy.correct_mnn(x, block, **scranpy.correct_mnn_defaults())
    assert (res["corrected"] == defs["corrected"]).all()

    # Trying some other options.
    res2 = scranpy.correct_mnn(x, block, merge_policy = "input")
    assert not (res["corrected"] == res2["corrected"]).all()
    res2 = scranpy.correct_mnn(x, block, num_steps = 2)
    assert not (res["corrected"] == res2["corrected"]).all()

    with pytest.raises(match="unknown merge"):
        scranpy.correct_mnn(x, block, merge_policy = "foobar")
