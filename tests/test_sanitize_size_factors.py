import numpy
import scranpy
import pytest


def test_sanitize_size_factors():
    f = numpy.random.rand(100)
    f[0] = 0
    f[1] = numpy.nan
    f[2] = numpy.inf
    f[3] = -1

    cf = scranpy.sanitize_size_factors(f)
    assert numpy.isfinite(cf).all()
    assert (cf > 0).all()
    assert (cf[4:] == f[4:]).all()

    defs = scranpy.sanitize_size_factors(f, **scranpy.sanitize_size_factors_defaults())
    assert (cf == defs).all()

    with pytest.raises(match="unknown option"):
        scranpy.sanitize_size_factors(f, handle_zero="foobar")
    with pytest.raises(match="size factor of zero"):
        scranpy.sanitize_size_factors(f, handle_zero="error")

    noop = scranpy.sanitize_size_factors(f, handle_zero="ignore", handle_negative="ignore", handle_nan="ignore", handle_infinite="ignore")
    assert numpy.array_equal(f, noop, equal_nan=True)

    scranpy.sanitize_size_factors(f, in_place=True)
    assert numpy.isfinite(f).all()
    assert (f > 0).all()
