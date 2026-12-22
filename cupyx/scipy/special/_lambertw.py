"""Lambert W function"""
from __future__ import annotations


from cupy import _core
from cupyx.scipy.special._xsf import xsf_complex_definition


lambertw_preamble = (
    "#include <cupy/xsf/lambertw.h>" + xsf_complex_definition)

_lambertw_scalar = _core.create_ufunc(
    "cupyx_scipy_lambertw_scalar",
    ("Dld->D", "Flf->F"),
    "out0 = from_xsf(xsf::lambertw(to_xsf(in0), in1, in2))",
    preamble=lambertw_preamble,
    doc='''Internal function. Do not use.''')


def lambertw(z, k=0, tol=1e-8):
    """Lambert W function.

    .. seealso:: :func:`scipy.special.lambertw`

    """
    return _lambertw_scalar(z, k, tol)
