from __future__ import annotations

from cupy import _core
from cupyx.scipy.special._xsf import xsf_complex_definition


wofz = _core.create_ufunc(
    'cupyx_scipy_special_wofz', ('F->F', 'D->D'),
    'out0 = from_xsf(xsf::wofz(to_xsf(in0)))',
    preamble='#include <cupy/xsf/erf.h>' + xsf_complex_definition,
    doc='''Faddeeva function.

    .. seealso:: :func:`scipy.special.wofz`

    ''')
