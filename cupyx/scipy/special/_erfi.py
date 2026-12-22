from __future__ import annotations

from cupy import _core
from cupyx.scipy.special._xsf import xsf_complex_definition


erfi = _core.create_ufunc(
    'cupyx_scipy_special_erfi', ('f->f', 'd->d', 'F->F', 'D->D'),
    'out0 = from_xsf(xsf::erfi(to_xsf(in0)))',
    preamble='#include <cupy/xsf/erf.h>' + xsf_complex_definition,
    doc='''Imaginary error function.

    .. seealso:: :func:`scipy.special.erfi`

    ''')
