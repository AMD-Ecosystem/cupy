from __future__ import annotations

from cupy import _core
from cupyx.scipy.special._xsf import xsf_complex_definition


dawsn = _core.create_ufunc(
    'cupyx_scipy_special_dawsn', ('f->f', 'd->d', 'F->F', 'D->D'),
    'out0 = from_xsf(xsf::dawsn(to_xsf(in0)))',
    preamble='#include <cupy/xsf/erf.h>' + xsf_complex_definition,
    doc='''Dawson's integral.

    .. seealso:: :func:`scipy.special.dawsn`

    ''')
