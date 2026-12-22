from __future__ import annotations

from cupy import _core


# xsf uses std::complex on HIP.
_wofz_preamble = """
#include <cupy/xsf/erf.h>

template <typename T>
__device__ inline T wofz(T z) {
    using R = typename T::value_type;
    const auto w = xsf::wofz(xsf::cxx::complex<R>(z.real(), z.imag()));
    return T(w.real(), w.imag());
}
"""


wofz = _core.create_ufunc(
    'cupyx_scipy_special_wofz', ('F->F', 'D->D'),
    'out0 = wofz(in0)',
    preamble=_wofz_preamble,
    doc='''Faddeeva function.

    .. seealso:: :func:`scipy.special.wofz`

    ''')
