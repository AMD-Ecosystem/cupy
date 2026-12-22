"""Circular and hyperbolic sine and cosine integrals."""
from __future__ import annotations


from cupy import _core
from cupyx.scipy.special._xsf import xsf_complex_definition

sici = _core.create_ufunc(
    'cupyx_scipy_special_sici',
    (
        (
            'f->ff',
            '''
            float si, ci;
            xsf::sici(in0, si, ci);
            out0 = si; out1 = ci;
            ''',
        ),
        (
            'd->dd',
            '''
            double si, ci;
            xsf::sici(in0, si, ci);
            out0 = si; out1 = ci;
            ''',
        ),
        (
            'F->FF',
            '''
            xsf::cxx::complex<float> si, ci;
            xsf::sici(to_xsf(in0), si, ci);
            out0 = from_xsf(si); out1 = from_xsf(ci);
            ''',
        ),
        (
            'D->DD',
            '''
            xsf::cxx::complex<double> si, ci;
            xsf::sici(to_xsf(in0), si, ci);
            out0 = from_xsf(si); out1 = from_xsf(ci);
            ''',
        ),
    ),
    preamble="#include <cupy/xsf/sici.h>" + xsf_complex_definition,
    doc="""Sine and cosine integrals.

    .. seealso:: :func:`scipy.special.sici`

    """
)

shichi = _core.create_ufunc(
    'cupyx_scipy_special_shichi',
    (
        (
            'f->ff',
            '''
            float shi, chi;
            xsf::shichi(in0, shi, chi);
            out0 = shi; out1 = chi;
            ''',
        ),
        (
            'd->dd',
            '''
            double shi, chi;
            xsf::shichi(in0, shi, chi);
            out0 = shi; out1 = chi;
            ''',
        ),
        (
            'F->FF',
            '''
            xsf::cxx::complex<float> shi, chi;
            xsf::shichi(to_xsf(in0), shi, chi);
            out0 = from_xsf(shi); out1 = from_xsf(chi);
            ''',
        ),
        (
            'D->DD',
            '''
            xsf::cxx::complex<double> shi, chi;
            xsf::shichi(to_xsf(in0), shi, chi);
            out0 = from_xsf(shi); out1 = from_xsf(chi);
            ''',
        ),
    ),
    preamble="#include <cupy/xsf/sici.h>" + xsf_complex_definition,
    doc="""Hyperbolic sine and cosine integrals.

    .. seealso:: :func:`scipy.special.shichi`

    """
)
