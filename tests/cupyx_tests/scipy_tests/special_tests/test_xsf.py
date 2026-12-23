from __future__ import annotations

import pytest

import cupy
from cupy import testing


# Each case combines functions whose preambles include different xsf headers.
_fused = {
    # Indexing selects the new fusion.
    'digamma_erfi_indexing': lambda sp, x, z: (
        sp.digamma(x[:, None]) + sp.erfi(x[:, None])),
    'digamma_wofz': lambda sp, x, z: sp.digamma(x) + sp.wofz(z),
    'lambertw_wofz': lambda sp, x, z: sp.lambertw(z) + sp.wofz(z),
    'digamma_lambertw': lambda sp, x, z: sp.digamma(z) + sp.lambertw(z),
    'dawsn_sici': lambda sp, x, z: sp.dawsn(z) + sp.sici(z)[0],
    'erfi_shichi': lambda sp, x, z: sp.erfi(x) + sp.shichi(x)[1],
}


@testing.with_requires('scipy')
class TestFusionXsf:

    @pytest.mark.parametrize('name', _fused)
    @testing.numpy_cupy_allclose(atol=1e-13, rtol=1e-10, scipy_name='scp')
    def test_fusion(self, xp, scp, name):
        x = xp.linspace(0.2, 2, 7)
        z = x + 0.3j

        @cupy.fuse()
        def f(x, z):
            return _fused[name](scp.special, x, z)

        return f(x, z)
