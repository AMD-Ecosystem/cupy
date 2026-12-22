from __future__ import annotations

import pickle
import unittest

import pytest

from cupy import cuda
from cupy.cuda import runtime


class TestExceptionPicklable(unittest.TestCase):

    def test(self):
        e1 = cuda.cusolver.CUSOLVERError(1)
        e2 = pickle.loads(pickle.dumps(e1))
        assert e1.args == e2.args
        assert str(e1) == str(e2)


@pytest.mark.skipif(not runtime.is_hip, reason='For ROCm/HIP environment')
@pytest.mark.parametrize('status, name', [
    (13, 'rocblas_status_check_numerics_fail'),
    (14, 'rocblas_status_excluded_from_build'),
    (15, 'rocblas_status_arch_mismatch'),
])
def test_hip_status_names(status, name):
    assert str(cuda.cusolver.CUSOLVERError(status)) == name
