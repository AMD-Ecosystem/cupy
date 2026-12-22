from __future__ import annotations

import pickle
import unittest

import pytest

from cupy.cuda import cublas
from cupy.cuda import runtime


class TestExceptionPicklable(unittest.TestCase):

    def test(self):
        e1 = cublas.CUBLASError(1)
        e2 = pickle.loads(pickle.dumps(e1))
        assert e1.args == e2.args
        assert str(e1) == str(e2)


@pytest.mark.skipif(not runtime.is_hip, reason='For ROCm/HIP environment')
@pytest.mark.parametrize('status, name', [
    (10, 'HIPBLAS_STATUS_INVALID_ENUM'),
    (11, 'HIPBLAS_STATUS_UNKNOWN'),
])
def test_hip_status_names(status, name):
    assert str(cublas.CUBLASError(status)) == name
