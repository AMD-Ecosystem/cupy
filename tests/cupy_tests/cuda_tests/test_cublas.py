from __future__ import annotations

import pickle
import unittest

import numpy
import pytest

import cupy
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


@pytest.mark.skipif(not runtime.is_hip, reason='For ROCm/HIP environment')
def test_hip_gemm_ex_int8():
    # The int32 result type must reach hipBLAS as HIPBLAS_R_32I
    a_cpu = numpy.arange(6, dtype=numpy.int8).reshape(2, 3, order='F')
    b_cpu = numpy.arange(12, dtype=numpy.int8).reshape(3, 4, order='F')
    a, b = cupy.asarray(a_cpu, order='F'), cupy.asarray(b_cpu, order='F')
    c = cupy.zeros((2, 4), dtype=numpy.int32, order='F')
    one = numpy.array(1, dtype=numpy.int32)
    zero = numpy.array(0, dtype=numpy.int32)
    cublas.gemmEx(
        cupy.cuda.get_cublas_handle(),
        cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N, 2, 4, 3,
        one.ctypes.data, a.data.ptr, runtime.CUDA_R_8I, 2,
        b.data.ptr, runtime.CUDA_R_8I, 3,
        zero.ctypes.data, c.data.ptr, runtime.CUDA_R_32I, 2,
        runtime.CUDA_R_32I, cublas.CUBLAS_GEMM_DEFAULT)
    numpy.testing.assert_array_equal(
        c.get(), a_cpu.astype(numpy.int32) @ b_cpu.astype(numpy.int32))
