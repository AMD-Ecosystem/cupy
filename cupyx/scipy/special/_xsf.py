"""Conversions between the complex types of CuPy and xsf."""
from __future__ import annotations


# CuPy kernels use thrust::complex. xsf uses it on CUDA, but std::complex on
# HIP. Include the xsf header before this. A fused kernel can contain this more
# than once, hence the include guard.
xsf_complex_definition = """

#ifndef CUPY_XSF_COMPLEX_DEFINED
#define CUPY_XSF_COMPLEX_DEFINED

#ifdef __HIPCC__
// Products and quotients of std::complex call these.
#include <__clang_cuda_complex_builtins.h>
#endif

template <typename T>
__device__ inline T to_xsf(T x) { return x; }

template <typename T>
__device__ inline xsf::cxx::complex<T> to_xsf(complex<T> z) {
    return xsf::cxx::complex<T>(z.real(), z.imag());
}

template <typename T>
__device__ inline T from_xsf(T x) { return x; }

template <typename T>
__device__ inline complex<T> from_xsf(xsf::cxx::complex<T> z) {
    return complex<T>(z.real(), z.imag());
}

#endif
"""
