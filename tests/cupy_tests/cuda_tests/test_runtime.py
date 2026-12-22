from __future__ import annotations

import pickle

import pytest

import cupy
from cupy import _environment
from cupy.cuda import driver
from cupy.cuda import pinned_memory
from cupy.cuda import runtime


class TestExceptionPicklable:

    def test(self):
        e1 = runtime.CUDARuntimeError(1)
        e2 = pickle.loads(pickle.dumps(e1))
        assert e1.args == e2.args
        assert str(e1) == str(e2)


class TestMemPool:

    @pytest.mark.skipif(runtime.is_hip,
                        reason='HIP does not support async allocator')
    @pytest.mark.skipif(driver._is_cuda_python()
                        and runtime.runtimeGetVersion() < 11020,
                        reason='cudaMemPool_t is supported since CUDA 11.2')
    @pytest.mark.skipif(not driver._is_cuda_python()
                        and driver.get_build_version() < 11020,
                        reason='cudaMemPool_t is supported since CUDA 11.2')
    @pytest.mark.skipif(runtime.deviceGetAttribute(
        runtime.cudaDevAttrMemoryPoolsSupported, 0) == 0,
        reason='cudaMemPool_t is not supported on device 0')
    def test_mallocFromPoolAsync(self):
        # also test create/destroy a pool
        props = runtime.MemPoolProps(
            runtime.cudaMemAllocationTypePinned,
            runtime.cudaMemHandleTypeNone,
            runtime.cudaMemLocationTypeDevice,
            0)  # on device 0
        pool = runtime.memPoolCreate(props)
        assert pool > 0
        s = cupy.cuda.Stream()
        ptr = runtime.mallocFromPoolAsync(128, pool, s.ptr)
        assert ptr > 0
        runtime.freeAsync(ptr, s.ptr)
        runtime.memPoolDestroy(pool)


def test_major_version():
    major = runtime._getCUDAMajorVersion()
    if runtime.is_hip:
        assert major == 0
    else:
        assert 10 < major < 20


def test_pointer_get_memory_type():
    # Thin helper must stay in sync with pointerGetAttributes(...).type
    device_arr = cupy.empty(4, dtype=cupy.float32)
    assert (runtime.pointerGetMemoryType(device_arr.data.ptr)
            == runtime.pointerGetAttributes(device_arr.data.ptr).type
            == runtime.memoryTypeDevice)

    pinned = runtime.hostAlloc(16, runtime.hostAllocDefault)
    try:
        assert (runtime.pointerGetMemoryType(pinned)
                == runtime.pointerGetAttributes(pinned).type
                == runtime.memoryTypeHost)
        assert pinned_memory.is_memory_pinned(pinned)
        assert not pinned_memory.is_memory_pinned(device_arr.data.ptr)
    finally:
        runtime.freeHost(pinned)

    managed = runtime.mallocManaged(16)
    try:
        assert (runtime.pointerGetMemoryType(managed)
                == runtime.pointerGetAttributes(managed).type
                == runtime.memoryTypeManaged)
    finally:
        runtime.free(managed)


# The HIP names that are not the CUDA ones with another prefix.
_hip_names = {
    'cudaDevAttrGlobalMemoryBusWidth': 'hipDeviceAttributeMemoryBusWidth',
    'cudaDevAttrGpuOverlap': 'hipDeviceAttributeDeviceOverlap',
    'cudaDevAttrMaxBlocksPerMultiprocessor':
        'hipDeviceAttributeMaxBlocksPerMultiProcessor',
    'cudaDevAttrMaxSharedMemoryPerBlockOptin':
        'hipDeviceAttributeSharedMemPerBlockOptin',
    'cudaDevAttrMaxSharedMemoryPerMultiprocessor':
        'hipDeviceAttributeSharedMemPerMultiprocessor',
    'cudaDevAttrMaxSurface1DWidth': 'hipDeviceAttributeMaxSurface1D',
    'cudaDevAttrMaxSurfaceCubemapWidth':
        'hipDeviceAttributeMaxSurfaceCubemap',
    'cudaDevAttrMaxTexture1DLinearWidth':
        'hipDeviceAttributeMaxTexture1DLinear',
    'cudaDevAttrMaxTexture1DMipmappedWidth':
        'hipDeviceAttributeMaxTexture1DMipmap',
    'cudaDevAttrMaxTextureCubemapWidth':
        'hipDeviceAttributeMaxTextureCubemap',
    'cudaDevAttrMultiProcessorCount':
        'hipDeviceAttributeMultiprocessorCount',
    'cudaDevAttrReservedSharedMemoryPerBlock':
        'hipDeviceAttributeReservedSharedMemPerBlock',
}


_not_in_hip = {
    'cudaGraphDebugDotFlagsConditionalNodeParams',
    'cudaLimitDevRuntimePendingLaunchCount',
    'cudaLimitDevRuntimeSyncDepth',
    'cudaLimitMaxL2FetchGranularity',
    'streamLegacy',
}


def _hip_name(name):
    if name in _hip_names:
        return _hip_names[name]
    for cuda, hip in (('cudaDevAttr', 'hipDeviceAttribute'),
                      ('cuda', 'hip'), ('CUDA_', 'HIP_'),
                      ('hostAlloc', 'hipHostMalloc')):
        if name.startswith(cuda):
            return hip + name[len(cuda):]
    return 'hip' + name[0].upper() + name[1:]


@pytest.mark.skipif(not runtime.is_hip, reason='For ROCm/HIP environment')
@pytest.mark.skipif(_environment.get_hipcc_path() is None,
                    reason='hipcc is not found')
def test_constants_match_hip_header():
    # hipcc sees the HIP runtime header, so a kernel can return its values
    values = {k: int(v) for k, v in vars(runtime).items()
              if isinstance(v, int) and not k.startswith('_')
              and k != 'is_hip' and k not in _not_in_hip}
    assert len(values) > 100
    code = '#include <hip/hip_runtime.h>\n#include <hip/library_types.h>\n'
    code += 'extern "C" __global__ void header_values(int* out) {\n'
    for i, name in enumerate(values):
        code += f'  out[{i}] = (int)(intptr_t){_hip_name(name)};\n'
    code += '}\n'
    out = cupy.empty(len(values), dtype=cupy.int32)
    mod = cupy.RawModule(code=code, backend='nvcc')
    mod.get_function('header_values')((1,), (1,), (out,))
    header = dict(zip(values, out.get().tolist()))
    assert values == header
