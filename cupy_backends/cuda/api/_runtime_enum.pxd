cpdef enum:
    # need to revisit this when cython supports C++ enums (in 3.0)
    # https://stackoverflow.com/a/67138945

    cudaMemoryTypeHost = 1
    cudaMemoryTypeDevice = 2

    cudaIpcMemLazyEnablePeerAccess = 1

    cudaMemAttachGlobal = 1
    cudaMemAttachHost = 2
    cudaMemAttachSingle = 4

    cudaCpuDeviceId = -1
    cudaInvalidDeviceId = -2

    cudaMemAdviseSetReadMostly = 1
    cudaMemAdviseUnsetReadMostly = 2
    cudaMemAdviseSetPreferredLocation = 3
    cudaMemAdviseUnsetPreferredLocation = 4
    cudaMemAdviseSetAccessedBy = 5
    cudaMemAdviseUnsetAccessedBy = 6

    CUDA_R_32F = 0  # 32 bit real
    CUDA_R_64F = 1  # 64 bit real
    CUDA_R_16F = 2  # 16 bit real
    CUDA_R_8I = 3  # 8 bit real as a signed integer
    CUDA_C_32F = 4  # 32 bit complex
    CUDA_C_64F = 5  # 64 bit complex
    CUDA_C_16F = 6  # 16 bit complex
    CUDA_C_8I = 7  # 8 bit complex as a pair of signed integers
    CUDA_R_8U = 8  # 8 bit real as a signed integer
    CUDA_C_8U = 9  # 8 bit complex as a pair of signed integers
    CUDA_R_32I = 10  # 32 bit real as a signed integer
    CUDA_C_32I = 11  # 32 bit complex as a pair of signed integers
    CUDA_R_16BF = 14  # bfloat16 real

    # CUDA Limits
    cudaLimitStackSize = 0x00
    cudaLimitPrintfFifoSize = 0x01
    cudaLimitMallocHeapSize = 0x02
    cudaLimitDevRuntimeSyncDepth = 0x03
    cudaLimitDevRuntimePendingLaunchCount = 0x04
    cudaLimitMaxL2FetchGranularity = 0x05

    # cudaChannelFormatKind
    cudaChannelFormatKindSigned = 0
    cudaChannelFormatKindUnsigned = 1
    cudaChannelFormatKindFloat = 2
    cudaChannelFormatKindNone = 3

    # CUDA array flags
    cudaArrayDefault = 0
    # cudaArrayLayered = 1
    cudaArraySurfaceLoadStore = 2
    # cudaArrayCubemap = 4
    # cudaArrayTextureGather = 8

    # cudaResourceType
    cudaResourceTypeArray = 0
    cudaResourceTypeMipmappedArray = 1
    cudaResourceTypeLinear = 2
    cudaResourceTypePitch2D = 3

    # cudaTextureAddressMode
    cudaAddressModeWrap = 0
    cudaAddressModeClamp = 1
    cudaAddressModeMirror = 2
    cudaAddressModeBorder = 3

    # cudaTextureFilterMode
    cudaFilterModePoint = 0
    cudaFilterModeLinear = 1

    # cudaTextureReadMode
    cudaReadModeElementType = 0
    cudaReadModeNormalizedFloat = 1

    # cudaMemPoolAttr
    # ----- added since 11.2 -----
    cudaMemPoolReuseFollowEventDependencies = 0x1
    cudaMemPoolReuseAllowOpportunistic = 0x2
    cudaMemPoolReuseAllowInternalDependencies = 0x3
    cudaMemPoolAttrReleaseThreshold = 0x4
    # ----- added since 11.3 -----
    cudaMemPoolAttrReservedMemCurrent = 0x5
    cudaMemPoolAttrReservedMemHigh = 0x6
    cudaMemPoolAttrUsedMemCurrent = 0x7
    cudaMemPoolAttrUsedMemHigh = 0x8

    # cudaMemAllocationType
    cudaMemAllocationTypePinned = 0x1

    # cudaMemAllocationHandleType
    cudaMemHandleTypeNone = 0x0
    cudaMemHandleTypePosixFileDescriptor = 0x1
    # cudaMemHandleTypeWin32 = 0x2
    # cudaMemHandleTypeWin32Kmt = 0x4

    # cudaMemLocationType
    cudaMemLocationTypeInvalid = 0          # CUDA 12.0
    cudaMemLocationTypeDevice = 1
    cudaMemLocationTypeHost = 2             # CUDA 12.0
    cudaMemLocationTypeHostNuma = 3         # CUDA 12.0
    cudaMemLocationTypeHostNumaCurrent = 4  # CUDA 12.0

    # cudaGraphDebugDotFlags
    cudaGraphDebugDotFlagsVerbose = 1<<0
    cudaGraphDebugDotFlagsKernelNodeParams = 1<<2
    cudaGraphDebugDotFlagsMemcpyNodeParams = 1<<3
    cudaGraphDebugDotFlagsMemsetNodeParams = 1<<4
    cudaGraphDebugDotFlagsHostNodeParams = 1<<5
    cudaGraphDebugDotFlagsEventNodeParams = 1<<6
    cudaGraphDebugDotFlagsExtSemasSignalNodeParams = 1<<7
    cudaGraphDebugDotFlagsExtSemasWaitNodeParams = 1<<8
    cudaGraphDebugDotFlagsKernelNodeAttributes = 1<<9
    cudaGraphDebugDotFlagsHandles = 1<<10
    cudaGraphDebugDotFlagsConditionalNodeParams = 1<<15

# This was a legacy mistake: the prefix "cuda" should have been removed
# so that we can directly assign their C counterparts here. Now because
# of backward compatibility and no flexible Cython macro (IF/ELSE), we
# have to duplicate the enum. (CUDA and HIP use different values!)
IF CUPY_HIP_VERSION > 0:
    # Take the values from the HIP header, because HIP has renumbered
    # hipDeviceAttribute_t. The order follows the CUDA block below.
    # Left out: attributes that HIP reports as several ints at once (layered
    # and gather textures, 2D/3D surfaces), which would overrun the output of
    # deviceGetAttribute, and the ones without a HIP counterpart.
    cdef extern from "hip/hip_runtime_api.h" nogil:
        cpdef enum:
            cudaDevAttrMaxThreadsPerBlock \
                "hipDeviceAttributeMaxThreadsPerBlock"
            cudaDevAttrMaxBlockDimX "hipDeviceAttributeMaxBlockDimX"
            cudaDevAttrMaxBlockDimY "hipDeviceAttributeMaxBlockDimY"
            cudaDevAttrMaxBlockDimZ "hipDeviceAttributeMaxBlockDimZ"
            cudaDevAttrMaxGridDimX "hipDeviceAttributeMaxGridDimX"
            cudaDevAttrMaxGridDimY "hipDeviceAttributeMaxGridDimY"
            cudaDevAttrMaxGridDimZ "hipDeviceAttributeMaxGridDimZ"
            cudaDevAttrMaxSharedMemoryPerBlock \
                "hipDeviceAttributeMaxSharedMemoryPerBlock"
            cudaDevAttrTotalConstantMemory \
                "hipDeviceAttributeTotalConstantMemory"
            cudaDevAttrWarpSize "hipDeviceAttributeWarpSize"
            cudaDevAttrMaxPitch "hipDeviceAttributeMaxPitch"
            cudaDevAttrMaxRegistersPerBlock \
                "hipDeviceAttributeMaxRegistersPerBlock"
            cudaDevAttrClockRate "hipDeviceAttributeClockRate"
            cudaDevAttrTextureAlignment "hipDeviceAttributeTextureAlignment"
            cudaDevAttrGpuOverlap "hipDeviceAttributeDeviceOverlap"
            cudaDevAttrMultiProcessorCount \
                "hipDeviceAttributeMultiprocessorCount"
            cudaDevAttrKernelExecTimeout "hipDeviceAttributeKernelExecTimeout"
            cudaDevAttrIntegrated "hipDeviceAttributeIntegrated"
            cudaDevAttrCanMapHostMemory "hipDeviceAttributeCanMapHostMemory"
            cudaDevAttrComputeMode "hipDeviceAttributeComputeMode"
            cudaDevAttrMaxTexture1DWidth "hipDeviceAttributeMaxTexture1DWidth"
            cudaDevAttrMaxTexture2DWidth "hipDeviceAttributeMaxTexture2DWidth"
            cudaDevAttrMaxTexture2DHeight \
                "hipDeviceAttributeMaxTexture2DHeight"
            cudaDevAttrMaxTexture3DWidth "hipDeviceAttributeMaxTexture3DWidth"
            cudaDevAttrMaxTexture3DHeight \
                "hipDeviceAttributeMaxTexture3DHeight"
            cudaDevAttrMaxTexture3DDepth "hipDeviceAttributeMaxTexture3DDepth"
            cudaDevAttrSurfaceAlignment "hipDeviceAttributeSurfaceAlignment"
            cudaDevAttrConcurrentKernels "hipDeviceAttributeConcurrentKernels"
            cudaDevAttrEccEnabled "hipDeviceAttributeEccEnabled"
            cudaDevAttrPciBusId "hipDeviceAttributePciBusId"
            cudaDevAttrPciDeviceId "hipDeviceAttributePciDeviceId"
            cudaDevAttrTccDriver "hipDeviceAttributeTccDriver"
            cudaDevAttrMemoryClockRate "hipDeviceAttributeMemoryClockRate"
            cudaDevAttrGlobalMemoryBusWidth "hipDeviceAttributeMemoryBusWidth"
            cudaDevAttrL2CacheSize "hipDeviceAttributeL2CacheSize"
            cudaDevAttrMaxThreadsPerMultiProcessor \
                "hipDeviceAttributeMaxThreadsPerMultiProcessor"
            cudaDevAttrAsyncEngineCount "hipDeviceAttributeAsyncEngineCount"
            cudaDevAttrUnifiedAddressing "hipDeviceAttributeUnifiedAddressing"
            cudaDevAttrPciDomainId "hipDeviceAttributePciDomainId"
            cudaDevAttrTexturePitchAlignment \
                "hipDeviceAttributeTexturePitchAlignment"
            cudaDevAttrMaxTextureCubemapWidth \
                "hipDeviceAttributeMaxTextureCubemap"
            cudaDevAttrMaxSurface1DWidth "hipDeviceAttributeMaxSurface1D"
            cudaDevAttrMaxSurfaceCubemapWidth \
                "hipDeviceAttributeMaxSurfaceCubemap"
            cudaDevAttrMaxTexture1DLinearWidth \
                "hipDeviceAttributeMaxTexture1DLinear"
            cudaDevAttrMaxTexture1DMipmappedWidth \
                "hipDeviceAttributeMaxTexture1DMipmap"
            cudaDevAttrStreamPrioritiesSupported \
                "hipDeviceAttributeStreamPrioritiesSupported"
            cudaDevAttrGlobalL1CacheSupported \
                "hipDeviceAttributeGlobalL1CacheSupported"
            cudaDevAttrLocalL1CacheSupported \
                "hipDeviceAttributeLocalL1CacheSupported"
            cudaDevAttrMaxSharedMemoryPerMultiprocessor \
                "hipDeviceAttributeSharedMemPerMultiprocessor"
            cudaDevAttrMaxRegistersPerMultiprocessor \
                "hipDeviceAttributeMaxRegistersPerMultiprocessor"
            cudaDevAttrManagedMemory "hipDeviceAttributeManagedMemory"
            cudaDevAttrIsMultiGpuBoard "hipDeviceAttributeIsMultiGpuBoard"
            cudaDevAttrMultiGpuBoardGroupID \
                "hipDeviceAttributeMultiGpuBoardGroupID"
            cudaDevAttrHostNativeAtomicSupported \
                "hipDeviceAttributeHostNativeAtomicSupported"
            cudaDevAttrSingleToDoublePrecisionPerfRatio \
                "hipDeviceAttributeSingleToDoublePrecisionPerfRatio"
            cudaDevAttrPageableMemoryAccess \
                "hipDeviceAttributePageableMemoryAccess"
            cudaDevAttrConcurrentManagedAccess \
                "hipDeviceAttributeConcurrentManagedAccess"
            cudaDevAttrComputePreemptionSupported \
                "hipDeviceAttributeComputePreemptionSupported"
            cudaDevAttrCanUseHostPointerForRegisteredMem \
                "hipDeviceAttributeCanUseHostPointerForRegisteredMem"
            cudaDevAttrCooperativeLaunch "hipDeviceAttributeCooperativeLaunch"
            cudaDevAttrCooperativeMultiDeviceLaunch \
                "hipDeviceAttributeCooperativeMultiDeviceLaunch"
            cudaDevAttrMaxSharedMemoryPerBlockOptin \
                "hipDeviceAttributeSharedMemPerBlockOptin"
            cudaDevAttrHostRegisterSupported \
                "hipDeviceAttributeHostRegisterSupported"
            cudaDevAttrPageableMemoryAccessUsesHostPageTables \
                "hipDeviceAttributePageableMemoryAccessUsesHostPageTables"
            cudaDevAttrDirectManagedMemAccessFromHost \
                "hipDeviceAttributeDirectManagedMemAccessFromHost"
            cudaDevAttrMaxBlocksPerMultiprocessor \
                "hipDeviceAttributeMaxBlocksPerMultiProcessor"
            cudaDevAttrReservedSharedMemoryPerBlock \
                "hipDeviceAttributeReservedSharedMemPerBlock"
            cudaDevAttrMemoryPoolsSupported \
                "hipDeviceAttributeMemoryPoolsSupported"
            cudaDevAttrMemoryPoolSupportedHandleTypes \
                "hipDeviceAttributeMemoryPoolSupportedHandleTypes"
            # The following are exposed as "deviceAttributeCo..."
            # cudaDevAttrComputeCapabilityMajor
            # cudaDevAttrComputeCapabilityMinor
ELSE:
    # For CUDA/RTD
    cpdef enum:
        cudaDevAttrMaxThreadsPerBlock = 1
        cudaDevAttrMaxBlockDimX
        cudaDevAttrMaxBlockDimY
        cudaDevAttrMaxBlockDimZ
        cudaDevAttrMaxGridDimX
        cudaDevAttrMaxGridDimY
        cudaDevAttrMaxGridDimZ
        cudaDevAttrMaxSharedMemoryPerBlock
        cudaDevAttrTotalConstantMemory
        cudaDevAttrWarpSize
        cudaDevAttrMaxPitch
        cudaDevAttrMaxRegistersPerBlock
        cudaDevAttrClockRate
        cudaDevAttrTextureAlignment
        cudaDevAttrGpuOverlap
        cudaDevAttrMultiProcessorCount
        cudaDevAttrKernelExecTimeout
        cudaDevAttrIntegrated
        cudaDevAttrCanMapHostMemory
        cudaDevAttrComputeMode
        cudaDevAttrMaxTexture1DWidth
        cudaDevAttrMaxTexture2DWidth
        cudaDevAttrMaxTexture2DHeight
        cudaDevAttrMaxTexture3DWidth
        cudaDevAttrMaxTexture3DHeight
        cudaDevAttrMaxTexture3DDepth
        cudaDevAttrMaxTexture2DLayeredWidth
        cudaDevAttrMaxTexture2DLayeredHeight
        cudaDevAttrMaxTexture2DLayeredLayers
        cudaDevAttrSurfaceAlignment
        cudaDevAttrConcurrentKernels
        cudaDevAttrEccEnabled
        cudaDevAttrPciBusId
        cudaDevAttrPciDeviceId
        cudaDevAttrTccDriver
        cudaDevAttrMemoryClockRate
        cudaDevAttrGlobalMemoryBusWidth
        cudaDevAttrL2CacheSize
        cudaDevAttrMaxThreadsPerMultiProcessor
        cudaDevAttrAsyncEngineCount
        cudaDevAttrUnifiedAddressing
        cudaDevAttrMaxTexture1DLayeredWidth
        cudaDevAttrMaxTexture1DLayeredLayers  # = 43; 44 is missing
        cudaDevAttrMaxTexture2DGatherWidth = 45
        cudaDevAttrMaxTexture2DGatherHeight
        cudaDevAttrMaxTexture3DWidthAlt
        cudaDevAttrMaxTexture3DHeightAlt
        cudaDevAttrMaxTexture3DDepthAlt
        cudaDevAttrPciDomainId
        cudaDevAttrTexturePitchAlignment
        cudaDevAttrMaxTextureCubemapWidth
        cudaDevAttrMaxTextureCubemapLayeredWidth
        cudaDevAttrMaxTextureCubemapLayeredLayers
        cudaDevAttrMaxSurface1DWidth
        cudaDevAttrMaxSurface2DWidth
        cudaDevAttrMaxSurface2DHeight
        cudaDevAttrMaxSurface3DWidth
        cudaDevAttrMaxSurface3DHeight
        cudaDevAttrMaxSurface3DDepth
        cudaDevAttrMaxSurface1DLayeredWidth
        cudaDevAttrMaxSurface1DLayeredLayers
        cudaDevAttrMaxSurface2DLayeredWidth
        cudaDevAttrMaxSurface2DLayeredHeight
        cudaDevAttrMaxSurface2DLayeredLayers
        cudaDevAttrMaxSurfaceCubemapWidth
        cudaDevAttrMaxSurfaceCubemapLayeredWidth
        cudaDevAttrMaxSurfaceCubemapLayeredLayers
        cudaDevAttrMaxTexture1DLinearWidth
        cudaDevAttrMaxTexture2DLinearWidth
        cudaDevAttrMaxTexture2DLinearHeight
        cudaDevAttrMaxTexture2DLinearPitch
        cudaDevAttrMaxTexture2DMipmappedWidth
        cudaDevAttrMaxTexture2DMipmappedHeight
        # The following are exposed as "deviceAttributeCo..."
        # cudaDevAttrComputeCapabilityMajor  # = 75
        # cudaDevAttrComputeCapabilityMinor  # = 76
        cudaDevAttrMaxTexture1DMipmappedWidth = 77
        cudaDevAttrStreamPrioritiesSupported
        cudaDevAttrGlobalL1CacheSupported
        cudaDevAttrLocalL1CacheSupported
        cudaDevAttrMaxSharedMemoryPerMultiprocessor
        cudaDevAttrMaxRegistersPerMultiprocessor
        cudaDevAttrManagedMemory
        cudaDevAttrIsMultiGpuBoard
        cudaDevAttrMultiGpuBoardGroupID
        cudaDevAttrHostNativeAtomicSupported
        cudaDevAttrSingleToDoublePrecisionPerfRatio
        cudaDevAttrPageableMemoryAccess
        cudaDevAttrConcurrentManagedAccess
        cudaDevAttrComputePreemptionSupported
        cudaDevAttrCanUseHostPointerForRegisteredMem
        cudaDevAttrReserved92
        cudaDevAttrReserved93
        cudaDevAttrReserved94
        cudaDevAttrCooperativeLaunch
        cudaDevAttrCooperativeMultiDeviceLaunch
        cudaDevAttrMaxSharedMemoryPerBlockOptin
        cudaDevAttrCanFlushRemoteWrites
        cudaDevAttrHostRegisterSupported
        cudaDevAttrPageableMemoryAccessUsesHostPageTables
        cudaDevAttrDirectManagedMemAccessFromHost  # = 101
        # added since CUDA 11.0
        cudaDevAttrMaxBlocksPerMultiprocessor = 106
        cudaDevAttrReservedSharedMemoryPerBlock = 111
        # added since CUDA 11.1
        cudaDevAttrSparseCudaArraySupported = 112
        cudaDevAttrHostRegisterReadOnlySupported = 113
        # added since CUDA 11.2
        cudaDevAttrMaxTimelineSemaphoreInteropSupported = 114
        cudaDevAttrMemoryPoolsSupported = 115
        # added since CUDA 11.3
        cudaDevAttrGPUDirectRDMASupported
        cudaDevAttrGPUDirectRDMAFlushWritesOptions
        cudaDevAttrGPUDirectRDMAWritesOrdering
        cudaDevAttrMemoryPoolSupportedHandleTypes
