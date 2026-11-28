// The FidelityFX API's backend entry points with Direct3D 12's and Vulkan's backends both built in: each backend's
// own carry its name (CMakeLists.txt), these pass a call to the one the contexts are made on
#include "api/internal/ffx_backends.h"

#include "gpu/fsr.h"

ffxReturnCode_t CreateBackendDX12(const ffxCreateContextDescHeader* desc, bool& found, FfxInterface* iface,
                                  size_t contexts, Allocator& alloc);
ffxReturnCode_t CreateBackendVK(const ffxCreateContextDescHeader* desc, bool& found, FfxInterface* iface,
                                size_t contexts, Allocator& alloc);
void* GetDeviceDX12(const ffxApiHeader* desc);
void* GetDeviceVK(const ffxApiHeader* desc);
FfxErrorCode GetResourceSizeFromDescriptionDX12(FfxDevice device, const FfxCreateResourceDescription* desc,
                                                uint64_t* bytes, uint64_t* alignment);
FfxErrorCode GetResourceSizeFromDescriptionVK(FfxDevice device, const FfxCreateResourceDescription* desc,
                                              uint64_t* bytes, uint64_t* alignment);
FfxErrorCode GetBackendContextGpuMemoryUsageDX12(FfxDevice device, size_t contexts, uint64_t* bytes);
FfxErrorCode GetBackendContextGpuMemoryUsageVK(FfxDevice device, size_t contexts, uint64_t* bytes);

ffxReturnCode_t CreateBackend(const ffxCreateContextDescHeader* desc, bool& found, FfxInterface* iface,
                              size_t contexts, Allocator& alloc) {
    if (fsr::OnVulkan()) return CreateBackendVK(desc, found, iface, contexts, alloc);
    return CreateBackendDX12(desc, found, iface, contexts, alloc);
}

void* GetDevice(const ffxApiHeader* desc) {
    if (fsr::OnVulkan()) return GetDeviceVK(desc);
    return GetDeviceDX12(desc);
}

FfxErrorCode GetResourceSizeFromDescription(FfxDevice device, const FfxCreateResourceDescription* desc,
                                            uint64_t* bytes, uint64_t* alignment) {
    if (fsr::OnVulkan()) return GetResourceSizeFromDescriptionVK(device, desc, bytes, alignment);
    return GetResourceSizeFromDescriptionDX12(device, desc, bytes, alignment);
}

FfxErrorCode GetBackendContextGpuMemoryUsage(FfxDevice device, size_t contexts, uint64_t* bytes) {
    if (fsr::OnVulkan()) return GetBackendContextGpuMemoryUsageVK(device, contexts, bytes);
    return GetBackendContextGpuMemoryUsageDX12(device, contexts, bytes);
}
