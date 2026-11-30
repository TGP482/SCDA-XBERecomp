#include "gpu/fsr/vulkan.h"

#include "gpu/vulkan_api.h"

#include <api/include/vk/ffx_api_vk.h>

namespace fsr::vulkan {

namespace {

ffxCreateBackendVKDesc g_backend{};

}  // namespace

void SetDevice(VkDevice_T* dev, VkPhysicalDevice_T* gpu, void* get_device_proc) {
    g_backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    g_backend.deviceContext = {dev, gpu, reinterpret_cast<PFN_vkGetDeviceProcAddr>(get_device_proc)};
}

void* Device() { return &g_backend.deviceContext; }

ffxApiHeader* Backend() {
    g_backend.header.pNext = nullptr;
    return &g_backend.header;
}

FfxApiResource Resource(const Image& i, uint32_t state, bool uav) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VkFormat(i.format);
    ci.extent = {i.w, i.h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    if (uav) ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    return ffxApiGetResourceVK(i.image, ffxApiGetImageResourceDescriptionVK(i.image, ci, 0), state);
}

}  // namespace fsr::vulkan
