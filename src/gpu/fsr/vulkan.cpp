#include "gpu/fsr/vulkan.h"

#include <api/include/vk/ffx_api_vk.h>
#include <framegeneration/include/vk/ffx_api_framegeneration_vk.h>

#include "core/log.h"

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

uint32_t SurfaceFormat(uint32_t vk_format) { return ffxApiGetSurfaceFormatVK(VkFormat(vk_format)); }

bool CreateSwapChain(ffxContext& ctx, const VkSwapchainCreateInfoKHR& info, VulkanSwapChain& sc, VkSwapchainKHR& out) {
    ffxCreateContextDescFrameGenerationSwapChainVersionVK version{};
    version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
    version.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;
    ffxCreateContextDescFrameGenerationSwapChainVK c{};
    c.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
    c.header.pNext = &version.header;
    c.physicalDevice = g_backend.deviceContext.vkPhysicalDevice;
    c.device = g_backend.deviceContext.vkDevice;
    out = VK_NULL_HANDLE;
    c.swapchain = &out;
    c.createInfo = info;
    c.createInfo.oldSwapchain = VK_NULL_HANDLE;
    // no async compute: generation runs on the game's queue
    c.gameQueue = {sc.game.queue, sc.game.family, nullptr};
    c.presentQueue = {sc.present.queue, sc.present.family, nullptr};
    c.imageAcquireQueue = {sc.acquire.queue, sc.acquire.family, nullptr};
    if (ffxReturnCode_t r = ffxCreateContext(&ctx, &c.header, nullptr); r != FFX_API_RETURN_OK) {
        LOGE("FSR: no frame generation swap chain (result %u)", r);
        out = VK_NULL_HANDLE;
        return false;
    }
    ffxQueryDescSwapchainReplacementFunctionsVK q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
    ffxQuery(&ctx, &q.header);
    sc.recreate = q.pOutCreateSwapchainFFXAPI;
    sc.destroy = q.pOutDestroySwapchainFFXAPI;
    sc.get_images = q.pOutGetSwapchainImagesKHR;
    sc.acquire_image = q.pOutAcquireNextImageKHR;
    sc.present_image = q.pOutQueuePresentKHR;
    return true;
}

ffxReturnCode_t RegisterUi(ffxContext& swap, const FfxApiResource& ui, uint32_t flags) {
    ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceVK d{};
    d.header.type = FFX_API_CONFIGURE_DESC_TYPE_FGSWAPCHAIN_REGISTERUIRESOURCE_VK;
    d.uiResource = ui;
    d.flags = flags;
    return ffxConfigure(&swap, &d.header);
}

}  // namespace fsr::vulkan
