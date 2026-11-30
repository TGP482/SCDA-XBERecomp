// FSR's Vulkan side, apart from fsr.cpp: the FidelityFX API's Vulkan and Direct3D 12 headers can't share a file
#pragma once
#include <api/include/ffx_api.h>
#include <api/include/ffx_api_types.h>

#include "gpu/fsr_vulkan.h"

class ffxProvider;

namespace fsr::vulkan {

void SetDevice(VkDevice_T* dev, VkPhysicalDevice_T* gpu, void* get_device_proc);
// the device the API's queries take
void* Device();
// the description a context's backend is made from
ffxApiHeader* Backend();
// uav: FSR writes it, a storage image
FfxApiResource Resource(const Image& i, uint32_t state, bool uav);
uint32_t SurfaceFormat(uint32_t vk_format);
// the frame generation swap chain's context, made from no swap chain, and its functions
bool CreateSwapChain(ffxContext& ctx, const VkSwapchainCreateInfoKHR& info, VulkanSwapChain& sc, VkSwapchainKHR& out);
// the layer the swap chain lays over every frame it shows, none when ui is empty
ffxReturnCode_t RegisterUi(ffxContext& swap, const FfxApiResource& ui, uint32_t flags);
// the Vulkan swap chain's provider, built under a name of its own (CMakeLists.txt)
ffxProvider* SwapChainProvider();

}  // namespace fsr::vulkan
