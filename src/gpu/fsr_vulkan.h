// FSR frame generation on Vulkan: its swap chain, made in place of the renderer's own and driven through the
// functions it hands back
#pragma once
#include "gpu/fsr.h"
#include "gpu/vulkan_api.h"

namespace fsr {

struct VulkanQueue {
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
};

// the queues the swap chain takes, each apart from the others, then the functions it hands back in place of
// vkCreateSwapchainKHR (recreating it in place), vkDestroySwapchainKHR and the image ones
struct VulkanSwapChain {
    VulkanQueue game;
    VulkanQueue present;
    VulkanQueue acquire;
    VkResult (*recreate)(VkDevice, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*,
                         void*) = nullptr;
    void (*destroy)(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks*, void*) = nullptr;
    PFN_vkGetSwapchainImagesKHR get_images = nullptr;
    PFN_vkAcquireNextImageKHR acquire_image = nullptr;
    PFN_vkQueuePresentKHR present_image = nullptr;
};

// from no swap chain; false when it can't be made
bool CreateSwapChain(const VkSwapchainCreateInfoKHR& info, VulkanSwapChain& sc, VkSwapchainKHR& out);
// generation stopped, the context, then the swap chain
void DestroySwapChain(VkDevice dev, const VulkanSwapChain& sc, VkSwapchainKHR swap);
// after Configure, on the render thread's commands with depth and motion in SHADER_READ_ONLY_OPTIMAL
void Prepare(VkCommandBuffer cmd, const Frame& f);

}  // namespace fsr
