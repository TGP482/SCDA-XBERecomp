#include "gpu/vulkan_api.h"

namespace gpu {

#define VK_DEFINE_FUNCTION(name) PFN_##name name = nullptr;
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
VK_GLOBAL_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_INSTANCE_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_DEVICE_FUNCTIONS(VK_DEFINE_FUNCTION)
#undef VK_DEFINE_FUNCTION

bool LoadVulkan() {
    // kept to the exit: a renderer swapped in later loads it again
    static HMODULE dll = LoadLibraryW(L"vulkan-1.dll");
    if (!dll) return false;
    auto proc = reinterpret_cast<void*>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(proc);
    if (!vkGetInstanceProcAddr) return false;
#define VK_LOAD_GLOBAL(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
    VK_GLOBAL_FUNCTIONS(VK_LOAD_GLOBAL)
#undef VK_LOAD_GLOBAL
    return vkCreateInstance && vkEnumerateInstanceExtensionProperties && vkEnumerateInstanceVersion;
}

void LoadInstanceFunctions(VkInstance instance) {
#define VK_LOAD_INSTANCE(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name));
    VK_INSTANCE_FUNCTIONS(VK_LOAD_INSTANCE)
#undef VK_LOAD_INSTANCE
}

const char* LoadDeviceFunctions(VkDevice device) {
    const char* missing = nullptr;
#define VK_LOAD_DEVICE(name)                                                      \
    name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));     \
    if (!name && !missing) missing = #name;
    VK_DEVICE_FUNCTIONS(VK_LOAD_DEVICE)
#undef VK_LOAD_DEVICE
    return missing;
}

}  // namespace gpu
