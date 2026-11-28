// The Vulkan swap chain's provider under the name its sources are built with (CMakeLists.txt), as Direct3D 12's has
// the same one; apart from fsr/vulkan.cpp, as the provider's headers bring the Direct3D 12 API's in
#define ffxProvider_Fsr3FrameGenerationSwapChain ffxProvider_Fsr3FrameGenerationSwapChainVK
#include "framegeneration/fsr3/include/ffx_provider_fsr3framegenerationswapchain.h"
#undef ffxProvider_Fsr3FrameGenerationSwapChain

#include "gpu/fsr/vulkan.h"

ffxProvider* fsr::vulkan::SwapChainProvider() { return &ffxProvider_Fsr3FrameGenerationSwapChainVK::GetInstance(); }
