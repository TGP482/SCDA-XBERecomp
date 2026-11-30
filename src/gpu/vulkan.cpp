// The title's Direct3D 8 calls drawn with Vulkan
#include "gpu/vulkan_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_vulkan.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/log.h"
#include "gpu/backend_common.h"
#include "gpu/cas_shader.h"
#include "gpu/fsr.h"
#include "gpu/fsr_vulkan.h"
#include "gpu/pipeline_cache.h"
#include "gpu/smaa_shader.h"
#include "gpu/smaa_textures.h"
#include "gpu/texturedumper.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

#include "image_symbols.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kUploadSize = 64ull << 20;
// a draw with less than this left in the ring submits first
constexpr uint64_t kUploadReserve = 8ull << 20;
constexpr VkDeviceSize kBlockBytes = 64ull << 20;  // device memory taken at a time
constexpr size_t kSamplersMax = 2048;
constexpr uint32_t kPassConstantBytes = 256;
constexpr uint32_t kStages = 4;
constexpr int64_t kSaveIdleMs = 10000;
constexpr VkFormat kSwapFormat = VK_FORMAT_B8G8R8A8_UNORM;
constexpr VkFormat kHdr10SwapFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
constexpr VkImageLayout kAttachment = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout kReadOnly = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
constexpr VkImageLayout kCopySource = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr VkImageLayout kCopyDest = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
constexpr VkMemoryPropertyFlags kHostWrite = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kHostRead = kHostWrite | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr VkBufferUsageFlags kRingUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
constexpr VkImageUsageFlags kTextureUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kColorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kDepthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;

// FSR: the layouts its inputs and output are handed over in, its output's usage and format
constexpr VkImageLayout kShaderRead = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr VkImageLayout kStorage = VK_IMAGE_LAYOUT_GENERAL;
constexpr VkImageUsageFlags kStorageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr DXGI_FORMAT kUpscaledFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
// versus draws no view for TAA or FSR
constexpr bool kStory = std::string_view(IMAGE_XBE) != "sc4_adv.xbe";
constexpr uint64_t kSceneKey = 1ull << 63;  // a targets_ key's: the view's own target at FSR's scale

VkFormat Vk(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_BC1_UNORM: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case DXGI_FORMAT_BC2_UNORM: return VK_FORMAT_BC2_UNORM_BLOCK;
        case DXGI_FORMAT_BC3_UNORM: return VK_FORMAT_BC3_UNORM_BLOCK;
        case DXGI_FORMAT_BC7_UNORM: return VK_FORMAT_BC7_UNORM_BLOCK;
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R16_FLOAT: return VK_FORMAT_R16_SFLOAT;
        case DXGI_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case DXGI_FORMAT_R16G16B16A16_UNORM: return VK_FORMAT_R16G16B16A16_UNORM;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R16_SINT: return VK_FORMAT_R16_SINT;
        case DXGI_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_SINT;
        case DXGI_FORMAT_R16G16B16A16_SINT: return VK_FORMAT_R16G16B16A16_SINT;
        case DXGI_FORMAT_R10G10B10A2_UNORM: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        default: return VK_FORMAT_UNDEFINED;
    }
}

VkBlendFactor Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case kBlendDestColor: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: case 0x8003: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// CmpFunc counts from 1 as Direct3D does, Vulkan from 0
VkCompareOp Cmp(uint32_t v) { return VkCompareOp(CmpFunc(v) - 1); }

VkStencilOp StencilOp(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

VkSamplerAddressMode Address(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

VkPrimitiveTopology Topology(const Assembled& a) {
    if (a.topology == Topology::Points) return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    if (a.topology == Topology::Lines) {
        return a.strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    }
    return a.strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

// a pipeline's topology class, PsoKey::topo; draws set the strip or list kind
VkPrimitiveTopology TopologyClass(uint32_t topo) {
    if (topo == uint32_t(Topology::Points)) return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    return topo == uint32_t(Topology::Lines) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

bool Compressed(DXGI_FORMAT f) {
    return f == DXGI_FORMAT_BC1_UNORM || f == DXGI_FORMAT_BC2_UNORM || f == DXGI_FORMAT_BC3_UNORM ||
           f == DXGI_FORMAT_BC7_UNORM;
}

// bytes of a 4x4 block for the compressed formats, else of a texel
uint32_t FormatBytes(DXGI_FORMAT f) {
    if (f == DXGI_FORMAT_BC1_UNORM) return 8;
    return Compressed(f) ? 16 : 4;
}

VkRect2D Rect(const RECT& r) {
    uint32_t w = uint32_t(std::max<LONG>(r.right - r.left, 0));
    uint32_t h = uint32_t(std::max<LONG>(r.bottom - r.top, 0));
    return {{r.left, r.top}, {w, h}};
}

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    auto named = [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; };
    return std::any_of(list.begin(), list.end(), named);
}

int64_t NowMs() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

// Vulkan draws points as big as the vertex shader says, Direct3D one pixel
std::string WithPointSize(std::string s) {
    auto after = [&](const char* at, const char* add) {
        size_t p = s.find(at);
        if (p != std::string::npos) s.insert(p + std::strlen(at), add);
    };
    after("    float4 pos : SV_Position;\n", "    [[vk::builtin(\"PointSize\")]] float psize : PSIZE;\n");
    after("    VOut o;\n", "    o.psize = 1;\n");
    return s;
}

// a piece of a block of device memory, and where the CPU sees it when the block is mapped
struct Allocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint8_t* map = nullptr;
    int block = -1;
};

// device memory in kBlockBytes blocks handed out first fit, buffers and images in blocks of their own kind (their
// granularity); a resource over half a block takes a block of its own
class Memory {
public:
    void Init(VkPhysicalDevice pd, VkDevice dev) {
        vkGetPhysicalDeviceMemoryProperties(pd, &props_);
        dev_ = dev;
    }
    bool Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out);
    void Free(Allocation& a);
    void Release();

private:
    struct Block {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        uint32_t type = 0;
        bool linear = false;
        bool own = false;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset to size
    };
    int Type(uint32_t bits, VkMemoryPropertyFlags want) const;
    int NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own);
    static bool Carve(Block& b, const VkMemoryRequirements& r, VkDeviceSize& at);

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties props_{};
    std::vector<Block> blocks_;
};

int Memory::Type(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < props_.memoryTypeCount; i++) {
        if ((bits >> i & 1) && (props_.memoryTypes[i].propertyFlags & want) == want) return int(i);
    }
    return -1;
}

// an empty slot is used again
int Memory::NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    Block b;
    if (vkAllocateMemory(dev_, &ai, nullptr, &b.memory) != VK_SUCCESS) return -1;
    if (props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* p = nullptr;
        vkMapMemory(dev_, b.memory, 0, VK_WHOLE_SIZE, 0, &p);
        b.map = static_cast<uint8_t*>(p);
    }
    b.type = type;
    b.linear = linear;
    b.own = own;
    if (!own) b.free[0] = size;
    auto empty = std::find_if(blocks_.begin(), blocks_.end(), [](const Block& o) { return !o.memory; });
    if (empty != blocks_.end()) {
        *empty = std::move(b);
        return int(empty - blocks_.begin());
    }
    blocks_.push_back(std::move(b));
    return int(blocks_.size() - 1);
}

// first fit of r in b's free ranges, the rest of the range kept free
bool Memory::Carve(Block& b, const VkMemoryRequirements& r, VkDeviceSize& at) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        VkDeviceSize first = it->first;
        VkDeviceSize end = first + it->second;
        VkDeviceSize start = (first + r.alignment - 1) & ~(r.alignment - 1);
        if (start + r.size > end) continue;
        b.free.erase(it);
        if (start > first) b.free[first] = start - first;
        if (start + r.size < end) b.free[start + r.size] = end - start - r.size;
        at = start;
        return true;
    }
    return false;
}

bool Memory::Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out) {
    int type = Type(r.memoryTypeBits, want);
    if (type < 0) return false;
    bool own = r.size > kBlockBytes / 2;
    VkDeviceSize at = 0;
    int index = -1;
    for (size_t i = 0; !own && i < blocks_.size(); i++) {
        Block& b = blocks_[i];
        bool fits = b.memory && !b.own && b.type == uint32_t(type) && b.linear == linear;
        if (fits && Carve(b, r, at)) {
            index = int(i);
            break;
        }
    }
    if (index < 0) {
        index = NewBlock(uint32_t(type), own ? r.size : kBlockBytes, linear, own);
        if (index < 0) return false;
        if (!own && !Carve(blocks_[size_t(index)], r, at)) return false;
    }
    Block& b = blocks_[size_t(index)];
    out = {b.memory, at, r.size, b.map ? b.map + at : nullptr, index};
    return true;
}

// the range goes back, joined to its free neighbours; a block of its own goes whole
void Memory::Free(Allocation& a) {
    if (a.block < 0) return;
    Block& b = blocks_[size_t(a.block)];
    if (b.own) {
        vkFreeMemory(dev_, b.memory, nullptr);
        b = Block{};
        a = {};
        return;
    }
    VkDeviceSize start = a.offset;
    VkDeviceSize size = a.size;
    auto next = b.free.lower_bound(start);
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == start) {
            start = prev->first;
            size += prev->second;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && start + size == next->first) {
        size += next->second;
        b.free.erase(next);
    }
    b.free[start] = size;
    a = {};
}

void Memory::Release() {
    for (Block& b : blocks_) {
        if (b.memory) vkFreeMemory(dev_, b.memory, nullptr);
    }
    blocks_.clear();
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    Allocation mem;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;    // what shaders read: the colour, or a depth image's depth
    VkImageView attach = VK_NULL_HANDLE;  // a depth image's depth and stencil as an attachment
    VkImageView stencil = VK_NULL_HANDLE;  // a depth image's stencil in green, made when a pass reads it
    Allocation mem;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t samples = 1;
};

// what CreateImage makes: 3D with depth over 1, a cube with six faces
struct ImageDesc {
    VkFormat format;
    uint32_t w;
    uint32_t h;
    VkImageUsageFlags usage;
    uint32_t depth = 1;
    uint32_t levels = 1;
    bool cube = false;
    uint32_t samples = 1;
};

// what a frame lets go of once the GPU is past it
struct Garbage {
    std::vector<Image> images;
    std::vector<Buffer> buffers;
    std::vector<VkSampler> samplers;
};

// a piece of the frame's upload ring, or of a buffer of its own for what does not fit
struct Alloc {
    VkBuffer buffer;
    VkDeviceSize offset;
    uint8_t* cpu;
};

struct Target : TargetBase {
    Image img;
    bool scene = false;              // the view's own while FSR draws it at the render resolution
    uint64_t scene_cleared = ~0ull;  // the present it was last cleared at, as the game clears the output's
    // single sample copy draws read: of the target being drawn to, or a multisampled one resolved
    Image fb;
};

struct Tex {
    Image img;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint32_t w = 0;  // as created, BC sizes rounded up to whole blocks
    uint32_t h = 0;
    uint64_t sig = 0;
    uint64_t frame = 0;
    bool norm = false;  // a normalization cube
    Tex* swap = nullptr;  // the texture pack's image drawn in its place
    uint64_t pack_key = 0;      // its pack image is still loading
    uint32_t pack_gen = 0;      // texturedumper::Generation the key was taken at, 0 after new bytes
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures : StageInfo {
    VkImageView view[kStages];
    uint32_t levels[kStages];  // mip levels of the view
};

// what a draw or a pass binds: the constants at b0 and b1, views at t0 to t3, samplers at s0 to s3
struct Bindings {
    VkDescriptorBufferInfo cb[2];
    VkImageView views[kStages];
    VkSampler samplers[kStages];
};

// a sampler as a stage asks for it: filters, address modes, anisotropy, the comparison (+1, 0 for none), level range
// and the border colour, which is left zero unless an address mode reads it
struct SamplerDesc {
    uint32_t min;
    uint32_t mag;
    uint32_t mip;
    uint32_t u;
    uint32_t v;
    uint32_t w;
    uint32_t aniso;
    uint32_t compare;
    float bias;
    float min_lod;
    float max_lod;
    float border[4];
};

// a full screen pass's pipeline: its source and entry points, then the target's format and samples and the blend
// Multiply: colour times the target's, its alpha kept; AlphaOnly writes alpha alone
enum class PassBlend : uint32_t { Replace, Over, Factor, Multiply, AlphaOnly };
struct PassKey {
    const char* hlsl;
    const char* vs;
    const char* ps;
    VkFormat format;
    uint32_t samples = 1;
    PassBlend blend = PassBlend::Replace;
    const char* defines = "";
};

// what a full screen pass reads at t0 to t3, made readable before its target opens
struct PostInputs {
    Image* img[4];
};

// CAS's inputs: the colour, and the picture its alpha comes from with the uv shift that takes the jitter out
struct SharpenInputs {
    Image* color;
    Image* alpha;
    float shift[2];
};

// a pass of kAoHlsl or kSoftShadowHlsl: its target and the scissor inside it, the blend, what it reads at t0 to t3
// made readable first, a view in place of an image's own where one is given; ms: the depth it reads is multisampled
struct ScenePass {
    const char* hlsl;
    const char* entry;
    Image* out;
    RECT scissor;
    PassBlend blend = PassBlend::Replace;
    Image* reads[4] = {};
    VkImageView views[4] = {};
    bool ms = false;
};

// what the ambient occlusion passes share: kAoHlsl's constants, the scene rectangle, whether it is GTAO
struct AoFrame {
    float c[20];
    RECT rect;
    bool gtao;
};

// what the soft shadow passes share: kSoftShadowHlsl's constants, the scene's viewport in its pixels
struct SoftShadowFrame {
    float c[12];
    RECT rect;
};

// Shrink's settings past the source and the size
struct ShrinkOptions {
    uint32_t taps = 1;
    float mul = 1;
};

// what a pipeline is made of past its shaders, the parts draws and passes differ in
struct PipelineParts {
    VkShaderModule vs;
    VkShaderModule ps;
    const VkPipelineVertexInputStateCreateInfo* input;
    VkPrimitiveTopology topology;
    const VkPipelineRasterizationStateCreateInfo* raster;
    uint32_t samples;
    const VkPipelineDepthStencilStateCreateInfo* depth;
    const VkPipelineColorBlendAttachmentState* blend;  // null without a colour target
    VkFormat color;
    VkFormat depth_format;  // undefined without a depth target
    std::span<const VkDynamicState> dynamic;
    VkPipelineCreateFlags flags;
    bool motion = false;  // TAA's drawn motion beside the colour, blend[1] its blend
};

// an image as FSR takes it
fsr::Image FsrImage(const Image& i) { return {nullptr, uint32_t(i.format), i.w, i.h, i.image}; }

// the core feature structs, chained; never copied, as they point at each other
struct CoreFeatures {
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
};

// the acquire and present semaphores of a frame that is shown
struct Presenting {
    VkSemaphore acquired;
    VkSemaphore rendered;
};

constexpr VkDynamicState kPassDynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                           VK_DYNAMIC_STATE_BLEND_CONSTANTS};
// only the factor blend reads the blend constants
constexpr uint32_t kPassDynamicNoFactor = 2;
// a draw sets its strip or list kind and, with vertex buffers, their strides
constexpr VkDynamicState kDrawDynamic[] = {
    VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS,    VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
constexpr uint32_t kDrawDynamicNoVertices = uint32_t(std::size(kDrawDynamic)) - 1;

// the stages and accesses an image's layout stands for, on either side of a barrier
struct Use {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};

Use UseOf(VkImageLayout l, bool depth) {
    switch (l) {
        case kAttachment:
            if (depth) {
                return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
            }
            return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
        case kReadOnly: return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case kCopySource: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case kCopyDest: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        case kShaderRead: return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT};
        case kStorage:
            return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT};
        // undefined and present: a swap chain image's acquire semaphore is waited at colour output
        default: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE};
    }
}

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points) override;
    void Present(const Surface& front, bool pillarbox) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;
    void Occlusion(const State& s, const float p[kOcclusionParams]) override;
    void FilterShadows(const State& s, const float p[kShadowFilterParams]) override;
    void ApplyShadows(const State& s) override;
    void SceneBegin(const SceneView& v) override;
    void SceneEnd(const State& s) override;
    void HudBegin(const State& s) override;
    void WaitGpuFrame(uint64_t n) override;
    bool Lost() override { return lost_; }

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer upload = VK_NULL_HANDLE;  // texture uploads, run before cmd
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        Buffer ring;
        uint64_t used = 0;
        uint64_t value = 0;  // the timeline value its last submit signals
        VkSemaphore acquired = VK_NULL_HANDLE;
        Garbage garbage;
    };

    // Init, in order, each callee right after its caller
    bool CreateInstance();
    bool CreateSurface(HWND hwnd);
    bool PickDevice();
    bool CreateDevice();
    void AskFsrFeatures(CoreFeatures& want);
    void PlanGenerationQueues(std::vector<uint32_t>& counts);
    void PickDepthFormat();
    bool CreateLayouts();
    void CreatePipelineCache();
    bool CreateFrames();
    void CreateDummies();
    void CreateSamplers();
    bool InitUi();
    static PFN_vkVoidFunction UiFunction(const char* name, void* self);
    void LoadSettings();
    void LatchFeatureSettings(const app::Settings& set);
    void ReleasePackTextures();

    // resources
    bool CreateImage(const ImageDesc& d, Image& out);
    void DestroyImage(Image& i);
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, Buffer& out);
    void DestroyBuffer(Buffer& b);
    void Retire(Image& i);
    void Retire(Buffer& b);
    void DestroyGarbage(Garbage& g);
    Alloc Upload(uint64_t size, uint64_t align);

    // recording
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    VkCommandBuffer Cmd() { return CurrentFrame().cmd; }
    void Begin();
    void Submit(bool wait, const Presenting* p = nullptr);
    void RecycleFrame(Frame& f);
    uint64_t Completed();
    void WaitValue(uint64_t v);
    void Transition(Image& img, VkImageLayout to);
    void UploadTransition(Image& img, VkImageLayout to);
    void BeginRendering(Image* color, Image* depth, Image* motion = nullptr);
    void EndRendering();
    void SetViewport(float x, float y, float w, float h);
    void SetScissor(const RECT& r);
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(Image& dst);
    void PushBindings(const Bindings& b);

    // pipelines
    VkShaderModule EnsureModule(uint64_t hash, ID3DBlob* code);
    VkResult CreateGraphicsPipeline(const PipelineParts& p, VkPipeline& out);
    VkPipeline EnsurePassPipeline(const PassKey& k);
    // factor: the blend constant of a factor blend pass
    void DrawFullScreen(VkPipeline p, const void* constants, size_t bytes, const VkImageView views[kStages],
                        const float* factor = nullptr);
    void Blit(VkImageView src, const float uvrect[4], const BlitOptions& o = {});
    bool DrawPostPass(const char* entry, Image& out, const PostInputs& in, std::span<const float> p,
                      const PostOptions& o = {});
    bool CreatePostImage(Image& t, DXGI_FORMAT f, uint32_t w, uint32_t h);
    void ClearImage(Image& img, const float c[4]);
    // Resolve, then its steps in call order
    void Resolve(Target& t);
    bool EnsureBloomTargets(uint32_t bw, uint32_t bh);
    bool EnsureExposureTarget();
    float UpdateExposureBlend(float adaptation_time);
    void DrawBloom(const PostInputs& in, const Target& t, uint32_t bw, uint32_t bh);
    void EnterHdr(Target& t);
    // Smaa, then its steps in call order
    Image* Smaa(Image& src, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool EnsureSmaaLookups();
    bool EnsureSmaaTargets(DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool DrawSmaaPasses(Image& src, const char* hlsl);
    bool DrawScenePass(const ScenePass& p, const float* c, size_t bytes);
    VkImageView EnsureStencilView(Image& img);
    // Occlusion, in order, each callee right after its caller
    bool EnsureAoTargets(uint32_t w, uint32_t h);
    void DrawOcclusionPasses(Target& rt, Target& ds, const AoFrame& f);
    // FilterShadows, in order, each callee right after its caller
    bool EnsureSoftShadowTargets(uint32_t w, uint32_t h);
    bool DrawSoftShadowPasses(Target& rt, Target& ds, const SoftShadowFrame& f);
    // TAA: Draw marks what writes motion, BindTargets attaches the drawn motion, SceneEnd resolves in order
    uint32_t SurfaceOutput(uint32_t output, uint64_t geometry);
    const float* MatchMotion(uint64_t signature, const State& s);
    bool EnsureTaaTargets(const Target& rt);
    void ClearDrawnMotion();
    bool DrawMotion(Target& ds, const MotionView& view);
    bool ResolveTaa(Target& rt, bool reset);
    bool Sharpen(const SharpenInputs& in, Target& out);
    void LogScene(bool ok, bool upscale, const Target& rt);
    // FSR: the render scale of every target but the view's, and of the view's; SceneEnd upscales in order
    bool Fsr() const { return kStory && app::Get().fsr && fsr::Upscaling(); }
    float BaseScale() const;
    float SceneScale() const;
    uint64_t SlotKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    void ClearSceneTarget(Target& t);
    bool UpscaleScene(const State& s, Target& rt, Target& ds, bool reset);
    bool EnsureUpscaleImages(const Target& rt, const Target& out);
    bool DrawFsrInputs(Target& rt);
    fsr::Frame FsrFrame(const Image& color, const Image& depth, bool reset) const;
    void UpscaleDepth(Target& ds, Target& out);
    // FSR frame generation: its swap chain made or dropped with the setting, then once a frame its inputs, the frame
    // without the HUD and its configuration before the present
    bool GenerationWanted() const;
    void RecreateSwapChain();
    bool EnsureDepthOne(uint32_t w, uint32_t h);
    void PrepareGeneration(Target& rt, Target& ds, bool reset);
    void ConfigureGeneration(bool enabled, uint32_t render_w, uint32_t render_h);
    bool EnsureHudless();
    void DrawHudLayer(Target* t, VkImageView r, bool pillarbox);
    bool ToneHudless();

    // targets
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    bool CreateTargetResource(Target& t, bool shadow, bool blur);
    void ClearWhole(Image& img, bool depth);
    void ReleaseTargets();
    uint32_t Samples(uint32_t want);
    void UploadTarget(Target& t, const Surface& s);
    bool CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h, Image& out);
    VkImageView EnsureFeedbackCopy(Target& t);
    Image* ReadableImage(Target& t);

    // Draw, in call order, each callee right after its caller
    bool BindTargets(const State& s);
    bool EnterHdrForScene(const State& s, const Assembled& a);
    uint64_t EnsureVertexShader(const State& s, const Assembled& a, const DrawShaders& sh);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    VkImageView BindTexture(const State& s, int stage, DrawTextures& stages);
    VkImageView BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, DrawTextures& stages);
    VkImageView BindGuestTexture(int stage, const TextureDesc& d, const FormatInfo& fi, DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    uint64_t EnsurePixelShader(const PixelKey& pk, uint64_t pkey);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    VkPipeline EnsurePipeline(const PsoKey& k, bool wait);
    void TakeBuilt();
    void DeliverBuilt(uint64_t h, VkPipeline p);
    VkPipeline CreatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps, bool compile, bool& pending);
    void UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                         GuestSize size, DrawConstants& c, Bindings& b);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, const DrawTextures& stages, Bindings& b);
    VkSampler EnsureSampler(const SamplerDesc& d);
    void SetViewportScissor(const State& s, uint32_t gw);
    void SetBlendFactorStencilRef(const State& s);
    void DrawGeometry(const Assembled& a);

    // Clear's arguments past the state
    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<RECT>& rs);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
    };
    void CopyByDraw(const Target& src_t, Image& src, Target& dst_t, const CopyList& l);
    void CopyByRegion(const Target& src_t, Image& src, Target& dst_t, const CopyList& l);

    // Present, in call order, each callee right after its caller
    void DetectHdr();
    void ResizeSwap();
    // hdr: HDR10 where the surface has it, else SDR
    bool CreateSwapChain(uint32_t w, uint32_t h, bool vsync, bool hdr);
    VkPresentModeKHR PresentMode(bool vsync);
    void DestroySwapImages();
    bool ReplaceSwapChain(VkSwapchainCreateInfoKHR& ci, VkSwapchainKHR& fresh);
    void DropSwapChain();
    void UploadGammaRamp(uint32_t brightness, uint32_t contrast);
    bool Acquire(VkSemaphore acquired, uint32_t& index);
    void DrawFrame(Target* t, bool pillarbox, uint32_t index);
    VkImageView PrepareShownFrame(Target* t);
    // ui: the F10 panel over it, which the frame without the HUD leaves out
    void DrawOutput(VkImageView r, bool pillarbox, Image& out, bool ui = true);
    void DrawSdrFrame(VkImageView r, bool pillarbox, Image& bb, bool ui = true);
    bool EnsureOutTargets();
    void DrawHdrFrame(VkImageView r, bool pillarbox, Image& bb, bool ui = true);
    void BlitFrame(VkImageView r, bool pillarbox, DXGI_FORMAT rtv);
    void RenderUi();
    void PresentImage(uint32_t index);
    void ReleaseOldTextures();
    void ResetFrame();
    void CountFps();
    void ApplySettings();
    void SavePipelinesWhenIdle();
    void SavePipelineFile();

    // reading targets back
    bool Shrink(Image& src, Image& down, uint32_t w, uint32_t h, const ShrinkOptions& o);
    Image* PrepareCopySource(Target& t, Image& down);
    void CopyToBuffer(Image& src, const Buffer& b, uint32_t w, uint32_t h);
    bool ReadBack(Image& src, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    // F3's capture: the targets as the frame leaves them, the textures its draws read
    void FinishCapture(const Surface& front);
    void CapStep(const Surface& rt);
    void CapSave(Target& t, const char* name);
    void CapSave(Image& src, uint32_t w, uint32_t h, float mul, const char* name);
    struct Late;
    void ResetLate(Late& l, const Target& t);
    void RecordLateCopy(Late& l, uint32_t slot, Image& src);

    VkInstance instance_ = VK_NULL_HANDLE;
    bool colorspace_ext_ = false;  // the instance has VK_EXT_swapchain_colorspace, for HDR10
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    uint32_t family_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    bool device_ready_ = false;  // every device function loaded
    VkQueue queue_ = VK_NULL_HANDLE;
    Memory memory_;
    // optional features the device has
    bool aniso_ = false;
    bool wireframe_ = false;
    bool robust_ = false;
    bool bias_control_ = false;  // depth bias in 24 bit units on a float depth buffer
    bool custom_border_ = false;
    bool fsr_ready_ = false;  // storage images read and written without a format, as FSR's shaders have them
    uint32_t custom_borders_ = 0;
    uint32_t custom_borders_max_ = 0;
    VkFormat depth_format_ = VK_FORMAT_UNDEFINED;
    bool depth_linear_ = false;  // the depth format filters linearly, for shadow comparisons
    bool hdr_ok_ = false;        // kHdrFormat draws and blends: shader model 3.0 HDR and HDR10 output need it
    VkDeviceSize ubo_align_ = 256;

    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    std::filesystem::path pipeline_file_;
    std::atomic<uint32_t> unsaved_{0};
    std::atomic<int64_t> last_new_ms_{0};
    std::atomic<bool> saving_{false};

    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    uint64_t value_ = 0;  // the last value a submit signals
    std::atomic<bool> lost_{false};
    std::atomic<uint64_t> present_value_[kFrames + 1] = {};  // by presents_, for WaitGpuFrame

    // the open render pass instance
    bool rendering_ = false;
    Image* open_color_ = nullptr;
    Image* open_depth_ = nullptr;
    Image* open_motion_ = nullptr;
    bool attachments_written_ = false;  // an instance ended since the last barrier over attachment writes

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swap_format_ = kSwapFormat;
    std::vector<Image> swap_images_;
    std::vector<VkSemaphore> rendered_;  // per swap chain image, waited by its present
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;
    bool vsync_ = true;
    bool swap_stale_ = false;  // out of date or suboptimal: made again at the next present
    bool minimized_ = false;
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool ui_ready_ = false;
    bool ready_ = false;  // Init went through

    // a stage without a texture reads zero from one of its kind
    Image dummy_[4];  // by TexKind, none as 2D
    VkSampler linear_ = VK_NULL_HANDLE;
    VkSampler point_ = VK_NULL_HANDLE;
    Image lut_;
    uint32_t ramp_set_ = ~0u;  // brightness << 8 | contrast the lookup holds, ~0u rebuilds it
    std::vector<uint8_t> game_ramp_;  // red, green, blue, 256 each; empty until the game sets one
    bool gamma_ = false;

    ShaderStore shaders_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, VkShaderModule> modules_;  // by source hash, the build threads' too
    std::mutex modules_lock_;
    std::unordered_map<uint64_t, VkPipeline> pipelines_;
    std::unordered_map<uint64_t, VkPipeline> pass_pipelines_;  // null when a pass's shaders failed
    std::unordered_map<uint64_t, VkSampler> samplers_;
    // async shaders: a pipeline that needs a compiler is built on the build threads, its draws skipped until it is back
    bool async_ = false;
    bool skipped_frame_ = false;
    bool shown_ = false;
    std::chrono::steady_clock::time_point shown_t_;
    std::unordered_set<uint64_t> building_;
    std::vector<std::pair<uint64_t, VkPipeline>> built_;
    std::mutex built_lock_;
    std::atomic<bool> built_ready_{false};

    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, Tex> textures_;
    std::unordered_map<uint64_t, Tex> pack_textures_;  // texture pack images by key, kept for the run
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's target is made again
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    float scale_ = 1.0f;
    float scene_scale_ = 1.0f;
    bool upscaling_ = false;  // FSR: the view is open and drawn at scene_scale_, upscaled into its output
    Image fsr_in_;            // the view's colour in a format FSR reads
    Image upscaled_;          // FSR's output, sharpened into the output's target
    // frame generation: its swap chain in use, the setting it was made for, the present last configured, the frame's
    // part of the back buffer; the queues its swap chain takes beside the game's, when the device has them
    bool generation_swap_ = false;
    bool generation_wanted_ = false;
    uint64_t configured_ = ~0ull;
    uint32_t frame_rect_[4] = {};
    bool fg_queues_ = false;
    uint32_t fg_present_index_ = 0;
    uint32_t fg_acquire_index_ = 0;
    fsr::VulkanSwapChain fg_;
    Image depth_one_;  // a multisampled view's depth at its first sample
    // the view's output as its post effects left it, then at the back buffer's size the frame as shown, without the
    // HUD and the HUD alone
    struct Hudless {
        Image frame;
        DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
        uint64_t kept = ~0ull;
        bool hdr = false;  // over the HDR headroom, unlike the shown frame
        Image toned;       // frame tone mapped as the shown one
        Image shown;
        Image bare;
        Image layer;
        uint64_t used = ~0ull;
    } hudless_;
    uint32_t shadow_res_ = 0;  // app::Settings::shadow_resolution the targets were made for
    uint32_t msaa_ = 1;        // samples in use
    uint32_t msaa_set_ = 0;    // app::Settings::msaa they came from
    // shader model 3.0 features, from the settings at each present
    bool sm3_ = false;
    bool hdr_ = false;
    bool tone_ = false;
    // HDR10 output: the window's display, the output asked and in use, the frame and panel targets it draws first
    ComPtr<IDXGIFactory4> factory_;  // tells the display's colour space and brightness
    HMONITOR hdr_mon_ = nullptr;
    bool hdr_display_ = false;
    bool hdr_want_ = false;
    bool hdr_out_ = false;
    float paper_nits_ = kDefaultPaperNits;
    float peak_nits_ = kDefaultPeakNits;
    Image out_[2];
    // resolve: quarter size bloom pair, the exposure pixel kept across frames
    Image bloom_[2];
    Image expo_;
    bool expo_fresh_ = true;
    std::chrono::steady_clock::time_point expo_t_ = std::chrono::steady_clock::now();
    // SMAA: edges, blend weights and the blended frame, at the frame's size; its two lookups
    Image smaa_[3];
    Image smaa_lut_[2];
    DXGI_FORMAT smaa_fmt_ = DXGI_FORMAT_UNKNOWN;
    // ambient occlusion: the raw pass and its first blur, each with view z beside it
    Image ao_[2];
    // Chaos Theory's soft shadows: the targets, the scene size they were made for, and what ApplyShadows writes back
    Image soft_[kSoftShadowTargets];
    uint32_t soft_w_ = 0;
    uint32_t soft_h_ = 0;
    uint32_t soft_scale_ = 1;  // the copy and the mask over Chaos Theory's 256x256 and 128x128
    uint32_t soft_rt_ = 0;     // surface data of the scene FilterShadows filtered, 0 when none is pending
    SoftShadowFrame soft_frame_{};
    // TAA: the view between SceneBegin and SceneEnd, its draws to back buffer sized targets offset by jitter host
    // pixels; motion, the history pair and the motion the draws wrote at the scene's size and format
    struct Taa {
        bool open = false;
        bool jittered = false;  // for TAA or FSR, not frame generation alone
        SceneView view{};
        bool cleared = false;  // the drawn motion, this view
        MotionHistory draws;
        std::unordered_set<uint64_t> surfaces;  // GeometryKey of the draws that wrote motion
        uint32_t motion_draws = 0;
        uint32_t matched = 0;
        bool fresh = true;  // the history holds nothing yet
        float jitter[2] = {};
        uint32_t phase = 0;
        float last[16] = {};  // WorldToScreen of the view last resolved
        uint64_t last_present = 0;
        Image drawn;
        Image motion;
        Image reactive;  // FSR's, from the drawn motion's blue
        Image history[2];
        uint32_t now = 0;  // the history written last
        uint32_t w = 0;
        uint32_t h = 0;
        DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    } taa_;
    bool motion_want_ = false;   // the draw writes motion when its target is the view's
    uint32_t scene_output_ = 0;  // SceneOutput of the draw
    bool bound_motion_ = false;  // the drawn motion is attached beside bound_rt_

    // surfaces locked without a wait: copies in flight, the newest finished one goes to guest memory
    struct Late {
        Buffer rb[kFrames];
        uint64_t value[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        Image down;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t next = 0;
    };
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;                    // DeliverLate runs on the title's thread
    std::atomic<uint64_t> presents_seen_{0};  // presents_ for DeliverLate

    CaptureLog cap_;
    // a texture a captured draw read, by guest data: saved from textures_ as the frame ends
    struct CapTex {
        uint32_t data;
        uint32_t w;
        uint32_t h;
    };
    std::vector<CapTex> cap_tex_;

    Assembled asm_;  // kept between draws for its buffers
    uint64_t presents_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    HWND hwnd = static_cast<HWND>(app::Window());
    fsr::Load();
    if (!LoadVulkan()) {
        LOGE("vulkan: vulkan-1.dll not found");
        return false;
    }
    if (!CreateInstance() || !CreateSurface(hwnd) || !PickDevice() || !CreateDevice()) return false;
    memory_.Init(physical_, device_);
    if (fsr_ready_) fsr::SetDevice(device_, physical_, reinterpret_cast<void*>(vkGetDeviceProcAddr));
    PickDepthFormat();
    if (depth_format_ == VK_FORMAT_UNDEFINED) {
        LOGE("vulkan: no depth format");
        return false;
    }
    VkFormatProperties hdr;
    vkGetPhysicalDeviceFormatProperties(physical_, Vk(kHdrFormat), &hdr);
    constexpr VkFormatFeatureFlags hdr_need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    hdr_ok_ = (hdr.optimalTilingFeatures & hdr_need) == hdr_need;
    if (!hdr_ok_) LOGR("vulkan: no 16 bit unorm targets, shader model 3.0 HDR and HDR10 output stay off");
    if (!CreateLayouts()) return false;
    cache::OpenShaderFiles();
    CreatePipelineCache();
    if (!CreateFrames()) return false;
    // a minimized window gets its swap chain once it is back
    RECT rc;
    GetClientRect(hwnd, &rc);
    bool vsync = app::Get().vsync;
    if (!CreateSwapChain(std::max<LONG>(rc.right - rc.left, 1), std::max<LONG>(rc.bottom - rc.top, 1), vsync,
                         false) &&
        !minimized_) {
        return false;
    }
    Begin();
    CreateDummies();
    CreateSamplers();
    if (!InitUi()) return false;
    LoadSettings();
    ready_ = true;
    LOGR("vulkan: %ux%u guest, %ux%u window, render scale %.3f", width, height, bb_w_, bb_h_, scale_);
    return true;
}

// a renderer swap: the build threads let go of this one, the GPU finishes, the pipelines are saved
VulkanBackend::~VulkanBackend() {
    cache::DropJobs();
    if (device_ && device_ready_) {
        vkDeviceWaitIdle(device_);
        if (ui_ready_) {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplVulkan_Shutdown();
        }
        DropSwapChain();
        fsr::Shutdown();
        SavePipelineFile();
        for (auto& [key, t] : targets_) {
            DestroyImage(t.img);
            DestroyImage(t.fb);
        }
        for (auto& [data, tx] : textures_) DestroyImage(tx.img);
        for (auto& [key, tx] : pack_textures_) DestroyImage(tx.img);
        for (auto& [data, l] : late_) {
            for (Buffer& b : l.rb) DestroyBuffer(b);
            DestroyImage(l.down);
        }
        for (Frame& f : frames_) {
            DestroyGarbage(f.garbage);
            DestroyBuffer(f.ring);
            vkDestroyCommandPool(device_, f.pool, nullptr);
            vkDestroySemaphore(device_, f.acquired, nullptr);
        }
        vkDestroySemaphore(device_, timeline_, nullptr);
        for (auto& [h, p] : pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [h, p] : built_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [h, p] : pass_pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [h, m] : modules_) vkDestroyShaderModule(device_, m, nullptr);
        for (auto& [h, s] : samplers_) vkDestroySampler(device_, s, nullptr);
        vkDestroySampler(device_, linear_, nullptr);
        vkDestroySampler(device_, point_, nullptr);
        for (Image& d : dummy_) DestroyImage(d);
        DestroyImage(lut_);
        for (Image* i : {&out_[0], &out_[1], &bloom_[0], &bloom_[1], &expo_, &smaa_[0], &smaa_[1], &smaa_[2],
                         &smaa_lut_[0], &smaa_lut_[1], &ao_[0], &ao_[1], &taa_.drawn, &taa_.motion,
                         &taa_.reactive, &taa_.history[0], &taa_.history[1], &fsr_in_, &upscaled_, &depth_one_,
                         &hudless_.frame, &hudless_.toned, &hudless_.shown, &hudless_.bare, &hudless_.layer}) {
            DestroyImage(*i);
        }
        for (Image& i : soft_) DestroyImage(i);
        vkDestroyDescriptorPool(device_, ui_pool_, nullptr);
        vkDestroyPipelineLayout(device_, layout_, nullptr);
        vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
        vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        memory_.Release();
    }
    if (device_ && vkDestroyDevice) vkDestroyDevice(device_, nullptr);
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

bool VulkanBackend::CreateInstance() {
    uint32_t version = 0;
    vkEnumerateInstanceVersion(&version);
    if (version < VK_API_VERSION_1_3) {
        LOGE("vulkan: version %u.%u, 1.3 is needed", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version));
        return false;
    }
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "SCDA";
    ai.apiVersion = VK_API_VERSION_1_3;
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> available(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, available.data());
    std::vector<const char*> extensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    colorspace_ext_ = HasExtension(available, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    if (colorspace_ext_) extensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    ci.enabledExtensionCount = uint32_t(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();
    if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) {
        instance_ = VK_NULL_HANDLE;
        LOGE("vulkan: no instance");
        return false;
    }
    LoadInstanceFunctions(instance_);
    return true;
}

bool VulkanBackend::CreateSurface(HWND hwnd) {
    VkWin32SurfaceCreateInfoKHR si{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    si.hinstance = GetModuleHandleW(nullptr);
    si.hwnd = hwnd;
    if (vkCreateWin32SurfaceKHR(instance_, &si, nullptr, &surface_) != VK_SUCCESS) {
        surface_ = VK_NULL_HANDLE;
        LOGE("vulkan: no surface for the window");
        return false;
    }
    return true;
}

// a graphics queue family that presents to the surface, -1 without one
int PresentingFamily(VkPhysicalDevice pd, VkSurfaceKHR surface) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, families.data());
    for (uint32_t i = 0; i < n; i++) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &present);
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) return int(i);
    }
    return -1;
}

// what the renderer cannot draw without: Vulkan 1.3's dynamic rendering, synchronization 2, timeline semaphores
// and pipeline cache control, BC textures, push descriptors and a swap chain
bool Usable(VkPhysicalDevice pd, const VkPhysicalDeviceProperties& p) {
    if (p.apiVersion < VK_API_VERSION_1_3) return false;
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ext.data());
    bool swapchain = HasExtension(ext, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (!swapchain || !HasExtension(ext, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) return false;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(pd, &f);
    return f.features.textureCompressionBC && f.features.independentBlend && f12.timelineSemaphore &&
           f13.dynamicRendering && f13.synchronization2 && f13.pipelineCreationCacheControl;
}

// the dedicated GPU first on hybrid laptops, as Direct3D asks for the high performance one
int DeviceRank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 1;
        default: return 0;
    }
}

bool VulkanBackend::PickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance_, &n, devices.data());
    int best_rank = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        int family = PresentingFamily(pd, surface_);
        bool usable = family >= 0 && Usable(pd, p);
        LOGR("Vulkan device: %s, Vulkan %u.%u%s", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
             VK_API_VERSION_MINOR(p.apiVersion), usable ? "" : ", lacks what the renderer needs");
        if (!usable || DeviceRank(p.deviceType) <= best_rank) continue;
        best_rank = DeviceRank(p.deviceType);
        physical_ = pd;
        props_ = p;
        family_ = uint32_t(family);
    }
    if (!physical_) {
        LOGE("vulkan: no device with Vulkan 1.3, push descriptors and BC textures");
        return false;
    }
    LOGR("Vulkan adapter: %s, driver %08X", props_.deviceName, props_.driverVersion);
    ubo_align_ = std::max<VkDeviceSize>(props_.limits.minUniformBufferOffsetAlignment, 16);
    return true;
}

bool VulkanBackend::CreateDevice() {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, ext.data());
    // the optional extensions' features asked only where the device has them
    bool has_bias = HasExtension(ext, VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME);
    bool has_border = HasExtension(ext, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    VkPhysicalDeviceDepthBiasControlFeaturesEXT bias{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 has{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (has_bias) {
        bias.pNext = has.pNext;
        has.pNext = &bias;
    }
    if (has_border) {
        border.pNext = has.pNext;
        has.pNext = &border;
    }
    vkGetPhysicalDeviceFeatures2(physical_, &has);
    bias_control_ = has_bias && bias.depthBiasControl && bias.leastRepresentableValueForceUnormRepresentation &&
                    bias.depthBiasExact;
    custom_border_ = has_border && border.customBorderColors && border.customBorderColorWithoutFormat;
    if (custom_border_) {
        VkPhysicalDeviceCustomBorderColorPropertiesEXT bp{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &bp};
        vkGetPhysicalDeviceProperties2(physical_, &p2);
        custom_borders_max_ = bp.maxCustomBorderColorSamplers;
    }
    aniso_ = has.features.samplerAnisotropy;
    wireframe_ = has.features.fillModeNonSolid;
    robust_ = has.features.robustBufferAccess;

    std::vector<const char*> names = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (bias_control_) names.push_back(VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME);
    if (custom_border_) names.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    VkPhysicalDeviceDepthBiasControlFeaturesEXT want_bias{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT};
    want_bias.depthBiasControl = want_bias.leastRepresentableValueForceUnormRepresentation =
        want_bias.depthBiasExact = VK_TRUE;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT want_border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    want_border.customBorderColors = want_border.customBorderColorWithoutFormat = VK_TRUE;
    CoreFeatures want;
    want.f13.dynamicRendering = want.f13.synchronization2 = want.f13.pipelineCreationCacheControl = VK_TRUE;
    want.f12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceFeatures& f = want.f.features;
    f.textureCompressionBC = VK_TRUE;
    // TAA's drawn motion blends apart from the colour
    f.independentBlend = VK_TRUE;
    f.samplerAnisotropy = aniso_;
    f.fillModeNonSolid = wireframe_;
    // vertices past a buffer's end read zero, as Direct3D's do
    f.robustBufferAccess = robust_;
    AskFsrFeatures(want);
    void** tail = &want.f13.pNext;
    if (bias_control_) {
        *tail = &want_bias;
        tail = &want_bias.pNext;
    }
    if (custom_border_) *tail = &want_border;

    std::vector<uint32_t> counts;
    PlanGenerationQueues(counts);
    std::vector<float> priorities(*std::max_element(counts.begin(), counts.end()), 1.0f);
    std::vector<VkDeviceQueueCreateInfo> queues;
    for (uint32_t f = 0; f < counts.size(); f++) {
        if (!counts[f]) continue;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = f;
        qi.queueCount = counts[f];
        qi.pQueuePriorities = priorities.data();
        queues.push_back(qi);
    }
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &want.f};
    di.queueCreateInfoCount = uint32_t(queues.size());
    di.pQueueCreateInfos = queues.data();
    di.enabledExtensionCount = uint32_t(names.size());
    di.ppEnabledExtensionNames = names.data();
    if (vkCreateDevice(physical_, &di, nullptr, &device_) != VK_SUCCESS) {
        device_ = VK_NULL_HANDLE;
        LOGE("vulkan: no device");
        return false;
    }
    if (const char* missing = LoadDeviceFunctions(device_)) {
        LOGE("vulkan: the driver lacks %s", missing);
        return false;
    }
    device_ready_ = true;
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    fg_.game = {queue_, family_};
    if (fg_queues_) {
        vkGetDeviceQueue(device_, fg_.present.family, fg_present_index_, &fg_.present.queue);
        vkGetDeviceQueue(device_, fg_.acquire.family, fg_acquire_index_, &fg_.acquire.queue);
    }
    LOGR("Vulkan features: anisotropy %d, wireframe %d, robust buffers %d, depth bias control %d, border colours %d, "
         "FSR %d", aniso_, wireframe_, robust_, bias_control_, custom_border_, fsr_ready_);
    return true;
}

// frame generation's swap chain presents and acquires on queues of its own: the present one in another family that
// draws or computes, else the game's, else any that presents; the acquire one wherever a queue is left. counts:
// the queues each family makes
void VulkanBackend::PlanGenerationQueues(std::vector<uint32_t>& counts) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &n, families.data());
    counts.assign(n, 0);
    counts[family_] = 1;
    auto spare = [&](uint32_t f) { return counts[f] < families[f].queueCount; };
    auto presents = [&](uint32_t f) {
        VkBool32 ok = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(physical_, f, surface_, &ok);
        return ok && spare(f);
    };
    constexpr VkQueueFlags kWork = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    int present = -1;
    for (uint32_t f = 0; f < n && present < 0; f++) {
        if (f != family_ && (families[f].queueFlags & kWork) && presents(f)) present = int(f);
    }
    if (present < 0 && presents(family_)) present = int(family_);
    for (uint32_t f = 0; f < n && present < 0; f++) {
        if (presents(f)) present = int(f);
    }
    if (present < 0) return;
    fg_.present.family = uint32_t(present);
    fg_present_index_ = counts[present]++;
    for (uint32_t f = 0; f < n; f++) {
        if (!spare(f)) continue;
        fg_.acquire.family = f;
        fg_acquire_index_ = counts[f]++;
        fg_queues_ = true;
        return;
    }
}

// FSR's compute shaders: storage images read and written without a format, which they need, then 16 bit maths,
// a scalar block layout and subgroup sizes, which they use where the device has them
void VulkanBackend::AskFsrFeatures(CoreFeatures& want) {
    CoreFeatures has;
    vkGetPhysicalDeviceFeatures2(physical_, &has.f);
    const VkPhysicalDeviceFeatures& h = has.f.features;
    fsr_ready_ = h.shaderStorageImageReadWithoutFormat && h.shaderStorageImageWriteWithoutFormat;
    VkPhysicalDeviceFeatures& w = want.f.features;
    w.shaderStorageImageReadWithoutFormat = w.shaderStorageImageWriteWithoutFormat = fsr_ready_;
    w.shaderInt16 = h.shaderInt16;
    want.f11.storageBuffer16BitAccess = has.f11.storageBuffer16BitAccess;
    want.f11.uniformAndStorageBuffer16BitAccess = has.f11.uniformAndStorageBuffer16BitAccess;
    want.f12.shaderFloat16 = has.f12.shaderFloat16;
    want.f12.scalarBlockLayout = has.f12.scalarBlockLayout;
    want.f13.subgroupSizeControl = has.f13.subgroupSizeControl;
    want.f13.computeFullSubgroups = has.f13.computeFullSubgroups;
}

// 24 bit depth as Direct3D's targets have it where the GPU has it, else 32 bit float
void VulkanBackend::PickDepthFormat() {
    constexpr VkFormatFeatureFlags need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormat f : {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT}) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(physical_, f, &fp);
        if ((fp.optimalTilingFeatures & need) != need) continue;
        depth_format_ = f;
        depth_linear_ = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        break;
    }
    bool d24 = depth_format_ == VK_FORMAT_D24_UNORM_S8_UINT;
    if (!d24 && !bias_control_) {
        LOGR("vulkan: float depth without depth bias control, polygon offsets scale with depth");
    }
    LOGR("vulkan: depth %s, linear compare %d", d24 ? "D24S8" : "D32S8", depth_linear_);
}

// one push descriptor set: the constants at b0 and b1, then the views and the samplers at their shifted bindings
bool VulkanBackend::CreateLayouts() {
    VkDescriptorSetLayoutBinding b[2 + 2 * kStages] = {};
    constexpr VkShaderStageFlags all = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    for (uint32_t i = 0; i < 2; i++) b[i] = {i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, all, nullptr};
    for (uint32_t i = 0; i < kStages; i++) {
        b[2 + i] = {kSpirvTextureBinding + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, all, nullptr};
        b[2 + kStages + i] = {kSpirvSamplerBinding + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, all, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    si.bindingCount = uint32_t(std::size(b));
    si.pBindings = b;
    if (vkCreateDescriptorSetLayout(device_, &si, nullptr, &set_layout_) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &set_layout_;
    return vkCreatePipelineLayout(device_, &li, nullptr, &layout_) == VK_SUCCESS;
}

// what this PC built in earlier runs; the driver drops data from another GPU or driver
void VulkanBackend::CreatePipelineCache() {
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    pipeline_file_ = app::ExeDir() / "shadercache" / (std::filesystem::path(exe).stem().wstring() + L"_vulkan.bin");
    std::vector<uint8_t> data;
    if (FILE* f = _wfopen(pipeline_file_.c_str(), L"rb")) {
        std::fseek(f, 0, SEEK_END);
        long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        data.resize(size > 0 ? size_t(size) : 0);
        if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        std::fclose(f);
    }
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size();
    ci.pInitialData = data.data();
    if (vkCreatePipelineCache(device_, &ci, nullptr, &pipeline_cache_) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        vkCreatePipelineCache(device_, &ci, nullptr, &pipeline_cache_);
    }
    LOGR("vulkan: pipeline cache %.1f MB", data.size() / 1048576.0);
}

bool VulkanBackend::CreateFrames() {
    for (Frame& f : frames_) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = family_;
        if (vkCreateCommandPool(device_, &pi, nullptr, &f.pool) != VK_SUCCESS) return false;
        VkCommandBuffer cbs[2];
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 2;
        if (vkAllocateCommandBuffers(device_, &ai, cbs) != VK_SUCCESS) return false;
        f.upload = cbs[0];
        f.cmd = cbs[1];
        if (!CreateBuffer(kUploadSize, kRingUsage, kHostWrite, f.ring)) return false;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device_, &si, nullptr, &f.acquired) != VK_SUCCESS) return false;
    }
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    return vkCreateSemaphore(device_, &si, nullptr, &timeline_) == VK_SUCCESS;
}

// zero filled stand ins for missing stages, and the gamma lookup, cleared until the first ramp
void VulkanBackend::CreateDummies() {
    ImageDesc d2{VK_FORMAT_B8G8R8A8_UNORM, 1, 1, kTextureUsage};
    ImageDesc d3 = d2;
    d3.depth = 2;
    ImageDesc cube = d2;
    cube.cube = true;
    ImageDesc lut{VK_FORMAT_B8G8R8A8_UNORM, 256, 1, kTextureUsage};
    CreateImage(d2, dummy_[kTexNone]);
    CreateImage(d2, dummy_[kTex2D]);
    CreateImage(d3, dummy_[kTex3D]);
    CreateImage(cube, dummy_[kTexCube]);
    CreateImage(lut, lut_);
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    for (Image* img : {&dummy_[0], &dummy_[1], &dummy_[2], &dummy_[3], &lut_}) {
        if (!img->image) continue;
        UploadTransition(*img, kCopyDest);
        vkCmdClearColorImage(CurrentFrame().upload, img->image, kCopyDest, &zero, 1, &all);
        UploadTransition(*img, kReadOnly);
    }
}

// the full screen passes' clamp samplers: linear at slot 0, point after
void VulkanBackend::CreateSamplers() {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = VK_LOD_CLAMP_NONE;
    vkCreateSampler(device_, &si, nullptr, &linear_);
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    vkCreateSampler(device_, &si, nullptr, &point_);
}

// Vulkan 1.3 names the KHR dynamic rendering functions ImGui asks for without their suffix
PFN_vkVoidFunction VulkanBackend::UiFunction(const char* name, void* self) {
    auto* b = static_cast<VulkanBackend*>(self);
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(b->device_, name);
    if (!f) f = vkGetInstanceProcAddr(b->instance_, name);
    std::string_view n(name);
    if (!f && n.ends_with("KHR")) f = vkGetDeviceProcAddr(b->device_, std::string(n.substr(0, n.size() - 3)).c_str());
    return f;
}

bool VulkanBackend::InitUi() {
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = 8;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(device_, &pi, nullptr, &ui_pool_) != VK_SUCCESS) return false;
    ImGui_ImplVulkan_InitInfo ii{};
    ii.Instance = instance_;
    ii.PhysicalDevice = physical_;
    ii.Device = device_;
    ii.QueueFamily = family_;
    ii.Queue = queue_;
    ii.DescriptorPool = ui_pool_;
    ii.MinImageCount = 2;
    ii.ImageCount = kFrames;
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.PipelineCache = pipeline_cache_;
    ii.UseDynamicRendering = true;
    ii.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &kSwapFormat;
    std::lock_guard lock(app::UiLock());
    if (!ImGui_ImplVulkan_LoadFunctions(UiFunction, this) || !ImGui_ImplVulkan_Init(&ii)) {
        LOGE("vulkan: the options panel could not be set up");
        return false;
    }
    ui_ready_ = true;
    return true;
}

void VulkanBackend::LoadSettings() {
    scale_ = BaseScale();
    scene_scale_ = SceneScale();
    shadow_res_ = app::Get().shadow_resolution;
    const app::Settings& set = app::Get();
    sm3_ = set.shader_model >= 3;
    hdr_ = sm3_ && set.hdr_rendering && hdr_ok_;
    LatchFeatureSettings(set);
    msaa_set_ = set.msaa;
    msaa_ = Samples(msaa_set_);
}

// tone mapping, async shaders and the texture pack from the settings; sm3_ is set before
void VulkanBackend::LatchFeatureSettings(const app::Settings& set) {
    tone_ = sm3_ && set.tone_mapping;
    async_ = set.async_shaders;
    if (texturedumper::Update()) ReleasePackTextures();
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets
// go of its old copy before it draws
void VulkanBackend::ReleasePackTextures() {
    for (auto& [key, tx] : pack_textures_) Retire(tx.img);
    pack_textures_.clear();
}

bool VulkanBackend::CreateImage(const ImageDesc& d, Image& out) {
    out = {};
    bool depth = d.format == depth_format_;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = d.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    ci.imageType = d.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = d.format;
    ci.extent = {d.w, d.h, d.depth};
    ci.mipLevels = d.levels;
    ci.arrayLayers = d.cube ? 6 : 1;
    ci.samples = VkSampleCountFlagBits(d.samples);
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = d.usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ci, nullptr, &out.image) != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, out.image, &req);
    bool bound = memory_.Allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, out.mem) &&
                 vkBindImageMemory(device_, out.image, out.mem.memory, out.mem.offset) == VK_SUCCESS;
    out.format = d.format;
    out.aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    out.w = d.w;
    out.h = d.h;
    out.samples = d.samples;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.image;
    vi.viewType = d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    if (d.cube) vi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    vi.format = d.format;
    VkImageAspectFlags read = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange = {read, 0, d.levels, 0, ci.arrayLayers};
    bool viewed = bound && vkCreateImageView(device_, &vi, nullptr, &out.view) == VK_SUCCESS;
    if (viewed && depth) {
        vi.subresourceRange.aspectMask = out.aspect;
        viewed = vkCreateImageView(device_, &vi, nullptr, &out.attach) == VK_SUCCESS;
    }
    if (!viewed) {
        DestroyImage(out);
        return false;
    }
    return true;
}

void VulkanBackend::DestroyImage(Image& i) {
    if (i.view) vkDestroyImageView(device_, i.view, nullptr);
    if (i.attach) vkDestroyImageView(device_, i.attach, nullptr);
    if (i.stencil) vkDestroyImageView(device_, i.stencil, nullptr);
    if (i.image) vkDestroyImage(device_, i.image, nullptr);
    memory_.Free(i.mem);
    i = {};
}

// host memory that reads back prefers the CPU's cache
bool VulkanBackend::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
                                 Buffer& out) {
    out = {};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 4);
    bi.usage = usage;
    if (vkCreateBuffer(device_, &bi, nullptr, &out.buffer) != VK_SUCCESS) {
        out.buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    bool allocated = memory_.Allocate(req, want, true, out.mem) ||
                     ((want & cached) && memory_.Allocate(req, want & ~cached, true, out.mem));
    if (!allocated || vkBindBufferMemory(device_, out.buffer, out.mem.memory, out.mem.offset) != VK_SUCCESS) {
        DestroyBuffer(out);
        return false;
    }
    return true;
}

void VulkanBackend::DestroyBuffer(Buffer& b) {
    if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
    memory_.Free(b.mem);
    b = {};
}

// freed once the GPU is past the frame that may still use it; an instance drawing to it ends first, as the Image
// that held it may hold another next
void VulkanBackend::Retire(Image& i) {
    if (open_color_ == &i || open_depth_ == &i || open_motion_ == &i) EndRendering();
    if (i.image) CurrentFrame().garbage.images.push_back(i);
    i = {};
}

void VulkanBackend::Retire(Buffer& b) {
    if (b.buffer) CurrentFrame().garbage.buffers.push_back(b);
    b = {};
}

void VulkanBackend::DestroyGarbage(Garbage& g) {
    for (Image& i : g.images) DestroyImage(i);
    for (Buffer& b : g.buffers) DestroyBuffer(b);
    for (VkSampler s : g.samplers) vkDestroySampler(device_, s, nullptr);
    g = {};
}

Alloc VulkanBackend::Upload(uint64_t size, uint64_t align) {
    Frame& f = CurrentFrame();
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= kUploadSize) {
        f.used = o + size;
        return {f.ring.buffer, o, f.ring.mem.map + o};
    }
    // too big for the ring: a buffer of its own, released with the frame
    Buffer b;
    if (!CreateBuffer(size, kRingUsage, kHostWrite, b)) {
        LOGE("vulkan: no %llu byte upload buffer", (unsigned long long)size);
        return {VK_NULL_HANDLE, 0, nullptr};
    }
    f.garbage.buffers.push_back(b);
    return {b.buffer, 0, b.mem.map};
}

void VulkanBackend::Begin() {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(CurrentFrame().upload, &bi);
    vkBeginCommandBuffer(CurrentFrame().cmd, &bi);
}

// the uploads, then the frame's commands; p: the frame goes to the swap chain image it acquired
void VulkanBackend::Submit(bool wait, const Presenting* p) {
    EndRendering();
    Frame& f = CurrentFrame();
    vkEndCommandBuffer(f.upload);
    vkEndCommandBuffer(f.cmd);
    VkCommandBufferSubmitInfo cbs[2] = {{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.upload, 0},
                                        {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.cmd, 0}};
    VkSemaphoreSubmitInfo signals[2] = {};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_, ++value_,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSemaphoreSubmitInfo acquired{};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 2;
    si.pCommandBufferInfos = cbs;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = signals;
    if (p) {
        acquired = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->acquired, 0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
        signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->rendered, 0,
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &acquired;
        si.signalSemaphoreInfoCount = 2;
    }
    VkResult r = vkQueueSubmit2(queue_, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS && !lost_.exchange(true)) LOGE("vulkan: submit failed (%d), the GPU is lost", int(r));
    f.value = value_;
    if (!wait) return;
    WaitValue(value_);
    RecycleFrame(f);
}

void VulkanBackend::RecycleFrame(Frame& f) {
    vkResetCommandPool(device_, f.pool, 0);
    DestroyGarbage(f.garbage);
    f.used = 0;
    Begin();
}

void VulkanBackend::Flush() { Submit(true); }

uint64_t VulkanBackend::Completed() {
    uint64_t v = 0;
    vkGetSemaphoreCounterValue(device_, timeline_, &v);
    return v;
}

// after a lost GPU nothing it was given finishes
void VulkanBackend::WaitValue(uint64_t v) {
    if (lost_ || v <= Completed()) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &v;
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_ERROR_DEVICE_LOST) lost_ = true;
}

// barriers stop the open render pass instance
void VulkanBackend::Transition(Image& img, VkImageLayout to) {
    if (img.layout == to || !img.image) return;
    EndRendering();
    bool depth = img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
    Use src = UseOf(img.layout, depth);
    Use dst = UseOf(to, depth);
    // presenting waits on the submit's semaphore, nothing in the queue after it
    if (to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) dst = {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(Cmd(), &di);
    img.layout = to;
}

// on the upload commands, which run before the frame's: only images the frame reads, which end up readable
void VulkanBackend::UploadTransition(Image& img, VkImageLayout to) {
    Use src = UseOf(img.layout, false);
    Use dst = UseOf(to, false);
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(CurrentFrame().upload, &di);
    img.layout = to;
}

// the instance stays open while the draws keep these targets; a new one waits for the attachment writes before it.
// motion: TAA's drawn motion beside the colour
void VulkanBackend::BeginRendering(Image* color, Image* depth, Image* motion) {
    if (rendering_ && open_color_ == color && open_depth_ == depth && open_motion_ == motion) return;
    EndRendering();
    if (color) Transition(*color, kAttachment);
    if (depth) Transition(*depth, kAttachment);
    if (motion) Transition(*motion, kAttachment);
    if (attachments_written_) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(Cmd(), &di);
        attachments_written_ = false;
    }
    VkRenderingAttachmentInfo ca[2];
    ca[0] = ca[1] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    for (VkRenderingAttachmentInfo* a : {&ca[0], &ca[1], &da}) {
        a->imageLayout = kAttachment;
        a->loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    const Image* sized = color ? color : depth;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {sized->w, sized->h}};
    ri.layerCount = 1;
    if (color) {
        ca[0].imageView = color->view;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = ca;
    }
    if (color && motion) {
        ca[1].imageView = motion->view;
        ri.colorAttachmentCount = 2;
    }
    if (depth) {
        da.imageView = depth->attach;
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &da;
    }
    vkCmdBeginRendering(Cmd(), &ri);
    rendering_ = true;
    open_color_ = color;
    open_depth_ = depth;
    open_motion_ = motion;
}

void VulkanBackend::EndRendering() {
    if (!rendering_) return;
    vkCmdEndRendering(Cmd());
    rendering_ = false;
    open_color_ = open_depth_ = open_motion_ = nullptr;
    attachments_written_ = true;
}

// y flipped: Vulkan's clip space points down, Direct3D's up
void VulkanBackend::SetViewport(float x, float y, float w, float h) {
    VkViewport vp{x, y + h, w, -h, 0, 1};
    vkCmdSetViewport(Cmd(), 0, 1, &vp);
}

void VulkanBackend::SetScissor(const RECT& r) {
    VkRect2D s = Rect(r);
    vkCmdSetScissor(Cmd(), 0, 1, &s);
}

void VulkanBackend::SetFullViewport(uint32_t w, uint32_t h) {
    SetViewport(0, 0, float(w), float(h));
    SetScissor({0, 0, LONG(w), LONG(h)});
}

// dst alone as the open target for a Blit, over all of it
void VulkanBackend::SetBlitTarget(Image& dst) {
    BeginRendering(&dst, nullptr);
    SetFullViewport(dst.w, dst.h);
}

// views left null read zero, samplers left null filter by point
void VulkanBackend::PushBindings(const Bindings& b) {
    VkDescriptorImageInfo views[kStages];
    VkDescriptorImageInfo samplers[kStages];
    for (uint32_t i = 0; i < kStages; i++) {
        views[i] = {VK_NULL_HANDLE, b.views[i] ? b.views[i] : dummy_[kTex2D].view, kReadOnly};
        samplers[i] = {b.samplers[i] ? b.samplers[i] : point_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    }
    VkWriteDescriptorSet w[4] = {};
    for (VkWriteDescriptorSet& x : w) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    for (uint32_t i = 0; i < 2; i++) {
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[i].pBufferInfo = &b.cb[i];
    }
    // one write each fills the four consecutive bindings
    w[2].dstBinding = kSpirvTextureBinding;
    w[2].descriptorCount = kStages;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[2].pImageInfo = views;
    w[3].dstBinding = kSpirvSamplerBinding;
    w[3].descriptorCount = kStages;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[3].pImageInfo = samplers;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 4, w);
}

// any thread: the build threads make pipelines from the same modules
VkShaderModule VulkanBackend::EnsureModule(uint64_t hash, ID3DBlob* code) {
    std::lock_guard lock(modules_lock_);
    VkShaderModule& m = modules_[hash];
    if (m) return m;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code->GetBufferSize();
    ci.pCode = static_cast<const uint32_t*>(code->GetBufferPointer());
    if (vkCreateShaderModule(device_, &ci, nullptr, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
    return m;
}

// any thread
VkResult VulkanBackend::CreateGraphicsPipeline(const PipelineParts& p, VkPipeline& out) {
    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, p.vs,
                 "main"};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, p.ps,
                 "main"};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = p.topology;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VkSampleCountFlagBits(std::max(p.samples, 1u));
    uint32_t colors = p.blend ? 1 : 0;
    if (p.motion) colors = 2;
    const VkFormat formats[2] = {p.color, Vk(kDrawnMotionFormat)};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = colors;
    cb.pAttachments = p.blend;
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(p.dynamic.size());
    dy.pDynamicStates = p.dynamic.data();
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = colors;
    ri.pColorAttachmentFormats = formats;
    ri.depthAttachmentFormat = ri.stencilAttachmentFormat = p.depth_format;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.flags = p.flags;
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = p.input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = p.raster;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = p.depth;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = layout_;
    VkResult r = vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &gi, nullptr, &out);
    if (r != VK_SUCCESS) out = VK_NULL_HANDLE;
    return r;
}

uint64_t PassHash(const PassKey& k) {
    uint64_t h = Hash(&k.hlsl, sizeof(k.hlsl));
    h = Hash(k.vs, std::strlen(k.vs), h);
    h = Hash(k.ps, std::strlen(k.ps), h);
    h = Hash(k.defines, std::strlen(k.defines), h);
    const uint32_t tail[3] = {uint32_t(k.format), k.samples, uint32_t(k.blend)};
    return Hash(tail, sizeof(tail), h);
}

// a full screen pass's pipeline, made once; null when its shaders can't be made
VkPipeline VulkanBackend::EnsurePassPipeline(const PassKey& k) {
    uint64_t h = PassHash(k);
    auto it = pass_pipelines_.find(h);
    if (it != pass_pipelines_.end()) return it->second;
    VkPipeline& p = pass_pipelines_[h];
    std::string text = std::string(k.defines) + k.hlsl;
    uint64_t vh = shaders_.Register(text, k.vs, kSpirvVs);
    uint64_t ph = shaders_.Register(text, k.ps, kSpirvPs);
    bool unused = false;
    ID3DBlob* vs = shaders_.EnsureCode(vh, true, unused);
    ID3DBlob* ps = shaders_.EnsureCode(ph, true, unused);
    VkShaderModule vm = vs ? EnsureModule(vh, vs) : VK_NULL_HANDLE;
    VkShaderModule pm = ps ? EnsureModule(ph, ps) : VK_NULL_HANDLE;
    if (!vm || !pm) return VK_NULL_HANDLE;
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                           VK_COLOR_COMPONENT_A_BIT;
    if (k.blend == PassBlend::Over) {
        // premultiplied colour, the target keeps its alpha
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    }
    if (k.blend == PassBlend::Factor) {
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        blend.dstColorBlendFactor = blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    }
    if (k.blend == PassBlend::Multiply) {
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    }
    if (k.blend == PassBlend::AlphaOnly) blend.colorWriteMask = VK_COLOR_COMPONENT_A_BIT;
    // no format: the pass writes depth alone
    bool depth_only = k.format == VK_FORMAT_UNDEFINED;
    ds.depthTestEnable = ds.depthWriteEnable = depth_only;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    uint32_t dynamic = k.blend == PassBlend::Factor ? uint32_t(std::size(kPassDynamic)) : kPassDynamicNoFactor;
    PipelineParts parts{.vs = vm, .ps = pm, .input = &input, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                        .raster = &rs, .samples = k.samples, .depth = &ds, .blend = depth_only ? nullptr : &blend,
                        .color = k.format, .depth_format = depth_only ? depth_format_ : VK_FORMAT_UNDEFINED,
                        .dynamic = std::span(kPassDynamic, dynamic), .flags = 0};
    if (CreateGraphicsPipeline(parts, p) != VK_SUCCESS) LOGE("vulkan: the %s pass's pipeline failed", k.ps);
    return p;
}

// the full screen triangle into the open target: constants at b0 and b1, views at t0 to t3, the clamp samplers
void VulkanBackend::DrawFullScreen(VkPipeline p, const void* constants, size_t bytes,
                                   const VkImageView views[kStages], const float* factor) {
    Alloc cb = Upload(kPassConstantBytes, ubo_align_);
    std::memcpy(cb.cpu, constants, bytes);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    if (factor) vkCmdSetBlendConstants(Cmd(), factor);
    Bindings b{};
    b.cb[0] = b.cb[1] = {cb.buffer, cb.offset, kPassConstantBytes};
    for (uint32_t i = 0; i < kStages; i++) b.views[i] = views[i];
    b.samplers[0] = linear_;
    PushBindings(b);
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
}

// into the open target, which SetBlitTarget or the caller set with its viewport; src readable
void VulkanBackend::Blit(VkImageView src, const float uvrect[4], const BlitOptions& o) {
    PassKey k{kBlitHlsl, "vs", "psmain", Vk(o.rtv), o.samples, o.over ? PassBlend::Over : PassBlend::Replace};
    VkPipeline p = EnsurePassPipeline(k);
    if (!p) return;
    float c[20] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                   o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    if (o.colour) {
        for (int row = 0; row < 3; row++) std::memcpy(c + 8 + row * 4, o.colour + row * 3, 3 * sizeof(float));
        c[11] = 1.0f;
    }
    const VkImageView views[kStages] = {src, lut_.view};
    DrawFullScreen(p, c, sizeof(c), views);
}

// a full screen pass of o.hlsl into out, reading in at t0 to t3 and p at b1; false when its shaders can't be made
bool VulkanBackend::DrawPostPass(const char* entry, Image& out, const PostInputs& in, std::span<const float> p,
                                 const PostOptions& o) {
    PassBlend blend = o.blend >= 0 ? PassBlend::Factor : PassBlend::Replace;
    VkPipeline pipeline = EnsurePassPipeline({o.hlsl, o.vs_entry, entry, out.format, out.samples, blend});
    if (!pipeline) return false;
    VkImageView views[kStages] = {};
    for (uint32_t i = 0; i < kStages; i++) {
        if (!in.img[i]) continue;
        Transition(*in.img[i], kReadOnly);
        views[i] = in.img[i]->view;
    }
    SetBlitTarget(out);
    float factor[4] = {o.blend, o.blend, o.blend, o.blend};
    DrawFullScreen(pipeline, p.data(), p.size_bytes(), views, o.blend >= 0 ? factor : nullptr);
    return true;
}

// a post pass target to draw and read; the one it replaces goes with the frame
bool VulkanBackend::CreatePostImage(Image& t, DXGI_FORMAT f, uint32_t w, uint32_t h) {
    Retire(t);
    return CreateImage({Vk(f), w, h, kColorUsage}, t);
}

void VulkanBackend::ClearImage(Image& img, const float c[4]) {
    Transition(img, kCopyDest);
    EndRendering();
    VkClearColorValue v;
    std::memcpy(v.float32, c, sizeof(v.float32));
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(Cmd(), img.image, kCopyDest, &v, 1, &all);
}

bool VulkanBackend::EnsureBloomTargets(uint32_t bw, uint32_t bh) {
    if (bloom_[0].image && bloom_[0].w == bw && bloom_[0].h == bh) return true;
    return CreatePostImage(bloom_[0], kBloomFormat, bw, bh) && CreatePostImage(bloom_[1], kBloomFormat, bw, bh);
}

bool VulkanBackend::EnsureExposureTarget() {
    if (expo_.image) return true;
    if (!CreatePostImage(expo_, kExposureFormat, 1, 1)) return false;
    expo_fresh_ = true;
    return true;
}

// how far this frame's exposure moves towards the scene's, as a blend factor
float VulkanBackend::UpdateExposureBlend(float adaptation_time) {
    auto now = std::chrono::steady_clock::now();
    float dt = std::max(std::chrono::duration<float>(now - expo_t_).count(), 0.0f);
    expo_t_ = now;
    float a = expo_fresh_ ? 0.0f : std::min(dt / adaptation_time, 1.0f);
    expo_fresh_ = false;
    return a;
}

// bright parts of in's source into bloom_[0], blurred across then down
void VulkanBackend::DrawBloom(const PostInputs& in, const Target& t, uint32_t bw, uint32_t bh) {
    float pb[8] = {kHeadroom, 0, 0, 0, 1.0f / t.w, 1.0f / t.h};
    DrawPostPass("bright", bloom_[0], in, pb);
    for (int pass = 0; pass < 2; pass++) {
        int from = pass;
        int to = 1 - pass;
        PostInputs b{{&bloom_[from], nullptr, nullptr}};
        float pp[8] = {0, 0, 0, 0, pass ? 0 : 1.0f / bw, pass ? 1.0f / bh : 0};
        DrawPostPass("blur", bloom_[to], b, pp);
    }
}

// the frame is read: exposure, bloom and tone mapping take the target back to 0..1
void VulkanBackend::Resolve(Target& t) {
    if (cap_.file) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_hdr_%08X", cap_.i, t.data);
        CapSave(t, name);
    }
    t.hdr = false;
    if (!EnsureFeedbackCopy(t)) return;
    uint32_t bw = std::max(1u, t.w / kBloomShrink);
    uint32_t bh = std::max(1u, t.h / kBloomShrink);
    if (!EnsureBloomTargets(bw, bh)) return;
    if (!EnsureExposureTarget()) return;
    const ToneMapPreset& tm = CurrentToneMap(tone_);
    // also keeps NaN in new memory out of the blend
    if (expo_fresh_) {
        float initial[4] = {tm.initial_scale, tm.initial_scale, tm.initial_scale, tm.initial_scale};
        ClearImage(expo_, initial);
    }
    float a = UpdateExposureBlend(tm.adaptation_time);
    PostInputs in{{&t.fb, nullptr, nullptr}};
    float pe[12] = {kHeadroom, tm.glow_strength, tm.glow_start / 255, tm.brightness_max,
                    tm.brightness_min, tm.dark_end, tm.normal_start, tm.normal_end,
                    tm.bright_start, tm.dark_scale, tm.normal_scale, tm.bright_scale};
    DrawPostPass("exposure", expo_, in, pe, {.blend = a});
    in.img[2] = &expo_;
    DrawBloom(in, t, bw, bh);
    in.img[1] = &bloom_[0];
    float pt[8] = {kHeadroom, kBloomStrength};
    DrawPostPass("tone", t.img, in, pt);
}

// the first 3D draw of a frame: what the target holds goes over the headroom
void VulkanBackend::EnterHdr(Target& t) {
    t.hdr_frame = presents_;
    VkImageView fb = EnsureFeedbackCopy(t);
    if (!fb) return;
    SetBlitTarget(t.img);
    float uv[4] = {0, 0, 1, 1};
    Blit(fb, uv, {.alpha = true, .mul = 1 / kHeadroom, .rtv = t.fmt, .samples = t.samples});
    t.hdr = true;
}

// smaa_textures.h: area 160 x 560 in two channels, search 64 x 16 in one; uploaded once, read only after
bool VulkanBackend::EnsureSmaaLookups() {
    constexpr SmaaLookup area{DXGI_FORMAT_R8G8_UNORM, 160, 560, 2, kSmaaArea};
    constexpr SmaaLookup search{DXGI_FORMAT_R8_UNORM, 64, 16, 1, kSmaaSearch};
    static_assert(sizeof(kSmaaArea) == area.w * area.h * area.bpp);
    static_assert(sizeof(kSmaaSearch) == search.w * search.h * search.bpp);
    if (smaa_lut_[1].image) return true;
    const SmaaLookup* lookups[2] = {&area, &search};
    for (int i = 0; i < 2; i++) {
        const SmaaLookup& l = *lookups[i];
        uint32_t bytes = l.w * l.h * l.bpp;
        Alloc a = Upload(bytes, 16);
        if (!a.cpu || !CreateImage({Vk(l.fmt), l.w, l.h, kTextureUsage}, smaa_lut_[i])) {
            Retire(smaa_lut_[0]);
            Retire(smaa_lut_[1]);
            return false;
        }
        std::memcpy(a.cpu, l.data, bytes);
        UploadTransition(smaa_lut_[i], kCopyDest);
        VkBufferImageCopy c{a.offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {l.w, l.h, 1}};
        vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, smaa_lut_[i].image, kCopyDest, 1, &c);
        UploadTransition(smaa_lut_[i], kReadOnly);
    }
    return true;
}

bool VulkanBackend::EnsureSmaaTargets(DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (smaa_[2].image && smaa_[2].w == w && smaa_[2].h == h && smaa_fmt_ == fmt) return true;
    const DXGI_FORMAT f[3] = {kSmaaEdgeFormat, kSmaaWeightFormat, fmt};
    for (int i = 0; i < 3; i++) {
        if (!CreatePostImage(smaa_[i], f[i], w, h)) {
            for (Image& t : smaa_) Retire(t);
            return false;
        }
    }
    smaa_fmt_ = fmt;
    LOGR("vulkan: SMAA %ux%u", w, h);
    return true;
}

// edges, blend weights, then the blend of src into smaa_[2]
bool VulkanBackend::DrawSmaaPasses(Image& src, const char* hlsl) {
    // edge detection discards where there is no edge, so the edges start clear each frame
    const float clear[4] = {};
    float p[8] = {1.0f / src.w, 1.0f / src.h, float(src.w), float(src.h)};
    ClearImage(smaa_[0], clear);
    PostInputs edges{{&src, nullptr, nullptr}};
    if (!DrawPostPass("smaa_edges", smaa_[0], edges, p, {.hlsl = hlsl, .vs_entry = "vs_edges"})) return false;
    ClearImage(smaa_[1], clear);
    PostInputs weights{{&smaa_[0], &smaa_lut_[0], &smaa_lut_[1]}};
    if (!DrawPostPass("smaa_weights", smaa_[1], weights, p, {.hlsl = hlsl, .vs_entry = "vs_weights"})) {
        return false;
    }
    PostInputs blend{{&src, &smaa_[1], nullptr}};
    return DrawPostPass("smaa_blend", smaa_[2], blend, p, {.hlsl = hlsl, .vs_entry = "vs_blend"});
}

// the frame as it is shown: SMAA's blend of src, null when it can't run
Image* VulkanBackend::Smaa(Image& src, DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    static const std::string hlsl = std::string(kSmaaConfig) + kSmaaHlsl + kSmaaPasses;
    if (!EnsureSmaaLookups()) return nullptr;
    if (!EnsureSmaaTargets(fmt, w, h)) return nullptr;
    if (!DrawSmaaPasses(src, hlsl.c_str())) return nullptr;
    return &smaa_[2];
}

// one pass over the scene's frame, its viewport the whole target; false when its shaders can't be made
bool VulkanBackend::DrawScenePass(const ScenePass& p, const float* c, size_t bytes) {
    const char* defines = p.ms ? "#define MS 1\n" : "";
    PassKey k{p.hlsl, "vs", p.entry, p.out->format, p.out->samples, p.blend, defines};
    VkPipeline pipeline = EnsurePassPipeline(k);
    if (!pipeline) return false;
    VkImageView views[kStages] = {};
    for (int i = 0; i < 4; i++) {
        if (!p.reads[i]) continue;
        Transition(*p.reads[i], kReadOnly);
        views[i] = p.views[i] ? p.views[i] : p.reads[i]->view;
    }
    BeginRendering(p.out, nullptr);
    SetViewport(0, 0, float(p.out->w), float(p.out->h));
    SetScissor(p.scissor);
    DrawFullScreen(pipeline, c, bytes, views);
    return true;
}

// Vulkan reads stencil in red, the passes read it in green as Direct3D's X24_G8 view gives it
VkImageView VulkanBackend::EnsureStencilView(Image& img) {
    if (img.stencil) return img.stencil;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.components.g = VK_COMPONENT_SWIZZLE_R;
    vi.subresourceRange = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device_, &vi, nullptr, &img.stencil) != VK_SUCCESS) img.stencil = VK_NULL_HANDLE;
    return img.stencil;
}

bool VulkanBackend::EnsureAoTargets(uint32_t w, uint32_t h) {
    if (ao_[1].image && ao_[1].w == w && ao_[1].h == h) return true;
    return CreatePostImage(ao_[0], kAoFormat, w, h) && CreatePostImage(ao_[1], kAoFormat, w, h);
}

// occlusion from ds's depth, blurred across, then blurred down and multiplied into rt
void VulkanBackend::DrawOcclusionPasses(Target& rt, Target& ds, const AoFrame& f) {
    VkImageView stencil = EnsureStencilView(ds.img);
    if (!stencil) return;
    float c[20];
    std::memcpy(c, f.c, sizeof(c));
    ScenePass occlusion{.hlsl = kAoHlsl, .entry = f.gtao ? "gtao" : "occlusion", .out = &ao_[0], .scissor = f.rect,
                        .reads = {&ds.img, nullptr, &ds.img}, .views = {nullptr, nullptr, stencil},
                        .ms = ds.samples > 1};
    if (!DrawScenePass(occlusion, c, sizeof(c))) return;
    // kAoHlsl's opt.zw: each pass's blur step
    c[14] = 1;
    ScenePass blur{.hlsl = kAoHlsl, .entry = "occlusion_blur", .out = &ao_[1], .scissor = f.rect,
                   .reads = {nullptr, &ao_[0]}};
    if (!DrawScenePass(blur, c, sizeof(c))) return;
    c[14] = 0;
    c[15] = 1;
    ScenePass apply{.hlsl = kAoHlsl, .entry = "occlusion_apply", .out = &rt.img, .scissor = f.rect,
                    .blend = PassBlend::Multiply, .reads = {nullptr, &ao_[1]}};
    DrawScenePass(apply, c, sizeof(c));
    rt.drawn = true;
}

// p: 1 / the projection's x and y scale, its x and y centre, then view z = p[4] / (ndc depth - p[5])
void VulkanBackend::Occlusion(const State& s, const float p[kOcclusionParams]) {
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    // the frame's own scene only, views drawn to smaller targets are left
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h ||
        ds->samples != rt->samples) {
        return;
    }
    const auto& v = s.viewport;
    float zr = v.max_z - v.min_z;
    RECT rect = ScaledViewportRect(v, *rt);
    if (rect.right <= rect.left || rect.bottom <= rect.top || zr <= 0) return;
    if (!EnsureAoTargets(rt->w, rt->h)) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u occlusion rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    float rect_w = float(rect.right - rect.left);
    float rect_h = float(rect.bottom - rect.top);
    // kAoHlsl's proj, zp, vp, opt and fog; each pass sets its blur step in opt.zw
    AoFrame f{.c = {p[0], p[1], p[2], p[3], p[4] * zr, v.min_z + p[5] * zr, 0, 0,
                    float(rect.left), float(rect.top), rect_w, rect_h, kAoRadius, kAoMaxSpan * rect_h, 0, 0,
                    p[6], p[7], p[8], 0},
              .rect = rect,
              .gtao = p[9] != 0};
    DrawOcclusionPasses(*rt, *ds, f);
}

bool VulkanBackend::EnsureSoftShadowTargets(uint32_t w, uint32_t h) {
    if (soft_[kSoftFiltered].image && soft_w_ == w && soft_h_ == h) return true;
    soft_w_ = w;
    soft_h_ = h;
    soft_scale_ = std::max<uint32_t>(1, uint32_t(std::lround(float(h) / guest_h_)));
    uint32_t copy_size = kSoftSmallSize * soft_scale_;
    uint32_t mask_size = kSoftQuarterSize * soft_scale_;
    const uint32_t sizes[kSoftShadowTargets][2] = {
        {copy_size, copy_size}, {mask_size, mask_size}, {mask_size, mask_size}, {w, h}};
    for (int i = 0; i < kSoftShadowTargets; i++) {
        if (!CreatePostImage(soft_[i], kSoftShadowFormats[i], sizes[i][0], sizes[i][1])) return false;
    }
    return true;
}

// the scene's depth and alpha to the 256x256 copy, its shadow to 128x128, the penumbra mask, the filtered shadow
bool VulkanBackend::DrawSoftShadowPasses(Target& rt, Target& ds, const SoftShadowFrame& f) {
    if (!EnsureFeedbackCopy(rt)) return false;
    Image* depth = &ds.img;
    Image* scene = &rt.fb;
    Image* copy = &soft_[kSoftSmall];
    bool ms = ds.samples > 1;
    Image* reads[kSoftShadowTargets][4] = {
        {depth, scene},
        {nullptr, nullptr, copy},
        {nullptr, nullptr, nullptr, &soft_[kSoftQuarter]},
        {depth, scene, copy, &soft_[kSoftPenumbra]}};
    const char* entries[kSoftShadowTargets] = {"shadow_small", "shadow_quarter", "shadow_penumbra", "shadow_filter"};
    float c[12];
    std::memcpy(c, f.c, sizeof(c));
    for (int i = 0; i < kSoftShadowTargets; i++) {
        Image& out = soft_[i];
        RECT whole{0, 0, LONG(out.w), LONG(out.h)};
        ScenePass pass{.hlsl = kSoftShadowHlsl, .entry = entries[i], .out = &out,
                       .scissor = i == kSoftFiltered ? f.rect : whole, .ms = ms && reads[i][0]};
        std::memcpy(pass.reads, reads[i], sizeof(pass.reads));
        if (!DrawScenePass(pass, c, sizeof(c))) return false;
    }
    return true;
}

// p: view z = p[0] / (ndc depth - p[1])
void VulkanBackend::FilterShadows(const State& s, const float p[kShadowFilterParams]) {
    soft_rt_ = 0;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    // the frame's own scene only
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h ||
        ds->samples != rt->samples) {
        return;
    }
    const auto& v = s.viewport;
    float zr = v.max_z - v.min_z;
    RECT rect = ScaledViewportRect(v, *rt);
    if (rect.right <= rect.left || rect.bottom <= rect.top || zr <= 0) return;
    if (!EnsureSoftShadowTargets(rt->w, rt->h)) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u soft shadows rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    float rect_w = float(rect.right - rect.left);
    float rect_h = float(rect.bottom - rect.top);
    float copy_size = float(kSoftSmallSize * soft_scale_);
    float mask_size = float(kSoftQuarterSize * soft_scale_);
    // kSoftShadowHlsl's zp, vp and sz
    SoftShadowFrame f{.c = {p[0] * zr, v.min_z + p[1] * zr, 0, 0, float(rect.left), float(rect.top), rect_w, rect_h,
                            copy_size, mask_size, 0, 0},
                      .rect = rect};
    if (!DrawSoftShadowPasses(*rt, *ds, f)) return;
    soft_rt_ = s.rt.data;
    soft_frame_ = f;
}

// the filtered shadow over the alpha of the scene FilterShadows read, inside its viewport
void VulkanBackend::ApplyShadows(const State& s) {
    Target* rt = FindTarget(s.rt, false);
    bool pending = rt && soft_rt_ && s.rt.data == soft_rt_ && rt->w == soft_w_ && rt->h == soft_h_;
    soft_rt_ = 0;
    if (!pending) return;
    float c[12];
    std::memcpy(c, soft_frame_.c, sizeof(c));
    ScenePass apply{.hlsl = kSoftShadowHlsl, .entry = "shadow_apply", .out = &rt->img, .scissor = soft_frame_.rect,
                    .blend = PassBlend::AlphaOnly, .reads = {nullptr, &soft_[kSoftFiltered]}};
    DrawScenePass(apply, c, sizeof(c));
    rt->drawn = true;
}

// TAA

// what the last views did, logged when it changes
void LogTaa(const char* what) {
    static std::string last;
    if (what == last) return;
    last = what;
    LOGR("TAA: %s", what);
}

void VulkanBackend::SceneBegin(const SceneView& v) {
    upscaling_ = Fsr();
    // TAA and FSR jitter the view; frame generation alone draws it as the game does
    taa_.jittered = upscaling_ || app::Get().taa;
    if (!taa_.jittered && !generation_swap_) return;
    taa_.view = v;
    // eight phases for each output pixel a view pixel covers
    float ratio = upscaling_ ? scale_ / scene_scale_ : 1.0f;
    TaaJitter(taa_.phase++, uint32_t(std::ceil(kTaaPhases * ratio * ratio)), taa_.jitter);
    if (!taa_.jittered) taa_.jitter[0] = taa_.jitter[1] = 0;
    taa_.draws.Begin();
    taa_.surfaces.clear();
    taa_.cleared = false;
    taa_.motion_draws = 0;
    taa_.matched = 0;
    taa_.open = true;
}

// the view's motion, then its colour resolved over the history and sharpened back into the scene, or with FSR
// upscaled into the output; frame generation takes the depth and motion
void VulkanBackend::SceneEnd(const State& s) {
    if (!std::exchange(taa_.open, false)) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    bool upscale = std::exchange(upscaling_, false);
    bool scene = rt && ds && rt->gw == guest_w_ && rt->gh == guest_h_ && ds->w == rt->w && ds->h == rt->h;
    // TAA and FSR draw without MSAA, frame generation alone reads a multisampled view's first sample
    if (!scene || (taa_.jittered && (rt->samples > 1 || ds->samples > 1))) {
        LogTaa("the view drew no back buffer sized scene");
        return;
    }
    if (!EnsureTaaTargets(*rt)) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u taa rt %08X ds %08X jitter %.3f %.3f, %u of %u motion draws matched\n", cap_.i++,
                s.rt.data, s.zs.data, taa_.jitter[0], taa_.jitter[1], taa_.matched, taa_.motion_draws);
    }
    // a history older than the last present shows another view
    bool reset = taa_.fresh || presents_ - taa_.last_present > 1;
    const float* now = taa_.view.world_to_screen;
    MotionView view{.now = now,
                    .last = reset ? now : taa_.last,
                    .viewport = s.viewport,
                    .gw = rt->gw,
                    .gh = rt->gh,
                    .scale = {float(rt->w) / float(rt->gw), float(rt->h) / float(rt->gh)},
                    .jitter = {taa_.jitter[0], taa_.jitter[1]}};
    std::memcpy(taa_.last, now, sizeof(taa_.last));
    taa_.last_present = presents_;
    bool motion = DrawMotion(*ds, view);
    bool ok = motion;
    if (upscale) ok = UpscaleScene(s, *rt, *ds, reset || !motion);
    else if (taa_.jittered) ok = motion && ResolveTaa(*rt, reset);
    taa_.fresh = !ok;
    LogScene(ok, upscale, *rt);
    if (generation_swap_ && motion) PrepareGeneration(*rt, *ds, reset);
}

void VulkanBackend::LogScene(bool ok, bool upscale, const Target& rt) {
    char what[96];
    if (!ok) std::snprintf(what, sizeof(what), "not resolved, the view can't be reprojected or a pass failed");
    else if (upscale) std::snprintf(what, sizeof(what), "FSR upscaling %ux%u", rt.w, rt.h);
    else if (taa_.jittered) std::snprintf(what, sizeof(what), "resolving %ux%u", rt.w, rt.h);
    else std::snprintf(what, sizeof(what), "motion for frame generation, %ux%u", rt.w, rt.h);
    LogTaa(what);
}

// a pass blended over a surface already drawn moves with it, no sprite
uint32_t VulkanBackend::SurfaceOutput(uint32_t output, uint64_t geometry) {
    if (output == kWritesMotion) taa_.surfaces.insert(geometry);
    else if (taa_.surfaces.count(geometry)) return 0;
    return output;
}

// last frame's vertex constants of the draw this one matched, null when none
const float* VulkanBackend::MatchMotion(uint64_t signature, const State& s) {
    const float* last = taa_.draws.Match(signature, s.vsc[0].data());
    taa_.motion_draws++;
    taa_.matched += last != nullptr;
    return last;
}

// made again when the scene's size or format changes
bool VulkanBackend::EnsureTaaTargets(const Target& rt) {
    if (taa_.motion.image && taa_.w == rt.w && taa_.h == rt.h && taa_.fmt == rt.fmt) return true;
    taa_.w = 0;
    taa_.fresh = true;
    taa_.cleared = false;
    bool ok = CreatePostImage(taa_.motion, kMotionFormat, rt.w, rt.h);
    ok = ok && CreatePostImage(taa_.drawn, kDrawnMotionFormat, rt.w, rt.h);
    ok = ok && CreatePostImage(taa_.reactive, kReactiveFormat, rt.w, rt.h);
    for (int i = 0; i < 2 && ok; i++) ok = CreatePostImage(taa_.history[i], rt.fmt, rt.w, rt.h);
    if (!ok) {
        LOGE("vulkan: no %ux%u TAA targets", rt.w, rt.h);
        return false;
    }
    taa_.w = rt.w;
    taa_.h = rt.h;
    taa_.fmt = rt.fmt;
    return true;
}

// once a view, before the first draw that writes it
void VulkanBackend::ClearDrawnMotion() {
    if (std::exchange(taa_.cleared, true)) return;
    const float none[4] = {kNoMotion, kNoMotion, 0, 0};
    ClearImage(taa_.drawn, none);
}

// the motion the draws wrote, the depth reprojected where none did
bool VulkanBackend::DrawMotion(Target& ds, const MotionView& view) {
    float c[kMotionConstants];
    if (!FillMotionConstants(view, c)) return false;
    ClearDrawnMotion();
    PostInputs in{{&ds.img, &taa_.drawn}};
    if (ds.samples == 1) return DrawPostPass("motion", taa_.motion, in, c, {.hlsl = kMotionHlsl});
    // a multisampled view's at its first sample, frame generation's depth too
    static const std::string ms = std::string("#define MS 1\n") + kMotionHlsl;
    if (!DrawPostPass("motion_ms", taa_.motion, in, c, {.hlsl = ms.c_str()})) return false;
    return EnsureDepthOne(ds.w, ds.h) && DrawPostPass("depth_one", depth_one_, in, c, {.hlsl = ms.c_str()});
}

// this frame's history from the scene over last frame's, sharpened back into the scene
bool VulkanBackend::ResolveTaa(Target& rt, bool reset) {
    uint32_t prev = taa_.now;
    uint32_t now = prev ^ 1;
    PostInputs in{{&rt.img, &taa_.history[prev], &taa_.motion, &taa_.drawn}};
    const float p[4] = {taa_.jitter[0] / float(rt.w), taa_.jitter[1] / float(rt.h), reset ? 1.0f : 0.0f, 0};
    if (!DrawPostPass("taa", taa_.history[now], in, p, {.hlsl = kTaaHlsl})) return false;
    taa_.now = now;
    // CAS from the history into the scene; on failure the history is copied in unsharpened
    Image& history = taa_.history[now];
    if (Sharpen({&history, &history, {}}, rt)) return true;
    Transition(history, kReadOnly);
    SetBlitTarget(rt.img);
    const float all[4] = {0, 0, 1, 1};
    Blit(history.view, all, {.alpha = true, .rtv = rt.fmt});
    return true;
}

// AMD CAS into a target, its alpha taken from in.alpha
bool VulkanBackend::Sharpen(const SharpenInputs& in, Target& out) {
    static const std::string hlsl = std::string(kCasDefines) + kFfxA + kCasLoad + kFfxCas + kCasPass;
    // CasSetup (ffx_cas.h) without scaling, at sharpness 0, AMD's default with the least ringing
    constexpr float kSharpness = 0.0f;
    const float p[8] = {-1.0f / std::lerp(8.0f, 5.0f, kSharpness), 0, 8, 0, in.shift[0], in.shift[1], 0, 0};
    if (!DrawPostPass("cas", out.img, {{in.color, in.alpha}}, p, {.hlsl = hlsl.c_str()})) return false;
    out.drawn = true;
    return true;
}

// FSR

// the render scale without FSR; with it the output's, as the view alone is drawn at the render resolution
float VulkanBackend::BaseScale() const {
    float scale = app::RenderScale(guest_h_);
    if (!Fsr()) return scale;
    // the output's height in whole pixels, so the upscaled view matches the targets the HUD draws on
    float out_h = std::round(scale * float(guest_h_) * 100.0f / float(app::Get().render_percent));
    return out_h / float(guest_h_);
}

float VulkanBackend::SceneScale() const {
    if (!Fsr()) return BaseScale();
    uint32_t percent = std::clamp(app::Get().render_percent, fsr::kMinPercent, fsr::kMaxPercent);
    // whole view pixels in height, so a mode's own size lands exactly (a third of 2160 is 720)
    float out_h = BaseScale() * float(guest_h_);
    return std::round(out_h * fsr::SceneFraction(percent)) / float(guest_h_);
}

// back buffer sized surfaces have a target of their own while FSR draws the view
uint64_t VulkanBackend::SlotKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetKey(data, depth);
    return upscaling_ && gw == guest_w_ && gh == guest_h_ ? key | kSceneKey : key;
}

// a view target cleared once a frame, as the game clears its output before the view
void VulkanBackend::ClearSceneTarget(Target& t) {
    if (std::exchange(t.scene_cleared, presents_) != presents_) ClearWhole(t.img, t.depth);
}

// the view's colour upscaled into the output surface's own target and sharpened, its depth beside it; the post
// effects and the HUD draw over that at the render scale
bool VulkanBackend::UpscaleScene(const State& s, Target& rt, Target& ds, bool reset) {
    Target* out = EnsureTarget(s.rt, false);
    Target* out_ds = EnsureTarget(s.zs, true);
    if (!out || !out_ds || !EnsureUpscaleImages(rt, *out)) return false;
    bool reactive = DrawFsrInputs(rt);
    fsr::Frame f = FsrFrame(fsr_in_, ds.img, reset);
    if (reactive) f.reactive = FsrImage(taa_.reactive);
    f.output = FsrImage(upscaled_);
    for (Image* i : {&fsr_in_, &ds.img, &taa_.motion, &taa_.reactive}) Transition(*i, kShaderRead);
    Transition(upscaled_, kStorage);
    EndRendering();
    bool ok = fsr::Upscale(Cmd(), f);
    if (ok) {
        const SharpenInputs in{&upscaled_, &rt.img, {taa_.jitter[0] / float(rt.w), taa_.jitter[1] / float(rt.h)}};
        ok = Sharpen(in, *out);
    }
    if (!ok) {
        // the view stretched over the output unsharpened, so the frame still shows
        Transition(rt.img, kReadOnly);
        SetBlitTarget(out->img);
        const float all[4] = {0, 0, 1, 1};
        Blit(rt.img.view, all, {.alpha = true, .rtv = out->fmt});
        out->drawn = true;
    }
    // colour over the HDR headroom stays so until the output's resolve
    out->hdr = rt.hdr;
    out->hdr_frame = rt.hdr_frame;
    UpscaleDepth(ds, *out_ds);
    return ok;
}

// FSR's input at the view's size, its output at the output's
bool VulkanBackend::EnsureUpscaleImages(const Target& rt, const Target& out) {
    bool in_sized = fsr_in_.image && fsr_in_.w == rt.w && fsr_in_.h == rt.h;
    if (!in_sized && !CreatePostImage(fsr_in_, kUpscaledFormat, rt.w, rt.h)) return false;
    if (upscaled_.image && upscaled_.w == out.w && upscaled_.h == out.h) return true;
    Retire(upscaled_);
    if (CreateImage({Vk(kUpscaledFormat), out.w, out.h, kStorageUsage}, upscaled_)) return true;
    LOGE("vulkan: no %ux%u FSR output", out.w, out.h);
    return false;
}

// the view's colour in a float format FSR reads, as it has no 16 bit unorm, and its reactive mask from the sprites'
// cover; false without the mask
bool VulkanBackend::DrawFsrInputs(Target& rt) {
    Transition(rt.img, kReadOnly);
    SetBlitTarget(fsr_in_);
    const float all[4] = {0, 0, 1, 1};
    Blit(rt.img.view, all, {.alpha = true, .rtv = kUpscaledFormat});
    const float none[4] = {};
    return DrawPostPass("reactive", taa_.reactive, {{nullptr, &taa_.drawn}}, none, {.hlsl = kMotionHlsl});
}

// the view as FSR and frame generation take it: colour, depth and motion, the camera, the jitter
fsr::Frame VulkanBackend::FsrFrame(const Image& color, const Image& depth, bool reset) const {
    const float* p = taa_.view.camera_to_screen;
    // a D3D projection: depth = m10 + m14 / z, so 0 at the near plane and 1 at the far one, infinite at m10 = 1
    constexpr float kFarthest = 1e7f;
    fsr::Frame f;
    f.color = FsrImage(color);
    f.depth = FsrImage(depth);
    f.motion = FsrImage(taa_.motion);
    f.near_plane = p[10] ? -p[14] / p[10] : 0;
    f.far_plane = p[10] < 1 ? p[14] / (1 - p[10]) : kFarthest;
    f.fov_y = 2 * std::atan(1 / p[5]);
    f.jitter[0] = taa_.jitter[0];
    f.jitter[1] = taa_.jitter[1];
    f.reset = reset;
    f.index = presents_;
    return f;
}

// the view's depth at the output's size, for what draws over the upscaled view; its stencil starts cleared
void VulkanBackend::UpscaleDepth(Target& ds, Target& out) {
    VkPipeline p = EnsurePassPipeline({kUpscaleDepthHlsl, "vs", "depth_up", VK_FORMAT_UNDEFINED, out.samples});
    if (!p) return;
    Transition(ds.img, kReadOnly);
    BeginRendering(nullptr, &out.img);
    VkClearAttachment stencil{VK_IMAGE_ASPECT_STENCIL_BIT};
    VkClearRect all{{{0, 0}, {out.w, out.h}}, 0, 1};
    vkCmdClearAttachments(Cmd(), 1, &stencil, 1, &all);
    SetFullViewport(out.w, out.h);
    const VkImageView views[kStages] = {ds.img.view};
    const float none[4] = {};
    DrawFullScreen(p, none, sizeof(none), views);
    out.drawn = true;
}

// Frame generation

// its swap chain takes queues of its own the device may not have
bool VulkanBackend::GenerationWanted() const {
    return kStory && fg_queues_ && app::Get().frame_generation && fsr::FrameGeneration();
}

// its swap chain made or dropped as the setting changes; ResizeSwap makes the swap chain again
void VulkanBackend::RecreateSwapChain() {
    DropSwapChain();
    generation_wanted_ = GenerationWanted();
    ResizeSwap();
}

bool VulkanBackend::EnsureDepthOne(uint32_t w, uint32_t h) {
    if (depth_one_.image && depth_one_.w == w && depth_one_.h == h) return true;
    return CreatePostImage(depth_one_, DXGI_FORMAT_R32_FLOAT, w, h);
}

// the view's depth and motion handed to frame generation, never over the F10 panel
void VulkanBackend::PrepareGeneration(Target& rt, Target& ds, bool reset) {
    ConfigureGeneration(!app::MenuOpen(), rt.w, rt.h);
    float to_world[16];
    if (!CameraToWorld(taa_.view, to_world)) return;
    Image& depth = ds.samples > 1 ? depth_one_ : ds.img;
    fsr::Frame f = FsrFrame(rt.img, depth, reset);
    for (int i = 0; i < 3; i++) {
        f.camera_right[i] = to_world[i];
        f.camera_up[i] = to_world[4 + i];
        f.camera_forward[i] = to_world[8 + i];
        f.camera_position[i] = to_world[12 + i];
    }
    Transition(depth, kShaderRead);
    Transition(taa_.motion, kShaderRead);
    EndRendering();
    fsr::Prepare(Cmd(), f);
}

// once a frame before its present through frame generation's swap chain
void VulkanBackend::ConfigureGeneration(bool enabled, uint32_t render_w, uint32_t render_h) {
    configured_ = presents_;
    fsr::Generation g;
    g.swap = swapchain_;
    g.index = presents_;
    g.enabled = enabled;
    g.frames = app::Get().frame_generation;
    g.render_w = render_w;
    g.render_h = render_h;
    std::copy(std::begin(frame_rect_), std::end(frame_rect_), g.rect);
    g.w = bb_w_;
    g.h = bb_h_;
    g.format = uint32_t(swap_format_);
    g.hdr = hdr_out_;
    if (enabled && EnsureHudless()) g.hud_image = hudless_.layer.image;
    if (fsr::Configure(g)) hudless_.used = presents_;
}

// the view's output as its post effects left it, before the HUD draws over it
void VulkanBackend::HudBegin(const State& s) {
    if (!generation_swap_) return;
    Target* rt = FindTarget(s.rt, false);
    if (!rt || rt->gw != guest_w_ || rt->gh != guest_h_) return;
    Image& frame = hudless_.frame;
    bool sized = frame.image && frame.w == rt->w && frame.h == rt->h && frame.format == rt->img.format;
    if (!sized && !CreatePostImage(frame, rt->fmt, rt->w, rt->h)) {
        LOGE("vulkan: no frame without the HUD");
        return;
    }
    // a multisampled frame is resolved into one sample
    Image* src = ReadableImage(*rt);
    if (!src) return;
    Transition(*src, kReadOnly);
    SetBlitTarget(frame);
    const float all[4] = {0, 0, 1, 1};
    Blit(src->view, all, {.alpha = true, .rtv = rt->fmt});
    hudless_.fmt = rt->fmt;
    hudless_.hdr = rt->hdr;
    hudless_.kept = presents_;
}

// the back buffer's size and format, made again when they change
bool VulkanBackend::EnsureHudless() {
    DXGI_FORMAT format = hdr_out_ ? kHdr10Format : kBgra;
    const Image& layer = hudless_.layer;
    if (layer.image && layer.w == bb_w_ && layer.h == bb_h_ && layer.format == Vk(format)) return true;
    for (Image* out : {&hudless_.shown, &hudless_.bare, &hudless_.layer}) {
        if (CreatePostImage(*out, format, bb_w_, bb_h_)) continue;
        LOGE("vulkan: no %ux%u HUD layer", bb_w_, bb_h_);
        return false;
    }
    return true;
}

// the frame as shown, then the frame kept before the HUD (else the shown one again) as the back buffer gets it, then
// the HUD alone where the two differ
void VulkanBackend::DrawHudLayer(Target* t, VkImageView r, bool pillarbox) {
    DrawOutput(r, pillarbox, hudless_.shown);
    bool kept = t && hudless_.kept == presents_ && (!hudless_.hdr || ToneHudless());
    Image& before = hudless_.hdr ? hudless_.toned : hudless_.frame;
    if (kept) {
        Transition(before, kReadOnly);
        r = before.view;
    }
    DrawOutput(r, pillarbox, hudless_.bare, false);
    const float none[4] = {};
    DrawPostPass("hud_layer", hudless_.layer, {{&hudless_.shown, &hudless_.bare}}, none, {.hlsl = kHudLayerHlsl});
    Transition(hudless_.layer, kShaderRead);
}

// the kept frame tone mapped as Resolve did the shown one, with that frame's bloom and exposure
bool VulkanBackend::ToneHudless() {
    const Image& frame = hudless_.frame;
    if (!bloom_[0].image || !expo_.image) return false;
    Image& toned = hudless_.toned;
    bool sized = toned.image && toned.w == frame.w && toned.h == frame.h && toned.format == frame.format;
    if (!sized && !CreatePostImage(toned, hudless_.fmt, frame.w, frame.h)) return false;
    float pt[8] = {kHeadroom, kBloomStrength};
    return DrawPostPass("tone", toned, {{&hudless_.frame, &bloom_[0], &expo_}}, pt);
}

// the surface's target at its size, null when there is none
Target* VulkanBackend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    // the shadow map's colour surface has no memory and colour writes off: depth alone is bound
    if (IsShadowSurface(s, depth) && !depth) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data);
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s, gw, gh);
    auto it = targets_.find(SlotKey(data, depth, gw, gh));
    bool sized = it != targets_.end() && it->second.gw == gw && it->second.gh == gh;
    return sized ? &it->second : nullptr;
}

// the surface's target, made again at its size when that changed
Target* VulkanBackend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    const ShadowTargets& sh = g_shadow;
    bool shadow = IsShadowSurface(s, depth);
    if (shadow && !depth) return nullptr;
    // the edge blur reads the scene: it follows the screen, unless the console's shadows are asked for
    bool blur = sh.blur_hi && !depth && shadow_res_ != kConsoleShadows && s.data >= sh.blur_lo && s.data < sh.blur_hi;
    uint32_t data = mem::VirtualFromPhysical(s.data);
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s, gw, gh);
    uint64_t key = SlotKey(data, depth, gw, gh);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second.gw == gw && it->second.gh == gh) return &it->second;
    if (it != targets_.end()) ReleaseTarget(it);
    Target t;
    t.depth = depth;
    t.gw = gw;
    t.gh = gh;
    t.scene = key & kSceneKey;
    if (!CreateTargetResource(t, shadow, blur)) return nullptr;
    t.data = data;
    t.bytes = depth ? gw * gh * 4 : GuestPitch(gw) * gh;
    t.epoch = DirtyEpoch(data);
    t.sig = MemSig(data, t.bytes);
    auto& ref = targets_[key] = std::move(t);
    return &ref;
}

// a resized target goes, after the instance drawing to it
void VulkanBackend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    Target& t = it->second;
    if (bound_rt_ == &t || bound_ds_ == &t) bound_rt_ = bound_ds_ = nullptr;
    Retire(t.img);
    Retire(t.fb);
    targets_.erase(it);
}

// the host image of a new target, at render scale or the shadow resolution, cleared as Direct3D's start
bool VulkanBackend::CreateTargetResource(Target& t, bool shadow, bool blur) {
    float sc = t.scene ? scene_scale_ : scale_;
    if (shadow && shadow_res_) sc = float(shadow_res_) / t.gw;
    t.w = std::max(1u, uint32_t(std::lround(t.gw * sc)));
    t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    if (shadow) LOGR("vulkan: shadow map %ux%u", t.w, t.h);
    // the scene, its depth and the colour surfaces drawn with that depth; the game's own maps and chains stay as
    // they are
    bool screen = t.gw == guest_w_ && t.gh == guest_h_;
    t.samples = screen ? msaa_ : 1;
    // the back buffer sized colour targets: the scene and the game's copies of it
    t.fmt = hdr_ && !blur && screen ? kHdrFormat : kBgra;
    ImageDesc d{t.depth ? depth_format_ : Vk(t.fmt), t.w, t.h, t.depth ? kDepthUsage : kColorUsage};
    d.samples = t.samples;
    if (!CreateImage(d, t.img)) return false;
    ClearWhole(t.img, t.depth);
    return true;
}

// depth to 1, colour to black
void VulkanBackend::ClearWhole(Image& img, bool depth) {
    EndRendering();
    Transition(img, kCopyDest);
    VkImageSubresourceRange all{img.aspect, 0, 1, 0, 1};
    if (depth) {
        VkClearDepthStencilValue one{1, 0};
        vkCmdClearDepthStencilImage(Cmd(), img.image, kCopyDest, &one, 1, &all);
        return;
    }
    VkClearColorValue black{};
    vkCmdClearColorImage(Cmd(), img.image, kCopyDest, &black, 1, &all);
}

void VulkanBackend::ReleaseTargets() {
    EndRendering();
    for (auto& [key, t] : targets_) {
        Retire(t.img);
        Retire(t.fb);
    }
    targets_.clear();
    bound_rt_ = bound_ds_ = nullptr;
}

// the sample count the device has for the scene's targets, the one asked for or the next under it
uint32_t VulkanBackend::Samples(uint32_t want) {
    const VkPhysicalDeviceLimits& l = props_.limits;
    VkSampleCountFlags counts = l.framebufferColorSampleCounts & l.framebufferDepthSampleCounts &
                                l.framebufferStencilSampleCounts & l.sampledImageColorSampleCounts &
                                l.sampledImageDepthSampleCounts;
    VkImageFormatProperties hdr{};
    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkResult has = vkGetPhysicalDeviceImageFormatProperties(physical_, Vk(kHdrFormat), VK_IMAGE_TYPE_2D,
                                                            VK_IMAGE_TILING_OPTIMAL, usage, 0, &hdr);
    if (hdr_ok_ && has == VK_SUCCESS) counts &= hdr.sampleCounts;
    uint32_t n = std::clamp(want, 1u, 8u);
    while (n > 1 && !(std::has_single_bit(n) && (counts & n))) n--;
    LOGR("vulkan: MSAA %ux (asked %u)", n, want);
    return n;
}

// BGRA pixels into a new w x h image, readable once the uploads have run
bool VulkanBackend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h,
                                       Image& out) {
    if (!CreateImage({VK_FORMAT_B8G8R8A8_UNORM, w, h, kTextureUsage}, out)) return false;
    Alloc a = Upload(uint64_t(w) * h * 4, 16);
    if (!a.cpu) {
        Retire(out);
        return false;
    }
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * w * 4, &px[size_t(y) * pitch], w * 4);
    UploadTransition(out, kCopyDest);
    VkBufferImageCopy c{a.offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, out.image, kCopyDest, 1, &c);
    UploadTransition(out, kReadOnly);
    return true;
}

// CPU pixels of a color surface into its host target, scaled
void VulkanBackend::UploadTarget(Target& t, const Surface& s) {
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    Image tex;
    if (!CreatePixelTexture(px, pitch, d.width, d.height, tex)) return;
    SetBlitTarget(t.img);
    float uv[4] = {0, 0, 1, 1};
    float mul = t.hdr ? 1 / kHeadroom : 1;
    Blit(tex.view, uv, {.alpha = true, .mul = mul, .rtv = t.fmt, .over = over, .samples = t.samples});
    Retire(tex);
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// a single sample copy of a colour target to read: while drawing to it, or resolved when it is multisampled
VkImageView VulkanBackend::EnsureFeedbackCopy(Target& t) {
    bool ms = t.samples > 1;
    if (!t.fb.image) {
        ImageDesc d{Vk(t.fmt), t.w, t.h, kTextureUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
        if (!CreateImage(d, t.fb)) return VK_NULL_HANDLE;
    } else if (ms && t.img.layout == kCopySource) {
        // every write takes the target out of this layout: the last resolve still holds
        Transition(t.fb, kReadOnly);
        return t.fb.view;
    }
    Transition(t.img, kCopySource);
    Transition(t.fb, kCopyDest);
    EndRendering();
    VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkExtent3D extent{t.w, t.h, 1};
    if (ms) {
        VkImageResolve r{layer, {0, 0, 0}, layer, {0, 0, 0}, extent};
        vkCmdResolveImage(Cmd(), t.img.image, kCopySource, t.fb.image, kCopyDest, 1, &r);
    } else {
        VkImageCopy c{layer, {0, 0, 0}, layer, {0, 0, 0}, extent};
        vkCmdCopyImage(Cmd(), t.img.image, kCopySource, t.fb.image, kCopyDest, 1, &c);
    }
    Transition(t.fb, kReadOnly);
    return t.fb.view;
}

// what a read of the target takes: the target itself, or a multisampled one's resolved copy; null for multisampled
// depth
Image* VulkanBackend::ReadableImage(Target& t) {
    if (t.samples == 1) return &t.img;
    if (t.depth) return nullptr;
    return EnsureFeedbackCopy(t) ? &t.fb : nullptr;
}

bool VulkanBackend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h || rt->samples != ds->samples)) ds = nullptr;
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
        rt->drawn = true;
    }
    if (ds) ds->drawn = true;
    if (rt && rt->scene) ClearSceneTarget(*rt);
    if (ds && ds->scene) ClearSceneTarget(*ds);
    // the drawn motion stays attached while the view's targets do, so the instance does too
    bool keep = bound_motion_ && rt == bound_rt_ && ds == bound_ds_;
    bool scene = rt && ds && rt->gw == guest_w_ && rt->gh == guest_h_ && rt->samples == 1;
    bound_rt_ = rt;
    bound_ds_ = ds;
    bound_motion_ = taa_.open && scene && (motion_want_ || keep) && EnsureTaaTargets(*rt);
    if (bound_motion_) ClearDrawnMotion();
    return true;
}

// HDR starts at a frame's first 3D draw into the HDR scene target; screen space quads never start it: a loading
// screen's fade redraws over the last tone mapped picture every frame
bool VulkanBackend::EnterHdrForScene(const State& s, const Assembled& a) {
    bool scene_target = bound_rt_ && bound_ds_ && bound_rt_->fmt == kHdrFormat;
    bool not_started = scene_target && !bound_rt_->hdr && bound_rt_->hdr_frame != presents_;
    bool depth_written_3d = !a.pretransformed && s.rs[kRsZEnable] && SimpleState(s, kMZWriteEnable);
    if (not_started && depth_written_3d) {
        EnterHdr(*bound_rt_);
        if (!BindTargets(s)) return false;
    }
    return true;
}

uint64_t VulkanBackend::EnsureVertexShader(const State& s, const Assembled& a, const DrawShaders& sh) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit != shader_src_.end()) return vit->second;
    std::string src = VertexHlsl(s, a, sh);
    if (sh.quad) src = QuadHlsl(std::move(src));
    uint64_t vh = shaders_.Register(WithPointSize(std::move(src)), "main", kSpirvVs);
    shader_src_[sh.vkey] = vh;
    return vh;
}

bool VulkanBackend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    for (int i = 0; i < int(kStages); i++) stages.view[i] = BindTexture(s, i, stages);
    // a texture's target may have been made again under the bound ones
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    return true;
}

VkImageView VulkanBackend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    info = {};
    stages.rt[stage] = false;
    stages.wide[stage] = 0;
    stages.levels[stage] = 1;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return VK_NULL_HANDLE;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;
    // rendered by the GPU: sample the target itself; DXT data loaded over a target's memory is not it
    auto tit = targets_.find(SlotKey(d.data, fi.depth, d.width, d.height));
    if (tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed) {
        return BindTargetTexture(s, stage, d, tit->second, stages);
    }
    return BindGuestTexture(stage, d, fi, stages);
}

VkImageView VulkanBackend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t,
                                             DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == draw_ds_) return VK_NULL_HANDLE;
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    // a pass shrinking it averages each tap over a console texel, else upscaled taps skip texels and ghost
    Target* rt = FindTarget(s.rt, false);
    float k = float(t.w) / t.gw;
    if (!t.depth && k > kUpscaledMin && rt && rt != &t && (t.gw > rt->gw || t.gh > rt->gh)) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    if (t.hdr) info.flags |= kTexHdr;
    // the console reads the pixels it is about to overwrite: give the draw a copy
    if (feedback) return EnsureFeedbackCopy(t);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    Image* img = ReadableImage(t);
    if (!img) return VK_NULL_HANDLE;
    Transition(*img, kReadOnly);
    return img->view;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.img.image && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
VkImageView VulkanBackend::BindGuestTexture(int stage, const TextureDesc& d, const FormatInfo& fi,
                                            DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    Tex& tx = textures_[d.data];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi)) return VK_NULL_HANDLE;
    // cheap change check once per frame: lock epochs plus a sample of the bytes
    if (tx.frame != presents_ + 1 || !same) {
        tx.frame = presents_ + 1;
        const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
        uint64_t sig = MemSig(d.data, total) ^ DirtyEpoch(d.data);
        if (sig != tx.sig || !same) {
            tx.sig = sig;
            UploadTexture(tx, d, fi, p);
            tx.pack_gen = 0;
        }
    }
    if (tx.pack_gen != texturedumper::Generation()) LatchPackKey(tx, d, fi);
    if (tx.pack_key) LatchPackImage(tx);
    const Tex& drawn = tx.swap ? *tx.swap : tx;
    stages.levels[stage] = drawn.levels;
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    if (tx.norm && d.cube && hdr_) info.flags |= kTexNormCube;
    return drawn.img.view;
}

// false when the texture could not be made, its entry dropped
bool VulkanBackend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi) {
    Retire(tx.img);
    tx = Tex{};
    tx.d = d;
    tx.fmt = HostFormat(fi.host);
    tx.w = d.width;
    tx.h = d.height;
    tx.levels = d.levels;
    if (fi.compressed && ((tx.w & 3) || (tx.h & 3))) {
        tx.w = (tx.w + 3) & ~3u;
        tx.h = (tx.h + 3) & ~3u;
        tx.levels = 1;
    }
    ImageDesc id{Vk(tx.fmt), tx.w, tx.h, kTextureUsage};
    id.depth = d.depth;
    id.levels = tx.levels;
    id.cube = d.cube;
    if (!CreateImage(id, tx.img)) {
        textures_.erase(d.data);
        return false;
    }
    return true;
}

// rows of row_size bytes into out, rows apart by row_size, slices of rows each; rows px lacks are zero
void FillLevelRows(uint8_t* out, uint32_t row_size, uint32_t rows, uint32_t slices, const std::vector<uint8_t>& px,
                   uint32_t pitch) {
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t* dst = out + (size_t(z) * rows + y) * row_size;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
            } else {
                std::memset(dst, 0, row_size);
            }
        }
    }
}

// on the upload commands, the image already a copy destination
void VulkanBackend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                       uint32_t pitch) {
    uint32_t w = std::max(1u, tx.w >> l);
    uint32_t h = std::max(1u, tx.h >> l);
    uint32_t slices = std::max(1u, tx.d.depth >> l);
    bool bc = Compressed(tx.fmt);
    uint32_t blocks_w = bc ? (w + 3) / 4 : w;
    uint32_t rows = bc ? (h + 3) / 4 : h;
    uint32_t row_size = blocks_w * FormatBytes(tx.fmt);
    Alloc a = Upload(uint64_t(row_size) * rows * slices, 16);
    if (!a.cpu) return;
    FillLevelRows(a.cpu, row_size, rows, slices, px, pitch);
    // the buffer's rows in texels: whole blocks for BC
    VkBufferImageCopy c{a.offset, bc ? blocks_w * 4 : w, bc ? rows * 4 : h, {VK_IMAGE_ASPECT_COLOR_BIT, l, f, 1},
                        {0, 0, 0}, {w, h, slices}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, tx.img.image, kCopyDest, 1, &c);
}

void VulkanBackend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p) {
    UploadTransition(tx.img, kCopyDest);
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, nullptr, px, pitch);
            if (d.cube && !l) UpdateNormCube(tx.norm, d, fi, f, px, pitch);
            UploadTextureLevel(tx, f, l, px, pitch);
        }
    }
    UploadTransition(tx.img, kReadOnly);
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void VulkanBackend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    tx.pack_gen = texturedumper::Generation();
    tx.swap = nullptr;
    uint64_t key = texturedumper::Key(d, fi, p, nullptr);
    texturedumper::Dump(key, d, p, nullptr);
    // dumping alone keys the bytes too: the pack image is not drawn then
    tx.pack_key = texturedumper::Replacing() ? key : 0;
}

// the pack image for tx's bytes once it has loaded; textures with the same bytes share its GPU copy
void VulkanBackend::LatchPackImage(Tex& tx) {
    auto it = pack_textures_.find(tx.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tx.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tx.pack_key = 0;
            return;
        }
        it = pack_textures_.emplace(tx.pack_key, Tex{}).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.img.view) tx.swap = &it->second;
    tx.pack_key = 0;
}

void VulkanBackend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.fmt = img.format;
    r.levels = uint32_t(img.levels.size());
    r.w = img.width;
    r.h = img.height;
    ImageDesc d{Vk(r.fmt), r.w, r.h, kTextureUsage};
    d.levels = r.levels;
    if (!CreateImage(d, r.img)) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    UploadTransition(r.img, kCopyDest);
    for (uint32_t l = 0; l < r.levels; l++) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    UploadTransition(r.img, kReadOnly);
}

uint64_t VulkanBackend::EnsurePixelShader(const PixelKey& pk, uint64_t pkey) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    auto pit = shader_src_.find(pkey ^ kPixelKeySalt);
    if (pit != shader_src_.end()) return pit->second;
    uint64_t ph = shaders_.Register(PixelHlsl(pk), "main", kSpirvPs);
    shader_src_[pkey ^ kPixelKeySalt] = ph;
    return ph;
}

void VulkanBackend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = vh;
    k.ps = ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++) {
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    }
    k.topo = uint32_t(a.topology);
    k.has_rt = bound_rt_ != nullptr;
    // TAA's drawn motion beside the colour: 2 written whole, 3 a sprite's cover in it, 4 left alone
    if (bound_motion_ && scene_output_ == kWritesMotion) k.has_rt = 2;
    else if (bound_motion_) k.has_rt = scene_output_ ? 3 : 4;
    k.has_ds = bound_ds_ != nullptr;
    k.rtfmt = bound_rt_ ? bound_rt_->fmt : 0;
    uint32_t samples = bound_rt_ ? bound_rt_->samples : bound_ds_->samples;
    k.msaa = samples > 1 ? samples : 0;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, float(bound_ds_->w) / bound_ds_->gw, k);
    KeyRasterizer(s, a, k);
}

void VulkanBackend::DeliverBuilt(uint64_t h, VkPipeline p) {
    std::lock_guard lock(built_lock_);
    built_.emplace_back(h, p);
    built_ready_.store(true, std::memory_order_release);
}

void VulkanBackend::TakeBuilt() {
    std::lock_guard lock(built_lock_);
    built_ready_ = false;
    for (auto& [h, p] : built_) {
        // a pipeline made meanwhile without waiting stays: recorded draws use it
        if (!pipelines_.emplace(h, p).second && p) vkDestroyPipeline(device_, p, nullptr);
        building_.erase(h);
    }
    built_.clear();
}

// null while its shaders or the pipeline itself are on the build threads
VkPipeline VulkanBackend::EnsurePipeline(const PsoKey& k, bool wait) {
    if (built_ready_.load(std::memory_order_acquire)) TakeBuilt();
    uint64_t h = Hash(&k, sizeof(k));
    auto it = pipelines_.find(h);
    if (it != pipelines_.end()) return it->second;
    bool async = async_ && !cap_.file && !wait;
    if (async && building_.count(h)) {
        skipped_frame_ = true;
        return VK_NULL_HANDLE;
    }
    bool pending = false;
    ID3DBlob* vs = shaders_.EnsureCode(k.vs, !async, pending);
    ID3DBlob* ps = shaders_.EnsureCode(k.ps, !async, pending);
    VkPipeline p = VK_NULL_HANDLE;
    if (!pending && vs && ps) p = CreatePipeline(k, vs, ps, !async, pending);
    if (pending) {
        building_.insert(h);
        skipped_frame_ = true;
        cache::Post([this, k, h] {
            bool unused = false;
            ID3DBlob* vs = shaders_.EnsureCode(k.vs, true, unused);
            ID3DBlob* ps = shaders_.EnsureCode(k.ps, true, unused);
            VkPipeline p = vs && ps ? CreatePipeline(k, vs, ps, true, unused) : VK_NULL_HANDLE;
            DeliverBuilt(h, p);
        }, true);
        return VK_NULL_HANDLE;
    }
    return pipelines_[h] = p;
}

// TAA's drawn motion, by PsoKey::has_rt: written whole, or by a sprite its cover in blue, the most kept
VkPipelineColorBlendAttachmentState DrawnMotionBlend(uint32_t has_rt) {
    VkPipelineColorBlendAttachmentState b{};
    if (has_rt == 2) {
        b.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                           VK_COLOR_COMPONENT_A_BIT;
    }
    if (has_rt == 3) {
        b.blendEnable = VK_TRUE;
        b.srcColorBlendFactor = b.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        b.srcAlphaBlendFactor = b.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        b.colorBlendOp = b.alphaBlendOp = VK_BLEND_OP_MAX;
        b.colorWriteMask = VK_COLOR_COMPONENT_B_BIT;
    }
    return b;
}

// from the pipeline cache, else from the driver when compile is set (any thread)
VkPipeline VulkanBackend::CreatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps, bool compile, bool& pending) {
    VkShaderModule vm = EnsureModule(k.vs, vs);
    VkShaderModule pm = EnsureModule(k.ps, ps);
    if (!vm || !pm) return VK_NULL_HANDLE;
    // ATTR0 to ATTR15 in register order, as the vertex shaders declare their inputs
    VkVertexInputAttributeDescription attrs[16];
    VkVertexInputBindingDescription binds[16];
    uint32_t na = 0;
    uint32_t nb = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        uint32_t buffer = (e >> 8) & 0xFF;
        attrs[na] = {na, buffer, Vk(DXGI_FORMAT(e & 0xFF)), e >> 16};
        na++;
        nb = std::max(nb, buffer + 1);
    }
    for (uint32_t b = 0; b < nb; b++) binds[b] = {b, 0, VK_VERTEX_INPUT_RATE_VERTEX};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = nb;
    input.pVertexBindingDescriptions = binds;
    input.vertexAttributeDescriptionCount = na;
    input.pVertexAttributeDescriptions = attrs;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = k.fill == kFillWireframe && wireframe_ ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.cullMode = k.cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rs.frontFace = k.ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = k.zbias || k.zslope;
    rs.depthBiasConstantFactor = float(k.zbias);
    rs.depthBiasSlopeFactor = k.zslope;
    rs.lineWidth = 1;
    // KeyDepthStencil's bias counts 24 bit units, what a float buffer is told to use too
    VkDepthBiasRepresentationInfoEXT unorm{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
    unorm.depthBiasRepresentation = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
    unorm.depthBiasExact = VK_TRUE;
    if (bias_control_ && depth_format_ != VK_FORMAT_D24_UNORM_S8_UINT) rs.pNext = &unorm;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = k.zen;
    ds.depthWriteEnable = k.zwrite;
    ds.depthCompareOp = Cmp(k.zfunc);
    ds.stencilTestEnable = k.sten;
    ds.front = {StencilOp(k.sfail), StencilOp(k.spass), StencilOp(k.szfail), Cmp(k.sfunc), k.smask, k.swmask, 0};
    ds.back = ds.front;

    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = k.blend;
    blend.srcColorBlendFactor = Blend(k.src, false);
    blend.dstColorBlendFactor = Blend(k.dst, false);
    blend.colorBlendOp = BlendOp(k.op);
    blend.srcAlphaBlendFactor = Blend(k.src, true);
    blend.dstAlphaBlendFactor = Blend(k.dst, true);
    blend.alphaBlendOp = BlendOp(k.op);
    blend.colorWriteMask = k.wmask;
    const VkPipelineColorBlendAttachmentState blends[2] = {blend, DrawnMotionBlend(k.has_rt)};

    uint32_t dynamic = nb ? uint32_t(std::size(kDrawDynamic)) : kDrawDynamicNoVertices;
    PipelineParts parts{.vs = vm, .ps = pm, .input = &input, .topology = TopologyClass(k.topo), .raster = &rs,
                        .samples = std::max(k.msaa, 1u), .depth = &ds, .blend = k.has_rt ? blends : nullptr,
                        .color = k.has_rt ? Vk(DXGI_FORMAT(k.rtfmt)) : VK_FORMAT_UNDEFINED,
                        .depth_format = k.has_ds ? depth_format_ : VK_FORMAT_UNDEFINED,
                        .dynamic = std::span(kDrawDynamic, dynamic),
                        .flags = compile ? 0u : VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
                        .motion = k.has_rt >= 2};
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = CreateGraphicsPipeline(parts, p);
    if (r == VK_PIPELINE_COMPILE_REQUIRED) {
        pending = true;
    } else if (r != VK_SUCCESS) {
        LOGE("vulkan: pipeline creation failed (%d)", int(r));
    } else {
        unsaved_++;
        last_new_ms_ = NowMs();
    }
    return p;
}

void VulkanBackend::UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k,
                                    const DrawTextures& stages, GuestSize size, DrawConstants& c, Bindings& b) {
    constexpr size_t kBank = sizeof(s.vsc);
    size_t bytes = sh.motion ? 2 * kBank + 16 : kBank;
    Alloc vc = Upload(bytes, ubo_align_);
    std::memcpy(vc.cpu, s.vsc.data(), kBank);
    if (sh.motion) {
        // last frame's of the draw this one matched, else its own; then whether one matched
        std::memcpy(vc.cpu + kBank, sh.last ? sh.last : s.vsc[0].data(), kBank);
        const float matched[4] = {sh.last ? 1.0f : 0.0f, 0, 0, 0};
        std::memcpy(vc.cpu + 2 * kBank, matched, sizeof(matched));
    }
    FillSurfaceConstants(s, size, c);
    FillCombinerConstants(s, c);
    FillHdrConstants(k, bound_rt_ && bound_rt_->hdr, c);
    FillTextureConstants(s, stages, c);
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c);
        FillLightConstants(s, sh.fk, c);
    }
    Alloc dc = Upload(sizeof(c), ubo_align_);
    std::memcpy(dc.cpu, &c, sizeof(c));
    b.cb[0] = {vc.buffer, vc.offset, bytes};
    b.cb[1] = {dc.buffer, dc.offset, sizeof(c)};
}

void VulkanBackend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < int(kStages); i++) {
        VkImageView view = stages.view[i];
        TextureDesc d;
        if (!s.textures[size_t(i)] || !Describe(s.textures[size_t(i)], d)) continue;
        bool tg = targets_.count(SlotKey(d.data, Format(d.format).depth, d.width, d.height));
        fprintf(cap_.file, " | t%d %08X fmt %X %ux%u%s%s", i, d.data, d.format, d.width, d.height, tg ? " target" : "",
                view ? "" : " unbound");
        if (view && !tg && stages.info[i].kind == kTex2D && cap_.seen.insert(d.data).second) {
            cap_tex_.push_back({d.data, d.width, d.height});
        }
    }
}

// the console's built in border colours where one matches, else one of its own while the device has room
VkBorderColor BorderColor(const float c[4], bool custom) {
    bool black = c[0] == 0 && c[1] == 0 && c[2] == 0;
    bool white = c[0] == 1 && c[1] == 1 && c[2] == 1;
    if (black && c[3] == 0) return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    if (black && c[3] == 1) return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    if (white && c[3] == 1) return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    if (custom) return VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
    if (c[3] < 0.5f) return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    return c[0] + c[1] + c[2] < 1.5f ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
}

VkSampler VulkanBackend::EnsureSampler(const SamplerDesc& d) {
    uint64_t key = Hash(&d, sizeof(d));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;
    if (samplers_.size() >= kSamplersMax) {
        for (auto& [k, s] : samplers_) CurrentFrame().garbage.samplers.push_back(s);
        samplers_.clear();
        custom_borders_ = 0;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = VkFilter(d.mag);
    si.minFilter = VkFilter(d.min);
    si.mipmapMode = VkSamplerMipmapMode(d.mip);
    si.addressModeU = VkSamplerAddressMode(d.u);
    si.addressModeV = VkSamplerAddressMode(d.v);
    si.addressModeW = VkSamplerAddressMode(d.w);
    si.mipLodBias = std::clamp(d.bias, -props_.limits.maxSamplerLodBias, props_.limits.maxSamplerLodBias);
    si.anisotropyEnable = d.aniso > 1 && aniso_;
    si.maxAnisotropy = std::min(float(d.aniso), props_.limits.maxSamplerAnisotropy);
    si.compareEnable = d.compare != 0;
    si.compareOp = d.compare ? VkCompareOp(d.compare - 1) : VK_COMPARE_OP_NEVER;
    si.minLod = d.min_lod;
    si.maxLod = d.max_lod;
    VkSamplerCustomBorderColorCreateInfoEXT custom{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    si.borderColor = BorderColor(d.border, custom_border_ && custom_borders_ < custom_borders_max_);
    if (si.borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) {
        std::memcpy(custom.customBorderColor.float32, d.border, sizeof(d.border));
        si.pNext = &custom;
        custom_borders_++;
    }
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(device_, &si, nullptr, &s);
    return samplers_[key] = s;
}

SamplerDesc StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, uint32_t aniso,
                         bool depth_linear) {
    SamplerDesc sd{};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    sd.min = lin(min) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.mag = lin(mag) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.mip = mip == kTexfLinear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // forced only where the title filters across mip levels and the texture has them
    if (aniso && lin(min) && mip && stages.levels[i] > 1 && !stages.info[i].shadow) an = aniso;
    sd.aniso = std::min<uint32_t>(an, 16);
    // Direct3D's anisotropic filter is linear at every step
    if (sd.aniso > 1) {
        sd.min = sd.mag = VK_FILTER_LINEAR;
        sd.mip = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    }
    // clamp: the draw's coordinates all lie in 0..1 (UnitTexcoords), so wrap is read as clamp
    sd.u = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.v = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.w = Address(t[kTssAddressW]);
    sd.bias = Bits(t[kTssMipLodBias]);
    sd.min_lod = float(t[kTssMaxMipLevel]);
    sd.max_lod = mip ? VK_LOD_CLAMP_NONE : sd.min_lod;
    bool border = sd.u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || sd.v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                  sd.w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (border) Color(t[kTssBorderColor], sd.border);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, Vulkan tests r OP texel; swap holds Direct3D's numbers less one, Vulkan's
        static const uint8_t swap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        bool filtered = (lin(min) || lin(mag)) && depth_linear;
        sd.min = sd.mag = filtered ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sd.mip = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sd.compare = swap[CmpFunc(s.rs[kRsShadowFunc]) - 1] + 1u;
        sd.aniso = 1;
    }
    return sd;
}

// a stage without a texture reads zero from a stand in of its kind
void VulkanBackend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, const DrawTextures& stages,
                                               Bindings& b) {
    bool clamp = AnyStageWraps(s) && UnitTexcoords(a);
    uint32_t aniso = app::Get().aniso;
    for (int i = 0; i < int(kStages); i++) {
        b.views[i] = stages.view[i] ? stages.view[i] : dummy_[stages.info[i].kind].view;
        b.samplers[i] = EnsureSampler(StageSampler(s, i, stages, clamp, aniso, depth_linear_));
    }
}

// viewport covers the target, the guest viewport is in the shader; scissor clips to it
void VulkanBackend::SetViewportScissor(const State& s, uint32_t gw) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    bool jittered = taa_.open && t->gw == guest_w_ && t->gh == guest_h_;
    SetViewport(jittered ? taa_.jitter[0] : 0, jittered ? taa_.jitter[1] : 0, W, H);
    SetScissor(ViewportScissorRect(s, gw, W, H));
}

void VulkanBackend::SetBlendFactorStencilRef(const State& s) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    vkCmdSetBlendConstants(Cmd(), bf);
    vkCmdSetStencilReference(Cmd(), VK_STENCIL_FACE_FRONT_AND_BACK, SimpleState(s, kMStencilRef) & 0xFF);
}

void VulkanBackend::DrawGeometry(const Assembled& a) {
    VkBuffer bufs[16];
    VkDeviceSize offsets[16];
    VkDeviceSize strides[16];
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        std::memcpy(vb.cpu, b.src, b.bytes);
        bufs[i] = vb.buffer;
        offsets[i] = vb.offset;
        strides[i] = b.stride;
    }
    if (a.buffer_count) vkCmdBindVertexBuffers2(Cmd(), 0, a.buffer_count, bufs, offsets, nullptr, strides);
    vkCmdSetPrimitiveTopology(Cmd(), Topology(a));
    if (!a.index_count) {
        vkCmdDraw(Cmd(), a.draw_count, 1, 0, 0);
        return;
    }
    uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
    Alloc ib = Upload(ibytes, 4);
    std::memcpy(ib.cpu, a.index_src, ibytes);
    vkCmdBindIndexBuffer(Cmd(), ib.buffer, ib.offset, a.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(Cmd(), a.index_count, 1, 0, a.base_vertex, 0);
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (cap_.file) CapStep(s.rt);
    Assembled& a = asm_;
    if (!Assemble(s, prim, start, count, indices, a)) return;
    // a versus level's first frame draws everything once: past the ring every upload would be a buffer of its own
    if (CurrentFrame().used > kUploadSize - kUploadReserve) Submit(true);
    DrawShaders sh = ClassifyShaders(s, a, count);
    scene_output_ = taa_.open && sh.prog ? SceneOutput(s) : 0;
    if (scene_output_) scene_output_ = SurfaceOutput(scene_output_, GeometryKey(s, prim, start, count, indices));
    motion_want_ = scene_output_ != 0;
    if (!BindTargets(s)) return;
    if (!EnterHdrForScene(s, a)) return;

    // vertex shader
    if (sh.prog) EnsureProgramHash(s);
    sh.motion = bound_motion_ && scene_output_ == kWritesMotion;
    if (sh.motion) sh.last = MatchMotion(MotionSignature(s, prim, start, count, indices), s);
    sh.vkey = VertexKey(s, a, sh);
    sh.vh = EnsureVertexShader(s, a, sh);

    // stage textures, then the pixel shader made for them
    DrawTextures stages;
    if (!BindStageTexturesAndTargets(s, stages)) return;
    PixelKey pk = MakePixelKey(s, stages.info);
    pk.quad = sh.quad;
    pk.motion = bound_motion_ ? scene_output_ : 0;
    sh.pkey = Hash(&pk, sizeof(pk));
    sh.ph = EnsurePixelShader(pk, sh.pkey);

    // pipeline; a quad is a picture or a pass over the screen: left out it shows what lies under it, so it waits
    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    VkPipeline pipeline = EnsurePipeline(k, count <= kQuadVertices);
    if (!pipeline) return;

    // constants, texture views and samplers, then the draw in its targets' instance
    GuestSize size;
    SurfaceSize(bound_rt_ ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    Bindings b{};
    UploadConstants(s, sh, k, stages, size, c, b);
    if (cap_.file) {
        WriteDrawLine(cap_, s, {prim, count, bound_ds_ ? s.zs.data : 0}, k, c);
        CaptureTextures(s, stages);
        EndDrawLine(cap_, s, a, {prim, count, 0}, sh.prog, c);
        CaptureShaders(cap_, s, a, sh, pk);
    }
    SetTextureViewsAndSamplers(s, a, stages, b);
    Image* motion = bound_motion_ ? &taa_.drawn : nullptr;
    BeginRendering(bound_rt_ ? &bound_rt_->img : nullptr, bound_ds_ ? &bound_ds_->img : nullptr, motion);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    PushBindings(b);
    SetViewportScissor(s, size.w);
    SetBlendFactorStencilRef(s);
    DrawGeometry(a);
}

// rs: the rects buffer, reused across targets; the instance drawing to t clears it, else one of its own
void VulkanBackend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<RECT>& rs) {
    rs.clear();
    if (c.count && c.rects) {
        for (uint32_t i = 0; i < c.count; i++) {
            int32_t r[4];
            std::memcpy(r, c.rects + size_t(i) * sizeof(r), sizeof(r));
            rs.push_back(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        rs.push_back(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
    if (!t.depth && LatchCpuWrite(t)) UploadTarget(t, s.rt);
    VkClearAttachment ca{};
    if (t.depth) {
        ca.aspectMask = ((c.flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                        ((c.flags & kClearStencil) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        ca.clearValue.depthStencil = {std::clamp(c.z, 0.0f, 1.0f), c.stencil & 0xFF};
    } else {
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        Color(c.color, ca.clearValue.color.float32);
        for (int i = 0; t.hdr && i < 3; i++) ca.clearValue.color.float32[i] /= kHeadroom;
    }
    std::vector<VkClearRect> cr;
    for (const RECT& r : rs) {
        if (r.right > r.left && r.bottom > r.top) cr.push_back({Rect(r), 0, 1});
    }
    t.drawn = true;
    if (cr.empty()) return;
    bool open = rendering_ && (open_color_ == &t.img || open_depth_ == &t.img);
    if (!open) BeginRendering(t.depth ? nullptr : &t.img, t.depth ? &t.img : nullptr);
    vkCmdClearAttachments(Cmd(), 1, &ca, uint32_t(cr.size()), cr.data());
}

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                          float z, uint32_t stencil) {
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", cap_.i++, s.rt.data, s.zs.data,
                flags, color, z);
    }
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    std::vector<RECT> rs;
    ClearArgs c{.count = count, .rects = rects, .flags = flags, .color = color, .z = z, .stencil = stencil};
    for (Target* t : {rt, ds}) {
        if (!t) continue;
        // the view's own wiped first, so the game's clear holds (the heat haze's neutral offsets)
        if (t->scene) ClearSceneTarget(*t);
        ClearTarget(*t, s, c, rs);
    }
}

// one Blit per rect: for formats that differ or a multisampled destination
void VulkanBackend::CopyByDraw(const Target& src_t, Image& src, Target& dst_t, const CopyList& l) {
    Transition(src, kReadOnly);
    BeginRendering(&dst_t.img, nullptr);
    float src_scale = float(src_t.w) / src_t.gw;
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        float whole_w = float(std::min(src_t.gw, dst_t.gw));
        float whole_h = float(std::min(src_t.gh, dst_t.gh));
        DrawnRect r{.x0 = 0, .y0 = 0, .x1 = whole_w, .y1 = whole_h};
        if (listed) r = ReadDrawnRect(l.src_rects, l.dst_points, i);
        if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
        float x = r.dx * dst_scale;
        float y = r.dy * dst_scale;
        float w = (r.x1 - r.x0) * dst_scale;
        float h = (r.y1 - r.y0) * dst_scale;
        RECT scissor{LONG(x), LONG(y), std::min(LONG(x + w), LONG(dst_t.w)), std::min(LONG(y + h), LONG(dst_t.h))};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        SetViewport(x, y, w, h);
        SetScissor(scissor);
        float uv[4] = {r.x0 / src_t.gw, r.y0 / src_t.gh, (r.x1 - r.x0) / src_t.gw, (r.y1 - r.y0) / src_t.gh};
        uint32_t taps = uint32_t(std::ceil(std::max(src_scale / dst_scale, 1.0f) - kTapsSlack));
        float mul = src_t.fmt != dst_t.fmt && dst_t.hdr ? 1 / kHeadroom : 1;
        Blit(src.view, uv, {.alpha = true, .taps = taps, .mul = mul, .rtv = dst_t.fmt, .samples = dst_t.samples});
    }
    dst_t.drawn = true;
}

// one image copy per rect, clamped to both targets
void VulkanBackend::CopyByRegion(const Target& src_t, Image& src, Target& dst_t, const CopyList& l) {
    Transition(src, kCopySource);
    Transition(dst_t.img, kCopyDest);
    EndRendering();
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    std::vector<VkImageCopy> regions;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t left = 0;
        uint32_t top = 0;
        uint32_t right = std::min(src_t.w, dst_t.w);
        uint32_t bottom = std::min(src_t.h, dst_t.h);
        uint32_t dx = 0;
        uint32_t dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            left = ScaleUnsigned(r.left, dst_scale);
            top = ScaleUnsigned(r.top, dst_scale);
            right = std::min(ScaleUnsigned(r.right, dst_scale), src_t.w);
            bottom = std::min(ScaleUnsigned(r.bottom, dst_scale), src_t.h);
            dx = left;
            dy = top;
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = ScaleUnsigned(p.x, dst_scale);
                dy = ScaleUnsigned(p.y, dst_scale);
            }
        }
        if (right <= left || bottom <= top || dx >= dst_t.w || dy >= dst_t.h) continue;
        right = std::min(right, left + dst_t.w - dx);
        bottom = std::min(bottom, top + dst_t.h - dy);
        VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        regions.push_back({layer, {int32_t(left), int32_t(top), 0}, layer, {int32_t(dx), int32_t(dy), 0},
                           {right - left, bottom - top, 1}});
    }
    if (!regions.empty()) {
        vkCmdCopyImage(Cmd(), src.image, kCopySource, dst_t.img.image, kCopyDest, uint32_t(regions.size()),
                       regions.data());
    }
    dst_t.drawn = true;
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                         uint32_t dst_points) {
    Target* src_t = FindTarget(src, false);
    if (cap_.file) {
        const char* from = "memory";
        if (src_t) from = src_t->drawn ? "target" : "idle target";
        fprintf(cap_.file, "%04u copy %08X %s to %08X\n", cap_.i++, src.data, from, dst.data);
    }
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            if (Target* dst_t = FindTarget(dst, false)) UploadTarget(*dst_t, dst);
        }
        return;
    }
    if (src_t->hdr) Resolve(*src_t);
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    Image* src_img = ReadableImage(*src_t);
    if (!src_img) return;
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points};
    if (src_t->fmt != dst_t->fmt || dst_t->samples > 1) {
        // formats differ, or the samples of a multisampled target have to be written: drawn across
        CopyByDraw(*src_t, *src_img, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, *src_img, *dst_t, l);
    if (cap_.file) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_.i, dst_t->data);
        CapSave(*dst_t, name);
    }
}

// the output the window's display has: a factory made before Windows HDR was switched no longer tells
void VulkanBackend::DetectHdr() {
    HMONITOR mon = MonitorFromWindow(static_cast<HWND>(app::Window()), MONITOR_DEFAULTTONEAREST);
    if (factory_ && mon == hdr_mon_ && factory_->IsCurrent()) return;
    hdr_mon_ = mon;
    if (!factory_ || !factory_->IsCurrent()) {
        factory_.Reset();
        CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_));
    }
    DXGI_OUTPUT_DESC1 desc{};
    bool found = factory_ && FindOutput(factory_.Get(), mon, desc);
    hdr_display_ = found && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    peak_nits_ = found && desc.MaxLuminance > 0 ? desc.MaxLuminance : kDefaultPeakNits;
    paper_nits_ = SdrWhiteNits(mon);
    app::g_hdr_display = hdr_display_;
    LOGR("Display HDR: %s, peak %.0f nits, SDR white %.0f nits", hdr_display_ ? "on" : "off", peak_nits_,
         paper_nits_);
}

// minimized: the swap chain waits for the window to come back
void VulkanBackend::ResizeSwap() {
    RECT rc;
    GetClientRect(static_cast<HWND>(app::Window()), &rc);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 0));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 0));
    bool vsync = app::Get().vsync;
    // Windows HDR on: HDR10 either way, SDR is encoded as Windows shows it rather than left to the driver
    bool hdr = hdr_display_ && hdr_ok_;
    minimized_ = !w || !h;
    if (minimized_) return;
    bool same = w == bb_w_ && h == bb_h_ && vsync == vsync_ && hdr == hdr_want_;
    if (swapchain_ && !swap_stale_ && same) return;
    CreateSwapChain(w, h, vsync, hdr);
}

// tearing without vertical sync where the display allows it
VkPresentModeKHR VulkanBackend::PresentMode(bool vsync) {
    if (vsync) return VK_PRESENT_MODE_FIFO_KHR;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, modes.data());
    for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
        if (std::find(modes.begin(), modes.end(), m) != modes.end()) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

void VulkanBackend::DestroySwapImages() {
    for (Image& i : swap_images_) vkDestroyImageView(device_, i.view, nullptr);
    swap_images_.clear();
    for (VkSemaphore s : rendered_) vkDestroySemaphore(device_, s, nullptr);
    rendered_.clear();
}

// the old swap chain goes once the GPU is idle
bool VulkanBackend::CreateSwapChain(uint32_t w, uint32_t h, bool vsync, bool hdr) {
    vkDeviceWaitIdle(device_);
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps);
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (!extent.width || !extent.height) {
        minimized_ = true;
        return false;
    }
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, formats.data());
    auto has = [&](VkFormat format, VkColorSpaceKHR space) {
        auto match = [&](const VkSurfaceFormatKHR& f) { return f.format == format && f.colorSpace == space; };
        return std::any_of(formats.begin(), formats.end(), match);
    };
    bool hdr10 = hdr && colorspace_ext_ && has(kHdr10SwapFormat, VK_COLOR_SPACE_HDR10_ST2084_EXT);
    if (hdr && !hdr10) LOGR("Display HDR: the swap chain can't show HDR10, SDR it is");
    if (!hdr10 && !has(kSwapFormat, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)) {
        LOGE("vulkan: the window can't show BGRA");
        return false;
    }
    VkFormat format = hdr10 ? kHdr10SwapFormat : kSwapFormat;
    uint32_t images = std::max(caps.minImageCount + 1, 3u);
    if (caps.maxImageCount) images = std::min(images, caps.maxImageCount);
    VkCompositeAlphaFlagBitsKHR composite = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & composite)) {
        composite = VkCompositeAlphaFlagBitsKHR(caps.supportedCompositeAlpha & -caps.supportedCompositeAlpha);
    }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = images;
    ci.imageFormat = format;
    ci.imageColorSpace = hdr10 ? VK_COLOR_SPACE_HDR10_ST2084_EXT : VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = composite;
    ci.presentMode = PresentMode(vsync);
    ci.clipped = VK_TRUE;
    VkSwapchainKHR fresh = VK_NULL_HANDLE;
    if (!ReplaceSwapChain(ci, fresh)) {
        LOGE("vulkan: no swap chain");
        return false;
    }
    DestroySwapImages();
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = fresh;
    PFN_vkGetSwapchainImagesKHR get_images = generation_swap_ ? fg_.get_images : vkGetSwapchainImagesKHR;
    get_images(device_, swapchain_, &n, nullptr);
    std::vector<VkImage> raw(n);
    get_images(device_, swapchain_, &n, raw.data());
    for (VkImage image : raw) {
        Image i;
        i.image = image;
        i.format = format;
        i.w = extent.width;
        i.h = extent.height;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &vi, nullptr, &i.view);
        swap_images_.push_back(i);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        vkCreateSemaphore(device_, &si, nullptr, &s);
        rendered_.push_back(s);
    }
    bb_w_ = extent.width;
    bb_h_ = extent.height;
    vsync_ = vsync;
    hdr_want_ = hdr;
    hdr_out_ = hdr10;
    swap_format_ = format;
    swap_stale_ = false;
    LOGR("vulkan: swap chain %ux%u, %u images, present mode %d%s", bb_w_, bb_h_, n, int(ci.presentMode),
         generation_swap_ ? ", FSR frame generation's" : "");
    return true;
}

// frame generation's swap chain is made afresh each time, from no swap chain: the one in use goes first
bool VulkanBackend::ReplaceSwapChain(VkSwapchainCreateInfoKHR& ci, VkSwapchainKHR& fresh) {
    generation_wanted_ = GenerationWanted();
    if (generation_swap_ || generation_wanted_) DropSwapChain();
    ci.oldSwapchain = swapchain_;
    generation_swap_ = generation_wanted_ && fsr::CreateSwapChain(ci, fg_, fresh);
    if (generation_swap_) return true;
    return vkCreateSwapchainKHR(device_, &ci, nullptr, &fresh) == VK_SUCCESS;
}

// the swap chain and its images go, frame generation's through FSR
void VulkanBackend::DropSwapChain() {
    vkDeviceWaitIdle(device_);
    DestroySwapImages();
    if (generation_swap_) fsr::DestroySwapChain(device_, fg_, swapchain_);
    else if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
    generation_swap_ = false;
}

void VulkanBackend::UploadGammaRamp(uint32_t brightness, uint32_t contrast) {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_set_ = brightness << 8 | contrast;
    Alloc a = Upload(kRampBytes, 16);
    const uint8_t* game = game_ramp_.empty() ? nullptr : game_ramp_.data();
    gamma_ = FillGammaRamp(brightness, contrast, game, a.cpu);
    UploadTransition(lut_, kCopyDest);
    VkBufferImageCopy c{a.offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {256, 1, 1}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, lut_.image, kCopyDest, 1, &c);
    UploadTransition(lut_, kReadOnly);
}

// false when the swap chain is out of date: made again at the next present, this frame not shown
bool VulkanBackend::Acquire(VkSemaphore acquired, uint32_t& index) {
    PFN_vkAcquireNextImageKHR acquire = generation_swap_ ? fg_.acquire_image : vkAcquireNextImageKHR;
    VkResult r = acquire(device_, swapchain_, UINT64_MAX, acquired, VK_NULL_HANDLE, &index);
    if (r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST) lost_ = true;
    return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
}

// what the frame shows: the target made readable, SMAA's blend of it when that is on
VkImageView VulkanBackend::PrepareShownFrame(Target* t) {
    Image* img = t ? ReadableImage(*t) : nullptr;
    if (!img) return VK_NULL_HANDLE;
    if (app::Get().smaa) {
        if (Image* aa = Smaa(*img, t->fmt, t->w, t->h)) img = aa;
    }
    Transition(*img, kReadOnly);
    return img->view;
}

void VulkanBackend::BlitFrame(VkImageView r, bool pillarbox, DXGI_FORMAT rtv) {
    float aspect = app::Aspect();
    float w = float(bb_w_);
    float h = float(bb_h_);
    float vw = std::min(w, h * aspect);
    float vh = vw / aspect;
    if (pillarbox) vw = vh * 4.0f / 3.0f;
    float uv[4] = {0, 0, 1, 1};
    const uint32_t rect[4] = {uint32_t((w - vw) / 2), uint32_t((h - vh) / 2), uint32_t(vw), uint32_t(vh)};
    std::copy(std::begin(rect), std::end(rect), frame_rect_);
    SetViewport((w - vw) / 2, (h - vh) / 2, vw, vh);
    SetScissor({0, 0, LONG(bb_w_), LONG(bb_h_)});
    uint32_t mode = app::Get().colour_blind;
    std::array<float, 9> colour = mode ? ColourBlindMatrix(mode) : std::array<float, 9>{};
    Blit(r, uv, {.gamma = gamma_, .rtv = rtv, .colour = mode ? colour.data() : nullptr});
}

void VulkanBackend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    app::DrawUi();
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), Cmd());
}

// with frame generation's HUD layer the back buffer goes without the HUD, its swap chain lays the layer over it
void VulkanBackend::DrawFrame(Target* t, bool pillarbox, uint32_t index) {
    VkImageView r = PrepareShownFrame(t);
    Image& bb = swap_images_[index];
    bb.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (generation_swap_ && hudless_.used == presents_) {
        DrawHudLayer(t, r, pillarbox);
        Transition(hudless_.bare, kCopySource);
        Transition(bb, kCopyDest);
        VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        VkImageCopy c{layer, {0, 0, 0}, layer, {0, 0, 0}, {bb_w_, bb_h_, 1}};
        vkCmdCopyImage(Cmd(), hudless_.bare.image, kCopySource, bb.image, kCopyDest, 1, &c);
    } else {
        DrawOutput(r, pillarbox, bb);
    }
    Transition(bb, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
}

void VulkanBackend::DrawOutput(VkImageView r, bool pillarbox, Image& out, bool ui) {
    if (hdr_out_ && EnsureOutTargets()) {
        DrawHdrFrame(r, pillarbox, out, ui);
    } else {
        DrawSdrFrame(r, pillarbox, out, ui);
    }
}

void VulkanBackend::DrawSdrFrame(VkImageView r, bool pillarbox, Image& bb, bool ui) {
    BeginRendering(&bb, nullptr);
    VkClearAttachment black{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
    black.clearValue.color.float32[3] = 1;
    VkClearRect all{{{0, 0}, {bb_w_, bb_h_}}, 0, 1};
    vkCmdClearAttachments(Cmd(), 1, &black, 1, &all);
    // without its targets an HDR10 back buffer stays black: the SDR pipelines don't match its format
    if (hdr_out_) return;
    if (r) BlitFrame(r, pillarbox, kBgra);
    if (ui) RenderUi();
}

bool VulkanBackend::EnsureOutTargets() {
    if (out_[0].image && out_[1].image && out_[0].w == bb_w_ && out_[0].h == bb_h_) return true;
    return CreatePostImage(out_[0], kHdrFormat, bb_w_, bb_h_) && CreatePostImage(out_[1], kBgra, bb_w_, bb_h_);
}

// the frame and the panel each into a target of their own, then both into the back buffer as HDR10; the panel
// stays at SDR white
void VulkanBackend::DrawHdrFrame(VkImageView r, bool pillarbox, Image& bb, bool ui) {
    const float clear[4] = {};
    ClearImage(out_[0], clear);
    ClearImage(out_[1], clear);
    SetBlitTarget(out_[0]);
    if (r) BlitFrame(r, pillarbox, kHdrFormat);
    SetBlitTarget(out_[1]);
    if (ui) RenderUi();
    PostInputs in{{&out_[0], &out_[1], nullptr}};
    bool sdr = !app::Get().hdr_output;
    float peak = sdr ? paper_nits_ : peak_nits_;
    float p[8] = {paper_nits_, peak, sdr ? 1.0f : 0.0f, 0};
    DrawPostPass("hdr10", bb, in, p, {.hlsl = kHdrHlsl});
}

void VulkanBackend::PresentImage(uint32_t index) {
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rendered_[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    PFN_vkQueuePresentKHR present = generation_swap_ ? fg_.present_image : vkQueuePresentKHR;
    VkResult r = present(queue_, &pi);
    if (r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST) lost_ = true;
}

void VulkanBackend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;    // presents between sweeps
    constexpr size_t kTexturesKept = 2048;  // no sweep below this many
    constexpr uint64_t kIdleFrames = 600;
    // textures unused for ten seconds go, levels stream theirs in and out
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            Retire(it->second.img);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

// the frame slot after the GPU is done with what it held three presents ago
void VulkanBackend::ResetFrame() {
    Frame& f = CurrentFrame();
    WaitValue(f.value);
    RecycleFrame(f);
}

void VulkanBackend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        app::g_fps = float(fps_n_ / el);
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void VulkanBackend::Present(const Surface& front, bool pillarbox) {
    if (cap_.file) {
        FinishCapture(front);
    } else if (g_capture.exchange(false)) {
        StartCapture(cap_);
    }
    DetectHdr();
    if (GenerationWanted() != generation_wanted_) RecreateSwapChain();
    ResizeSwap();
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (t && t->hdr) Resolve(*t);
    if (const app::Settings& s = app::Get(); (s.brightness << 8 | s.contrast) != ramp_set_)
        UploadGammaRamp(s.brightness, s.contrast);

    // a frame missing draws still on the build threads is not shown, the last whole one stays up: otherwise a new
    // effect's intermediate passes flash on screen
    auto now_t = std::chrono::steady_clock::now();
    bool hold = skipped_frame_ && shown_ && now_t - shown_t_ < kHoldMax;
    skipped_frame_ = false;
    Frame& f = CurrentFrame();
    uint32_t index = 0;
    bool show = !hold && !minimized_ && swapchain_ && Acquire(f.acquired, index);
    if (show) DrawFrame(t, pillarbox, index);
    Presenting p{f.acquired, show ? rendered_[index] : VK_NULL_HANDLE};
    Submit(false, show ? &p : nullptr);
    present_value_[presents_ % (kFrames + 1)].store(value_);
    if (generation_swap_ && configured_ != presents_) ConfigureGeneration(false, 0, 0);
    if (show) {
        PresentImage(index);
        shown_ = true;
        shown_t_ = now_t;
    }

    presents_++;
    presents_seen_.store(presents_);
    frame_++;
    ReleaseOldTextures();
    ResetFrame();
    CountFps();
    ApplySettings();
    SavePipelinesWhenIdle();
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void VulkanBackend::WaitGpuFrame(uint64_t n) { WaitValue(present_value_[n % (kFrames + 1)].load()); }

void VulkanBackend::ApplySettings() {
    float want = BaseScale();
    float scene = SceneScale();
    const app::Settings& set = app::Get();
    uint32_t shadows = set.shadow_resolution;
    sm3_ = set.shader_model >= 3;
    LatchFeatureSettings(set);
    bool hdr = sm3_ && set.hdr_rendering && hdr_ok_;
    uint32_t msaa = msaa_;
    if (set.msaa != msaa_set_) {
        msaa_set_ = set.msaa;
        msaa = Samples(msaa_set_);
    }
    bool scaled = std::fabs(want - scale_) > 1e-4f || std::fabs(scene - scene_scale_) > 1e-4f;
    if (scaled || shadows != shadow_res_ || hdr != hdr_ || msaa != msaa_) {
        hdr_ = hdr;
        msaa_ = msaa;
        expo_fresh_ = true;
        ReleaseTargets();
        scale_ = want;
        scene_scale_ = scene;
        shadow_res_ = shadows;
    }
}

// a few seconds after the last new pipeline, on a build thread
void VulkanBackend::SavePipelinesWhenIdle() {
    if (!unsaved_ || NowMs() - last_new_ms_ < kSaveIdleMs || saving_.exchange(true)) return;
    cache::Post([this] {
        SavePipelineFile();
        saving_ = false;
    });
}

// beside the other caches, through a file of this process's own so another one reading it keeps a whole one
void VulkanBackend::SavePipelineFile() {
    uint32_t n = unsaved_.exchange(0);
    size_t size = 0;
    if (!n || vkGetPipelineCacheData(device_, pipeline_cache_, &size, nullptr) != VK_SUCCESS || !size) return;
    std::vector<uint8_t> data(size);
    if (vkGetPipelineCacheData(device_, pipeline_cache_, &size, data.data()) != VK_SUCCESS) return;
    std::filesystem::path tmp = pipeline_file_;
    tmp += L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    bool ok = false;
    if (FILE* f = _wfopen(tmp.c_str(), L"wb")) {
        ok = std::fwrite(data.data(), 1, size, f) == size;
        ok = std::fclose(f) == 0 && ok;
    }
    if (!ok || !MoveFileExW(tmp.c_str(), pipeline_file_.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(tmp.c_str());
        unsaved_ += n;
        return;
    }
    LOGR("vulkan: pipeline cache %u new, %.1f MB saved", n, size / 1048576.0);
}

// filters src into down, a w x h BGRA image made on first use, left as a copy source
bool VulkanBackend::Shrink(Image& src, Image& down, uint32_t w, uint32_t h, const ShrinkOptions& o) {
    if (!down.image && !CreateImage({kSwapFormat, w, h, kColorUsage}, down)) return false;
    Transition(src, kReadOnly);
    SetBlitTarget(down);
    float uv[4] = {0, 0, 1, 1};
    Blit(src.view, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    Transition(down, kCopySource);
    return true;
}

// the target as a guest sized BGRA copy source: itself, or down holding it shrunk; null on failure
Image* VulkanBackend::PrepareCopySource(Target& t, Image& down) {
    if (t.hdr) Resolve(t);
    Image* r = ReadableImage(t);
    if (!r) return nullptr;
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) return Shrink(*r, down, t.gw, t.gh, {}) ? &down : nullptr;
    Transition(*r, kCopySource);
    return r;
}

// rows packed, then made visible to the CPU for when the submit is done
void VulkanBackend::CopyToBuffer(Image& src, const Buffer& b, uint32_t w, uint32_t h) {
    Transition(src, kCopySource);
    EndRendering();
    VkBufferImageCopy c{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(Cmd(), src.image, kCopySource, b.buffer, 1, &c);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(Cmd(), &di);
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
bool VulkanBackend::ReadBack(Image& src, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    Buffer rb;
    if (!CreateBuffer(uint64_t(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, rb)) return false;
    CopyToBuffer(src, rb, w, h);
    Flush();
    out.assign(rb.mem.map, rb.mem.map + size_t(w) * h * 4);
    DestroyBuffer(rb);
    return true;
}

// the CPU reads a surface the GPU drew: bring the pixels back
void VulkanBackend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(TargetKey(data, false));
    if (it == targets_.end() || !it->second.drawn) return;
    Target& t = it->second;
    Image down;
    Image* src = PrepareCopySource(t, down);
    std::vector<uint8_t> px;
    bool read = src && ReadBack(*src, t.gw, t.gh, px);
    Retire(down);
    if (!read) return;
    // color targets are 32 bit linear in guest memory, the pitch rounds to 64 bytes
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

// A NOOVERWRITE lock: the console reads whatever the GPU has finished, so a surface locked every frame gets the newest
// finished copy (a frame or two old) and the CPU never waits on the GPU; one locked now and then still waits in Sync
void VulkanBackend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool VulkanBackend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint64_t done = Completed();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.value[i] && l.value[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.value[i] > l.value[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) return false;
    if (l.value[best] > l.delivered) {
        const uint8_t* p = l.rb[best].mem.map;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.gw * 4, l.gw * 4);
        l.delivered = l.value[best];
    }
    return true;
}

// a slot set for another size: its buffers go with the frame
void VulkanBackend::ResetLate(Late& l, const Target& t) {
    for (Buffer& b : l.rb) Retire(b);
    Retire(l.down);
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// src into the readback buffer of the slot, made on first use
void VulkanBackend::RecordLateCopy(Late& l, uint32_t slot, Image& src) {
    Buffer& rb = l.rb[slot];
    if (!rb.buffer && !CreateBuffer(uint64_t(l.gw) * l.gh * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, rb)) {
        return;
    }
    CopyToBuffer(src, rb, l.gw, l.gh);
    l.value[slot] = value_ + 1;  // the next Submit signals it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

void VulkanBackend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetKey(data, false));
    if (it == targets_.end()) return;
    Target& t = it->second;
    // what DeliverLate or Sync left in guest memory is no CPU write to upload back
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) ResetLate(l, t);
    // a copy for a later lock, unless the GPU is a whole ring behind
    uint32_t slot = l.next;
    if (l.value[slot] > Completed()) return;
    Image* src = PrepareCopySource(t, l.down);
    if (src) RecordLateCopy(l, slot, *src);
}

void VulkanBackend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    if (Target* f = FindTarget(front, false)) CapSave(*f, "final");
    for (const CapTex& t : cap_tex_) {
        auto it = textures_.find(t.data);
        if (it == textures_.end()) continue;
        Tex& drawn = it->second.swap ? *it->second.swap : it->second;
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        CapSave(drawn.img, t.w, t.h, 1, name);
    }
    fclose(cap_.file);
    cap_.file = nullptr;
    cap_tex_.clear();
    LOGR("vulkan: frame captured to %s", cap_.dir.string().c_str());
}

// the frame moves to another target: save the one it leaves
void VulkanBackend::CapStep(const Surface& rt) {
    uint32_t d = rt.header ? mem::VirtualFromPhysical(rt.data) : 0;
    if (d == cap_.rt) return;
    auto it = targets_.find(TargetKey(cap_.rt, false));
    if (cap_.rt && it != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X", cap_.i, cap_.rt);
        CapSave(it->second, name);
    }
    auto z = targets_.find(TargetKey(cap_.rt, true));
    if (cap_.rt && z != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X_z", cap_.i, cap_.rt);
        CapSave(z->second, name);
    }
    cap_.rt = d;
}

void VulkanBackend::CapSave(Target& t, const char* name) {
    if (Image* r = ReadableImage(t)) CapSave(*r, t.gw, t.gh, t.hdr ? kHeadroom : 1, name);
}

// src shrunk to w x h, colour times mul, as name.bmp
void VulkanBackend::CapSave(Image& src, uint32_t w, uint32_t h, float mul, const char* name) {
    Image down;
    std::vector<uint8_t> px;
    if (Shrink(src, down, w, h, {.mul = mul}) && ReadBack(down, w, h, px)) WriteBmp(cap_, name, px, w, h);
    Retire(down);
}

// the game's ramp is Shadow Calibration's, brightness and contrast apply after it
void VulkanBackend::SetGamma(const uint8_t* ramp) {
    game_ramp_.assign(ramp, ramp + 768);
    ramp_set_ = ~0u;
}

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() { return std::make_unique<VulkanBackend>(); }

}  // namespace gpu
