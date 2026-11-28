#pragma once
#include <atomic>
#include <cstdint>
#include <memory>

#include "gpu/state.h"

namespace app {
enum class Renderer : uint32_t;
}

namespace gpu {

// D3DCLEAR flags as the XDK defines them
enum : uint32_t {
    kClearTarget = 0xF0,  // ARGB channels
    kClearZ = 0x01,
    kClearStencil = 0x02,
};

constexpr int kOcclusionParams = 10;

// the frame's view as its scene node keeps them, rows of 4: world to -1..1 y up, and camera to screen
struct SceneView {
    float world_to_screen[16];
    float camera_to_screen[16];
};
constexpr int kShadowFilterParams = 2;

class Backend {
public:
    virtual ~Backend() = default;
    // the title's back buffer size, the output window may differ
    virtual bool Init(uint32_t width, uint32_t height) = 0;
    // rects: count D3DRECTs (4 x int32), null for the whole viewport
    virtual void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                       uint32_t stencil) = 0;
    // indices: the title's 16 bit indices, null for non indexed draws, then start is the first vertex
    virtual void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) = 0;
    virtual void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
                      uint32_t dst_points_va) = 0;
    // pillarbox: the frame is a 4:3 picture
    virtual void Present(const Surface& front, bool pillarbox) = 0;
    // the CPU is about to touch this resource's memory: write GPU results back first
    virtual void Sync(uint32_t data_va, uint32_t size) = 0;
    // a lock that does not wait for the GPU (NOOVERWRITE): a result a frame or two old is what the console gives too
    virtual void SyncLate(uint32_t data_va) = 0;
    // SyncLate in two for the render thread: DeliverLate (any thread) writes the newest finished copy to guest memory,
    // false when there is none recent; RecordLate (in order with the draws) starts a copy for a later lock
    virtual bool DeliverLate(uint32_t) { return false; }
    virtual void RecordLate(uint32_t) {}
    virtual void Flush() = 0;
    virtual void SetGamma(const uint8_t* ramp /*3 x 256*/) = 0;
    // ambient occlusion from the depth of the scene so far, multiplied into its colour. p: 1 / the projection's x and y
    // scale, its x and y centre, then view z = p[4] / (ndc depth - p[5]), then the fog already drawn:
    // amount p[8] * saturate(p[6] * view z + p[7]), then p[9]: 1 for GTAO, 0 for SSAO
    virtual void Occlusion(const State&, const float /*p*/[kOcclusionParams]) {}
    // Chaos Theory's shader model 3 soft shadows: FilterShadows filters the shadow the scene's alpha holds, from its
    // depth with view z = p[0] / (ndc depth - p[1]); ApplyShadows, after the game's own edge blur, writes it back
    virtual void FilterShadows(const State&, const float /*p*/[kShadowFilterParams]) {}
    virtual void ApplyShadows(const State&) {}
    // TAA and FSR over the frame's view: from SceneBegin its draws to back buffer sized targets are jittered, SceneEnd
    // resolves them into the scene before the post effects
    virtual void SceneBegin(const SceneView&) {}
    virtual void SceneEnd(const State&) {}
    // the view's post effects done, before the HUD draws over it: frame generation keeps the frame
    virtual void HudBegin(const State&) {}

    // the XDK's fences and busy checks against the render thread; a backend that draws at once is never behind
    virtual uint32_t Fence() { return ++fence_; }
    virtual bool FencePending(uint32_t) { return false; }
    virtual void WaitFence(uint32_t) {}
    virtual bool Busy(uint32_t /*resource*/) { return false; }
    virtual void WaitResource(uint32_t /*resource*/) {}
    // until the GPU has drawn present number n, counted from 0; any thread
    virtual void WaitGpuFrame(uint64_t /*n*/) {}
    // the GPU was removed, hung or reset: nothing drawn shows again; any thread
    virtual bool Lost() { return false; }

private:
    uint32_t fence_ = 0;
};

std::unique_ptr<Backend> CreateBackend(app::Renderer renderer);
// a feature level 11_0 device on the hardware adapter the Direct3D 12 renderer uses
bool D3D12Supported();
// the same backend driven from a thread of its own: calls return once recorded
// it swaps in the renderer the settings name after the present that finds them changed; renderer: inner's
// one that fails to start, or loses the GPU, gives way to the first of the others that starts
std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner, app::Renderer renderer);

// the pipeline library to disk now: before a quick reboot starts the next process, and at quit
void SavePipelineCache();

// the frame buffer holds a 4:3 picture until a draw from outside it (in_splash: draws that belong to it)
inline std::atomic<bool> g_splash{false};
inline std::atomic<int> g_in_splash{0};
inline std::atomic<bool> g_shown_splash{false};  // the frame on screen was presented 4:3
// the game side drew a 4:3 picture this frame (versus' loading page): the next Swap shows it 4:3, whatever drew after
inline std::atomic<bool> g_splash_next{false};

// F3: save the next frame, every draw and target, under captures
inline std::atomic<bool> g_capture{false};

// night vision is on: tone mapping takes the level's night vision preset
inline std::atomic<bool> g_night_vision{false};

// the game's shadow map, the colour surface bound beside it and the swizzled chain aliased over the map's memory
// that blurs shadow edges on screen, by surface data as the headers hold it; blur_hi is 0 until the game made them
struct ShadowTargets {
    uint32_t map = 0, color = 0, blur_lo = 0, blur_hi = 0;
};
inline ShadowTargets g_shadow;  // written under the D3D lock

}  // namespace gpu
