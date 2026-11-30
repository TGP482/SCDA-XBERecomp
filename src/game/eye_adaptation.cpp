// The engine's eye adaptation, thiscall(render interface) once a frame. It asks the viewport whether night vision
// is on; the answer picks the night vision tone mapping preset. The adapted level moves 1/n of the way to the
// measured one each frame, n from the LevelInfo, so past 30 fps it snaps whenever the camera turns: n is set for
// the frame's time to keep the console's 30 Hz pace.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "gpu/backend.h"
#include "xdk/hle.h"

using namespace kernel;

namespace {

constexpr uint32_t kViewport = 0x04;       // render interface field
constexpr uint32_t kIsNightVision = 0xB8;  // viewport vtable slot

// render interface +0x1D0 its viewport, viewport +0x34 its actor, actor +0xF4 its LevelInfo
constexpr uint32_t kRenderViewport = 0x1D0, kViewActor = 0x34, kLevel = 0xF4;
constexpr uint32_t kDeltaSeconds = 0x3F4, kRiseFrames = 0x408, kFallFrames = 0x40C;  // LevelInfo
constexpr float kFixedStep = 1.0f / 30, kMaxDelta = 0.05f;

void SetF(uint32_t va, float f) { std::memcpy(HostPtr(va), &f, 4); }

uint32_t LevelInfo(uint32_t render) {
    uint32_t viewport = R32(render + kRenderViewport);
    uint32_t actor = viewport ? R32(viewport + kViewActor) : 0;
    return actor ? R32(actor + kLevel) : 0;
}

// the frames that cover in delta seconds what n frames cover at 30 Hz; the game takes n under 1 as 1
float Paced(float n, float delta) {
    if (n <= 1 || delta <= 0) return n;
    return 1 / (1 - std::pow(1 - 1 / n, delta / kFixedStep));
}

}  // namespace

X86_EXTERN_FUNC(__imp__sub_002F39A7);
X86_FUNC(sub_002F39A7) {
    uint32_t self = ctx.ecx;
    uint32_t viewport = R32(R32(ctx.esp + 4) + kViewport);
    ctx.ecx = viewport;
    gpu::g_night_vision = CallGuest(ctx, R32(R32(viewport) + kIsNightVision), {}) != 0;
    ctx.ecx = self;
    uint32_t level = LevelInfo(self);
    if (!level) {
        __imp__sub_002F39A7(ctx, base);
        return;
    }
    float delta = std::clamp(GF(level + kDeltaSeconds), 0.0f, kMaxDelta);
    float rise = GF(level + kRiseFrames);
    float fall = GF(level + kFallFrames);
    SetF(level + kRiseFrames, Paced(rise, delta));
    SetF(level + kFallFrames, Paced(fall, delta));
    __imp__sub_002F39A7(ctx, base);
    SetF(level + kRiseFrames, rise);
    SetF(level + kFallFrames, fall);
}
