// what the SDK's sound capture asks of its renderer side
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "app/app.h"
#include "gpu/capture.h"
#include "kernel/kernel.h"

namespace gpu {

std::filesystem::path CaptureFolder(const std::string& prefix) {
    SYSTEMTIME t;
    GetLocalTime(&t);
    char stamp[32];
    std::snprintf(stamp, sizeof(stamp), "%02u%02u%02u", t.wHour, t.wMinute, t.wSecond);
    return app::ExeDir() / "captures" / (prefix + stamp);
}

static void PrintCallers(std::FILE* out) {
    constexpr int kStackWords = 64;
    kernel::Thread* t = kernel::Current();
    if (!t || !t->ctx) return;
    std::fprintf(out, " | thread %X", t->id);
    for (const kernel::StackEntry& e : kernel::GuestStack(*t->ctx, kStackWords)) {
        std::fprintf(out, " %08X", e.returns_to);
    }
}

[[maybe_unused]] static const bool g_callers_ready = [] {
    g_print_callers = PrintCallers;
    return true;
}();

void CallLog::Close() {}

}  // namespace gpu
