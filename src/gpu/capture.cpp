// what the SDK's sound capture asks of its renderer side, no key starts one here
#include "gpu/capture.h"

#include "app/app.h"

namespace gpu {

std::filesystem::path CaptureFolder(const std::string& prefix) { return app::ExeDir() / "captures" / prefix; }
void CallLog::Close() {}

}  // namespace gpu
