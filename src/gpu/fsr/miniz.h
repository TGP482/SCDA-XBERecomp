// miniz as far as the FidelityFX Vulkan backend uses it: the blobs built here are never compressed
#pragma once
typedef unsigned char mz_uint8;
typedef unsigned long mz_ulong;
constexpr int MZ_OK = 0;
inline int mz_uncompress(mz_uint8*, mz_ulong*, const mz_uint8*, mz_ulong) { return -1; }
