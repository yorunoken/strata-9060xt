#pragma once
#include "strata/kernels/iq_kernels.hpp"

namespace strata::kernels {
bool experts_flat(const NativeExpertLayout& L, const unsigned long long* ptr, const int* start, const int* count,
                  const int* dst, const int* tok, int groups, int entries, const void* x, void* hq, float* out,
                  void* stream, int phase);
}
