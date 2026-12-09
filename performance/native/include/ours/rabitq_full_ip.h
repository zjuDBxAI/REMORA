#pragma once

#include <cstddef>
#include <numeric>

#include "rabitqlib/index/estimator.hpp"

namespace ours {

// The full-bit IP estimator consumes the rotated float query and its scaled
// sum only. SplitSingleQuery additionally quantizes/transposes a 4-bit query
// for the separate 1-bit estimator; that work is unused by full IP scoring.
// This view borrows its query buffer, which must outlive its use.
struct RabitqFullIpContext {
  const float *query = nullptr;
  float kbxsumq = 0;

  RabitqFullIpContext() = default;
  RabitqFullIpContext(const float *values, size_t dim, size_t extra_bits)
      : query(values) {
    const float c_b = -static_cast<float>((1 << (extra_bits + 1)) - 1) / 2.F;
    const float sumq = std::accumulate(values, values + dim, 0.F);
    kbxsumq = sumq * c_b;
  }

  float Score(const char *bin_data, const char *ex_data,
              float (*ip_func)(const float *, const uint8_t *, size_t),
              size_t dim, size_t extra_bits) const {
    rabitqlib::ConstBinDataMap<float> bin(bin_data, dim);
    rabitqlib::ConstExDataMap<float> ex(ex_data, dim, extra_bits);
    const float binary_ip = rabitqlib::mask_ip_x0_q(query, bin.bin_code(), dim);
    // Keep the official split_single_fulldist expression and its reduction
    // functions; g_add is zero on the existing IP adapter. No score-based
    // pruning, arithmetic rewrite, or floating-point override is introduced.
    const float distance = ex.f_add_ex() + 0.F +
        (ex.f_rescale_ex() *
         (static_cast<float>(1 << extra_bits) * binary_ip +
          ip_func(query, ex.ex_code(), dim) + kbxsumq));
    return 1.F - distance;
  }
};

}  // namespace ours
