#ifndef OURS_JI_FAST8_H_
#define OURS_JI_FAST8_H_

#include "ours/ji_online.h"
#include <array>
#include <immintrin.h>
#include <stdexcept>

namespace ours {

// Preserve the frozen scorer's 16-lane accumulation order and scalar tail.
// In particular, never insert primary scores into the correction accumulator:
// that would change the floating-point addition order.
class JiPacked8x8Scorer {
 public:
  explicit JiPacked8x8Scorer(const JiOnlineIndex& index) : index_(&index) {
#if !defined(__AVX512F__) || !defined(__AVX512DQ__)
    throw std::invalid_argument("fixed scorer requires AVX-512F and AVX-512DQ");
#endif
    if (!index.direct_8x8_)
      throw std::invalid_argument("fixed scorer requires byte-aligned 8x8-bit REMORA");
    // AVX-512 i32 gathers sign-extend offsets. This covers all current graphs
    // (up to 1B nodes); reject a larger mapping rather than wrap node offsets.
    if (index.node_count_ > (uint64_t{1} << 31))
      throw std::invalid_argument("fixed scorer requires at most 2^31 nodes");
    codes_ = index.packed_codes_;
    nodes_ = index.node_count_;
    for (size_t g = 0; g < 8; ++g) offsets_[g] = index.groups_[g].lut_offset;
  }

  void Prefetch(const uint32_t* ids, size_t count) const {
    for (size_t i=0;i<count;++i) {
      if (ids[i]>=nodes_) throw std::out_of_range("REMORA node id");
      __builtin_prefetch(codes_+ids[i],0,1);
    }
  }

  void Compute(const JiQueryContext& query, const uint32_t* ids, size_t count,
               float* corrections) const { Run<false>(query,ids,count,corrections); }
  void Add(const JiQueryContext& query, const uint32_t* ids, size_t count,
           float* scores) const { Run<true>(query,ids,count,scores); }

 private:
  template<bool AddToPrimary>
  __attribute__((noinline,optimize("no-associative-math")))
  void Run(const JiQueryContext& query,const uint32_t* ids,size_t count,float* output) const {
    if (!count) return;
    if(count && (!ids || !output)) throw std::invalid_argument("null REMORA batch");
    for(size_t i=0;i<count;++i) if(ids[i]>=nodes_) throw std::out_of_range("REMORA node id");
    const float* lut[8];
    for(size_t g=0;g<8;++g) {
      if(offsets_[g]+256>query.lookup.size()) throw std::invalid_argument("REMORA query LUT shape");
      lut[g]=query.lookup.data()+offsets_[g];
    }
    size_t i=0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const auto mask=_mm512_set1_epi64(255);
    for(;i+16<=count;i+=16) {
      // Exactly one 64-bit code gather per candidate, reused for all 8 groups.
      auto a=_mm512_i32gather_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i)),codes_,8);
      auto b=_mm512_i32gather_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i+8)),codes_,8);
      __m512 sum=_mm512_set1_ps(query.mean_bias);
      for(size_t g=0;g<8;++g) {
        auto lo=_mm512_cvtepi64_epi32(_mm512_and_si512(a,mask));
        auto hi=_mm512_cvtepi64_epi32(_mm512_and_si512(b,mask));
        auto offsets=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
        sum=_mm512_add_ps(sum,_mm512_i32gather_ps(offsets,lut[g],4));
        a=_mm512_srli_epi64(a,8);b=_mm512_srli_epi64(b,8);
      }
      if constexpr(AddToPrimary)sum=_mm512_add_ps(_mm512_loadu_ps(output+i),sum);
      _mm512_storeu_ps(output+i,sum);
    }
#endif
    // Frozen -Ofast scalar Correction() has its own reassociation order.
    // Reuse it for the same tail positions instead of silently changing bits.
    for(;i<count;++i) {
      const float correction=index_->Correction(query,ids[i]);
      if constexpr(AddToPrimary)output[i]=output[i]+correction;
      else output[i]=correction;
    }
  }

  const JiOnlineIndex* index_;
  const uint64_t* codes_;
  uint64_t nodes_;
  std::array<uint64_t,8> offsets_{};
};
} // namespace ours
#endif
