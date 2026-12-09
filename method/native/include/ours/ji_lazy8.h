#pragma once
#include "ours/ji_fast8.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace ours {
struct RemoraWorkStats {
  uint64_t remora_seen=0,remora_codes_read=0,remora_lut_reads=0;
  uint64_t remora_global_skipped=0,remora_partial_skipped=0,remora_complete=0;
};
struct RemoraQueryBounds {
  std::array<float,8> maxima{};
  float upper=std::numeric_limits<float>::infinity();
  bool valid=false;
};

class JiLazy8Scorer {
 public:
  explicit JiLazy8Scorer(const JiOnlineIndex& index):index_(&index),exact_(index) {
    codes_=index.packed_codes_;nodes_=index.node_count_;
    for(size_t g=0;g<8;++g)offsets_[g]=index.groups_[g].lut_offset;
  }

  // Bound every 8-add float reduction order, including the frozen scalar tail.
  // The staged SIMD test below instead follows its exact sequential order.
  __attribute__((optimize("no-fast-math")))
  RemoraQueryBounds PrepareBounds(const JiQueryContext& query) const {
    RemoraQueryBounds out;
    if(!std::isfinite(query.mean_bias))return out;
    double maximum=query.mean_bias,absolute=std::abs(double(query.mean_bias));
    const double infinity=std::numeric_limits<double>::infinity();
    for(size_t g=0;g<8;++g) {
      if(offsets_[g]+256>query.lookup.size())throw std::invalid_argument("lazy LUT shape");
      const float* row=query.lookup.data()+offsets_[g];
      float largest=-std::numeric_limits<float>::infinity();double magnitude=0;
      for(size_t k=0;k<256;++k) {
        if(!std::isfinite(row[k]))return out;
        largest=std::max(largest,row[k]);magnitude=std::max(magnitude,std::abs(double(row[k])));
      }
      out.maxima[g]=largest;
      maximum=std::nextafter(maximum+double(largest),infinity);
      absolute=std::nextafter(absolute+magnitude,infinity);
    }
    constexpr double unit=0x1p-24;
    constexpr double gamma=16*unit/(1-16*unit);
    if(absolute>double(std::numeric_limits<float>::max())/(1+gamma))return out;
    // Also cover subnormal-input/output flushing enabled by the frozen build.
    double upper=std::nextafter(maximum+std::nextafter(gamma*absolute,infinity),infinity);
    upper=std::nextafter(upper+64*double(std::numeric_limits<float>::min()),infinity);
    out.upper=float(upper);
    if(double(out.upper)<upper)out.upper=std::nextafter(out.upper,std::numeric_limits<float>::infinity());
    out.valid=std::isfinite(out.upper);return out;
  }

  // scores starts with primary scores. keep[i]==0 means the candidate was
  // proved unable to enter the full queue and must be omitted from insertion.
  // Preserve the original batch positions to retain the frozen reduction order.
  template<unsigned Stage,unsigned SparseLimit=0>
  __attribute__((noinline,optimize("no-associative-math")))
  void AddBounded(const JiQueryContext& query,const RemoraQueryBounds& bounds,
                  const uint32_t* ids,size_t count,float* scores,uint8_t* keep,
                  bool can_prune,float threshold,RemoraWorkStats& stats) const {
    static_assert(Stage==0||Stage==2||Stage==4);
    stats.remora_seen+=count;
    if(!count)return;
    if(!ids||!scores||!keep)throw std::invalid_argument("null lazy batch");
    for(size_t i=0;i<count;++i)if(ids[i]>=nodes_)throw std::out_of_range("lazy node ID");
    if(!can_prune||!bounds.valid) {
      exact_.Add(query,ids,count,scores);std::fill(keep,keep+count,uint8_t{1});
      stats.remora_codes_read+=count;stats.remora_lut_reads+=8*count;stats.remora_complete+=count;return;
    }
    const float* lut[8];for(size_t g=0;g<8;++g)lut[g]=query.lookup.data()+offsets_[g];
    const auto mask=_mm512_set1_epi64(255);
    const auto limit=_mm512_set1_ps(threshold),global=_mm512_set1_ps(bounds.upper);
    size_t i=0;
    for(;i+16<=count;i+=16) {
      auto primary=_mm512_loadu_ps(scores+i);
      __mmask16 active=__mmask16(~_mm512_cmp_ps_mask(_mm512_add_ps(primary,global),limit,_CMP_LT_OQ));
      unsigned initial=__builtin_popcount(unsigned(active));
      stats.remora_global_skipped+=16-initial;
      if(!active){std::fill(keep+i,keep+i+16,uint8_t{0});continue;}
      if constexpr(SparseLimit>0) {
        if(initial<=SparseLimit) {
          std::fill(keep+i,keep+i+16,uint8_t{0});unsigned remaining=unsigned(active);
          while(remaining) {
            unsigned lane=__builtin_ctz(remaining);remaining&=remaining-1;
            const uint64_t word=codes_[ids[i+lane]];
            float correction=query.mean_bias;
            for(size_t g=0;g<8;++g)correction+=lut[g][uint8_t(word>>(8*g))];
            scores[i+lane]=scores[i+lane]+correction;keep[i+lane]=1;
          }
          stats.remora_codes_read+=initial;stats.remora_lut_reads+=8*initial;stats.remora_complete+=initial;continue;
        }
      }
      stats.remora_codes_read+=initial;
      auto lo_ids=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i));
      auto hi_ids=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i+8));
      auto a=_mm512_mask_i32gather_epi64(_mm512_setzero_si512(),__mmask8(active),lo_ids,codes_,8);
      auto b=_mm512_mask_i32gather_epi64(_mm512_setzero_si512(),__mmask8(active>>8),hi_ids,codes_,8);
      auto sum=_mm512_set1_ps(query.mean_bias);
      for(size_t g=0;g<8;++g) {
        auto low=_mm512_cvtepi64_epi32(_mm512_and_si512(a,mask));
        auto high=_mm512_cvtepi64_epi32(_mm512_and_si512(b,mask));
        auto at=_mm512_inserti64x4(_mm512_castsi256_si512(low),high,1);
        auto entry=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),active,at,lut[g],4);
        sum=_mm512_add_ps(sum,entry);
        if constexpr(Stage!=0)if((g+1)%Stage==0)stats.remora_lut_reads+=Stage*__builtin_popcount(unsigned(active));
        a=_mm512_srli_epi64(a,8);b=_mm512_srli_epi64(b,8);
        if constexpr(Stage!=0) {
          if((g+1)%Stage==0 && g+1<8) {
            auto upper=sum;
            for(size_t rest=g+1;rest<8;++rest)upper=_mm512_add_ps(upper,_mm512_set1_ps(bounds.maxima[rest]));
            auto rejected=_mm512_cmp_ps_mask(_mm512_add_ps(primary,upper),limit,_CMP_LT_OQ);
            active=__mmask16(active&~rejected);
            if(!active)break;
          }
        }
      }
      unsigned remaining=__builtin_popcount(unsigned(active));
      if constexpr(Stage==0)stats.remora_lut_reads+=8*initial;
      stats.remora_partial_skipped+=initial-remaining;stats.remora_complete+=remaining;
      if(active)_mm512_mask_storeu_ps(scores+i,active,_mm512_add_ps(primary,sum));
      for(size_t lane=0;lane<16;++lane)keep[i+lane]=uint8_t((active>>lane)&1);
    }
    // Do not compact IDs: original positions determine the scalar tail's
    // floating-point reduction order. Only the original tail calls Correction.
    for(;i<count;++i) {
      if(scores[i]+bounds.upper<threshold) {keep[i]=0;++stats.remora_global_skipped;continue;}
      const uint64_t word=codes_[ids[i]];
      const float first=lut[1][uint8_t(word>>8)]+lut[2][uint8_t(word>>16)];
      const float second=lut[0][uint8_t(word)]+lut[7][uint8_t(word>>56)];
      const float third=lut[3][uint8_t(word>>24)]+lut[4][uint8_t(word>>32)];
      const float fourth=lut[5][uint8_t(word>>40)]+lut[6][uint8_t(word>>48)];
      const float correction=((first+second)+(third+query.mean_bias))+fourth;
      scores[i]=scores[i]+correction;keep[i]=1;
      ++stats.remora_codes_read;stats.remora_lut_reads+=8;++stats.remora_complete;
    }
  }
 private:
  const JiOnlineIndex* index_;
  JiPacked8x8Scorer exact_;
  const uint64_t* codes_;
  uint64_t nodes_;
  std::array<uint64_t,8> offsets_{};
};
} // namespace ours
