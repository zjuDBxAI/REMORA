#pragma once
#include "ours/generic_primary.h"
#include "ours/ji_online.h"
#include <immintrin.h>
#include <algorithm>
#include <stdexcept>

namespace ours {
// Zero-copy view into the existing immutable index mappings. The index owners
// must outlive this scorer. Primary and correction accumulators stay separate.
class PqRemoraScorer {
 public:
  PqRemoraScorer(const GenericPrimaryIndex& primary,const JiOnlineIndex* remora)
      : primary_(&primary),remora_(remora),view_(primary.PqCodeView()) {
    if(view_.groups%4 || view_.record_bytes!=view_.groups)
      throw std::invalid_argument("joint scorer requires PQ8 groups divisible by four");
    if(remora) {
      if(!remora->direct_8x8_ || remora->node_count_!=view_.nodes || view_.nodes>(uint64_t{1}<<31))
        throw std::invalid_argument("joint scorer REMORA layout mismatch");
      codes_=remora->packed_codes_;
      for(size_t g=0;g<8;++g)lut_offsets_[g]=remora->groups_[g].lut_offset;
    }
  }

  void Primary(const GenericPrimaryIndex::QueryContext& context,const uint32_t* ids,
               size_t count,float* scores) const { Run<false>(context,nullptr,ids,count,scores); }
  void Primary32(const GenericPrimaryIndex::QueryContext& context,const uint32_t* ids,
                 size_t count,float* scores) const { Wide<2>(context,ids,count,scores); }
  void Primary64(const GenericPrimaryIndex::QueryContext& context,const uint32_t* ids,
                 size_t count,float* scores) const { Wide<4>(context,ids,count,scores); }
  void Joint(const GenericPrimaryIndex::QueryContext& context,const JiQueryContext& query,
             const uint32_t* ids,size_t count,float* scores) const { Run<true>(context,&query,ids,count,scores); }

 private:
  // Each ZMM still spans 16 floats. Larger batches interleave independent
  // vectors; they do not alter a query's traversal or defer any score.
  template<size_t Blocks>
  __attribute__((noinline,optimize("no-associative-math")))
  void Wide(const GenericPrimaryIndex::QueryContext& context,const uint32_t* ids,
            size_t count,float* scores) const {
    constexpr size_t Width=16*Blocks;
    if(count<Width) {
      if constexpr(Blocks==4)Wide<2>(context,ids,count,scores);
      else Primary(context,ids,count,scores);
      return;
    }
    if(!ids||!scores||context.lut.size()!=size_t(view_.groups)*256 || !context.base_pair_rows.empty())
      throw std::invalid_argument("wide scorer batch/context mismatch");
    for(size_t i=0;i<count;++i)if(ids[i]>=view_.nodes)throw std::out_of_range("wide scorer node ID");
    const auto stride=_mm512_set1_epi64(view_.record_bytes),mask=_mm512_set1_epi32(255);
    size_t i=0;
    for(;i+Width<=count;i+=Width) {
      __m512i atlo[Blocks],athi[Blocks];__m512 sums[Blocks];
#pragma GCC unroll 4
      for(size_t b=0;b<Blocks;++b) {
        atlo[b]=_mm512_mullo_epi64(_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i+b*16))),stride);
        athi[b]=_mm512_mullo_epi64(_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i+b*16+8))),stride);
        sums[b]=_mm512_setzero_ps();
      }
      for(size_t k=i+Width;k<std::min(count,i+2*Width);++k)
        __builtin_prefetch(view_.records+uint64_t(ids[k])*view_.record_bytes,0,1);
      for(uint32_t g=0;g<view_.groups;g+=4) {
        const auto delta=_mm512_set1_epi64(g);
#pragma GCC unroll 4
        for(size_t b=0;b<Blocks;++b) {
          auto lo=_mm512_i64gather_epi32(_mm512_add_epi64(atlo[b],delta),view_.records,1);
          auto hi=_mm512_i64gather_epi32(_mm512_add_epi64(athi[b],delta),view_.records,1);
          auto packed=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
          __m512 entries[4];
          for(uint32_t k=0;k<4;++k) {
            entries[k]=_mm512_i32gather_ps(_mm512_and_si512(packed,mask),context.lut.data()+size_t(g+k)*256,4);
            packed=_mm512_srli_epi32(packed,8);
          }
          sums[b]=_mm512_add_ps(sums[b],_mm512_add_ps(_mm512_add_ps(entries[0],entries[1]),_mm512_add_ps(entries[2],entries[3])));
        }
      }
#pragma GCC unroll 4
      for(size_t b=0;b<Blocks;++b)_mm512_storeu_ps(scores+i+b*16,sums[b]);
    }
    if(i<count) {
      if constexpr(Blocks==4)Wide<2>(context,ids+i,count-i,scores+i);
      else Primary(context,ids+i,count-i,scores+i);
    }
  }

  template<bool Enhanced>
  __attribute__((noinline,optimize("no-associative-math")))
  void Run(const GenericPrimaryIndex::QueryContext& context,const JiQueryContext* query,
           const uint32_t* ids,size_t count,float* scores) const {
    if(!count)return;
    if(!ids||!scores||context.lut.size()!=size_t(view_.groups)*256 || !context.base_pair_rows.empty())
      throw std::invalid_argument("joint scorer batch/context mismatch");
    for(size_t i=0;i<count;++i)if(ids[i]>=view_.nodes)throw std::out_of_range("joint scorer node ID");
    const float* rlut[8];
    if constexpr(Enhanced) {
      if(!remora_||!query)throw std::invalid_argument("missing joint correction context");
      for(size_t g=0;g<8;++g) {
        if(lut_offsets_[g]+256>query->lookup.size())throw std::invalid_argument("joint REMORA LUT shape");
        rlut[g]=query->lookup.data()+lut_offsets_[g];
      }
    }
    const auto stride=_mm512_set1_epi64(view_.record_bytes);
    const auto mask32=_mm512_set1_epi32(255),mask64=_mm512_set1_epi64(255);
    size_t i=0;
    for(;i+16<=count;i+=16) {
      auto idlo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i));
      auto idhi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids+i+8));
      auto atlo=_mm512_mullo_epi64(_mm512_cvtepu32_epi64(idlo),stride);
      auto athi=_mm512_mullo_epi64(_mm512_cvtepu32_epi64(idhi),stride);
      __m512i rlo{},rhi{};
      if constexpr(Enhanced) {
        rlo=_mm512_i32gather_epi64(idlo,codes_,8);rhi=_mm512_i32gather_epi64(idhi,codes_,8);
      }
      if(i+16<count)for(size_t k=i+16;k<std::min(count,i+32);++k) {
        __builtin_prefetch(view_.records+uint64_t(ids[k])*view_.record_bytes,0,1);
        if constexpr(Enhanced)__builtin_prefetch(codes_+ids[k],0,1);
      }
      auto primary=_mm512_setzero_ps();
      for(uint32_t g=0;g<view_.groups;g+=4) {
        auto delta=_mm512_set1_epi64(g);
        auto lo=_mm512_i64gather_epi32(_mm512_add_epi64(atlo,delta),view_.records,1);
        auto hi=_mm512_i64gather_epi32(_mm512_add_epi64(athi,delta),view_.records,1);
        auto packed=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
        __m512 entries[4];
        for(uint32_t k=0;k<4;++k) {
          auto code=_mm512_and_si512(packed,mask32);
          entries[k]=_mm512_i32gather_ps(code,context.lut.data()+size_t(g+k)*256,4);
          packed=_mm512_srli_epi32(packed,8);
        }
        // The frozen -Ofast PQ kernel forms a balanced sum of each four
        // entries before adding the result to its running accumulator.
        primary=_mm512_add_ps(primary,_mm512_add_ps(
            _mm512_add_ps(entries[0],entries[1]),_mm512_add_ps(entries[2],entries[3])));
      }
      if constexpr(Enhanced) {
        auto correction=_mm512_set1_ps(query->mean_bias);
        for(size_t g=0;g<8;++g) {
          auto lo=_mm512_cvtepi64_epi32(_mm512_and_si512(rlo,mask64));
          auto hi=_mm512_cvtepi64_epi32(_mm512_and_si512(rhi,mask64));
          auto codes=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
          correction=_mm512_add_ps(correction,_mm512_i32gather_ps(codes,rlut[g],4));
          rlo=_mm512_srli_epi64(rlo,8);rhi=_mm512_srli_epi64(rhi,8);
        }
        primary=_mm512_add_ps(primary,correction);
      }
      _mm512_storeu_ps(scores+i,primary);
    }
    // Preserve the original primary batch8 tail and REMORA batch16 tail.
    if(i<count) {
      primary_->ScoreBatch(context,ids+i,count-i,scores+i);
      if constexpr(Enhanced)for(;i<count;++i)scores[i]=scores[i]+remora_->Correction(*query,ids[i]);
    }
  }
  const GenericPrimaryIndex* primary_;
  const JiOnlineIndex* remora_;
  GenericPrimaryIndex::PQCodeView view_;
  const uint64_t* codes_=nullptr;
  uint64_t lut_offsets_[8]{};
};
} // namespace ours
