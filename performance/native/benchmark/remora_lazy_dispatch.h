#pragma once
#include "ours/ji_lazy8.h"
namespace remora_lazy {
enum class Policy {Full,Global,Stage4,Stage2,GlobalPrefetch,Sparse2,Sparse4,Stage4Prefetch};
static Policy policy=Policy::Full;
static std::unique_ptr<ours::JiLazy8Scorer> scorer;
static void Configure(const std::string& name,const ours::JiOnlineIndex* index) {
  if(name=="full")policy=Policy::Full;
  else if(name=="global")policy=Policy::Global;
  else if(name=="stage4")policy=Policy::Stage4;
  else if(name=="stage2")policy=Policy::Stage2;
  else if(name=="global-prefetch")policy=Policy::GlobalPrefetch;
  else if(name=="sparse2")policy=Policy::Sparse2;
  else if(name=="sparse4")policy=Policy::Sparse4;
  else if(name=="stage4-prefetch")policy=Policy::Stage4Prefetch;
  else throw std::invalid_argument("invalid REMORA policy "+name);
  if(policy!=Policy::Full) {
    if(!index)throw std::invalid_argument("REMORA pruning requires a REMORA model");
    scorer=std::make_unique<ours::JiLazy8Scorer>(*index);
  }
}
template<class Primary,class Context> static void PrimaryOnly(const Primary& primary,const Context& context,
 const uint32_t* ids,size_t n,float* scores) {
  if constexpr(std::is_same_v<Primary,ours::GenericPrimaryIndex>) {
    if(fast_remora::joint)fast_remora::joint->Primary(context,ids,n,scores);
    else primary.ScoreBatch(context,ids,n,scores);
  } else primary.ScoreBatch(context,ids,n,scores);
}
static void Add(const ours::JiQueryContext& q,const ours::RemoraQueryBounds& b,const uint32_t* ids,size_t n,
 float* scores,uint8_t* keep,bool full,float threshold,ours::RemoraWorkStats& stats) {
  if(policy==Policy::Sparse2)scorer->AddBounded<0,2>(q,b,ids,n,scores,keep,full,threshold,stats);
  else if(policy==Policy::Sparse4)scorer->AddBounded<0,4>(q,b,ids,n,scores,keep,full,threshold,stats);
  else if(policy==Policy::Stage4Prefetch)scorer->AddBounded<4>(q,b,ids,n,scores,keep,full,threshold,stats);
  else if(policy==Policy::Global||policy==Policy::GlobalPrefetch)scorer->AddBounded<0>(q,b,ids,n,scores,keep,full,threshold,stats);
  else if(policy==Policy::Stage4)scorer->AddBounded<4>(q,b,ids,n,scores,keep,full,threshold,stats);
  else scorer->AddBounded<2>(q,b,ids,n,scores,keep,full,threshold,stats);
}
}
