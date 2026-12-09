#pragma once
#include "ours/ji_fast8.h"
#include "ours/pq_remora_joint.h"
#include <type_traits>
namespace fast_remora {
enum class Kernel { Reference, Specialized, Fused, Prefetch, Primary16, Primary32, Primary64, Joint16 };
static Kernel kernel=Kernel::Reference;
static bool profile_batches=false;
static std::atomic<uint64_t> batch_histogram[257]{};
static std::unique_ptr<ours::JiPacked8x8Scorer> scorer;
static std::unique_ptr<ours::PqRemoraScorer> joint;
template<class Primary> static void Configure(const std::string& name,const ours::JiOnlineIndex* index,const Primary& primary) {
  if(name=="reference") kernel=Kernel::Reference;
  else if(name=="specialized") kernel=Kernel::Specialized;
  else if(name=="fused") kernel=Kernel::Fused;
  else if(name=="fused-prefetch") kernel=Kernel::Prefetch;
  else if(name=="primary16")kernel=Kernel::Primary16;
  else if(name=="primary32")kernel=Kernel::Primary32;
  else if(name=="primary64")kernel=Kernel::Primary64;
  else if(name=="joint16")kernel=Kernel::Joint16;
  else throw std::invalid_argument("invalid REMORA kernel: "+name);
  if(kernel==Kernel::Primary16||kernel==Kernel::Primary32||kernel==Kernel::Primary64||kernel==Kernel::Joint16) {
    if constexpr(std::is_same_v<Primary,ours::GenericPrimaryIndex>)joint=std::make_unique<ours::PqRemoraScorer>(primary,index);
    else throw std::invalid_argument("joint scorer requires GenericPrimaryIndex PQ");
  }
  if(index && kernel!=Kernel::Reference) scorer=std::make_unique<ours::JiPacked8x8Scorer>(*index);
}
static inline void Prefetch(const ours::JiOnlineIndex* index,const uint32_t* ids,size_t count) {
  if(index && (kernel==Kernel::Prefetch||kernel==Kernel::Primary16||kernel==Kernel::Primary32||kernel==Kernel::Primary64)) scorer->Prefetch(ids,count);
}
static inline void Merge(const ours::JiOnlineIndex& index,const ours::JiQueryContext& query,
                         const uint32_t* ids,size_t count,float* scores,std::vector<float>& temp) {
  if(kernel==Kernel::Fused||kernel==Kernel::Prefetch) { scorer->Add(query,ids,count,scores);return; }
  temp.resize(count);
  if(kernel==Kernel::Specialized)scorer->Compute(query,ids,count,temp.data());
  else index.ComputeCorrectionsBatch(query,ids,count,temp.data());
  for(size_t i=0;i<count;++i)scores[i]+=temp[i];
}
template<class Primary,class Context>
static inline void Score(const Primary& primary,const Context& context,const ours::JiOnlineIndex* index,
 const ours::JiQueryContext* query,const uint32_t* ids,size_t count,float* scores,std::vector<float>& temp) {
  if(profile_batches)batch_histogram[std::min<size_t>(count,256)].fetch_add(1,std::memory_order_relaxed);
  if constexpr(std::is_same_v<Primary,ours::GenericPrimaryIndex>) {
    if(kernel==Kernel::Primary16||kernel==Kernel::Primary32||kernel==Kernel::Primary64||kernel==Kernel::Joint16) {
      if(index&&kernel==Kernel::Joint16)joint->Joint(context,*query,ids,count,scores);
      else {
        Prefetch(index,ids,count);
        if(kernel==Kernel::Primary32)joint->Primary32(context,ids,count,scores);
        else if(kernel==Kernel::Primary64)joint->Primary64(context,ids,count,scores);
        else joint->Primary(context,ids,count,scores);
        if(index)scorer->Add(*query,ids,count,scores);
      }
      return;
    }
  }
  Prefetch(index,ids,count);primary.ScoreBatch(context,ids,count,scores);
  if(index)Merge(*index,*query,ids,count,scores,temp);
}
}
