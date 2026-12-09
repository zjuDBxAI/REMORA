#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ours {
// One worker owns each table. Generation tags reuse storage between queries;
// capacity depends on the search budget rather than the dataset node count.
template<class Generation=uint32_t> class FlatVisited {
  static_assert(std::is_unsigned<Generation>::value && sizeof(Generation)<=4);
 public:
  void Begin(size_t hint) {
    if(hint!=last_hint_) {
      base_capacity_=16;base_shift_=60;
      while(base_capacity_<hint) {
        if(base_capacity_>std::numeric_limits<size_t>::max()/2)
          throw std::length_error("visited capacity overflow");
        base_capacity_*=2;--base_shift_;
      }
      last_hint_=hint;
    }
    capacity_=base_capacity_;shift_=base_shift_;
    if(slots_.size()<capacity_)slots_.resize(capacity_);
    Advance();size_=0;
  }
  bool Insert(uint32_t id) {
    if(size_>=capacity_-capacity_/4)Grow();
    return InsertKnownCapacity(id);
  }
  size_t size() const{return size_;}
  size_t storage_bytes() const{return slots_.capacity()*sizeof(uint64_t);}
 private:
  void Advance() {
    generation_=static_cast<Generation>(generation_+Generation{1});
    if(!generation_) {std::fill(slots_.begin(),slots_.end(),uint64_t{0});generation_=1;}
    tag_=uint64_t(generation_)<<32;
  }
  bool InsertKnownCapacity(uint32_t id) {
    size_t at=(uint64_t(id)*0x9e3779b97f4a7c15ULL)>>shift_;
    for(;;at=(at+1)&(capacity_-1)) {
      auto& slot=slots_[at];
      if((slot&0xffffffff00000000ULL)!=tag_) {slot=tag_|id;++size_;return true;}
      if(uint32_t(slot)==id)return false;
    }
  }
  void Grow() {
    if(capacity_>std::numeric_limits<size_t>::max()/2)
      throw std::length_error("visited capacity overflow");
    std::vector<uint32_t> old;old.reserve(size_);
    for(size_t i=0;i<capacity_;++i)if((slots_[i]&0xffffffff00000000ULL)==tag_)old.push_back(uint32_t(slots_[i]));
    capacity_*=2;--shift_;if(slots_.size()<capacity_)slots_.resize(capacity_);
    Advance();size_=0;for(auto id:old)InsertKnownCapacity(id);
  }
  std::vector<uint64_t> slots_;
  size_t capacity_=16,base_capacity_=16,last_hint_=std::numeric_limits<size_t>::max(),size_=0;
  unsigned shift_=60,base_shift_=60;
  Generation generation_=0;
  uint64_t tag_=0;
};
} // namespace ours
