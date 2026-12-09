#pragma once
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ours {
// Same sorted candidate order and tie breaker as the supplied comparator.
template<class Candidate,class Compare> class ReusableCandidatePool {
 public:
  std::vector<Candidate>& values;
  ReusableCandidatePool(size_t n,std::vector<Candidate>& storage,Compare compare,bool fast)
      :values(storage),cap_(n),compare_(compare),fast_(fast) {
    if(!n)throw std::invalid_argument("empty candidate capacity");
    values.clear();values.reserve(n+1);
  }
  void Insert(Candidate candidate) {
    // Strictly worse candidates would be rejected by the original lower_bound.
    // Leave equality to that path to preserve duplicate/expanded semantics too.
    if(fast_ && values.size()==cap_ && compare_(values.back(),candidate))return;
    auto at=std::lower_bound(values.begin(),values.end(),candidate,compare_);
    if(values.size()==cap_&&at==values.end())return;
    auto position=size_t(at-values.begin());
    values.insert(at,candidate);if(values.size()>cap_)values.pop_back();
    if(fast_ && position<cursor_)cursor_=position;
  }
  std::optional<Candidate> Pop() {
    if(!fast_) {
      for(auto& c:values)if(!c.expanded) {c.expanded=true;return c;}
      return std::nullopt;
    }
    while(cursor_<values.size()&&values[cursor_].expanded)++cursor_;
    if(cursor_==values.size())return std::nullopt;
    auto& c=values[cursor_++];c.expanded=true;return c;
  }
 private:
  size_t cap_,cursor_=0;
  Compare compare_;
  bool fast_;
};
} // namespace ours
