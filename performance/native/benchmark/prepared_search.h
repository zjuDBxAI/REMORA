// Derived from the frozen Search() body. Query contexts are prepared outside its timer.
#pragma once
template<class Primary,class Context> static Result SearchPrepared(const Primary& primary,const DiskGraph& graph,const RawVectors& raw,
 const NodeCache& cache,const float* query,const Context& context,const ours::JiQueryContext* ji_context,uint32_t beam,uint32_t k,uint32_t rerank,bool collect=false,
 const RerankVectorCache* vectors=nullptr,uint64_t active_rows=0,const ours::JiOnlineIndex* ji=nullptr){
  auto began=Clock::now();Result result;Pool pool(beam);
  std::unordered_set<uint32_t> visited;visited.reserve(size_t(beam)*32);uint32_t entry=graph.header.entry;
  float entry_score=primary.Score(context,entry);if(ji)entry_score+=ji->Correction(*ji_context,entry);
  pool.Insert({entry,entry_score,false});visited.insert(entry);++result.stats.comparisons;
  Buffer g(graph.ScratchBytes()),v(raw.ScratchBytes());std::vector<uint32_t> fresh;std::vector<float> scores,corrections;
  for(;;){auto current=pool.Pop();if(!current)break;++result.stats.expansions;if(collect)result.expanded.push_back(current->id);
    auto it=cache.nodes.find(current->id);std::vector<uint32_t> disk;
    if(it==cache.nodes.end()){if(graph.resident||(graph.adjacency_cache&&graph.adjacency_cache->Get(current->id)))++result.stats.graph_hits;else ++result.stats.graph_misses;disk=graph.Read(current->id,g,&result.stats);}
    else ++result.stats.graph_hits;
    const auto& neighbors=it==cache.nodes.end()?disk:it->second.neighbors;fresh.clear();
    for(uint32_t id:neighbors)if(visited.insert(id).second)fresh.push_back(id);
    scores.resize(fresh.size());fast_remora::Score(primary,context,ji,ji_context,fresh.data(),fresh.size(),scores.data(),corrections);
    result.stats.comparisons+=fresh.size();

    for(size_t i=0;i<fresh.size();++i)pool.Insert({fresh[i],scores[i],false});
  }
  auto retained=pool.values;
  if(rerank){retained.resize(std::min<size_t>(rerank,retained.size()));std::vector<float> values(raw.dim);
    for(auto& c:retained){auto it=cache.nodes.find(c.id);const float* point=vectors?vectors->Get(c.id,active_rows):nullptr;
      if(point)++result.stats.vector_hits;
      else if(it==cache.nodes.end()){++result.stats.vector_misses;raw.Read(c.id,values.data(),v,&result.stats);point=values.data();}
      else{++result.stats.vector_hits;point=it->second.raw.data();}
      c.score=ours::Fp32InnerProduct(query,point,raw.dim);
    }std::sort(retained.begin(),retained.end(),Better);
  }
  for(size_t i=0;i<std::min<size_t>(k,retained.size());++i){result.ids.push_back(retained[i].id);result.scores.push_back(retained[i].score);}
  result.stats.visited=visited.size();result.ms=Seconds(began)*1000;return result;
}
