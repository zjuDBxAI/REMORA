#pragma once
// Derived from the frozen Search() body. Query contexts are prepared outside its timer.
template<class Primary,class Context> static Result SearchVisitedPrepared(const Primary& primary,const DiskGraph& graph,const RawVectors& raw,
 const NodeCache& cache,const float* query,const Context& context,const ours::JiQueryContext* ji_context,uint32_t beam,uint32_t k,uint32_t rerank,bool collect=false,
 const RerankVectorCache* vectors=nullptr,uint64_t active_rows=0,const ours::JiOnlineIndex* ji=nullptr){
  auto began=Clock::now();Result result;Pool pool(beam);
  auto& visited=search_workspace::Get().visited;visited.Begin(size_t(beam)*32);uint32_t entry=graph.header.entry;
  float entry_score=primary.Score(context,entry);if(ji)entry_score+=ji->Correction(*ji_context,entry);
  pool.Insert({entry,entry_score,false});visited.Insert(entry);++result.stats.comparisons;
  Buffer g(graph.ScratchBytes()),v(raw.ScratchBytes());std::vector<uint32_t> fresh;std::vector<float> scores,corrections;
  for(;;){auto current=pool.Pop();if(!current)break;++result.stats.expansions;if(collect)result.expanded.push_back(current->id);
    auto it=cache.nodes.find(current->id);std::vector<uint32_t> disk;
    if(it==cache.nodes.end()){if(graph.resident||(graph.adjacency_cache&&graph.adjacency_cache->Get(current->id)))++result.stats.graph_hits;else ++result.stats.graph_misses;disk=graph.Read(current->id,g,&result.stats);}
    else ++result.stats.graph_hits;
    const auto& neighbors=it==cache.nodes.end()?disk:it->second.neighbors;fresh.clear();
    for(uint32_t id:neighbors)if(visited.Insert(id))fresh.push_back(id);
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

// Derived from the frozen Search() body. Query contexts are prepared outside its timer.
template<class Primary,class Context> static Result SearchWorkspacePrepared(const Primary& primary,const DiskGraph& graph,const RawVectors& raw,
 const NodeCache& cache,const float* query,const Context& context,const ours::JiQueryContext* ji_context,uint32_t beam,uint32_t k,uint32_t rerank,bool collect=false,
 const RerankVectorCache* vectors=nullptr,uint64_t active_rows=0,const ours::JiOnlineIndex* ji=nullptr,const ours::RemoraQueryBounds* supplied_bounds=nullptr){
  auto began=Clock::now();Result result;auto& work=search_workspace::Get();
  ours::ReusableCandidatePool<Candidate,decltype(&Better)> pool(beam,work.candidates,&Better,search_workspace::engine==search_workspace::Engine::Queue);
  const bool bounded=ji&&remora_lazy::policy!=remora_lazy::Policy::Full;
  std::optional<ours::RemoraQueryBounds> online_bound;
  if(bounded&&!supplied_bounds) {online_bound=remora_lazy::scorer->PrepareBounds(*ji_context);supplied_bounds=&*online_bound;}
  auto& visited=search_workspace::Get().visited;visited.Begin(size_t(beam)*32);uint32_t entry=graph.header.entry;
  float entry_score=primary.Score(context,entry);if(ji)entry_score+=ji->Correction(*ji_context,entry);
  if(ji){++result.stats.remora_seen;++result.stats.remora_codes_read;result.stats.remora_lut_reads+=8;++result.stats.remora_complete;}
  pool.Insert({entry,entry_score,false});visited.Insert(entry);++result.stats.comparisons;
  Buffer& g=*work.graph;Buffer& v=*work.vector;auto& fresh=work.fresh;auto& scores=work.scores;auto& corrections=work.corrections;
  for(;;){auto current=pool.Pop();if(!current)break;++result.stats.expansions;if(collect)result.expanded.push_back(current->id);
    auto it=cache.nodes.find(current->id);std::span<const uint32_t> disk;
    if(it==cache.nodes.end()){if(graph.resident||(graph.adjacency_cache&&graph.adjacency_cache->Get(current->id)))++result.stats.graph_hits;else ++result.stats.graph_misses;disk=graph.ReadView(current->id,g,&result.stats);}
    else ++result.stats.graph_hits;
    const std::span<const uint32_t> neighbors=it==cache.nodes.end()?disk:std::span<const uint32_t>(it->second.neighbors);fresh.clear();
    for(uint32_t id:neighbors)if(visited.Insert(id))fresh.push_back(id);
    scores.resize(fresh.size());
    if(bounded) {
      if(fast_remora::profile_batches)fast_remora::batch_histogram[std::min<size_t>(fresh.size(),256)].fetch_add(1,std::memory_order_relaxed);
      if(remora_lazy::policy==remora_lazy::Policy::GlobalPrefetch||remora_lazy::policy==remora_lazy::Policy::Sparse2||remora_lazy::policy==remora_lazy::Policy::Sparse4||remora_lazy::policy==remora_lazy::Policy::Stage4Prefetch)
        fast_remora::scorer->Prefetch(fresh.data(),fresh.size());
      remora_lazy::PrimaryOnly(primary,context,fresh.data(),fresh.size(),scores.data());
      work.keep.resize(fresh.size());const bool full=pool.values.size()==beam;
      remora_lazy::Add(*ji_context,*supplied_bounds,fresh.data(),fresh.size(),scores.data(),work.keep.data(),full,full?pool.values.back().score:0.f,result.stats);
    } else {
      fast_remora::Score(primary,context,ji,ji_context,fresh.data(),fresh.size(),scores.data(),corrections);
      if(ji) {result.stats.remora_seen+=fresh.size();result.stats.remora_codes_read+=fresh.size();result.stats.remora_lut_reads+=8*fresh.size();result.stats.remora_complete+=fresh.size();}
    }
    result.stats.comparisons+=fresh.size();

    for(size_t i=0;i<fresh.size();++i)if(!bounded||work.keep[i])pool.Insert({fresh[i],scores[i],false});
  }
  Clock::time_point traversal_end;if(phase_timing_enabled)traversal_end=Clock::now();
  auto& retained=pool.values;
  if(rerank){retained.resize(std::min<size_t>(rerank,retained.size()));auto& values=work.raw_values;
    for(auto& c:retained){auto it=cache.nodes.find(c.id);const float* point=vectors?vectors->Get(c.id,active_rows):nullptr;
      if(point)++result.stats.vector_hits;
      else if(it==cache.nodes.end()){++result.stats.vector_misses;raw.Read(c.id,values.data(),v,&result.stats);point=values.data();}
      else{++result.stats.vector_hits;point=it->second.raw.data();}
      c.score=ours::Fp32InnerProduct(query,point,raw.dim);
    }std::sort(retained.begin(),retained.end(),Better);
  }
  Clock::time_point rerank_end;if(phase_timing_enabled)rerank_end=Clock::now();
  for(size_t i=0;i<std::min<size_t>(k,retained.size());++i){result.ids.push_back(retained[i].id);result.scores.push_back(retained[i].score);}
  result.stats.visited=visited.size();
  const auto end=Clock::now();result.ms=std::chrono::duration<double,std::milli>(end-began).count();
  if(phase_timing_enabled) {
    result.traversal_ms=std::chrono::duration<double,std::milli>(traversal_end-began).count();
    const auto interval=std::chrono::duration<double,std::milli>(rerank_end-traversal_end).count();
    result.rerank_ms=rerank?interval:0.;
    result.finalize_ms=std::chrono::duration<double,std::milli>(end-rerank_end).count()+(rerank?0.:interval);
  }return result;
}

template<class Primary,class Context> static Result SearchVisitedQueuePrepared(const Primary& primary,const DiskGraph& graph,const RawVectors& raw,
 const NodeCache& cache,const float* query,const Context& context,const ours::JiQueryContext* ji_context,uint32_t beam,uint32_t k,uint32_t rerank,bool collect=false,
 const RerankVectorCache* vectors=nullptr,uint64_t active_rows=0,const ours::JiOnlineIndex* ji=nullptr){
  auto began=Clock::now();Result result;std::vector<Candidate> candidate_storage;
  ours::ReusableCandidatePool<Candidate,decltype(&Better)> pool(beam,candidate_storage,&Better,true);
  auto& visited=search_workspace::Get().visited;visited.Begin(size_t(beam)*32);uint32_t entry=graph.header.entry;
  float entry_score=primary.Score(context,entry);if(ji)entry_score+=ji->Correction(*ji_context,entry);
  pool.Insert({entry,entry_score,false});visited.Insert(entry);++result.stats.comparisons;
  Buffer g(graph.ScratchBytes()),v(raw.ScratchBytes());std::vector<uint32_t> fresh;std::vector<float> scores,corrections;
  for(;;){auto current=pool.Pop();if(!current)break;++result.stats.expansions;if(collect)result.expanded.push_back(current->id);
    auto it=cache.nodes.find(current->id);std::vector<uint32_t> disk;
    if(it==cache.nodes.end()){if(graph.resident||(graph.adjacency_cache&&graph.adjacency_cache->Get(current->id)))++result.stats.graph_hits;else ++result.stats.graph_misses;disk=graph.Read(current->id,g,&result.stats);}
    else ++result.stats.graph_hits;
    const auto& neighbors=it==cache.nodes.end()?disk:it->second.neighbors;fresh.clear();
    for(uint32_t id:neighbors)if(visited.Insert(id))fresh.push_back(id);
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

