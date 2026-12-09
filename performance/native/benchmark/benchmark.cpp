// Dataset-general experiment 1: all FP32 vectors cached only when budget permits.
// The same original graph search and O_DIRECT rerank path as the cache pilot.
// A persistent process accepts individual grid points; index setup is excluded.
#include "cache_core.h"
#include "experiment1_primaries.h"
#include "prepared_search.h"
#include "adjacency_cache_profile.h"


static double Milliseconds(Clock::time_point begin,Clock::time_point end) {
  return std::chrono::duration<double,std::milli>(end-begin).count();
}
static std::pair<std::string,std::string> PhaseSummary(const std::vector<Result>& results,const std::string& mode,const std::string& prefix) {
  const std::string names=",timing_mode,phase_timing,preparation_mean_ms,primary_preparation_mean_ms,residual_preparation_mean_ms,bounds_preparation_mean_ms,traversal_mean_ms,rerank_mean_ms,finalize_mean_ms,cleanup_other_mean_ms,preparation_p95_ms,traversal_p95_ms,rerank_p95_ms,phase_sum_max_abs_error_ms";
  std::ostringstream values;values<<std::setprecision(14)<<','<<mode<<','<<(phase_timing_enabled?1:0);
  if(!phase_timing_enabled) {for(int i=0;i<12;++i)values<<',';return {names,values.str()};}
  std::vector<double> sums(8,0.0),prep,graph,rerank;double max_error=0;
  std::ostringstream rows;rows<<"query_index,total_ms,preparation_ms,primary_preparation_ms,residual_preparation_ms,bounds_preparation_ms,traversal_ms,rerank_ms,finalize_ms,cleanup_other_ms\n"<<std::setprecision(14);
  for(size_t i=0;i<results.size();++i) {
    const auto& r=results[i];double a[]={r.prepare_ms,r.primary_prepare_ms,r.residual_prepare_ms,r.bounds_prepare_ms,r.traversal_ms,r.rerank_ms,r.finalize_ms,r.cleanup_other_ms};
    for(size_t j=0;j<8;++j)sums[j]+=a[j];
    prep.push_back(r.prepare_ms);graph.push_back(r.traversal_ms);rerank.push_back(r.rerank_ms);
    max_error=std::max(max_error,std::abs(r.ms-r.prepare_ms-r.traversal_ms-r.rerank_ms-r.finalize_ms-r.cleanup_other_ms));
    rows<<i<<','<<r.ms;for(double x:a)rows<<','<<x;rows<<'\n';
  }
  for(double x:sums)values<<','<<x/results.size();
  auto p95=[](std::vector<double>& v){std::sort(v.begin(),v.end());return v[std::min<size_t>(v.size()-1,size_t(std::ceil(.95*v.size())-1))];};
  values<<','<<p95(prep)<<','<<p95(graph)<<','<<p95(rerank)<<','<<max_error;
  {std::ofstream out(prefix+".phase-latencies.csv");out<<rows.str();Require(bool(out),"write phase latency rows");}
  Require(max_error<1e-8,"phase sum differs from full per-query latency");
  return {names,values.str()};
}

static std::vector<uint32_t> ReadCacheIds(const std::string& path){
  std::ifstream in(path,std::ios::binary);uint32_t n=0,d=0;in.read((char*)&n,4);in.read((char*)&d,4);
  Require(bool(in)&&d==1&&FileSize(path)==8+uint64_t(n)*4,"invalid cache ID file");
  std::vector<uint32_t> ids(n);in.read((char*)ids.data(),uint64_t(n)*4);Require(bool(in),"read cache IDs");return ids;
}
static std::string ReadText(const std::string& path){std::ifstream in(path);return std::string((std::istreambuf_iterator<char>(in)),{});}
static void SaveText(const std::string& path,const std::string& text){
  {std::ofstream out(path+".tmp");out<<text;out.flush();Require(bool(out),"write marker");}
  std::filesystem::rename(path+".tmp",path);
}
template<class Primary> int RunExperiment(const std::map<std::string,std::string>& a, const Primary& primary){
  auto val=[&](const std::string& k,std::string fallback=""){auto it=a.find(k);return it==a.end()?fallback:it->second;};
  auto num=[&](const std::string& k,uint64_t fallback){return std::stoull(val(k,std::to_string(fallback)));};
  const uint64_t limit=num("--memory-limit-gib",256)*GiB;rlimit rl{limit,limit};Require(!setrlimit(RLIMIT_AS,&rl),"RLIMIT_AS failed");
  const uint32_t threads=num("--threads",8),profile_threads=num("--profile-threads",8),ntrain=num("--profile-queries",1000000),warm=num("--warmup-queries",100);
  const uint32_t profile_beam=num("--profile-beam",200),profile_rerank=num("--profile-rerank",200),k=10;
  Require(threads&&profile_threads&&ntrain&&profile_beam>=profile_rerank&&profile_rerank>=k,"invalid profiling parameters");
  const auto root=val("--output");std::filesystem::create_directories(root+"/raw");std::filesystem::create_directories(root+"/cache");
  DiskGraph graph(val("--graph"),val("--offsets"));RawVectors raw(val("--base"));
  const std::string search_engine=val("--search-engine","reference");
  search_workspace::Initialize(search_engine,std::max(threads,profile_threads),graph.ScratchBytes(),raw.ScratchBytes(),raw.dim,graph.header.max_degree);
  ours::MappedFbin queries(val("--queries"));PrefixQueries train(val("--train-queries"),ntrain+warm);
  std::unique_ptr<ours::JiOnlineIndex> ji;
  if(!val("--ji-model").empty())ji=std::make_unique<ours::JiOnlineIndex>(ours::JiOnlineIndex::Load(val("--ji-model"),val("--ji-codes")));
  const std::string remora_kernel=val("--remora-kernel","reference");
  fast_remora::Configure(remora_kernel,ji.get(),primary);
  const std::string remora_policy=val("--remora-policy","full");
  remora_lazy::Configure(remora_policy,ji.get());
  Require(remora_policy=="full"||search_engine=="queue","lazy scorer requires queue engine");
  Require(raw.rows==primary.nodes()&&raw.rows==graph.header.nodes&&raw.dim==primary.original_dim()&&queries.dim()==raw.dim&&train.dim==raw.dim,"input shape mismatch");
  Require(!ji||(ji->node_count()==raw.rows&&ji->budget_bits()==64&&ji->groups()==8&&ji->dim()==((raw.dim+63)/64)*64),"expected matching fixed 8x8-bit REMORA");
  const std::string kind=val("--primary-kind","opq-pq"),method=val("--method",kind)+(ji?"-remora":"");
  Require(method.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==std::string::npos,"invalid method");
  const uint64_t code_bytes=primary.storage_bytes(),refiner_bytes=ji?FileSize(val("--ji-codes")):0;
  const uint64_t books=(kind=="extended-rabitq"?0:FileSize(val("--model")))+(ji?FileSize(val("--ji-model"))+ji->runtime_cache_bytes():0);
  phase_timing_enabled=num("--phase-timing",0)!=0;
  Require(search_engine=="queue","full-query benchmark uses the frozen queue engine");
  const std::string timing_mode=val("--timing-mode","online");
  Require(timing_mode=="online"||timing_mode=="prepared","invalid timing mode");
  using Context=decltype(primary.Prepare(queries.Row(0),raw.dim));
  std::vector<std::optional<Context>> prepared_primary;
  std::vector<std::optional<ours::JiQueryContext>> prepared_ji;
  std::vector<ours::RemoraQueryBounds> prepared_bounds;
  uint64_t primary_lut_bytes=0,remora_lut_bytes=0;
  const uint64_t rss_before_prepare=StatusKB("VmRSS");
  double prepare_seconds=0;
  if(timing_mode=="prepared") {
    const uint32_t count=queries.rows()+warm;
    prepared_primary.resize(count);if(ji)prepared_ji.resize(count);
    if(remora_lazy::policy!=remora_lazy::Policy::Full)prepared_bounds.resize(count);
    auto prepare_begin=Clock::now();
    Parallel(count,threads,[&](uint32_t i){
      const float* query=i<queries.rows()?queries.Row(i):train.Row(ntrain+i-queries.rows());
      prepared_primary[i].emplace(primary.Prepare(query,raw.dim));
      if(ji)prepared_ji[i].emplace(ji->PrepareQueryZeroPadded(query,raw.dim));
      if(!prepared_bounds.empty())prepared_bounds[i]=remora_lazy::scorer->PrepareBounds(*prepared_ji[i]);
      return Result{};
    });
    prepare_seconds=Seconds(prepare_begin);
    for(const auto& c:prepared_primary) {
      if constexpr(requires { c->lut; }) primary_lut_bytes+=c->lut.capacity()*sizeof(float);
    }
    for(const auto& c:prepared_ji) remora_lut_bytes+=c->lookup.capacity()*sizeof(float);
  }
  const uint64_t rss_after_prepare=StatusKB("VmRSS");
  const uint64_t context_rss_delta=rss_after_prepare>rss_before_prepare?rss_after_prepare-rss_before_prepare:0;
  const uint64_t reserve=num("--reserve-gib",8)*GiB,lookup=uint64_t(raw.rows)*4;
  const uint64_t other=code_bytes+refiner_bytes+books+FileSize(val("--queries"))+train.values.capacity()*4+context_rss_delta+(64ULL<<20);
  const auto placement=val("--graph-storage","resident");
  Require(placement=="resident"||placement=="disk"||placement=="auto","unknown graph placement");
  const bool resident=placement=="resident"||(placement=="auto"&&graph.file.bytes+graph.index.bytes+other+lookup+reserve+8<limit);
  if(resident)graph.resident=std::make_unique<Mapping>(val("--graph"));
  AdjacencyCache adjacency;
  const uint64_t adjacency_budget=num("--adjacency-cache-mib",0)*(uint64_t{1}<<20);
  if(adjacency_budget) {
    adjacency.Load(val("--adjacency-cache-directory"),raw.rows,adjacency_budget);
    graph.adjacency_cache=&adjacency;
  }
  const uint64_t graph_bytes=graph.index.bytes+(resident?graph.file.bytes:0)+adjacency.PayloadBytes();
  const uint64_t fixed=graph_bytes+other+adjacency.LookupBytes();
  Require(fixed+lookup+reserve+8<limit,"no remaining cache budget");
  const uint64_t max_rows=std::min<uint64_t>({raw.rows,(limit-fixed-lookup-reserve-8)/(raw.dim*4),num("--max-cache-rows",raw.rows)});
  auto prefault=[&]{
    std::cout<<"[stage] resident graph/PQ/REMORA prefault"<<std::endl;
    primary.PrefaultCodes();graph.index.Prefault();if(graph.resident)graph.resident->Prefault();if(ji)ji->PrefaultCodes();
    float checksum=0;for(uint32_t i=0;i<queries.rows();i+=4)checksum+=queries.Row(i)[0];asm volatile(""::"x"(checksum):"memory");
  };
  prefault();RerankVectorCache cache;
  const auto cache_mode=val("--cache-mode","all-fp32");
  Require(cache_mode=="all-fp32"||cache_mode=="profiled-fp32","unknown cache mode");
  if(cache_mode=="all-fp32") {
    Require(fixed+lookup+reserve+raw.file.bytes<=limit,"full FP32 cache does not fit the memory budget");
    cache.rows=raw.rows;cache.dim=raw.dim;cache.slots.resize(raw.rows);
    std::iota(cache.slots.begin(),cache.slots.end(),int32_t{0});
    cache.values=std::make_unique<Mapping>(val("--base"));cache.values->Prefault();
  } else {
    const auto source=val("--vector-cache-source");
    const auto payload=source+"/hot-vectors.fbin";
    Require(std::filesystem::exists(payload)&&std::filesystem::exists(payload+".signature"),"immutable vector cache missing");
    auto ids=ReadCacheIds(source+"/rerank-ranked-ids.ibin");
    ids.resize(std::min<uint64_t>(ids.size(),max_rows));
    const auto signature=ReadText(payload+".signature");
    Require(!signature.empty(),"missing cache provenance");
    LoadVectorCachePrefix(cache,ids,raw,payload,signature);
  }
  const uint64_t accounted=fixed+cache.IndexBytes()+cache.PayloadBytes();Require(accounted+reserve<=limit,"cache violates memory reserve");
  uint32_t truth_rows=0,truth_dim=0;std::ifstream truth_file(val("--truth"),std::ios::binary);
  truth_file.read((char*)&truth_rows,4);truth_file.read((char*)&truth_dim,4);Require(bool(truth_file)&&truth_dim>=k&&truth_rows>=queries.rows(),"invalid truth file");
  std::vector<uint32_t> truth(uint64_t(queries.rows())*truth_dim);truth_file.read((char*)truth.data(),truth.size()*4);Require(bool(truth_file),"short truth");
  NodeCache empty;
  auto search_query=[&](const float* query,uint32_t prepared_id,uint32_t beam,uint32_t depth){
    if(timing_mode=="prepared") {
      const auto* correction=ji?&*prepared_ji.at(prepared_id):nullptr;
      if(search_workspace::engine==search_workspace::Engine::VisitedQueue)
        return SearchVisitedQueuePrepared(primary,graph,raw,empty,query,*prepared_primary.at(prepared_id),correction,beam,k,depth,false,&cache,cache.rows,ji.get());
      if(search_workspace::engine==search_workspace::Engine::Visited)
        return SearchVisitedPrepared(primary,graph,raw,empty,query,*prepared_primary.at(prepared_id),correction,beam,k,depth,false,&cache,cache.rows,ji.get());
      if(search_workspace::engine!=search_workspace::Engine::Reference)
        return SearchWorkspacePrepared(primary,graph,raw,empty,query,*prepared_primary.at(prepared_id),correction,beam,k,depth,false,&cache,cache.rows,ji.get(),prepared_bounds.empty()?nullptr:&prepared_bounds.at(prepared_id));
      return SearchPrepared(primary,graph,raw,empty,query,*prepared_primary.at(prepared_id),correction,beam,k,depth,false,&cache,cache.rows,ji.get());
    }

    const auto query_begin=Clock::now();Result result;
    Clock::time_point primary_end,residual_end,prepare_end;
    {
      auto context=primary.Prepare(query,raw.dim);
      if(phase_timing_enabled)primary_end=Clock::now();
      std::optional<ours::JiQueryContext> correction;
      if(ji)correction.emplace(ji->PrepareQueryZeroPadded(query,raw.dim));
      if(phase_timing_enabled)residual_end=Clock::now();
      std::optional<ours::RemoraQueryBounds> bounds;
      if(ji&&remora_lazy::policy!=remora_lazy::Policy::Full)
        bounds.emplace(remora_lazy::scorer->PrepareBounds(*correction));
      if(phase_timing_enabled)prepare_end=Clock::now();
      result=SearchWorkspacePrepared(primary,graph,raw,empty,query,context,
        correction?&*correction:nullptr,beam,k,depth,false,&cache,cache.rows,
        ji.get(),bounds?&*bounds:nullptr);
    } // Query-context destruction is included in the full query timer.
    const auto query_end=Clock::now();result.ms=Milliseconds(query_begin,query_end);
    if(phase_timing_enabled) {
      result.primary_prepare_ms=Milliseconds(query_begin,primary_end);
      result.residual_prepare_ms=Milliseconds(primary_end,residual_end);
      result.bounds_prepare_ms=Milliseconds(residual_end,prepare_end);
      result.prepare_ms=Milliseconds(query_begin,prepare_end);
      result.cleanup_other_ms=result.ms-result.prepare_ms-result.traversal_ms-result.rerank_ms-result.finalize_ms;
      Require(result.cleanup_other_ms>=-1e-8,"negative query cleanup time");
    }
    return result;

  };
  std::cout<<"[query-prepare] mode="<<timing_mode<<" seconds="<<prepare_seconds
    <<" context_rss_delta="<<context_rss_delta<<" primary_lut_bytes="<<primary_lut_bytes
    <<" remora_lut_bytes="<<remora_lut_bytes<<std::endl;
  // Pin the charged resident working set so a concurrent GPU scanner cannot
  // evict graph/PQ/cache pages and silently add paging I/O to query timings.
  const bool lock_memory=num("--lock-memory",0)!=0;
  if(lock_memory)Require(mlockall(MCL_CURRENT)==0,std::string("cannot lock resident working set: ")+strerror(errno));
  std::ostringstream allocation;allocation<<"{\"ready\":true,\"method\":\""<<method<<"\",\"entry\":"<<graph.header.entry
    <<",\"nodes\":"<<raw.rows<<",\"raw_dim\":"<<raw.dim<<",\"query_input_bytes\":"<<FileSize(val("--queries"))<<",\"cache_mode\":\""<<cache_mode<<"\",\"graph_storage\":\""<<(resident?"resident":"disk")<<"\",\"graph_file_bytes\":"<<graph.file.bytes<<",\"graph_bytes\":"<<graph_bytes<<",\"primary_code_bytes\":"<<code_bytes<<",\"refiner_code_bytes\":"<<refiner_bytes
    <<",\"codebooks_transform_bytes\":"<<books<<",\"profile_input_bytes\":"<<train.values.capacity()*4<<",\"cache_rows\":"<<cache.rows
    <<",\"cache_payload_bytes\":"<<cache.PayloadBytes()<<",\"cache_lookup_bytes\":"<<cache.IndexBytes()<<",\"accounted_bytes\":"<<accounted
    <<",\"reserve_bytes\":"<<reserve<<",\"memory_limit_bytes\":"<<limit<<",\"virtual_bytes\":"<<StatusKB("VmSize")
    <<",\"remora_policy\":\""<<remora_policy<<"\",\"prepared_bound_bytes\":"<<prepared_bounds.capacity()*sizeof(ours::RemoraQueryBounds)<<",\"search_engine\":\""<<search_engine<<"\""<<",\"remora_kernel\":\""<<remora_kernel<<"\""<<",\"timing_mode\":\""<<timing_mode<<"\",\"query_prepare_seconds\":"<<std::setprecision(14)<<prepare_seconds
    <<",\"prepared_context_rss_delta_bytes\":"<<context_rss_delta<<",\"prepared_primary_lut_bytes\":"<<primary_lut_bytes
    <<",\"prepared_remora_lut_bytes\":"<<remora_lut_bytes<<",\"locked_bytes\":"<<StatusKB("VmLck")<<",\"memory_locked\":"<<(lock_memory?"true":"false")<<"}\n";
  SaveText(root+"/ready.json",allocation.str());std::cout<<"[ready] waiting for stream commands"<<std::endl;
  const std::string header="point,method,beam,requested_rerank,effective_rerank,repeat,queries,threads,recall_at_10,qps,mean_ms,p50_ms,p95_ms,p99_ms,cache_hit_rate,direct_ops_per_query,direct_requested_bytes_per_query,process_read_bytes,visited,expanded,comparisons,graph_bytes,primary_code_bytes,refiner_code_bytes,codebooks_transform_bytes,runtime_buffer_bytes,cache_payload_bytes,cache_lookup_bytes,accounted_bytes,peak_rss_bytes,peak_virtual_bytes,memory_limit_bytes,remora_seen_per_query,remora_codes_read_per_query,remora_lut_reads_per_query,remora_global_skipped_per_query,remora_partial_skipped_per_query,remora_complete_per_query,graph_hit_rate,graph_cache_payload_bytes,graph_cache_lookup_bytes,graph_cache_rows\n";
  std::vector<std::unordered_map<uint32_t,float>> profile_scores(queries.rows());
  std::string line;
  while(std::getline(std::cin,line)){
    if(line=="quit")break;
    // Recall discovery only: one graph traversal yields every integer rerank
    // depth. These timings are never reported as search QPS or latency.
    if(line.starts_with("recall-profile,")) {
      std::istringstream stream(line);std::vector<std::string> parts;std::string item;
      while(std::getline(stream,item,','))parts.push_back(item);
      Require(parts.size()==4,"profile requires beam,queries,token");
      const uint32_t beam=std::stoul(parts[1]),nq=std::stoul(parts[2]),cap=std::min<uint32_t>(beam,200);
      const std::string token=parts[3];
      Require(timing_mode=="prepared"&&search_engine=="queue"&&beam>=10&&nq&&nq<=queries.rows(),"invalid recall profile");
      Require(token.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==std::string::npos,"invalid profile token");
      std::vector<uint8_t> prefix_hits(size_t(nq)*cap);
      auto profile_begin=Clock::now();
      auto result=Parallel(nq,threads,[&](uint32_t i){
        const auto* correction=ji?&*prepared_ji.at(i):nullptr;
        auto row=SearchWorkspacePrepared(primary,graph,raw,empty,queries.Row(i),*prepared_primary.at(i),
            correction,beam,cap,0,false,&cache,cache.rows,ji.get(),prepared_bounds.empty()?nullptr:&prepared_bounds.at(i));
        Require(row.ids.size()==cap,"short profiling candidate pool");
        struct Ranked {uint32_t id;float score;bool relevant;};
        std::vector<Ranked> best;best.reserve(11);uint8_t hits=0;
        auto better=[](const Ranked&a,const Ranked&b){return a.score>b.score||(a.score==b.score&&a.id<b.id);};
        for(uint32_t j=0;j<cap;++j) {
          const auto id=row.ids[j];const float* point=cache.Get(id,cache.rows);float exact_score;
          if(point)exact_score=ours::Fp32InnerProduct(queries.Row(i),point,raw.dim);
          else {
            auto& memo=profile_scores[i];auto found=memo.find(id);
            if(found!=memo.end())exact_score=found->second;
            else {
              auto& work=search_workspace::Get();raw.Read(id,work.raw_values.data(),*work.vector);
              exact_score=ours::Fp32InnerProduct(queries.Row(i),work.raw_values.data(),raw.dim);
              if(memo.size()>=1024)memo.clear();memo.emplace(id,exact_score);
            }
          }
          bool relevant=std::find(truth.begin()+i*truth_dim,truth.begin()+i*truth_dim+10,id)!=truth.begin()+i*truth_dim+10;
          Ranked candidate{id,exact_score,relevant};
          auto at=std::lower_bound(best.begin(),best.end(),candidate,better);
          if(best.size()<10||at!=best.end()) {
            best.insert(at,candidate);hits+=relevant;
            if(best.size()>10){hits-=best.back().relevant;best.pop_back();}
          }
          prefix_hits[size_t(i)*cap+j]=hits;
        }
        return row;
      });
      uint64_t visited=0,expanded=0;for(const auto& r:result){visited+=r.stats.visited;expanded+=r.stats.expansions;}
      const auto folder=root+"/profiles/";std::filesystem::create_directories(folder);
      {std::ofstream out(folder+token+".prefix-hits.u8",std::ios::binary);out.write((char*)prefix_hits.data(),prefix_hits.size());Require(bool(out),"write prefix recall hits");}
      std::ostringstream curve;curve<<"beam,rerank,queries,recall_at_10\n"<<std::setprecision(14);
      for(uint32_t depth=10;depth<=cap;++depth) {
        uint64_t hits=0;for(uint32_t i=0;i<nq;++i)hits+=prefix_hits[size_t(i)*cap+depth-1];
        curve<<beam<<','<<depth<<','<<nq<<','<<double(hits)/(nq*10)<<'\n';
      }
      SaveText(folder+token+".recall.csv",curve.str());
      std::ostringstream meta;meta<<"{\"status\":\"COMPLETE\",\"beam\":"<<beam<<",\"queries\":"<<nq<<",\"max_rerank\":"<<cap
        <<",\"visited\":"<<double(visited)/nq<<",\"expanded\":"<<double(expanded)/nq<<",\"profiling_seconds\":"<<Seconds(profile_begin)<<",\"timing_result\":false}\n";
      SaveText(folder+token+".complete.json",meta.str());
      std::cout<<"[recall-profile] "<<token<<" beam="<<beam<<" queries="<<nq<<" seconds="<<Seconds(profile_begin)<<std::endl;
      continue;
    }

    if(line=="phase-timing-on") {phase_timing_enabled=true;continue;}
    if(line=="phase-timing-off") {phase_timing_enabled=false;continue;}
    if(line=="timing-parity") {
      Require(timing_mode=="online"&&search_engine=="queue","timing parity requires online queue engine");
      const auto count=std::min<uint32_t>(num("--parity-queries",100),queries.rows());
      for(uint32_t i=0;i<count;++i) {
        const auto* query=queries.Row(i);auto context=primary.Prepare(query,raw.dim);
        std::optional<ours::JiQueryContext> correction;if(ji)correction.emplace(ji->PrepareQueryZeroPadded(query,raw.dim));
        std::optional<ours::RemoraQueryBounds> bounds;
        if(ji&&remora_lazy::policy!=remora_lazy::Policy::Full)bounds.emplace(remora_lazy::scorer->PrepareBounds(*correction));
        for(uint32_t beam:{uint32_t(20),uint32_t(70),uint32_t(200)})for(uint32_t requested:{uint32_t(0),uint32_t(10),uint32_t(200)}) {
          const auto depth=std::min(beam,requested);
          auto reference=SearchWorkspacePrepared(primary,graph,raw,empty,query,context,correction?&*correction:nullptr,beam,k,depth,false,&cache,cache.rows,ji.get(),bounds?&*bounds:nullptr);
          auto actual=search_query(query,i,beam,depth);
          Require(reference.ids==actual.ids&&reference.scores==actual.scores&&reference.stats.visited==actual.stats.visited&&reference.stats.comparisons==actual.stats.comparisons&&reference.stats.expansions==actual.stats.expansions,"full preparation changed IDs/scores/traversal");
        }
      }
      SaveText(root+"/timing-parity.json","{\"passed\":true,\"ids_scores_traversal_equal\":true,\"queries\":"+std::to_string(count)+",\"configurations_per_query\":9}\n");continue;
    }

    if(line=="prefault"){prefault();cache.values->Prefault();SaveText(root+"/prefault-complete","ready\n");continue;}
    if(line=="policy-full") {remora_lazy::policy=remora_lazy::Policy::Full;continue;}
    if(line=="policy-sparse4") {Require(!prepared_bounds.empty(),"policy switch requires prebuilt bounds");remora_lazy::policy=remora_lazy::Policy::Sparse4;continue;}
    if(line=="batch-profile") {
      std::ostringstream out;out<<"beam,fresh_nodes,batches,nodes\n";
      for(uint32_t b:{uint32_t(70),uint32_t(150)}) {
        for(auto& n:fast_remora::batch_histogram)n.store(0);
        fast_remora::profile_batches=true;
        auto trajectories=Parallel(std::min<uint32_t>(1000,ntrain),threads,[&](uint32_t i){return Search(primary,graph,raw,empty,train.Row(i),b,k,30,true,&cache,cache.rows,ji.get());});
        const std::string current=remora_lazy::policy==remora_lazy::Policy::Full?"full":"sparse4";
        std::ofstream trace(root+"/trace-"+current+"-b"+std::to_string(b)+".bin",std::ios::binary);
        uint32_t count=trajectories.size();trace.write((char*)&count,4);
        for(const auto& row:trajectories) {
          uint32_t expanded=row.expanded.size();trace.write((char*)&expanded,4);trace.write((char*)row.expanded.data(),expanded*4);
          trace.write((char*)&row.stats.visited,8);trace.write((char*)&row.stats.comparisons,8);
          trace.write((char*)row.ids.data(),row.ids.size()*4);trace.write((char*)row.scores.data(),row.scores.size()*4);
        }
        trace.flush();Require(bool(trace),"write trajectory proof");
        fast_remora::profile_batches=false;
        for(size_t n=0;n<257;++n) {auto total=fast_remora::batch_histogram[n].load();if(total)out<<b<<','<<n<<','<<total<<','<<total*n<<'\n';}
      }
      SaveText(root+"/batch-profile-"+(remora_lazy::policy==remora_lazy::Policy::Full?"full":"sparse4")+".csv",out.str());continue;
    }
    if(line=="check"){
      const uint32_t n=std::min<uint64_t>(num("--parity-queries",100),queries.rows());
      for(uint32_t b:{profile_beam,uint32_t(2000)}){
        auto on=Parallel(n,threads,[&](uint32_t i){return Search(primary,graph,raw,empty,queries.Row(i),b,k,std::min(b,profile_rerank),false,&cache,cache.rows,ji.get());});
        graph.adjacency_cache=nullptr;
        auto off=Parallel(n,threads,[&](uint32_t i){return Search(primary,graph,raw,empty,queries.Row(i),b,k,std::min(b,profile_rerank),false,nullptr,0,ji.get());});
        graph.adjacency_cache=&adjacency;
        if(timing_mode=="prepared") {
          auto pres=Parallel(n,threads,[&](uint32_t i){return search_query(queries.Row(i),i,b,std::min(b,profile_rerank));});
          for(uint32_t i=0;i<n;++i)Require(pres[i].ids==on[i].ids&&pres[i].scores==on[i].scores&&pres[i].stats.visited==on[i].stats.visited&&pres[i].stats.comparisons==on[i].stats.comparisons&&pres[i].stats.expansions==on[i].stats.expansions,"prepared query changed IDs/scores/traversal");
        }
        for(uint32_t i=0;i<n;++i)Require(on[i].ids==off[i].ids&&on[i].scores.size()==off[i].scores.size()&&!memcmp(on[i].scores.data(),off[i].scores.data(),on[i].scores.size()*4),"cache changed IDs or scores");
      }
      SaveText(root+"/cache-parity.json","{\"passed\":true,\"ids_scores_bitwise_equal\":true}\n");continue;
    }
    std::istringstream row(line);std::vector<std::string> fields;std::string field;while(std::getline(row,field,','))fields.push_back(field);
    Require(fields.size()==5,"expected beam,rerank,repeat,point,queries");const uint32_t beam=std::stoul(fields[0]),requested=std::stoul(fields[1]),rep=std::stoul(fields[2]),nq=std::stoul(fields[4]);
    const auto point=fields[3];Require(point.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==std::string::npos&&!point.empty(),"invalid point name");
    const uint32_t depth=std::min(beam,requested);Require(beam>=k&&(!depth||depth>=k)&&nq>0&&nq<=queries.rows(),"invalid grid point");
    const uint32_t stride=nq==num("--screen-queries",2000)?num("--screen-stride",1):1;
    Require(uint64_t(nq-1)*stride<queries.rows(),"screen query stride outside inputs");
    Parallel(warm,threads,[&](uint32_t i){return search_query(train.Row(ntrain+i),queries.rows()+i,beam,depth);});
    const auto before=ReadBytes();auto began=Clock::now();auto result=Parallel(nq,threads,[&](uint32_t i){const uint32_t qid=i*stride;return search_query(queries.Row(qid),qid,beam,depth);});
    const double seconds=Seconds(began);const uint64_t read_bytes=ReadBytes()-before;uint64_t hits=0;IOStats total;std::vector<double> latency;std::vector<uint32_t> output_ids;std::vector<float> output_scores;
    for(size_t i=0;i<result.size();++i){const auto& r=result[i];Require(r.ids.size()==k,"too few results");latency.push_back(r.ms);
      total.graph_hits+=r.stats.graph_hits;total.graph_misses+=r.stats.graph_misses;
      total.remora_seen+=r.stats.remora_seen;total.remora_codes_read+=r.stats.remora_codes_read;total.remora_lut_reads+=r.stats.remora_lut_reads;total.remora_global_skipped+=r.stats.remora_global_skipped;total.remora_partial_skipped+=r.stats.remora_partial_skipped;total.remora_complete+=r.stats.remora_complete;
      total.vector_hits+=r.stats.vector_hits;total.vector_misses+=r.stats.vector_misses;total.ops+=r.stats.ops;total.requested_bytes+=r.stats.requested_bytes;total.visited+=r.stats.visited;total.expansions+=r.stats.expansions;total.comparisons+=r.stats.comparisons;
      for(auto id:r.ids)if(std::find(truth.begin()+i*stride*truth_dim,truth.begin()+i*stride*truth_dim+k,id)!=truth.begin()+i*stride*truth_dim+k)++hits;
      output_ids.insert(output_ids.end(),r.ids.begin(),r.ids.end());output_scores.insert(output_scores.end(),r.scores.begin(),r.scores.end());}
    const auto mean=std::accumulate(latency.begin(),latency.end(),0.0)/nq;std::sort(latency.begin(),latency.end());
    auto pct=[&](double p){return latency[std::min<size_t>(latency.size()-1,size_t(std::ceil(p*latency.size())-1))];};
    const uint64_t rss=StatusKB("VmHWM"),vpeak=StatusKB("VmPeak"),mandatory=graph_bytes+code_bytes+refiner_bytes+books;
    Require(rss<=limit&&vpeak<=limit,"measured memory exceeded cap");const auto prefix=root+"/raw/"+point;
    Write(prefix+".ids.ibin",output_ids,nq,k);Write(prefix+".scores.fbin",output_scores,nq,k);
    // Persist existing per-query measurements after the batch timer has stopped.
    {std::ofstream out(prefix+".latencies.csv");out<<"query_index,total_ms\n"<<std::setprecision(14);
      for(size_t i=0;i<result.size();++i)out<<i*stride<<','<<result[i].ms<<'\n';
      Require(bool(out),"write query latencies");}
    std::ostringstream record;record<<header<<std::setprecision(14)<<point<<','<<method<<','<<beam<<','<<requested<<','<<depth<<','<<rep<<','<<nq<<','<<threads<<','<<double(hits)/(nq*k)<<','<<nq/seconds<<','<<mean<<','<<pct(.5)<<','<<pct(.95)<<','<<pct(.99)<<','
      <<(total.vector_hits+total.vector_misses?double(total.vector_hits)/(total.vector_hits+total.vector_misses):0)<<','<<double(total.ops)/nq<<','<<double(total.requested_bytes)/nq<<','<<read_bytes<<','<<double(total.visited)/nq<<','<<double(total.expansions)/nq<<','<<double(total.comparisons)/nq<<','
      <<graph_bytes<<','<<code_bytes<<','<<refiner_bytes<<','<<books<<','<<(rss>mandatory?rss-mandatory:0)<<','<<cache.PayloadBytes()<<','<<cache.IndexBytes()<<','<<accounted<<','<<rss<<','<<vpeak<<','<<limit<<','<<double(total.remora_seen)/nq<<','<<double(total.remora_codes_read)/nq<<','<<double(total.remora_lut_reads)/nq<<','<<double(total.remora_global_skipped)/nq<<','<<double(total.remora_partial_skipped)/nq<<','<<double(total.remora_complete)/nq<<','<<(total.graph_hits+total.graph_misses?double(total.graph_hits)/(total.graph_hits+total.graph_misses):0)<<','<<adjacency.PayloadBytes()<<','<<adjacency.LookupBytes()<<','<<adjacency.rows<<'\n';
    const auto phase=PhaseSummary(result,timing_mode,prefix);
    auto enriched=record.str();enriched.pop_back();enriched+=phase.second+"\n";enriched.insert(header.size()-1,phase.first);
    SaveText(prefix+".metrics.csv",enriched);SaveText(prefix+".complete","complete\n");
    std::cout<<"[point] "<<point<<" recall="<<double(hits)/(nq*k)<<" qps="<<nq/seconds<<std::endl;
  }
  SaveText(root+"/workspace-final.json","{\"persistent_worker_bytes\":"+std::to_string(search_workspace::Bytes())+"}\n");
  return 0;
}
int main(int argc,char** argv){try{
  std::map<std::string,std::string> a;
  for(int i=1;i<argc;++i){Require(i+1<argc,"missing option value");std::string key=argv[i];a[key]=argv[++i];}
  auto get=[&](const std::string& key,const std::string& fallback=""){auto it=a.find(key);return it==a.end()?fallback:it->second;};
  // Apply the cap before mapping primary records.
  const uint64_t limit=std::stoull(get("--memory-limit-gib","256"))*GiB;rlimit rl{limit,limit};Require(!setrlimit(RLIMIT_AS,&rl),"RLIMIT_AS failed");
  const auto kind=get("--primary-kind","opq-pq");
  if(kind=="extended-rabitq"){experiment1::RabitqPrimary primary(get("--codes"),get("--rabitq-config","faster"));return RunExperiment(a,primary);}
  if(kind=="saq"){experiment1::SaqPrimary primary(get("--model"),get("--codes"));return RunExperiment(a,primary);}
  Require(kind=="opq-pq"||kind=="qaq"||kind=="leanvec-ood","unknown primary kind");
  auto primary=ours::GenericPrimaryIndex::Load(get("--model"),get("--codes"));return RunExperiment(a,primary);
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}}

