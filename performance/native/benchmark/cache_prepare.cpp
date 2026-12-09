// Neutral sample-query cache selection using the frozen native algorithms.
#include "cache_core.h"
#include "experiment1_primaries.h"
#include "adjacency_cache_profile.h"

template<class Primary> static int Prepare(const std::map<std::string,std::string>& a,const Primary& p){
 auto v=[&](const std::string& k,const std::string& fallback=""){auto it=a.find(k);return it==a.end()?fallback:it->second;};
 auto n=[&](const std::string& k,uint64_t fallback){return std::stoull(v(k,std::to_string(fallback)));};
 const auto root=v("--output");std::filesystem::create_directories(root);
 const uint32_t threads=n("--threads",8),count=n("--profile-queries",1000),beam=n("--profile-beam",200),depth=n("--profile-rerank",200);
 Require(threads&&count&&depth>=10&&beam>=depth,"invalid cache profiling arguments");
 DiskGraph graph(v("--graph"),v("--offsets"));RawVectors raw(v("--base"));PrefixQueries queries(v("--train-queries"),count);
 Require(graph.header.nodes==p.nodes()&&raw.rows==p.nodes()&&queries.dim==raw.dim&&raw.dim==p.original_dim(),"cache input shapes");
 if(v("--graph-storage","resident")=="resident")graph.resident=std::make_unique<Mapping>(v("--graph"));
 search_workspace::Initialize("queue",threads,graph.ScratchBytes(),raw.ScratchBytes(),raw.dim,graph.header.max_degree);
 fast_remora::Configure("reference",nullptr,p);remora_lazy::Configure("full",nullptr);
 std::ostringstream signature;signature<<"remora-neutral-primary-only-cache-v1\n"<<beam<<' '<<depth<<' '<<count<<'\n';
 for(const auto& key:{"--graph","--model","--codes","--base","--train-queries"}){
  const auto path=v(key);signature<<path<<' '<<FileSize(path)<<' '<<Mtime(path)<<'\n';
 }
 const auto wanted=std::min<uint64_t>(raw.rows,n("--cache-rows",raw.rows));
 Require(wanted>0,"cache rows must be positive");
 auto ids=RerankProfile(p,graph,raw,queries,count,beam,depth,threads,wanted,root,signature.str());
 Require(!ids.empty(),"no reranking cache candidates");
 RerankVectorCache cache;cache.Load(ids,raw,root+"/hot-vectors.fbin",signature.str());
 const auto adj=n("--adjacency-cache-mib",0)*(1ULL<<20);
 if(adj)PrepareAdjacencyCache(p,graph,raw,queries,count,beam,threads,adj,root+"/adjacency",signature.str(),nullptr);
 std::ofstream done(root+"/cache-preparation.json");
 done<<"{\"primary_only_profile\":true,\"cache_rows\":"<<ids.size()<<",\"profile_queries\":"<<count
     <<",\"entry\":"<<graph.header.entry<<",\"payload_bytes\":"<<cache.PayloadBytes()<<"}\n";
 return 0;
}
int main(int argc,char** argv){try{
 std::map<std::string,std::string> a;
 for(int i=1;i<argc;i+=2){Require(i+1<argc,"expected --option value");a[argv[i]]=argv[i+1];}
 const auto cap=std::stoull(a.count("--memory-limit-gib")?a.at("--memory-limit-gib"):"256")*GiB;
 rlimit limit{cap,cap};Require(!setrlimit(RLIMIT_AS,&limit),"RLIMIT_AS");
 const auto kind=a.at("--primary-kind");
 if(kind=="extended-rabitq"){experiment1::RabitqPrimary p(a.at("--codes"),"faster");return Prepare(a,p);}
 if(kind=="saq"){experiment1::SaqPrimary p(a.at("--model"),a.at("--codes"));return Prepare(a,p);}
 Require(kind=="opq-pq"||kind=="qaq"||kind=="leanvec-ood","unknown primary kind");
 auto p=ours::GenericPrimaryIndex::Load(a.at("--model"),a.at("--codes"));return Prepare(a,p);
}catch(const std::exception& e){std::cerr<<"cache preparation: "<<e.what()<<'\n';return 1;}}
