// One-shot compressed graph search. No parameter sweep or performance experiment.
#include "storage_cache.h"
#include "primary_scorers.h"
#include "generic_scorer.h"
using namespace remora_storage;

static std::map<std::string,std::string> Arguments(int argc,char** argv){
 std::map<std::string,std::string> out;
 for(int i=1;i<argc;++i){std::string k=argv[i];
  if(k=="--help"){std::cout<<"remora_search --primary-kind KIND --primary-model MODEL --primary-codes CODES --graph GRAPH --base BASE.fbin --queries Q.fbin --output PREFIX\n"
   <<"[--ji-model online.bin --ji-codes side.bin] [--beam 200 --topk 10 --rerank 0 --threads 8]\n"
   <<"[--graph-storage resident|ssd --offsets OFFSETS] [--cache-queries BUILD.fbin --cache-rows N --cache-directory DIR]\n"
   <<"[--adjacency-cache-directory DIR --adjacency-cache-mib N]\n";std::exit(0);}
  if(k.rfind("--",0)!=0||i+1>=argc)throw std::invalid_argument("expected --option value: "+k);
  out[k]=argv[++i];
 }return out;
}
template<class Primary> int Run(const std::map<std::string,std::string>& a,const Primary& p){
 auto value=[&](const std::string& k,const std::string& d=""){auto it=a.find(k);return it==a.end()?d:it->second;};
 auto number=[&](const std::string& k,uint64_t d){auto s=value(k);return s.empty()?d:std::stoull(s);};
 const std::string prefix=value("--output"),offsets=value("--offsets",prefix+".graph-offsets.bin");
 if(!std::filesystem::path(prefix).parent_path().empty())std::filesystem::create_directories(std::filesystem::path(prefix).parent_path());
 if(!std::filesystem::exists(offsets))BuildOffsets(value("--graph"),offsets);
 DiskGraph graph(value("--graph"),offsets);RawVectors raw(value("--base"));
 Require(graph.header.nodes==p.nodes()&&raw.rows==p.nodes()&&raw.dim==p.original_dim(),"primary/graph/base mismatch");
 auto storage=value("--graph-storage","resident");Require(storage=="resident"||storage=="ssd","graph storage must be resident or ssd");
 if(storage=="resident")graph.resident=std::make_unique<Mapping>(value("--graph"));
 AdjacencyCache adjacency;auto adj=value("--adjacency-cache-directory");
 if(!adj.empty()){adjacency.Load(adj,p.nodes(),number("--adjacency-cache-mib",0)*(1ULL<<20));graph.adjacency_cache=&adjacency;}
 std::unique_ptr<ours::JiOnlineIndex> ji;
 if(!value("--ji-model").empty()){
  Require(!value("--ji-codes").empty(),"missing --ji-codes");
  ji=std::make_unique<ours::JiOnlineIndex>(ours::JiOnlineIndex::Load(value("--ji-model"),value("--ji-codes")));
  Require(ji->node_count()==p.nodes()&&ji->dim()>=raw.dim,"REMORA/primary mismatch");
 }
 const uint32_t beam=number("--beam",200),k=number("--topk",10),rerank=number("--rerank",0),threads=number("--threads",8);
 Require(k>0&&beam>=k&&threads>0&&(!rerank||rerank>=k),"invalid beam/topk/rerank/threads");
 const uint64_t wanted=number("--cache-rows",0);RerankVectorCache vectors;
 if(wanted){
  auto cacheq=value("--cache-queries"),dir=value("--cache-directory");Require(!cacheq.empty()&&!dir.empty(),"cache rows require --cache-queries and --cache-directory");
  std::filesystem::create_directories(dir);uint32_t total=0;{std::ifstream in(cacheq,std::ios::binary);in.read(reinterpret_cast<char*>(&total),4);Require(bool(in),"cache queries header");}
  uint32_t count=std::min<uint64_t>(total,number("--cache-profile-queries",1000));Require(count>0,"empty cache queries");
  PrefixQueries train(cacheq,count);Require(train.dim==raw.dim,"cache query dimensions");
  std::ostringstream signature;signature<<"remora-primary-only-cache-v1\n";
  for(const auto& file:{value("--graph"),value("--primary-model"),value("--primary-codes"),value("--base"),cacheq})signature<<file<<' '<<FileSize(file)<<' '<<Mtime(file)<<'\n';
  signature<<beam<<' '<<std::max(k,rerank)<<' '<<count<<' '<<wanted;
  auto ids=RerankProfile(p,graph,raw,train,count,beam,std::max(k,rerank),threads,std::min<uint64_t>(wanted,p.nodes()),dir,signature.str());
  vectors.Load(ids,raw,dir+"/hot-vectors.fbin",signature.str());
 }
 ours::MappedFbin queries(value("--queries"));Require(queries.dim()==raw.dim,"search query dimensions");
 uint64_t nq=std::min<uint64_t>(queries.rows(),number("--query-limit",queries.rows()));Require(nq>0&&nq<=UINT32_MAX,"invalid query count");
 NodeCache empty;auto results=Parallel(uint32_t(nq),threads,[&](uint32_t i){return Search(p,graph,raw,empty,queries.Row(i),beam,k,rerank,false,wanted?&vectors:nullptr,vectors.rows,ji.get());});
 std::vector<uint32_t> ids;std::vector<float> scores;ids.reserve(nq*k);scores.reserve(nq*k);
 for(const auto& result:results){Require(result.ids.size()==k,"graph search returned fewer than topk; inspect graph reachability");ids.insert(ids.end(),result.ids.begin(),result.ids.end());scores.insert(scores.end(),result.scores.begin(),result.scores.end());}
 Write(prefix+".ids.ibin",ids,nq,k);Write(prefix+".scores.fbin",scores,nq,k);
 std::cout<<"Wrote "<<nq<<" query results to "<<prefix<<".ids.ibin\n";return 0;
}
int main(int argc,char** argv){try{
 auto a=Arguments(argc,argv);
 for(const auto& k:{"--primary-kind","--primary-model","--primary-codes","--graph","--base","--queries","--output"})Require(a.count(k),std::string("missing ")+k);
 const auto kind=a.at("--primary-kind");
 if(kind=="saq"){remora_primary::SaqPrimary p(a.at("--primary-model"),a.at("--primary-codes"));return Run(a,p);}
 if(kind=="extended-rabitq"){remora_primary::RabitqPrimary p(a.at("--primary-codes"),"faster");return Run(a,p);}
 Require(kind=="opq-pq"||kind=="qaq"||kind=="leanvec-ood","unsupported primary kind");
 remora_primary::GenericPrimary p(a.at("--primary-model"),a.at("--primary-codes"));return Run(a,p);
}catch(const std::exception& e){std::cerr<<"remora_search: "<<e.what()<<'\n';return 1;}}

