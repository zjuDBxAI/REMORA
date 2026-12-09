// Candidate collection using frozen initialized REMORA traversal.
#define REMORA_TRAINING_RANDOM_IO
#include "primary_engine.h"
#include <functional>
#include <unistd.h>

namespace {
template<class Primary> class PreparedPrimary {
  const Primary &primary_;
  using NativeContext = decltype(std::declval<const Primary &>().Prepare(nullptr, 0));
  NativeContext context_;
 public:
  using Context = std::reference_wrapper<const NativeContext>;
  PreparedPrimary(const Primary &p,const float *q,uint32_t d):primary_(p),context_(p.Prepare(q,d)){}
  Context Prepare(const float *,uint32_t) const {return std::cref(context_);}
  float Score(Context c,uint32_t id) const {return primary_.Score(c.get(),id);}
  void ScoreBatch(Context c,const uint32_t *ids,size_t n,float *s) const {primary_.ScoreBatch(c.get(),ids,n,s);}
  const float *Transformed(Context c) const {return primary_.Transformed(c.get());}
  uint64_t nodes() const {return primary_.nodes();}
  uint32_t original_dim() const {return primary_.original_dim();}
  uint32_t scorer_dim() const {return primary_.scorer_dim();}
};

template<class T> void SaveArray(const std::filesystem::path &p,const std::vector<T> &v) {
  std::ofstream f(p,std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
  f.close();if(!f)throw std::runtime_error("failed writing "+p.string());
}

template<class Primary> int Collect(const Arguments &a,const Primary &p,const std::vector<uint32_t> &beams,
                                   const std::optional<uint32_t> &entry,const std::string &signature) {
  if(a.rerank_candidates || a.terminal_ji || a.lazy_ji)
    throw std::runtime_error("capture requires frozen traversal scores without reranking, terminal-only corrections, or lazy pruning");
  if(signature.empty() || signature.find_first_not_of("0123456789abcdef")!=std::string::npos)
    throw std::runtime_error("--capture-signature must be a nonempty lowercase hexadecimal provenance key");
  std::unique_ptr<ours::JiOnlineIndex> ji;
  if(!a.disable_ji) {
    if(a.ji_query_space!="raw")throw std::runtime_error("initialized REMORA capture requires --ji-query-space raw");
    ji=std::make_unique<ours::JiOnlineIndex>(ours::JiOnlineIndex::Load(a.ji_model,a.ji_side_codes));
    if(ji->node_count()!=p.nodes() || ji->dim()<p.original_dim())
      throw std::runtime_error("initialized REMORA and primary shapes differ");
  }
  const std::string mode=ji ? "initialized-remora" : "primary-only";
  const auto root=std::filesystem::path(a.out_prefix);
  std::filesystem::create_directories(root);
  const auto binding=root/"capture-binding.txt";
  std::ostringstream spec;
  spec<<"2 "<<signature<<" "<<mode<<" "<<(ji ? ji->model_id() : 0)<<" "<<a.query_start<<" "<<a.query_limit;
  for(const auto b:beams)spec<<" "<<b;
  spec<<" entry="<<(entry ? std::to_string(*entry) : "stored");
  if(std::filesystem::exists(binding)) {
    std::ifstream input(binding);std::string previous((std::istreambuf_iterator<char>(input)),{});
    if(previous!=spec.str())throw std::runtime_error("capture provenance changed; use a fresh output directory");
  } else {
    for(const auto &item:std::filesystem::directory_iterator(root))
      if(item.is_directory() && std::filesystem::exists(item.path()/"complete.json"))
        throw std::runtime_error("legacy candidate chunks cannot be reused for a new traversal protocol");
    std::ofstream output(binding);output<<spec.str();output.close();
    if(!output)throw std::runtime_error("cannot write capture provenance");
  }
  ours::MappedFbin queries(a.queries);
  if(queries.dim()!=p.original_dim())throw std::runtime_error("query dimensions mismatch");
  std::cout<<"[capture] loading packed graph once\n"<<std::flush;
  auto graph=ours::RoarGraph::LoadPacked(a.graph);
  const auto stored_entry=graph.entry_point();
  if(entry)graph.OverrideSearchEntry(*entry);
  // Adjacency is now in owned CSR memory. Release the duplicate file cache,
  // leaving room for sparse code pages under the container's memory limit.
  const int graph_fd=open(a.graph.c_str(),O_RDONLY);
  if(graph_fd>=0) {posix_fadvise(graph_fd,0,0,POSIX_FADV_DONTNEED);close(graph_fd);}
  if(graph.size()!=p.nodes())throw std::runtime_error("primary/graph node count mismatch");
  const uint64_t end=std::min<uint64_t>(queries.rows(),a.query_start+a.query_limit);
  if(end<=a.query_start)throw std::runtime_error("empty query range");
  std::cout<<"[capture] graph ready; stored-entry="<<stored_entry<<" entry="<<graph.entry_point()<<" query range="<<a.query_start<<":"<<end<<"\n"<<std::flush;
  const std::unique_ptr<ours::ExactVectorStore> no_base;
  constexpr uint32_t chunk_size=256;
  for(uint64_t begin=a.query_start;begin<end;begin+=chunk_size) {
    auto dir=std::filesystem::path(a.out_prefix)/("q"+std::to_string(begin));
    const uint32_t rows=std::min<uint64_t>(chunk_size,end-begin);
    if(std::filesystem::exists(dir/"complete.json")) {
      std::ifstream input(dir/"complete.json");
      const std::string meta((std::istreambuf_iterator<char>(input)),{});
      if(meta.find("\"capture_signature\":\""+signature+"\"")==std::string::npos)
        throw std::runtime_error("candidate chunk belongs to a different capture");
      std::cout<<"[capture reuse] "<<begin<<":"<<begin+rows<<"\n"<<std::flush;continue;
    }
    std::vector<std::vector<QueryResult>> results(beams.size(),std::vector<QueryResult>(rows));
    std::vector<std::vector<std::vector<float>>> primary_scores(beams.size(),std::vector<std::vector<float>>(rows));
    std::atomic<uint32_t> next{0};std::atomic<bool> stop{false};std::exception_ptr error;std::mutex error_mutex;
    auto worker=[&]() {
      try {
        TerminalWorkspace workspace;
        while(!stop.load()) {
          const auto local=next.fetch_add(1);if(local>=rows)break;
          PreparedPrimary<Primary> prepared(p,queries.Row(begin+local),queries.dim());
          for(size_t b=0;b<beams.size();++b) {
            results[b][local]=SearchOne(prepared,ji.get(),graph,queries.Row(begin+local),queries.dim(),
                beams[b],beams[b],0,no_base.get(),false,false,false,true,false,false,false,0,&workspace,false);
            if(results[b][local].ids.size()!=beams[b])
              throw std::runtime_error("candidate pool smaller than beam; check entry reachability before training");
            auto &scores=primary_scores[b][local];const auto &ids=results[b][local].ids;
            scores.resize(ids.size());
            prepared.ScoreBatch(prepared.Prepare(nullptr,0),ids.data(),ids.size(),scores.data());
          }
        }
      } catch(...) {stop=true;std::lock_guard<std::mutex> guard(error_mutex);if(!error)error=std::current_exception();}
    };
    std::vector<std::thread> threads;
    for(uint32_t t=0;t<std::min(a.threads,rows);++t)threads.emplace_back(worker);
    for(auto &t:threads)t.join();
    if(error)std::rethrow_exception(error);
    std::filesystem::create_directories(dir);
    for(size_t b=0;b<beams.size();++b) {
      auto prefix=dir/("b"+std::to_string(beams[b]));
      std::vector<uint32_t> qids,ids;std::vector<uint64_t> offsets{0};std::vector<float> scores,traversal;
      for(uint32_t q=0;q<rows;++q) {
        qids.push_back(begin+q);auto &r=results[b][q];
        ids.insert(ids.end(),r.ids.begin(),r.ids.end());
        const auto &primary=primary_scores[b][q];scores.insert(scores.end(),primary.begin(),primary.end());
        traversal.insert(traversal.end(),r.scores.begin(),r.scores.end());
        offsets.push_back(ids.size());
      }
      SaveArray(prefix.string()+".qids.u32",qids);SaveArray(prefix.string()+".offsets.u64",offsets);
      SaveArray(prefix.string()+".ids.u32",ids);SaveArray(prefix.string()+".primary.f32",scores);
      SaveArray(prefix.string()+".traversal.f32",traversal);
    }
    std::ofstream complete(dir/"complete.json.tmp");
    complete<<"{\"query_start\":"<<begin<<",\"query_end\":"<<begin+rows<<",\"rows\":"<<rows
      <<",\"entry_id\":"<<graph.entry_point()<<",\"capture_protocol_version\":2,\"capture_signature\":\""<<signature
      <<"\",\"traversal_mode\":\""<<mode<<"\",\"residual_enabled\":"<<(ji ? "true" : "false")
      <<",\"status\":\"COMPLETE\"}\n";
    complete.close();std::filesystem::rename(dir/"complete.json.tmp",dir/"complete.json");
    std::cout<<"[capture] completed "<<begin+rows-a.query_start<<"/"<<end-a.query_start<<" queries\n"<<std::flush;
  }
  return 0;
}
}

int main(int argc,char **argv) {
  try {
    if(argc==2 && std::string(argv[1])=="--capture-capabilities") {
      std::cout<<"{\"capture_protocol_version\":2,\"modes\":[\"initialized-remora\",\"primary-only\"],\"separate_primary_scores\":true}\n";
      return 0;
    }
    std::vector<char*> normal{argv[0]};std::vector<uint32_t> beams;
    std::optional<uint32_t> entry;std::string signature;
    for(int i=1;i<argc;++i) {
      const std::string key=argv[i];
      if(key=="--capture-signature") {
        if(++i>=argc)throw std::runtime_error("missing capture signature");
        signature=argv[i];
      } else if(key=="--entry-id") {
        if(++i>=argc)throw std::runtime_error("missing entry ID");
        const auto value=std::stoull(argv[i]);
        if(value>UINT32_MAX)throw std::runtime_error("entry ID out of range");
        entry=static_cast<uint32_t>(value);
      } else if(key=="--training-beams") {
        if(++i>=argc)throw std::runtime_error("missing training beams");
        std::istringstream values(argv[i]);uint32_t b;while(values>>b)beams.push_back(b);
      } else normal.push_back(argv[i]);
    }
    if(beams.empty() || *std::min_element(beams.begin(),beams.end())<10)throw std::runtime_error("invalid training beams");
    const auto a=ParseArguments(normal.size(),normal.data());
    if(a.primary_kind=="saq") {SaqPrimary p(a.primary_model,a.primary_codes);return Collect(a,p,beams,entry,signature);}
    if(a.primary_kind=="extended-rabitq") {RabitqPrimary p(a.primary_codes,a.rabitq_config);return Collect(a,p,beams,entry,signature);}
    GenericPrimary p(a.primary_model,a.primary_codes);return Collect(a,p,beams,entry,signature);
  } catch(const std::exception &e) {std::cerr<<"[capture error] "<<e.what()<<"\n";return 1;}
}
