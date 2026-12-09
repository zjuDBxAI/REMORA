#pragma once
// DiskANN-style static node caching for the existing, unmodified RoarGraph.
// Selection follows Microsoft DiskANN (MIT), src/pq_flash_index.cpp:
// generate_cache_list_from_sample_queries, cache_bfs_levels, load_cache_list.
// Traversal remains REMORA primary-only RoarGraph; this is not a DiskANN index.
#include "ours/generic_primary.h"
#include "ours/ji_online.h"
#include "ours/fp32_inner_product.h"
#include "ours/mapped_fbin.h"
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>


namespace remora_storage {
using Clock=std::chrono::steady_clock;
constexpr uint64_t GiB=uint64_t{1}<<30;
static void Require(bool ok,const std::string& what){if(!ok)throw std::runtime_error(what);}
static uint64_t FileSize(const std::string& p){return std::filesystem::file_size(p);}
static int64_t Mtime(const std::string& p){struct stat s{};Require(stat(p.c_str(),&s)==0,"stat: "+p);return int64_t(s.st_mtim.tv_sec)*1000000000+s.st_mtim.tv_nsec;}
static double Seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}

struct Buffer {
  void* p=nullptr;size_t n=0;
  explicit Buffer(size_t bytes):n(bytes){Require(posix_memalign(&p,4096,bytes)==0,"aligned allocation");}
  ~Buffer(){free(p);} Buffer(const Buffer&)=delete;
};
struct IOStats {uint64_t graph_hits=0,graph_misses=0,vector_hits=0,vector_misses=0,ops=0,requested_bytes=0,expansions=0,visited=0,comparisons=0;};
class DirectFile {
 public:
  std::string path;int fd=-1;uint64_t bytes=0;
  explicit DirectFile(std::string p):path(std::move(p)),bytes(FileSize(path)){
    fd=open(path.c_str(),O_RDONLY|O_DIRECT);Require(fd>=0,"O_DIRECT open: "+path+": "+strerror(errno));
  }
  ~DirectFile(){if(fd>=0)close(fd);}
  const char* Read(uint64_t offset,size_t length,Buffer& buf,IOStats* stats=nullptr) const {
    Require(offset<=bytes&&length<=bytes-offset,"read beyond EOF: "+path);
    uint64_t begin=offset/4096*4096;size_t size=((offset-begin+length+4095)/4096)*4096;
    Require(size<=buf.n,"direct read buffer too small");
    ssize_t got;
    do{got=pread(fd,buf.p,size,begin);}while(got<0&&errno==EINTR);
    Require(got>=0&&uint64_t(got)>=offset-begin+length,"direct read failed: "+path+": "+strerror(errno));
    if(stats){++stats->ops;stats->requested_bytes+=size;}
    return static_cast<const char*>(buf.p)+(offset-begin);
  }
};
class Mapping {
 public:
  int fd=-1;void* p=nullptr;uint64_t bytes=0;
  explicit Mapping(const std::string& path,uint64_t prefix_bytes=0):bytes(prefix_bytes?prefix_bytes:FileSize(path)){
    Require(bytes&&bytes<=FileSize(path),"invalid mapping prefix: "+path);
    fd=open(path.c_str(),O_RDONLY);Require(fd>=0,"mapping open: "+path);
    p=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);Require(p!=MAP_FAILED,"mmap: "+path);
  }
  ~Mapping(){if(p&&p!=MAP_FAILED)munmap(p,bytes);if(fd>=0)close(fd);}
  void Prefault() const {const auto* q=static_cast<const volatile uint8_t*>(p);uint8_t x=0;for(uint64_t i=0;i<bytes;i+=4096)x^=q[i];asm volatile(""::"r"(x):"memory");}
};
// Compact, immutable adjacency cache. Selection is by expansion frequency;
// the records preserve the original graph's neighbor order exactly.
// Included after Mapping in storage_cache.h.


class AdjacencyCache {
 public:
  std::unique_ptr<Mapping> offsets_map, records_map;
  std::vector<uint64_t> table;
  uint64_t rows=0, record_bytes=0;
  const uint64_t* offsets=nullptr;
  static uint64_t Hash(uint32_t id) {
    uint64_t x=uint64_t(id)+0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
  }
  static uint64_t Slots(uint64_t n) {
    if(!n)return 0;
    uint64_t size=1;while(size<n*2)size*=2;return size;
  }
  uint64_t PayloadBytes() const {return offsets_map?offsets_map->bytes+record_bytes:0;}
  uint64_t LookupBytes() const {return table.capacity()*8;}
  uint64_t Bytes() const {return PayloadBytes()+LookupBytes();}
  const char* Get(uint32_t id) const {
    if(!rows)return nullptr;
    const auto key=uint64_t(id)+1;uint64_t slot=Hash(id)&(table.size()-1);
    for(;;){uint64_t word=table[slot];if(!word)return nullptr;
      if((word>>32)==key)return static_cast<const char*>(records_map->p)+offsets[uint32_t(word)];
      slot=(slot+1)&(table.size()-1);
    }
  }
  void Load(const std::string& root,uint64_t nodes,uint64_t budget) {
    if(!budget)return;
    Mapping all(root+"/offsets.u64");Require(all.bytes>=24,"short cached graph offsets");
    const auto* p=static_cast<const uint64_t*>(all.p);const uint64_t total=p[0];
    Require(p[1]==nodes&&all.bytes==16+(total+1)*8,"cached graph shape");
    const auto* starts=p+2;Require(starts[0]==0&&starts[total]==FileSize(root+"/records.bin"),"cached graph endpoints");
    uint64_t low=0,high=total;
    while(low<high){uint64_t middle=(low+high+1)/2;
      if(16+(middle+1)*8+starts[middle]+Slots(middle)*8<=budget)low=middle;else high=middle-1;}
    rows=low;if(!rows)return;Require(rows<=UINT32_MAX,"graph cache row overflow");
    record_bytes=starts[rows];offsets_map=std::make_unique<Mapping>(root+"/offsets.u64",16+(rows+1)*8);
    offsets=static_cast<const uint64_t*>(offsets_map->p)+2;
    records_map=std::make_unique<Mapping>(root+"/records.bin",record_bytes);
    table.assign(Slots(rows),0);
    std::ifstream ids(root+"/ranked-ids.ibin",std::ios::binary);uint32_t n=0,d=0;
    ids.read((char*)&n,4);ids.read((char*)&d,4);Require(ids&&n==total&&d==1,"graph cache IDs header");
    for(uint64_t row=0;row<rows;++row){uint32_t id=0;ids.read((char*)&id,4);
      Require(ids&&id<nodes,"graph cache ID out of range");uint64_t slot=Hash(id)&(table.size()-1);
      while(table[slot]){Require((table[slot]>>32)!=uint64_t(id)+1,"duplicate graph cache ID");slot=(slot+1)&(table.size()-1);}
      table[slot]=((uint64_t(id)+1)<<32)|row;
      Require(offsets[row]<offsets[row+1]&&offsets[row+1]<=record_bytes,"graph cache offset order");
    }
    offsets_map->Prefault();records_map->Prefault();Require(Bytes()<=budget,"graph cache budget overflow");
  }
};

#pragma pack(push,1)
struct OffsetHeader {char magic[8];uint64_t nodes,graph_bytes;int64_t mtime_ns;uint32_t entry,reserved;uint64_t max_degree;};
#pragma pack(pop)
static_assert(sizeof(OffsetHeader)==48);

static void BuildOffsets(const std::string& graph,const std::string& output) {
  DirectFile input(graph);Buffer window(64<<20);uint64_t begin=~uint64_t{0},end=0;
  auto u32=[&](uint64_t offset){
    if(!(offset>=begin&&offset+4<=end)){
      begin=offset/window.n*window.n;size_t count=std::min<uint64_t>(window.n,input.bytes-begin);
      input.Read(begin,count,window);end=begin+count;
    }
    uint32_t v;memcpy(&v,static_cast<char*>(window.p)+(offset-begin),4);return v;
  };
  OffsetHeader h{};memcpy(h.magic,"RGDOFF01",8);h.entry=u32(0);h.nodes=u32(4);
  h.graph_bytes=input.bytes;h.mtime_ns=Mtime(graph);Require(h.nodes&&h.entry<h.nodes,"invalid graph header");
  std::vector<char> write_buffer(8<<20);std::ofstream out;out.rdbuf()->pubsetbuf(write_buffer.data(),write_buffer.size());
  out.open(output+".tmp",std::ios::binary);Require(bool(out),"create offsets");
  out.write(reinterpret_cast<char*>(&h),sizeof(h));uint64_t offset=8;
  for(uint64_t id=0;id<h.nodes;++id){
    out.write(reinterpret_cast<char*>(&offset),8);uint32_t degree=u32(offset);
    Require(degree<=h.nodes,"invalid graph degree");h.max_degree=std::max<uint64_t>(h.max_degree,degree);
    offset+=4+uint64_t(degree)*4;Require(offset<=input.bytes,"truncated graph");
    if(id%10000000==0)std::cout<<"[offsets] "<<id<<'/'<<h.nodes<<std::endl;
  }
  Require(offset==input.bytes,"graph has trailing bytes");out.write(reinterpret_cast<char*>(&offset),8);
  out.seekp(0);out.write(reinterpret_cast<char*>(&h),sizeof(h));out.flush();Require(bool(out),"write offsets");out.close();
  int fd=open((output+".tmp").c_str(),O_RDONLY);Require(fd>=0&&fsync(fd)==0,"sync offsets");close(fd);
  std::filesystem::rename(output+".tmp",output);std::cout<<"[offsets complete] "<<output<<std::endl;
}

class DiskGraph {
 public:
  DirectFile file;Mapping index;OffsetHeader header;const uint64_t* offsets=nullptr;
  std::unique_ptr<Mapping> resident;
  const AdjacencyCache* adjacency_cache=nullptr;
  DiskGraph(const std::string& graph,const std::string& offset):file(graph),index(offset){
    Require(index.bytes>=sizeof(header),"short offsets header");memcpy(&header,index.p,sizeof(header));
    Require(memcmp(header.magic,"RGDOFF01",8)==0&&header.reserved==0&&header.graph_bytes==file.bytes&&header.mtime_ns==Mtime(graph),"offsets are not bound to this graph");
    Require(index.bytes==sizeof(header)+8*(header.nodes+1),"invalid offsets size");
    offsets=reinterpret_cast<const uint64_t*>(static_cast<const char*>(index.p)+sizeof(header));
    Require(offsets[0]==8&&offsets[header.nodes]==file.bytes&&header.entry<header.nodes,"invalid offsets endpoints");
    Require(header.max_degree<=1000000,"unreasonable graph degree");
  }
  std::vector<uint32_t> Read(uint32_t id,Buffer& scratch,IOStats* stats=nullptr) const {
    Require(id<header.nodes,"graph node out of range");uint64_t bytes=offsets[id+1]-offsets[id];
    Require(bytes>=4&&bytes<=4*(header.max_degree+1),"invalid node record");
    const char* cached=adjacency_cache?adjacency_cache->Get(id):nullptr;
    const char* ptr=cached?cached:(resident?static_cast<const char*>(resident->p)+offsets[id]:file.Read(offsets[id],bytes,scratch,stats));
    uint32_t n;memcpy(&n,ptr,4);
    Require(bytes==4+uint64_t(n)*4,"offset/degree mismatch");std::vector<uint32_t> row(n);
    memcpy(row.data(),ptr+4,n*4);for(auto v:row)Require(v<header.nodes,"invalid neighbor ID");return row;
  }
  size_t ScratchBytes() const{return ((4*(header.max_degree+1)+8191)/4096)*4096;}
};
class RawVectors {
 public:
  DirectFile file;uint32_t rows=0,dim=0;
  explicit RawVectors(const std::string& path):file(path){Buffer b(4096);const char* p=file.Read(0,8,b);memcpy(&rows,p,4);memcpy(&dim,p+4,4);Require(file.bytes==8+uint64_t(rows)*dim*4,"invalid raw vectors");}
  void Read(uint32_t id,float* output,Buffer& scratch,IOStats* stats=nullptr) const {
    Require(id<rows,"raw node out of range");const char* p=file.Read(8+uint64_t(id)*dim*4,dim*4,scratch,stats);memcpy(output,p,dim*4);
  }
  size_t ScratchBytes() const{return ((uint64_t(dim)*4+8191)/4096)*4096;}
};

// Separate cache for the FP32 vectors actually requested by terminal reranking.
// A dense ID-to-slot table is charged to the same memory budget as its payload.
class RerankVectorCache {
 public:
  std::vector<int32_t> slots;
  std::unique_ptr<Mapping> values;
  uint64_t rows=0;uint32_t dim=0;
  const float* Get(uint32_t id,uint64_t active_rows) const {
    if(!active_rows)return nullptr;
    const int32_t slot=slots.at(id);
    return slot>=0&&uint64_t(slot)<active_rows
      ?reinterpret_cast<const float*>(static_cast<const char*>(values->p)+8)+uint64_t(slot)*dim:nullptr;
  }
  uint64_t IndexBytes() const{return slots.capacity()*sizeof(int32_t);}
  uint64_t PayloadBytes() const{return rows*dim*4;}
  void Load(const std::vector<uint32_t>& ids,const RawVectors& raw,const std::string& path,
            const std::string& signature){
    rows=ids.size();dim=raw.dim;Require(rows<=INT32_MAX,"cache slot overflow");
    slots.assign(raw.rows,-1);
    for(size_t i=0;i<ids.size();++i){Require(ids[i]<raw.rows&&slots[ids[i]]==-1,"invalid or repeated vector cache ID");slots[ids[i]]=i;}
    std::ifstream marker(path+".signature");std::string saved((std::istreambuf_iterator<char>(marker)),{});
    const uint64_t bytes=8+PayloadBytes();
    if(saved!=signature||!std::filesystem::exists(path)||FileSize(path)!=bytes){
      const auto tmp=path+".tmp";int fd=open(tmp.c_str(),O_RDWR|O_CREAT|O_TRUNC,0644);
      Require(fd>=0&&ftruncate(fd,bytes)==0,"create FP32 vector cache");
      void* mapped=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
      Require(mapped!=MAP_FAILED,"map writable vector cache");
      uint32_t n=rows;memcpy(mapped,&n,4);memcpy(static_cast<char*>(mapped)+4,&dim,4);
      float* output=reinterpret_cast<float*>(static_cast<char*>(mapped)+8);Buffer buffer(64<<20);
      uint64_t copied=0;
      const uint64_t block_rows=std::min<uint64_t>(65536,(buffer.n-4096)/(dim*4));
      Require(block_rows>0,"vector dimension exceeds loader buffer");
      uint64_t next_log=0;
      for(uint64_t begin=0;begin<raw.rows;begin+=block_rows){
        const uint64_t count=std::min<uint64_t>(block_rows,raw.rows-begin);
        const char* block=raw.file.Read(8+begin*dim*4,count*dim*4,buffer);
        for(uint64_t j=0;j<count;++j){int32_t slot=slots[begin+j];if(slot>=0){
          memcpy(output+uint64_t(slot)*dim,block+j*dim*4,dim*4);++copied;
        }}
        if(begin>=next_log){std::cout<<"[vector-cache-load] scanned_rows="<<begin<<'/'<<raw.rows<<" copied="<<copied<<'/'<<rows<<std::endl;next_log=begin+10000000;}
      }
      Require(copied==rows,"cache payload incomplete");
      Require(msync(mapped,bytes,MS_SYNC)==0&&fsync(fd)==0,"sync vector cache");
      munmap(mapped,bytes);close(fd);std::filesystem::rename(tmp,path);
      std::ofstream done(path+".signature.tmp");done<<signature;done.close();std::filesystem::rename(path+".signature.tmp",path+".signature");
    }
    values=std::make_unique<Mapping>(path);uint32_t n,d;memcpy(&n,values->p,4);memcpy(&d,static_cast<char*>(values->p)+4,4);
    Require(n==rows&&d==dim,"vector cache header mismatch");values->Prefault();
  }
};
struct CacheNode {std::vector<uint32_t> neighbors;std::vector<float> raw;};
struct NodeCache {
  std::unordered_map<uint32_t,CacheNode> nodes;
  uint64_t PayloadBytes() const {uint64_t n=0;for(const auto& [id,row]:nodes)n+=row.neighbors.capacity()*4+row.raw.capacity()*4;return n;}
  void Load(const std::vector<uint32_t>& ids,const DiskGraph& graph,const RawVectors& raw,uint32_t threads){
    std::vector<CacheNode> rows(ids.size());std::atomic<size_t> next{0};std::exception_ptr error;std::mutex mutex;
    std::vector<std::thread> workers;
    for(uint32_t t=0;t<threads;++t)workers.emplace_back([&]{try{
      Buffer g(graph.ScratchBytes()),v(raw.ScratchBytes());for(;;){size_t i=next.fetch_add(1);if(i>=ids.size())break;
        rows[i].neighbors=graph.Read(ids[i],g);rows[i].raw.resize(raw.dim);raw.Read(ids[i],rows[i].raw.data(),v);
      }}catch(...){std::lock_guard<std::mutex> lock(mutex);error=std::current_exception();}});
    for(auto& t:workers)t.join();if(error)std::rethrow_exception(error);
    nodes.reserve(ids.size());for(size_t i=0;i<ids.size();++i)nodes.emplace(ids[i],std::move(rows[i]));
  }
};
struct Candidate {uint32_t id;float score;bool expanded=false;};
static bool Better(const Candidate& a,const Candidate& b){return a.score>b.score||(a.score==b.score&&a.id<b.id);}
class Pool {
 public:
  std::vector<Candidate> values;size_t cap;
  explicit Pool(size_t n):cap(n){values.reserve(n+1);}
  void Insert(Candidate c){auto it=std::lower_bound(values.begin(),values.end(),c,Better);if(values.size()==cap&&it==values.end())return;values.insert(it,c);if(values.size()>cap)values.pop_back();}
  std::optional<Candidate> Pop(){for(auto& c:values)if(!c.expanded){c.expanded=true;return c;}return std::nullopt;}
};
struct Result {std::vector<uint32_t> ids,expanded;std::vector<float> scores;IOStats stats;double ms=0;};
template<class Primary> static Result Search(const Primary& primary,const DiskGraph& graph,const RawVectors& raw,
 const NodeCache& cache,const float* query,uint32_t beam,uint32_t k,uint32_t rerank,bool collect=false,
 const RerankVectorCache* vectors=nullptr,uint64_t active_rows=0,const ours::JiOnlineIndex* ji=nullptr){
  auto began=Clock::now();Result result;auto context=primary.Prepare(query,primary.original_dim());Pool pool(beam);
#if defined(REMORA_REUSE_QUERY_WORKSPACE)
  const ours::JiQueryContext* ji_context=nullptr;
  if(ji){
    // Each worker owns its LUT/projection buffers. This search never uses the
    // lazy-pruning bound, so prepare the identical LUT without that reduction.
    thread_local ours::JiQueryWorkspace ji_workspace;
    ji_context=&ji->PrepareTerminalQuery(query,primary.original_dim(),ji_workspace);
  }
#else
  std::optional<ours::JiQueryContext> ji_context;
  if(ji)ji_context=ji->PrepareQueryZeroPadded(query,primary.original_dim());
#endif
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
    scores.resize(fresh.size());primary.ScoreBatch(context,fresh.data(),fresh.size(),scores.data());
    result.stats.comparisons+=fresh.size();
    if(ji){corrections.resize(fresh.size());ji->ComputeCorrectionsBatch(*ji_context,fresh.data(),fresh.size(),corrections.data());
      for(size_t i=0;i<fresh.size();++i)scores[i]+=corrections[i];}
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
template<class F> static std::vector<Result> Parallel(uint32_t n,uint32_t threads,F fn){
  std::vector<Result> results(n);std::atomic<uint32_t> next{0};std::exception_ptr error;std::mutex mutex;std::vector<std::thread> workers;
  for(uint32_t t=0;t<threads;++t)workers.emplace_back([&]{try{for(;;){uint32_t i=next.fetch_add(1);if(i>=n)break;results[i]=fn(i);}}
    catch(...){std::lock_guard<std::mutex> lock(mutex);error=std::current_exception();}});
  for(auto& t:workers)t.join();if(error)std::rethrow_exception(error);return results;
}
template<class Primary> static std::vector<uint32_t> Profile(const Primary& primary,const DiskGraph& graph,const RawVectors& raw,
 const ours::MappedFbin& train,uint32_t n,uint32_t beam,uint32_t count,uint32_t threads){
  NodeCache empty;auto result=Parallel(n,threads,[&](uint32_t i){return Search(primary,graph,raw,empty,train.Row(i),beam,1,0,true);});
  std::unordered_map<uint32_t,uint32_t> visits;
  for(const auto& row:result)for(auto id:row.expanded)++visits[id];
  std::vector<std::pair<uint32_t,uint32_t>> ranked(visits.begin(),visits.end());
  auto better=[](auto a,auto b){return a.second>b.second||(a.second==b.second&&a.first<b.first);};
  count=std::min<size_t>(count,ranked.size());std::partial_sort(ranked.begin(),ranked.begin()+count,ranked.end(),better);
  std::vector<uint32_t> ids;for(uint32_t i=0;i<count;++i)ids.push_back(ranked[i].first);
  std::cout<<"[profile] sample_queries="<<n<<" expanded_unique="<<ranked.size()<<" cache_nodes="<<ids.size()<<std::endl;return ids;
}
static std::vector<uint32_t> BFS(const DiskGraph& graph,size_t count){
  std::vector<uint32_t> output,level{graph.header.entry};std::unordered_set<uint32_t> seen;
  Buffer scratch(graph.ScratchBytes());
  while(!level.empty()&&output.size()<count){std::sort(level.begin(),level.end());level.erase(std::unique(level.begin(),level.end()),level.end());std::vector<uint32_t> next;
    for(auto id:level){if(!seen.insert(id).second)continue;output.push_back(id);if(output.size()==count)break;
      auto row=graph.Read(id,scratch);for(auto v:row)if(seen.find(v)==seen.end())next.push_back(v);
    }level.swap(next);
  }return output;
}
template<class T> static void Write(const std::string& path,const std::vector<T>& values,uint32_t rows,uint32_t dim){
  std::ofstream out(path,std::ios::binary);out.write(reinterpret_cast<char*>(&rows),4);out.write(reinterpret_cast<char*>(&dim),4);
  out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));Require(bool(out),"write output: "+path);
}
static uint64_t StatusKB(const std::string& key){std::ifstream in("/proc/self/status");std::string line;while(std::getline(in,line))if(line.rfind(key+":",0)==0){std::istringstream s(line.substr(key.size()+1));uint64_t x;s>>x;return x*1024;}return 0;}
static uint64_t ReadBytes(){std::ifstream in("/proc/self/io");std::string key;uint64_t n;while(in>>key>>n)if(key=="read_bytes:")return n;return 0;}

// Load only the training prefix, rather than mapping the entire 8 GB input.
struct PrefixQueries {
  uint32_t dim=0;std::vector<float> values;
  PrefixQueries(const std::string& path,uint32_t rows){
    std::ifstream in(path,std::ios::binary);uint32_t total=0;
    in.read(reinterpret_cast<char*>(&total),4);in.read(reinterpret_cast<char*>(&dim),4);
    Require(bool(in)&&total>=rows&&dim>0&&FileSize(path)==8+uint64_t(total)*dim*4,"invalid training prefix");
    values.resize(uint64_t(rows)*dim);in.read(reinterpret_cast<char*>(values.data()),values.size()*4);
    Require(bool(in),"short training prefix");
  }
  const float* Row(uint32_t i)const{return values.data()+uint64_t(i)*dim;}
};

template<class Primary> static std::vector<uint32_t> RerankProfile(const Primary& primary,const DiskGraph& graph,
 const RawVectors& raw,const PrefixQueries& train,uint32_t n,uint32_t beam,uint32_t rerank,
 uint32_t threads,uint64_t wanted,const std::string& root,const std::string& signature,const ours::JiOnlineIndex* ji=nullptr){
  const auto path=root+"/rerank-ranked-ids.ibin";
  std::ifstream marker(path+".signature");std::string saved((std::istreambuf_iterator<char>(marker)),{});
  if(saved==signature&&std::filesystem::exists(path)){
    std::ifstream in(path,std::ios::binary);uint32_t rows=0,dim=0;in.read(reinterpret_cast<char*>(&rows),4);in.read(reinterpret_cast<char*>(&dim),4);
    Require(dim==1&&rows<=wanted&&FileSize(path)==8+uint64_t(rows)*4,"invalid saved cache IDs");
    std::vector<uint32_t> ids(rows);in.read(reinterpret_cast<char*>(ids.data()),ids.size()*4);Require(bool(in),"read saved cache IDs");
    std::cout<<"[rerank-profile] reusing ranked IDs rows="<<rows<<std::endl;return ids;
  }
  std::vector<uint32_t> counts(raw.rows,0);NodeCache empty;auto started=Clock::now();uint32_t next_log=0;
  // Amortize worker creation/TLB shootdowns on the 1B mappings. Each
  // independent query still contributes the exact same integer counts.
  for(uint32_t begin=0;begin<n;begin+=8192){uint32_t batch=std::min<uint32_t>(8192,n-begin);
    // No FP32 reads: these are the exact PQ candidates the measured search reranks.
    Parallel(batch,threads,[&](uint32_t j){auto row=Search(primary,graph,raw,empty,train.Row(begin+j),beam,rerank,0,false,nullptr,0,ji);
      for(uint32_t id:row.ids)__atomic_fetch_add(&counts[id],uint32_t{1},__ATOMIC_RELAXED);return Result{};});
    if(begin+batch>=next_log){std::cout<<"[rerank-profile] queries="<<begin+batch<<'/'<<n<<" elapsed_s="<<Seconds(started)<<std::endl;next_log=begin+batch+10000;}
  }
  std::vector<uint64_t> histogram(uint64_t(n)+1,0);uint64_t accesses=0,unique=0;
  for(auto c:counts){Require(c<=n,"invalid rerank count");if(c){++histogram[c];++unique;accesses+=c;}}
  const uint64_t selected=std::min(wanted,unique);std::vector<uint32_t> ids(selected);
  std::vector<uint64_t> cursor(histogram.size()),end(histogram.size());uint64_t cumulative=0;
  for(uint64_t c=n;c>0;--c){cursor[c]=cumulative;cumulative+=std::min(histogram[c],selected-cumulative);end[c]=cumulative;}
  for(uint64_t id=0;id<counts.size();++id){auto c=counts[id];if(c&&cursor[c]<end[c])ids[cursor[c]++]=id;}
  Write(root+"/rerank-counts.u32.ibin",counts,raw.rows,1);
  int fd=open((root+"/rerank-counts.u32.ibin").c_str(),O_RDONLY);
  Require(fd>=0&&fsync(fd)==0,"sync rerank counts");posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);close(fd);
  Write(path+".tmp",ids,ids.size(),1);std::filesystem::rename(path+".tmp",path);
  std::ofstream report(root+"/profile.json");report<<"{\"profile_queries\":"<<n<<",\"candidate_accesses\":"<<accesses
    <<",\"unique_candidates\":"<<unique<<",\"selected_rows\":"<<selected<<",\"wanted_rows\":"<<wanted
    <<",\"raw_vector_reads\":0,\"seconds\":"<<Seconds(started)<<"}\n";report.close();
  std::ofstream done(path+".signature.tmp");done<<signature;done.close();std::filesystem::rename(path+".signature.tmp",path+".signature");
  std::cout<<"[rerank-profile] complete unique="<<unique<<" selected="<<selected<<" accesses="<<accesses<<std::endl;return ids;
}


}
