// Preparation only: rank expanded graph nodes on held-out build queries.
// No official evaluation queries contribute to cache selection.
#pragma once

static void DurableFile(const std::string& path) {
  int fd=open(path.c_str(),O_RDONLY);Require(fd>=0&&fsync(fd)==0,"sync "+path);close(fd);
}

template<class Primary> static void PrepareAdjacencyCache(
 const Primary& primary,const DiskGraph& graph,const RawVectors& raw,const PrefixQueries& train,
 uint32_t n,uint32_t beam,uint32_t threads,uint64_t max_bytes,const std::string& root,
 const std::string& signature,const ours::JiOnlineIndex* ji) {
  std::filesystem::create_directories(root);
  std::ifstream marker(root+"/signature");std::string saved((std::istreambuf_iterator<char>(marker)),{});
  if(saved==signature&&std::filesystem::exists(root+"/records.bin")&&std::filesystem::exists(root+"/offsets.u64")) {
    std::cout<<"[adjacency-profile] reusing "<<root<<std::endl;return;
  }
  Require(graph.adjacency_cache==nullptr,"profile must use original graph");
  std::vector<uint32_t> counts(raw.rows,0);NodeCache empty;auto began=Clock::now();
  for(uint32_t begin=0;begin<n;begin+=8192){uint32_t batch=std::min<uint32_t>(8192,n-begin);
    Parallel(batch,threads,[&](uint32_t j){auto row=Search(primary,graph,raw,empty,train.Row(begin+j),beam,0,0,true,nullptr,0,ji);
      for(uint32_t id:row.expanded)__atomic_fetch_add(&counts[id],uint32_t{1},__ATOMIC_RELAXED);return Result{};});
    std::cout<<"[adjacency-profile] queries="<<begin+batch<<'/'<<n<<" elapsed_s="<<Seconds(began)<<std::endl;
  }
  std::vector<uint64_t> histogram(uint64_t(n)+1,0);uint64_t unique=0,visits=0;
  for(uint32_t count:counts){Require(count<=n,"invalid expansion count");if(count){++unique;visits+=count;++histogram[count];}}
  std::vector<uint32_t> ids(unique);std::vector<uint64_t> cursor(histogram.size());uint64_t sum=0;
  for(uint64_t count=n;count>0;--count){cursor[count]=sum;sum+=histogram[count];}
  for(uint64_t id=0;id<counts.size();++id)if(counts[id])ids[cursor[counts[id]]++]=id;
  uint64_t payload=0,selected=0;
  while(selected<ids.size()){
    uint32_t id=ids[selected];uint64_t bytes=graph.offsets[id+1]-graph.offsets[id];
    if(16+(selected+2)*8+payload+bytes+AdjacencyCache::Slots(selected+1)*8>max_bytes)break;
    payload+=bytes;++selected;
  }
  Require(selected>0,"empty adjacency cache");ids.resize(selected);ids.shrink_to_fit();
  Write(root+"/ranked-ids.ibin.tmp",ids,selected,1);DurableFile(root+"/ranked-ids.ibin.tmp");
  std::filesystem::rename(root+"/ranked-ids.ibin.tmp",root+"/ranked-ids.ibin");
  std::vector<uint64_t> starts(selected+1,0);
  std::fill(counts.begin(),counts.end(),UINT32_MAX);
  for(uint64_t row=0;row<selected;++row){uint32_t id=ids[row];counts[id]=row;starts[row+1]=starts[row]+graph.offsets[id+1]-graph.offsets[id];}
  const auto records=root+"/records.bin.tmp";int fd=open(records.c_str(),O_RDWR|O_CREAT|O_TRUNC,0644);
  Require(fd>=0&&ftruncate(fd,payload)==0,"create adjacency payload");
  void* target=mmap(nullptr,payload,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);Require(target!=MAP_FAILED,"map adjacency payload");
  Buffer window(64<<20),scratch(graph.ScratchBytes());uint64_t begin=UINT64_MAX,end=0,copied=0;
  for(uint64_t id=0;id<raw.rows;++id){uint32_t row=counts[id];if(row==UINT32_MAX)continue;
    uint64_t offset=graph.offsets[id],bytes=graph.offsets[id+1]-offset;
    if(!(offset>=begin&&offset+bytes<=end)){
      begin=offset/window.n*window.n;uint64_t size=std::min<uint64_t>(window.n,graph.file.bytes-begin);
      graph.file.Read(begin,size,window);end=begin+size;
    }
    const char* source=offset+bytes<=end?static_cast<const char*>(window.p)+(offset-begin):graph.file.Read(offset,bytes,scratch);
    memcpy(static_cast<char*>(target)+starts[row],source,bytes);++copied;
  }
  Require(copied==selected,"incomplete adjacency cache");Require(msync(target,payload,MS_SYNC)==0&&fsync(fd)==0,"sync adjacency payload");
  munmap(target,payload);close(fd);std::filesystem::rename(records,root+"/records.bin");
  {std::ofstream out(root+"/offsets.u64.tmp",std::ios::binary);uint64_t nodes=raw.rows;
    out.write((char*)&selected,8);out.write((char*)&nodes,8);out.write((char*)starts.data(),starts.size()*8);out.flush();Require(bool(out),"write adjacency offsets");}
  DurableFile(root+"/offsets.u64.tmp");std::filesystem::rename(root+"/offsets.u64.tmp",root+"/offsets.u64");
  {std::ofstream out(root+"/profile.json");out<<"{\"profile_queries\":"<<n<<",\"beam\":"<<beam<<",\"unique_expanded\":"<<unique
    <<",\"expansions\":"<<visits<<",\"selected_nodes\":"<<selected<<",\"record_bytes\":"<<payload<<",\"seconds\":"<<Seconds(began)<<"}\n";}
  {std::ofstream out(root+"/signature.tmp");out<<signature;out.flush();Require(bool(out),"write adjacency signature");}
  DurableFile(root+"/signature.tmp");std::filesystem::rename(root+"/signature.tmp",root+"/signature");
  std::cout<<"[adjacency-profile] complete rows="<<selected<<" record_bytes="<<payload<<" seconds="<<Seconds(began)<<std::endl;
}

static void LoadVectorCachePrefix(RerankVectorCache& cache,const std::vector<uint32_t>& ids,
 const RawVectors& raw,const std::string& path,const std::string& signature) {
  // A fresh experiment has ranked IDs but no materialized FP32 payload yet.
  // Build it with the same ordered IDs and atomic writer used by the original
  // vector-cache path. Existing payloads must still pass provenance checks.
  if(!std::filesystem::exists(path)&&!std::filesystem::exists(path+".signature")) {
    std::cout<<"[stage] creating FP32 vector cache, rows="<<ids.size()<<std::endl;
    cache.Load(ids,raw,path,signature);return;
  }
  std::ifstream marker(path+".signature");std::string saved((std::istreambuf_iterator<char>(marker)),{});
  Require(saved==signature,"vector cache source provenance mismatch");
  uint32_t rows=0,dim=0;{std::ifstream in(path,std::ios::binary);in.read((char*)&rows,4);in.read((char*)&dim,4);Require(bool(in),"vector cache header");}
  Require(dim==raw.dim&&rows>=ids.size()&&FileSize(path)==8+uint64_t(rows)*dim*4,"vector cache prefix shape");
  cache.rows=ids.size();cache.dim=dim;cache.slots.assign(raw.rows,-1);
  for(uint64_t row=0;row<ids.size();++row){Require(ids[row]<raw.rows&&cache.slots[ids[row]]==-1,"bad vector cache ID");cache.slots[ids[row]]=row;}
  cache.values=std::make_unique<Mapping>(path,8+cache.PayloadBytes());cache.values->Prefault();
}
