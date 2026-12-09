// Compact, immutable adjacency cache. Selection is by expansion frequency;
// the records preserve the original graph's neighbor order exactly.
// Included after Mapping in diskann_cache_benchmark_main.cpp.
#pragma once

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
