#include "storage_cache.h"
#include "primary_scorers.h"
using remora_storage::Mapping;
using remora_storage::Require;
#include "rabitqlib/quantization/pack_excode.hpp"
#include <omp.h>

struct CpuPrimary {
  std::unique_ptr<ours::GenericPrimaryIndex> generic;
  std::unique_ptr<remora_primary::RabitqPrimary> rabitq;
  std::unique_ptr<remora_primary::SaqPrimary> saq;
  std::unique_ptr<Mapping> auxiliary;
  remora_primary::RabitqHeader header{};
  uint64_t nodes=0;uint32_t raw_dim=0,dim=0;
  std::vector<std::pair<uint32_t,uint8_t>> locations;
  CpuPrimary(const char* kind,const char* model,const char* codes,const char* reconstruction) {
    std::string k(kind);
    if(k=="saq"){
      saq=std::make_unique<remora_primary::SaqPrimary>(model,codes);
      nodes=saq->nodes();raw_dim=saq->original_dim();dim=saq->scorer_dim();
      Require(reconstruction&&*reconstruction,"SAQ requires its validated exported reconstruction");
      auxiliary=std::make_unique<Mapping>(reconstruction);uint32_t n,d;
      memcpy(&n,auxiliary->p,4);memcpy(&d,static_cast<char*>(auxiliary->p)+4,4);
      Require(n==nodes&&d==dim&&auxiliary->bytes==8+nodes*dim*4,"SAQ reconstruction shape");
    }else if(k=="extended-rabitq"){
      rabitq=std::make_unique<remora_primary::RabitqPrimary>(codes,"faster");
      nodes=rabitq->nodes();raw_dim=rabitq->original_dim();dim=rabitq->scorer_dim();
      auxiliary=std::make_unique<Mapping>(codes);memcpy(&header,auxiliary->p,sizeof(header));
      uint32_t bits=header.total_bits-1;Require(bits>0&&bits<=7,"unsupported RaBitQ bits");
      locations.resize(dim*bits);std::vector<uint8_t> raw(dim),packed(dim*bits/8);
      for(uint32_t j=0;j<dim;++j)for(uint32_t bit=0;bit<bits;++bit){
        std::fill(raw.begin(),raw.end(),0);std::fill(packed.begin(),packed.end(),0);raw[j]=1U<<bit;
        rabitqlib::quant::rabitq_impl::ex_bits::packing_rabitqplus_code(raw.data(),packed.data(),dim,bits);
        uint32_t found=0;for(uint32_t b=0;b<packed.size();++b)if(packed[b]){locations[j*bits+bit]={b,packed[b]};++found;}
        Require(found==1,"RaBitQ official packing permutation");
      }
    }else{
      generic=std::make_unique<ours::GenericPrimaryIndex>(ours::GenericPrimaryIndex::Load(model,codes));
      nodes=generic->nodes();raw_dim=generic->original_dim();dim=generic->scorer_dim();
    }
  }
  void Basis(float* output,int threads) const {
#pragma omp parallel for num_threads(threads) schedule(static)
    for(uint32_t j=0;j<raw_dim;++j){std::vector<float> q(raw_dim,0);q[j]=1;
      if(generic){auto c=generic->Prepare(q.data(),raw_dim);memcpy(output+uint64_t(j)*dim,c.transformed.data(),dim*4);}
      else if(rabitq){auto c=rabitq->Prepare(q.data(),raw_dim);memcpy(output+uint64_t(j)*dim,rabitq->Transformed(c),dim*4);}
      else {auto c=saq->Prepare(q.data(),raw_dim);memcpy(output+uint64_t(j)*dim,saq->Transformed(c),dim*4);}
    }
  }
  void Decode(const uint32_t* ids,size_t count,float* output,int threads) const {
#pragma omp parallel for num_threads(threads) schedule(static)
    for(size_t i=0;i<count;++i){uint32_t id=ids[i];float* out=output+i*dim;
      if(generic)generic->Reconstruct(id,out,dim);
      else if(saq)memcpy(out,static_cast<const char*>(auxiliary->p)+8+uint64_t(id)*dim*4,dim*4);
      else {
        const char* bin=static_cast<const char*>(auxiliary->p)+sizeof(header)+header.rotator_bytes+uint64_t(id)*header.bin_bytes_per_vec;
        const char* ex=static_cast<const char*>(auxiliary->p)+sizeof(header)+header.rotator_bytes+nodes*header.bin_bytes_per_vec+uint64_t(id)*header.ex_bytes_per_vec;
        uint32_t bits=header.total_bits-1;rabitqlib::ConstExDataMap<float> stored(ex,dim,bits);
        float scale=-stored.f_rescale_ex(),center=(float(1U<<header.total_bits)-1)*.5f;
        for(uint32_t j=0;j<dim;++j){uint32_t low=0;uint64_t signs;
          memcpy(&signs,bin+(j/64)*8,8);uint32_t sign=(signs>>(63-j%64))&1;
          for(uint32_t bit=0;bit<bits;++bit){auto p=locations[j*bits+bit];if(uint8_t(ex[p.first])&p.second)low|=1U<<bit;}
          out[j]=scale*(float((sign<<bits)+low)-center);
        }
      }
    }
  }
  void Scores(const float* q,const uint32_t* ids,size_t count,float* out) const {
    if(generic){auto c=generic->Prepare(q,raw_dim);generic->ScoreBatch(c,ids,count,out);}
    else if(rabitq){auto c=rabitq->Prepare(q,raw_dim);rabitq->ScoreBatch(c,ids,count,out);}
    else {auto c=saq->Prepare(q,raw_dim);saq->ScoreBatch(c,ids,count,out);}
  }
};
extern "C" void* primary_cpu_open(const char* kind,const char* model,const char* codes,const char* reconstruction){
  try{return new CpuPrimary(kind,model,codes,reconstruction);}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return nullptr;}}
extern "C" void primary_cpu_close(void* p){delete static_cast<CpuPrimary*>(p);}
extern "C" void primary_cpu_info(void* p,uint64_t* output){auto& c=*static_cast<CpuPrimary*>(p);output[0]=c.nodes;output[1]=c.raw_dim;output[2]=c.dim;}
extern "C" void primary_cpu_basis(void* p,float* output,int threads){static_cast<CpuPrimary*>(p)->Basis(output,threads);}
extern "C" void primary_cpu_decode(void* p,const uint32_t* ids,size_t n,float* output,int threads){static_cast<CpuPrimary*>(p)->Decode(ids,n,output,threads);}
extern "C" void primary_cpu_scores(void* p,const float* query,const uint32_t* ids,size_t n,float* output){static_cast<CpuPrimary*>(p)->Scores(query,ids,n,output);}
