#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "defines.hpp"

namespace ours {
// Optional trailer after the upstream SaqData. Old models remain readable.
// A is row-major output-by-input; all dimensions are retained, no centering.
class SaqPcaRotation {
 public:
  void LoadMatrix(const std::string& path, uint32_t dim) {
    std::ifstream f(path, std::ios::binary);
    uint32_t shape[2]; f.read(reinterpret_cast<char*>(shape), sizeof(shape));
    if (!f || shape[0]!=dim || shape[1]!=dim) throw std::runtime_error("Wrong SAQ PCA matrix dimensions");
    values_.resize(uint64_t(dim)*dim); dim_=dim;
    f.read(reinterpret_cast<char*>(values_.data()), values_.size()*sizeof(float));
    if (!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Incomplete SAQ PCA matrix");
  }
  void LoadTrailer(std::istream& f, uint32_t dim) {
    if (f.peek()==std::char_traits<char>::eof()) { f.clear(); return; }
    char magic[8]; uint32_t fields[2];
    f.read(magic,8); f.read(reinterpret_cast<char*>(fields),sizeof(fields));
    const bool centered=std::memcmp(magic,"SAQPCA02",8)==0;
    if (!f || (!centered && std::memcmp(magic,"SAQPCA01",8)) || fields[0]!=dim || fields[1]!=0)
      throw std::runtime_error("Unsupported SAQ PCA trailer");
    if(centered) {
      bias_.resize(dim);
      f.read(reinterpret_cast<char*>(bias_.data()),dim*sizeof(float));
    }
    dim_=dim; values_.resize(uint64_t(dim)*dim);
    f.read(reinterpret_cast<char*>(values_.data()),values_.size()*sizeof(float));
    if (!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Incomplete SAQ PCA trailer");
    f.clear();
  }
  void SaveTrailer(std::ostream& f) const {
    if (!enabled()) return;
    f.write(centered()?"SAQPCA02":"SAQPCA01",8); const uint32_t fields[2]={dim_,0};
    f.write(reinterpret_cast<const char*>(fields),sizeof(fields));
    if(centered()) f.write(reinterpret_cast<const char*>(bias_.data()),bias_.size()*sizeof(float));
    f.write(reinterpret_cast<const char*>(values_.data()),values_.size()*sizeof(float));
  }
  bool enabled() const { return !values_.empty(); }
  bool SameAs(const SaqPcaRotation& other) const { return dim_==other.dim_ && values_==other.values_ && bias_==other.bias_; }
  bool centered() const { return !bias_.empty(); }
  void LoadBias(const std::string& path,uint32_t dim) {
    std::ifstream f(path,std::ios::binary);uint32_t shape[2];f.read(reinterpret_cast<char*>(shape),8);
    if(!enabled() || dim!=dim_ || !f || shape[0]!=1 || shape[1]!=dim) throw std::runtime_error("Wrong PCA bias shape");
    bias_.resize(dim);f.read(reinterpret_cast<char*>(bias_.data()),dim*sizeof(float));
    if(!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Incomplete PCA bias");
  }
  saqlib::FloatVec ProjectedMean() const {
    saqlib::FloatVec result=saqlib::FloatVec::Zero(dim_);
    for(uint32_t i=0;i<bias_.size();++i) result[i]=-bias_[i];
    return result;
  }
  void Apply(const float* input, uint32_t dim, saqlib::FloatVec& output) const {
    ApplyRotation(input,dim,output);
    if(centered()) for(uint32_t i=0;i<dim;++i) output[i]+=bias_[i];
  }
  void ApplyRotation(const float* input, uint32_t dim, saqlib::FloatVec& output) const {
    output.resize(dim);
    if (!enabled()) { std::memcpy(output.data(),input,dim*sizeof(float)); return; }
    if (dim!=dim_) throw std::runtime_error("SAQ PCA input dimension mismatch");
    Eigen::Map<const saqlib::FloatVec> x(input,dim);
    Eigen::Map<const saqlib::FloatRowMat> a(values_.data(),dim,dim);
    output.noalias() = x * a.transpose();
  }
 private:
  uint32_t dim_=0;
  std::vector<float> values_;
  std::vector<float> bias_;
};
} // namespace ours
