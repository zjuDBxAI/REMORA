#pragma once
#include "ours/ji_online.h"
#include "ours/generic_primary.h"
#include "ours/mapped_fbin.h"
#include "ours/rabitq_full_ip.h"
#include "ours/saq_pca.h"

#include <omp.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "efanna2e/parameters.h"
#include "index_bipartite.h"

#include "rabitqlib/index/estimator.hpp"
#include "rabitqlib/index/query.hpp"
#include "rabitqlib/quantization/data_layout.hpp"
#include "rabitqlib/quantization/pack_excode.hpp"
#include "rabitqlib/quantization/rabitq.hpp"
#include "rabitqlib/utils/rotator.hpp"

#include "quantization/saq_data.hpp"
#include "quantization/saq_estimator.hpp"
#include "quantization/saq_quantizer.hpp"
#include "quantization/single_data.hpp"
#include "utils/code_helper.hpp"

namespace {

using Clock = std::chrono::steady_clock;

class Mapping {
 public:
  explicit Mapping(const std::string &path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open: " + path);
    struct stat status {};
    if (fstat(fd_, &status) != 0 || status.st_size <= 0)
      throw std::runtime_error("cannot stat or empty file: " + path);
    size_ = static_cast<size_t>(status.st_size);
    data_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (data_ == MAP_FAILED) {
      data_ = nullptr;
      throw std::runtime_error("cannot mmap: " + path);
    }
  }
  ~Mapping() {
    if (data_) munmap(data_, size_);
    if (fd_ >= 0) close(fd_);
  }
  Mapping(const Mapping &) = delete;
  Mapping &operator=(const Mapping &) = delete;
  const void *data() const { return data_; }
  size_t size() const { return size_; }

 private:
  int fd_ = -1;
  void *data_ = nullptr;
  size_t size_ = 0;
};

#pragma pack(push, 1)
struct RabitqHeader {
  char magic[8];
  uint32_t version;
  uint32_t metric_type;
  uint32_t rotator_type;
  uint32_t total_bits;
  uint64_t num_points;
  uint64_t dim;
  uint64_t padded_dim;
  uint64_t bin_bytes_per_vec;
  uint64_t ex_bytes_per_vec;
  uint64_t rotator_bytes;
};

struct SaqCodeHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint64_t rows;
  uint64_t record_bytes;
  uint64_t model_bytes;
  uint64_t reserved[3];
};
#pragma pack(pop)
static_assert(sizeof(RabitqHeader) == 72);
static_assert(sizeof(SaqCodeHeader) == 64);

struct BitLocation {
  uint32_t byte = 0;
  uint8_t mask = 0;
};

template <class Pack>
std::vector<BitLocation> BuildBitLocations(uint32_t dim, uint32_t bits,
                                           size_t packed_bytes, Pack pack) {
  std::vector<BitLocation> result(static_cast<size_t>(dim) * bits);
  if (bits == 0) return result;
  std::vector<uint16_t> raw(dim, 0);
  std::vector<uint8_t> packed(packed_bytes, 0);
  for (uint32_t coordinate = 0; coordinate < dim; ++coordinate) {
    for (uint32_t bit = 0; bit < bits; ++bit) {
      std::fill(raw.begin(), raw.end(), 0);
      std::fill(packed.begin(), packed.end(), 0);
      raw[coordinate] = static_cast<uint16_t>(1U << bit);
      pack(raw.data(), packed.data());
      BitLocation location;
      uint32_t found = 0;
      for (uint32_t byte = 0; byte < packed.size(); ++byte) {
        const uint8_t value = packed[byte];
        for (uint32_t packed_bit = 0; packed_bit < 8; ++packed_bit) {
          const uint8_t mask = static_cast<uint8_t>(1U << packed_bit);
          if (value & mask) {
            location = BitLocation{byte, mask};
            ++found;
          }
        }
      }
      if (found != 1)
        throw std::runtime_error("compressed code layout is not a bit permutation");
      result[static_cast<size_t>(coordinate) * bits + bit] = location;
    }
  }
  return result;
}

uint32_t DecodeBits(const uint8_t *packed,
                    const std::vector<BitLocation> &locations,
                    uint32_t coordinate, uint32_t bits) {
  uint32_t value = 0;
  for (uint32_t bit = 0; bit < bits; ++bit) {
    const BitLocation location =
        locations[static_cast<size_t>(coordinate) * bits + bit];
    if (packed[location.byte] & location.mask) value |= 1U << bit;
  }
  return value;
}

class RabitqPrimary {
 public:
  struct QueryContext {
    std::vector<float> transformed;
    ours::RabitqFullIpContext query;
    QueryContext() = default;
    QueryContext(QueryContext &&) = default;
    QueryContext &operator=(QueryContext &&) = default;
    QueryContext(const QueryContext &) = delete;
    QueryContext &operator=(const QueryContext &) = delete;
  };
  using PairContext = ours::RabitqFullIpContext;
  static constexpr size_t kAnchorCacheEntries = 64;
  struct Scratch {
    struct Anchor {
      uint32_t id = std::numeric_limits<uint32_t>::max();
      std::vector<float> values;
      PairContext query;
    };
    std::array<Anchor, kAnchorCacheEntries> anchors;
    uint64_t cache_hits = 0, cache_misses = 0;
  };

  RabitqPrimary(const std::string &path, const std::string &config_name)
      : mapping_(path) {
    if (mapping_.size() < sizeof(header_))
      throw std::runtime_error("truncated RaBitQ file");
    std::memcpy(&header_, mapping_.data(), sizeof(header_));
    if (std::memcmp(header_.magic, "RBQROAR1", 8) != 0 ||
        header_.version != 1 || header_.metric_type != rabitqlib::METRIC_IP ||
        header_.total_bits < 2 || header_.total_bits > 9)
      throw std::runtime_error("unsupported Extended-RaBitQ file");
    const uint64_t expected = sizeof(header_) + header_.rotator_bytes +
                              header_.num_points *
                                  (header_.bin_bytes_per_vec +
                                   header_.ex_bytes_per_vec);
    if (mapping_.size() != expected)
      throw std::runtime_error("RaBitQ file-size mismatch");
    rotator_.reset(rabitqlib::choose_rotator<float>(
        header_.dim,
        static_cast<rabitqlib::RotatorType>(header_.rotator_type),
        header_.padded_dim));
    rotator_->load(static_cast<const char *>(mapping_.data()) + sizeof(header_));
    bin_begin_ = static_cast<const char *>(mapping_.data()) + sizeof(header_) +
                 header_.rotator_bytes;
    ex_begin_ = bin_begin_ + header_.num_points * header_.bin_bytes_per_vec;
    ex_bits_ = header_.total_bits - 1;
    config_ = config_name == "faster"
                  ? rabitqlib::quant::faster_config(header_.padded_dim,
                                                    header_.total_bits)
                  : rabitqlib::quant::RabitqConfig();
    if (config_name != "faster" && config_name != "exact")
      throw std::invalid_argument("rabitq-config must be faster or exact");
    ip_func_ = rabitqlib::select_excode_ipfunc(ex_bits_);
    const size_t packed_bytes = header_.padded_dim * ex_bits_ / 8;
    ex_locations_ = BuildBitLocations(
        static_cast<uint32_t>(header_.padded_dim),
        static_cast<uint32_t>(ex_bits_), packed_bytes,
        [&](const uint16_t *raw16, uint8_t *packed) {
          std::vector<uint8_t> raw(header_.padded_dim);
          for (uint32_t i = 0; i < header_.padded_dim; ++i)
            raw[i] = static_cast<uint8_t>(raw16[i]);
          rabitqlib::quant::rabitq_impl::ex_bits::packing_rabitqplus_code(
              raw.data(), packed, header_.padded_dim, ex_bits_);
        });
  }

  uint64_t nodes() const { return header_.num_points; }
  uint32_t original_dim() const { return static_cast<uint32_t>(header_.dim); }
  uint32_t scorer_dim() const {
    return static_cast<uint32_t>(header_.padded_dim);
  }
  uint64_t storage_bytes() const { return mapping_.size(); }
  Scratch MakeScratch() const { return Scratch{}; }

  QueryContext Prepare(const float *query, uint32_t dim) const {
    if (dim != original_dim())
      throw std::invalid_argument("RaBitQ query dimension mismatch");
    std::vector<float> transformed(scorer_dim());
    rotator_->rotate(query, transformed.data());
    return PrepareTransformed(std::move(transformed));
  }
  PairContext PreparePair(const float *query) const {
    return PairContext(query, scorer_dim(), ex_bits_);
  }
  PairContext PrepareCachedPair(uint32_t id, Scratch &scratch) const {
    // Per-thread, bounded cache of immutable primary reconstructions. The
    // view is consumed by the current prepared-anchor operation; replacing a
    // slot never changes any code or graph edge. JI combined anchors bypass it.
    auto &anchor = scratch.anchors[(id ^ (id >> 16)) & (kAnchorCacheEntries - 1)];
    if (anchor.id != id) {
      anchor.values.resize(scorer_dim());
      Reconstruct(id, anchor.values.data(), scratch);
      anchor.query = PreparePair(anchor.values.data());
      anchor.id = id;
      ++scratch.cache_misses;
    } else {
      ++scratch.cache_hits;
    }
    return anchor.query;
  }
  const float *Transformed(const QueryContext &context) const {
    return context.transformed.data();
  }
  float Score(const QueryContext &context, uint32_t id) const {
    return context.query.Score(Bin(id), Ex(id), ip_func_, scorer_dim(), ex_bits_);
  }
  void ScoreBatch(const QueryContext &context, const uint32_t *ids,
                  size_t count, float *scores) const {
    for (size_t i = 0; i < count; ++i) scores[i] = Score(context, ids[i]);
  }
  float PairScore(PairContext &context, Scratch &, uint32_t id) const {
    return context.Score(Bin(id), Ex(id), ip_func_, scorer_dim(), ex_bits_);
  }
  void PairScoreBatch(PairContext &context, Scratch &scratch,
                      const uint32_t *ids, size_t count, float *scores) const {
    for (size_t i = 0; i < count; ++i)
      scores[i] = PairScore(context, scratch, ids[i]);
  }
  void Reconstruct(uint32_t id, float *output, Scratch &) const {
    if (id >= nodes()) throw std::out_of_range("RaBitQ node id");
    auto bin = rabitqlib::ConstBinDataMap<float>(Bin(id), scorer_dim());
    auto ex = rabitqlib::ConstExDataMap<float>(Ex(id), scorer_dim(), ex_bits_);
    const uint64_t *sign = bin.bin_code();
    const uint8_t *extra = ex.ex_code();
    const float scale = -ex.f_rescale_ex();
    const uint32_t sign_bit = 1U << ex_bits_;
    const float center = -static_cast<float>(sign_bit) + 0.5f;
    for (uint32_t coordinate = 0; coordinate < scorer_dim(); ++coordinate) {
      const uint32_t positive =
          (sign[coordinate / 64] &
           (uint64_t{1} << (63U - coordinate % 64U)))
              ? 1U
              : 0U;
      const uint32_t low = DecodeBits(extra, ex_locations_, coordinate,
                                      static_cast<uint32_t>(ex_bits_));
      output[coordinate] =
          scale * (static_cast<float>(low + positive * sign_bit) + center);
    }
  }

 private:
  QueryContext PrepareTransformed(std::vector<float> transformed) const {
    QueryContext result;
    result.transformed = std::move(transformed);
    result.query = PairContext(result.transformed.data(), scorer_dim(), ex_bits_);
    return result;
  }
  const char *Bin(uint32_t id) const {
    return bin_begin_ + static_cast<uint64_t>(id) * header_.bin_bytes_per_vec;
  }
  const char *Ex(uint32_t id) const {
    return ex_begin_ + static_cast<uint64_t>(id) * header_.ex_bytes_per_vec;
  }

  Mapping mapping_;
  RabitqHeader header_{};
  std::unique_ptr<rabitqlib::Rotator<float>> rotator_;
  const char *bin_begin_ = nullptr;
  const char *ex_begin_ = nullptr;
  size_t ex_bits_ = 0;
  rabitqlib::quant::RabitqConfig config_;
  decltype(rabitqlib::select_excode_ipfunc(1)) ip_func_;
  std::vector<BitLocation> ex_locations_;
};

struct AlignedFree {
  void operator()(uint8_t *value) const { std::free(value); }
};

class SaqPrimary {
 public:
  struct Scratch {
    saqlib::SaqSingleDataWrapper wrapper;
    std::unique_ptr<uint8_t, AlignedFree> memory;
    std::array<uint32_t,64> anchor_ids;
    std::vector<float> decoded_anchors;
    std::array<uint64_t,4096> pair_keys;
    std::array<float,4096> pair_scores;
    uint64_t cache_hits=0,cache_misses=0,pair_hits=0,pair_misses=0;
    // Lazily allocated: official query scoring never needs this cache.
    std::array<uint32_t,4096> candidate_ids;
    std::vector<uint8_t> candidate_codes;
    std::vector<float> candidate_scales;
    std::vector<uint8_t> decode_codes;
    uint64_t candidate_hits=0,candidate_misses=0,simd_decodes=0;
    Scratch(const saqlib::SaqData &data, size_t bytes)
        : wrapper(data.quant_plan) {
      void *raw = nullptr;
      if (posix_memalign(&raw, 64, ((bytes + 63) / 64) * 64) != 0)
        throw std::bad_alloc();
      memory.reset(static_cast<uint8_t *>(raw));
      std::memset(memory.get(),0,((bytes+63)/64)*64);
      wrapper.set_memory_base(memory.get());
      anchor_ids.fill(UINT32_MAX); pair_keys.fill(UINT64_MAX);
      candidate_ids.fill(UINT32_MAX);
      decoded_anchors.resize(64*data.data_variance.cols());
      decode_codes.resize(data.data_variance.cols());
    }
    Scratch(Scratch &&) = default;
    Scratch &operator=(Scratch &&) = default;
    Scratch(const Scratch &) = delete;
    Scratch &operator=(const Scratch &) = delete;
  };
  struct QueryContext {
    saqlib::FloatVec original;
    saqlib::FloatVec transformed;
    Scratch scratch;
    std::unique_ptr<saqlib::SaqSingleEstimator<saqlib::DistType::IP>> estimator;
    float mean_score=0;
    QueryContext(const saqlib::SaqData &data, const ours::SaqPcaRotation &pca, const saqlib::FloatVec &mean, const float *query, uint32_t dim,
                 size_t bytes)
        : original(dim), scratch(data, bytes) {
      pca.ApplyRotation(query,dim,original);
      saqlib::SAQuantizerSingle transformer(&data);
      transformer.transform(original, &transformed);
      if(pca.centered()) mean_score=transformed.dot(mean);
      saqlib::SearcherConfig config;
      config.dist_type = saqlib::DistType::IP;
      estimator =
          std::make_unique<saqlib::SaqSingleEstimator<saqlib::DistType::IP>>(
              data, config, original);
    }
  };
  struct PairContext {
    const float *transformed=nullptr;
    uint32_t anchor_id=UINT32_MAX;
    float mean_score=0;
#ifdef REMORA_SAQ_LEGACY_PAIRS
    std::vector<float> owned;
    PairContext(const float *query,uint32_t dim,uint32_t id=UINT32_MAX,float correction=0)
        :anchor_id(id),mean_score(correction),owned(query,query+dim) { transformed=owned.data(); }
#else
    PairContext(const float *query,uint32_t,uint32_t id=UINT32_MAX,float correction=0):transformed(query),anchor_id(id),mean_score(correction) {}
#endif
  };

  SaqPrimary(const std::string &model_path, const std::string &codes_path)
      : codes_(codes_path) {
    std::ifstream input(model_path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open SAQ model: " + model_path);
    data_.load(input); pca_.LoadTrailer(input,data_.num_dim);
    if(pca_.centered()) {
      saqlib::SAQuantizerSingle transformer(&data_);
      transformer.transform(pca_.ProjectedMean(),&scorer_mean_);
    }
    if (codes_.size() < sizeof(header_))
      throw std::runtime_error("truncated SAQ codes");
    std::memcpy(&header_, codes_.data(), sizeof(header_));
    if (std::memcmp(header_.magic, "SAQCODE1", 8) != 0 ||
        header_.version != 1 || header_.header_bytes != sizeof(SaqCodeHeader) ||
        header_.record_bytes == 0 ||
        header_.model_bytes != std::filesystem::file_size(model_path) ||
        codes_.size() != sizeof(SaqCodeHeader) +
                             header_.rows * header_.record_bytes)
      throw std::runtime_error("invalid SAQ code file");
    code_begin_ = static_cast<const uint8_t *>(codes_.data()) + sizeof(header_);
    uint32_t offset = 0;
    for (const auto &plan : data_.quant_plan) {
      Segment segment;
      segment.dim = static_cast<uint32_t>(plan.first);
      segment.bits = static_cast<uint32_t>(plan.second);
      segment.offset = offset;
      if (segment.bits > 1) {
        const uint32_t low_bits = segment.bits - 1;
        const size_t packed_bytes =
            static_cast<size_t>(segment.dim) * low_bits / 8;
        auto pack = saqlib::utils::get_compacted_code16_func(low_bits);
        segment.low_locations = BuildBitLocations(
            segment.dim, low_bits, packed_bytes,
            [=](const uint16_t *raw, uint8_t *packed) {
              pack(packed, raw, segment.dim);
            });
      }
      if(segment.bits!=0 && (segment.bits!=4 || segment.dim%64!=0))
        fast_four_bit_=false;
      segments_.push_back(std::move(segment));
      offset += static_cast<uint32_t>(plan.first);
    }
    if (offset != scorer_dim())
      throw std::runtime_error("SAQ segment dimensions do not match scorer dim");
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__) || defined(REMORA_SAQ_LEGACY_PAIRS) || defined(REMORA_SAQ_PREVIOUS_PATH)
    fast_four_bit_=false;
#endif
    if(fast_four_bit_) {
      // Derive immutable offsets from the official wrapper once. Scoring
      // reads native packed fields directly, without copying record padding.
      Scratch layout_scratch(data_,header_.record_bytes);
      for(uint32_t index=0;index<segments_.size();++index) {
        auto &layout=segments_[index];
        if(!layout.bits) continue;
        const auto &segment=layout_scratch.wrapper.get_segment(index);
        layout.short_offset=segment.short_code()-layout_scratch.memory.get();
        layout.long_offset=segment.long_code()-layout_scratch.memory.get();
        layout.scale_offset=reinterpret_cast<const uint8_t *>(&segment.long_factor().rescale)-layout_scratch.memory.get();
      }
    }
  }

  uint64_t nodes() const { return header_.rows; }
  uint32_t original_dim() const { return static_cast<uint32_t>(data_.num_dim); }
  uint32_t scorer_dim() const {
    return static_cast<uint32_t>(data_.data_variance.cols());
  }
  uint64_t storage_bytes() const { return codes_.size(); }
  Scratch MakeScratch() const { return Scratch(data_, header_.record_bytes); }
  bool FourBitFastPathEnabled() const { return fast_four_bit_; }
  QueryContext Prepare(const float *query, uint32_t dim) const {
    if (dim != original_dim())
      throw std::invalid_argument("SAQ query dimension mismatch");
    return QueryContext(data_, pca_, scorer_mean_, query, dim, header_.record_bytes);
  }
  PairContext PreparePair(const float *query) const {
    return PairContext(query,scorer_dim(),UINT32_MAX,MeanScore(query));
  }
  PairContext PrepareCachedPair(uint32_t id,Scratch &scratch) const {
    const uint32_t slot=(id^(id>>16))&63;
    float *decoded=scratch.decoded_anchors.data()+uint64_t(slot)*scorer_dim();
    if (scratch.anchor_ids[slot]!=id) {
      Reconstruct(id,decoded,scratch);scratch.anchor_ids[slot]=id;++scratch.cache_misses;
    } else ++scratch.cache_hits;
    return PairContext(decoded,scorer_dim(),id,MeanScore(decoded));
  }
  const float *Transformed(const QueryContext &context) const {
    return context.transformed.data();
  }
  float Score(QueryContext &context, uint32_t id) const {
    Load(id, context.scratch);
    const float score=context.estimator->compAccurateDist(context.scratch.wrapper);
    return pca_.centered()?score+context.mean_score:score;
  }
  void ScoreBatch(QueryContext &context, const uint32_t *ids, size_t count,
                  float *scores) const {
    for (size_t i = 0; i < count; ++i) scores[i] = Score(context, ids[i]);
  }
  float PairScore(PairContext &context, Scratch &scratch, uint32_t id) const {
#ifndef REMORA_SAQ_LEGACY_PAIRS
    if(context.anchor_id!=UINT32_MAX) {
      const uint64_t key=(uint64_t(context.anchor_id)<<32)|id;
      const uint32_t slot=((key^(key>>32))*11400714819323198485ULL)>>52;
      if(scratch.pair_keys[slot]==key) { ++scratch.pair_hits;return scratch.pair_scores[slot]; }
      const float centered_score=ScoreCandidate(context.transformed,id,scratch);
      const float score=pca_.centered()?centered_score+context.mean_score:centered_score;
      scratch.pair_keys[slot]=key;scratch.pair_scores[slot]=score;++scratch.pair_misses;return score;
    }
#endif
    const float score=ScoreCandidate(context.transformed,id,scratch);
    return pca_.centered()?score+context.mean_score:score;
  }
  void PairScoreBatch(PairContext &context, Scratch &scratch,
                      const uint32_t *ids, size_t count, float *scores) const {
    for (size_t i = 0; i < count; ++i) {
      if(fast_four_bit_ && i+4<count && ids[i+4]<nodes()) {
        const uint8_t *record=code_begin_+uint64_t(ids[i+4])*header_.record_bytes;
        for(const auto &layout:segments_) if(layout.bits) {
          _mm_prefetch(reinterpret_cast<const char *>(record+layout.short_offset),_MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char *>(record+layout.long_offset),_MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char *>(record+layout.scale_offset),_MM_HINT_T0);
        }
      }
      scores[i] = PairScore(context, scratch, ids[i]);
    }
  }
  void Reconstruct(uint32_t id, float *output, Scratch &scratch) const {
    std::fill(output, output + scorer_dim(), 0.0f);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if(fast_four_bit_) {
      if(id>=nodes()) throw std::out_of_range("SAQ node id");
      const uint8_t *record=code_begin_+uint64_t(id)*header_.record_bytes;
      for(uint32_t index=0;index<segments_.size();++index) {
        const auto &layout=segments_[index];
        if(!layout.bits) continue;
        DecodeFourBit(layout,record+layout.short_offset,record+layout.long_offset,scratch.decode_codes.data()+layout.offset);
        float rescale;
        std::memcpy(&rescale,record+layout.scale_offset,sizeof(rescale));
        const __m512 scale=_mm512_set1_ps(rescale);
        for(uint32_t d=0;d<layout.dim;d+=16) {
          const __m512 norm=NormalizedFourBit(scratch.decode_codes.data()+layout.offset+d);
          _mm512_storeu_ps(output+layout.offset+d,_mm512_mul_ps(scale,norm));
        }
      }
      ++scratch.simd_decodes;
      AddMean(output);
      return;
    }
#endif
    Load(id, scratch);
    Decode(nullptr, output, scratch);
    AddMean(output);
  }

 private:
  float MeanScore(const float *query) const {
    if(!pca_.centered()) return 0;
    return Eigen::Map<const saqlib::FloatVec>(query,scorer_dim()).dot(scorer_mean_);
  }
  void AddMean(float *output) const {
    if(pca_.centered()) for(uint32_t d=0;d<scorer_dim();++d) output[d]+=scorer_mean_[d];
  }
  struct Segment {
    uint32_t dim = 0;
    uint32_t bits = 0;
    uint32_t offset = 0;
    size_t short_offset=0,long_offset=0,scale_offset=0;
    std::vector<BitLocation> low_locations;
  };
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
  static void DecodeFourBit(const Segment &layout,const uint8_t *short_code,
                            const uint8_t *long_code,uint8_t *out) {
    const __m128i low_mask=_mm_set1_epi8(3),top_mask=_mm_set1_epi8(4);
    for(uint32_t d=0;d<layout.dim;d+=64) {
      const uint8_t *packed=long_code+uint64_t(d)*3/8;
      const __m128i compact=_mm_loadu_si128(reinterpret_cast<const __m128i *>(packed));
      uint64_t top,sign;
      std::memcpy(&top,packed+16,sizeof(top));
      std::memcpy(&sign,short_code+d/8,sizeof(sign));
      sign=saqlib::utils::reverse_bits_u64(sign);
      const __m128i upper[4]={
        _mm_and_si128(_mm_set_epi64x(top<<1,top<<2),top_mask),
        _mm_and_si128(_mm_set_epi64x(top>>1,top),top_mask),
        _mm_and_si128(_mm_set_epi64x(top>>3,top>>2),top_mask),
        _mm_and_si128(_mm_set_epi64x(top>>5,top>>4),top_mask)};
      const __m128i lower[4]={
        _mm_and_si128(compact,low_mask),
        _mm_and_si128(_mm_srli_epi16(compact,2),low_mask),
        _mm_and_si128(_mm_srli_epi16(compact,4),low_mask),
        _mm_and_si128(_mm_srli_epi16(compact,6),low_mask)};
      for(uint32_t lane=0;lane<4;++lane) {
        const __m128i high=_mm_maskz_set1_epi8(static_cast<__mmask16>(sign>>(lane*16)),8);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out+d+lane*16),
                        _mm_or_si128(_mm_or_si128(lower[lane],upper[lane]),high));
      }
    }
  }
  static __m512 NormalizedFourBit(const uint8_t *codes) {
    const __m512i values=_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
    // All sixteen results are exactly representable in FP32.
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(values),_mm512_set1_ps(0.125f),_mm512_set1_ps(-0.9375f));
  }
  uint32_t CandidateSlot(uint32_t id) const {
    return (uint64_t(id)*11400714819323198485ULL)>>52;
  }
  const uint8_t *CachedCandidate(uint32_t id,Scratch &scratch) const {
    if(id>=nodes()) throw std::out_of_range("SAQ node id");
    if(scratch.candidate_codes.empty()) {
      scratch.candidate_codes.resize(4096*scorer_dim());
      scratch.candidate_scales.resize(4096*segments_.size());
    }
    const uint32_t slot=CandidateSlot(id);
    uint8_t *decoded=scratch.candidate_codes.data()+uint64_t(slot)*scorer_dim();
    if(scratch.candidate_ids[slot]==id) { ++scratch.candidate_hits;return decoded; }
    const uint8_t *record=code_begin_+uint64_t(id)*header_.record_bytes;
    float *scales=scratch.candidate_scales.data()+uint64_t(slot)*segments_.size();
    for(uint32_t index=0;index<segments_.size();++index) {
      const auto &layout=segments_[index];
      if(!layout.bits) continue;
      DecodeFourBit(layout,record+layout.short_offset,record+layout.long_offset,decoded+layout.offset);
      std::memcpy(scales+index,record+layout.scale_offset,sizeof(float));
    }
    scratch.candidate_ids[slot]=id;++scratch.candidate_misses;++scratch.simd_decodes;
    return decoded;
  }
  float FourBitScore(const float *query,uint32_t id,Scratch &scratch) const {
    const uint8_t *codes=CachedCandidate(id,scratch);
    const float *scales=scratch.candidate_scales.data()+uint64_t(CandidateSlot(id))*segments_.size();
    __m512 sum0=_mm512_setzero_ps(),sum1=sum0,sum2=sum0,sum3=sum0;
    for(uint32_t index=0;index<segments_.size();++index) {
      const auto &layout=segments_[index];
      if(!layout.bits) continue;
      const __m512 scale=_mm512_set1_ps(scales[index]);
      for(uint32_t d=0;d<layout.dim;d+=64) {
        const float *q=query+layout.offset+d;
        const uint8_t *c=codes+layout.offset+d;
        sum0=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(q),scale),NormalizedFourBit(c),sum0);
        sum1=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(q+16),scale),NormalizedFourBit(c+16),sum1);
        sum2=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(q+32),scale),NormalizedFourBit(c+32),sum2);
        sum3=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(q+48),scale),NormalizedFourBit(c+48),sum3);
      }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sum0,sum1),_mm512_add_ps(sum2,sum3)));
  }
#endif
  float ScoreCandidate(const float *query,uint32_t id,Scratch &scratch) const {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if(fast_four_bit_) return FourBitScore(query,id,scratch);
#endif
    Load(id,scratch);return DotDecoded(query,scratch);
  }
  void Load(uint32_t id, Scratch &scratch) const {
    if (id >= nodes()) throw std::out_of_range("SAQ node id");
    std::memcpy(scratch.memory.get(),
                code_begin_ + static_cast<uint64_t>(id) * header_.record_bytes,
                header_.record_bytes);
  }
  static uint32_t DecodeShort(const uint8_t *packed, uint32_t coordinate) {
    const uint32_t raw_byte = coordinate / 8;
    const uint32_t stored_byte = raw_byte + 7U - 2U * (raw_byte % 8U);
    return (packed[stored_byte] & (0x80U >> (coordinate % 8U))) ? 1U : 0U;
  }
  float Decode(const float *query, float *output, const Scratch &scratch) const {
    float score = 0.0f;
    for (uint32_t index = 0; index < segments_.size(); ++index) {
      const Segment &layout = segments_[index];
      const auto &segment = scratch.wrapper.get_segment(index);
      if (layout.bits == 0) continue;
      const uint32_t low_bits = layout.bits - 1;
      const uint32_t sign_bit = 1U << low_bits;
      const float delta = 2.0f / static_cast<float>(1U << layout.bits);
      const float scale = segment.long_factor().rescale;
      for (uint32_t coordinate = 0; coordinate < layout.dim; ++coordinate) {
        const uint32_t low = low_bits == 0
                                 ? 0U
                                 : DecodeBits(segment.long_code(),
                                              layout.low_locations, coordinate,
                                              low_bits);
        const uint32_t code =
            low + DecodeShort(segment.short_code(), coordinate) * sign_bit;
        const float value =
            scale * ((static_cast<float>(code) + 0.5f) * delta - 1.0f);
        if (output) output[layout.offset + coordinate] = value;
        if (query) score += query[layout.offset + coordinate] * value;
      }
    }
    return score;
  }
  float DotDecoded(const float *query, const Scratch &scratch) const {
    return Decode(query, nullptr, scratch);
  }

  saqlib::SaqData data_;
  ours::SaqPcaRotation pca_;
  saqlib::FloatVec scorer_mean_;
  Mapping codes_;
  SaqCodeHeader header_{};
  const uint8_t *code_begin_ = nullptr;
  std::vector<Segment> segments_;
  bool fast_four_bit_=true;
};

class GenericPrimary {
 public:
  using QueryContext = ours::GenericPrimaryIndex::QueryContext;
  struct PairContext {
    QueryContext owned;
    const QueryContext *cached = nullptr;
    uint32_t anchor_id = UINT32_MAX;
    const QueryContext &Values() const { return cached ? *cached : owned; }
  };
  struct Scratch {
    std::vector<float> reconstruction;
    std::vector<QueryContext> affine_anchors;
    std::array<uint32_t, 64> anchor_ids;
    std::vector<uint64_t> pair_keys;
    std::vector<float> pair_scores;
    uint64_t cache_hits = 0, cache_misses = 0;
    uint64_t pair_hits = 0, pair_misses = 0;
    explicit Scratch(uint32_t dim = 0, bool affine = false)
        : reconstruction(dim), affine_anchors(affine ? 64 : 0),
          pair_keys(affine ? 4096 : 0, UINT64_MAX),
          pair_scores(affine ? 4096 : 0) {
      anchor_ids.fill(UINT32_MAX);
    }
  };

  GenericPrimary(const std::string &model_path, const std::string &codes_path)
      : index_(ours::GenericPrimaryIndex::Load(model_path, codes_path)) {}
  uint64_t nodes() const { return index_.nodes(); }
  uint32_t original_dim() const { return index_.original_dim(); }
  uint32_t scorer_dim() const { return index_.scorer_dim(); }
  uint64_t storage_bytes() const { return index_.storage_bytes(); }
  bool AffinePairCacheEnabled() const {
    return index_.encoding() != ours::GenericPrimaryIndex::Encoding::kCodebook8;
  }
  Scratch MakeScratch() const { return Scratch(scorer_dim(), AffinePairCacheEnabled()); }
  QueryContext PrepareQuery(const float *query, uint32_t dim) const {
    return index_.Prepare(query, dim);
  }
  QueryContext Prepare(const float *query, uint32_t dim) const {
    return index_.Prepare(query, dim);
  }
  PairContext PreparePair(const float *query) const {
    PairContext result;
    result.owned = index_.PrepareTransformed(query, scorer_dim());
    return result;
  }
  PairContext PrepareCachedPair(uint32_t id, Scratch &scratch) const {
    const uint32_t slot = (id ^ (id >> 16)) & 63;
    if (scratch.anchor_ids[slot] != id) {
      index_.Reconstruct(id, scratch.reconstruction.data(), scorer_dim());
      scratch.affine_anchors[slot] =
          index_.PrepareTransformed(scratch.reconstruction.data(), scorer_dim());
      scratch.anchor_ids[slot] = id;
      ++scratch.cache_misses;
    } else {
      ++scratch.cache_hits;
    }
    PairContext result;
    result.cached = &scratch.affine_anchors[slot];
    result.anchor_id = id;
    return result;
  }
  void PrepareBasePairAnchor(uint32_t anchor, PairContext &context) const {
    context.cached = nullptr;
    context.anchor_id = UINT32_MAX;
    index_.PrepareBasePairAnchor(anchor, context.owned);
  }
  const float *Transformed(const QueryContext &context) const {
    return context.transformed.data();
  }
  float Score(QueryContext &context, uint32_t id) const {
    return index_.Score(context, id);
  }
  void ScoreBatch(QueryContext &context, const uint32_t *ids, size_t count,
                  float *scores) const {
    index_.ScoreBatch(context, ids, count, scores);
  }
  float PairScore(PairContext &context, Scratch &scratch, uint32_t id) const {
    // Cache the ordered pair: affine FP32 rounding need not be symmetric.
    // Batch scores keep their existing SIMD path and never populate this
    // scalar cache, so different scalar/batch accumulation orders cannot mix.
    if (context.anchor_id != UINT32_MAX) {
      const uint64_t key = (uint64_t(context.anchor_id) << 32) | id;
      const uint32_t slot = ((key ^ (key >> 33)) * 11400714819323198485ULL) >> 52;
      if (scratch.pair_keys[slot] == key) {
        ++scratch.pair_hits;
        return scratch.pair_scores[slot];
      }
      const float score = index_.Score(context.Values(), id);
      scratch.pair_keys[slot] = key;
      scratch.pair_scores[slot] = score;
      ++scratch.pair_misses;
      return score;
    }
    return index_.Score(context.Values(), id);
  }
  void PairScoreBatch(PairContext &context, Scratch &, const uint32_t *ids,
                      size_t count, float *scores) const {
    index_.ScoreBatch(context.Values(), ids, count, scores);
  }
  void Reconstruct(uint32_t id, float *output, Scratch &) const {
    index_.Reconstruct(id, output, scorer_dim());
  }
  void PrepareBasePairLookup() { index_.PrepareBasePairLookup(); }
  uint64_t BasePairLookupBytes() const { return index_.BasePairLookupBytes(); }
  float BasePairScore(uint32_t candidate, uint32_t anchor) const {
    return index_.BasePairScore(candidate, anchor);
  }

 private:
  ours::GenericPrimaryIndex index_;
};


} // namespace
