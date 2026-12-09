// Scorers copied without arithmetic changes from primary_ji_search_main.cpp.
// Keep baseline and REMORA traversal on the production primary score path.
#pragma once
#include "ours/saq_pca.h"
#include "rabitqlib/index/estimator.hpp"
#include "rabitqlib/index/query.hpp"
#include "rabitqlib/quantization/data_layout.hpp"
#include "rabitqlib/quantization/rabitq.hpp"
#include "rabitqlib/utils/rotator.hpp"
#include "quantization/saq_data.hpp"
#include "quantization/saq_estimator.hpp"
#include "quantization/saq_quantizer.hpp"
#include "quantization/single_data.hpp"
namespace remora_primary {
using remora_storage::Mapping;
using remora_storage::Require;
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

class RabitqPrimary {
public:
  struct Context {
    std::vector<float> transformed;
    std::unique_ptr<rabitqlib::SplitSingleQuery<float>> query;
  };

  RabitqPrimary(const std::string &path, const std::string &config_name)
      : mapping_(path) {
    if (mapping_.bytes < sizeof(header_))
      throw std::runtime_error("truncated RaBitQ file");
    std::memcpy(&header_, mapping_.p, sizeof(header_));
    if (std::memcmp(header_.magic, "RBQROAR1", 8) != 0 ||
        header_.version != 1 || header_.metric_type != rabitqlib::METRIC_IP ||
        header_.total_bits < 2)
      throw std::runtime_error("unsupported Extended-RaBitQ file");
    const uint64_t expected = sizeof(header_) + header_.rotator_bytes +
                              header_.num_points * (header_.bin_bytes_per_vec +
                                                    header_.ex_bytes_per_vec);
    if (mapping_.bytes != expected)
      throw std::runtime_error("RaBitQ file-size mismatch");
    rotator_.reset(rabitqlib::choose_rotator<float>(
        header_.dim, static_cast<rabitqlib::RotatorType>(header_.rotator_type),
        header_.padded_dim));
    rotator_->load(static_cast<const char *>(mapping_.p) +
                   sizeof(header_));
    bin_begin_ = static_cast<const char *>(mapping_.p) + sizeof(header_) +
                 header_.rotator_bytes;
    ex_begin_ = bin_begin_ + header_.num_points * header_.bin_bytes_per_vec;
    ex_bits_ = header_.total_bits - 1;
    if (config_name == "faster")
      config_ = rabitqlib::quant::faster_config(header_.padded_dim,
                                                header_.total_bits);
    else if (config_name == "exact")
      config_ = rabitqlib::quant::RabitqConfig();
    else
      throw std::invalid_argument("rabitq-config must be faster or exact");
    ip_func_ = rabitqlib::select_excode_ipfunc(ex_bits_);
  }
  uint64_t nodes() const { return header_.num_points; }
  uint32_t original_dim() const { return header_.dim; }
  uint32_t scorer_dim() const { return header_.padded_dim; }
  uint64_t storage_bytes() const { return mapping_.bytes; }
  void PrefaultCodes() const { mapping_.Prefault(); }
  Context Prepare(const float *query, uint32_t dim) const {
    if (dim != header_.dim)
      throw std::invalid_argument("RaBitQ query dimension mismatch");
    Context result;
    result.transformed.resize(header_.padded_dim);
    rotator_->rotate(query, result.transformed.data());
    result.query = std::make_unique<rabitqlib::SplitSingleQuery<float>>(
        result.transformed.data(), header_.padded_dim, ex_bits_, config_,
        rabitqlib::METRIC_IP);
    return result;
  }
  float Score(const Context &context, uint32_t id) const {
    float distance = 0.0f, lower = 0.0f, binary_ip = 0.0f;
    rabitqlib::split_single_fulldist(
        bin_begin_ + static_cast<uint64_t>(id) * header_.bin_bytes_per_vec,
        ex_begin_ + static_cast<uint64_t>(id) * header_.ex_bytes_per_vec,
        ip_func_, *context.query, header_.padded_dim, ex_bits_, distance, lower,
        binary_ip, 0.0f, 0.0f);
    return 1.0f - distance;
  }
  void ScoreBatch(const Context &context, const uint32_t *ids, size_t count,
                  float *scores) const {
    for (size_t index = 0; index < count; ++index) {
      if (index + 8 < count) {
        __builtin_prefetch(
            bin_begin_ + static_cast<uint64_t>(ids[index + 8]) *
                             header_.bin_bytes_per_vec,
            0, 1);
        __builtin_prefetch(
            ex_begin_ + static_cast<uint64_t>(ids[index + 8]) *
                            header_.ex_bytes_per_vec,
            0, 1);
      }
      scores[index] = Score(context, ids[index]);
    }
  }
  const float *Transformed(const Context &context) const {
    return context.transformed.data();
  }

private:
  Mapping mapping_;
  RabitqHeader header_{};
  std::unique_ptr<rabitqlib::Rotator<float>> rotator_;
  const char *bin_begin_ = nullptr;
  const char *ex_begin_ = nullptr;
  size_t ex_bits_ = 0;
  rabitqlib::quant::RabitqConfig config_;
  decltype(rabitqlib::select_excode_ipfunc(1)) ip_func_;
};

struct AlignedFree {
  void operator()(uint8_t *value) const { std::free(value); }
};

class SaqPrimary {
public:
  struct Context {
    saqlib::FloatVec original;
    saqlib::FloatVec transformed;
    saqlib::SaqSingleDataWrapper wrapper;
    std::unique_ptr<uint8_t, AlignedFree> scratch;
    std::unique_ptr<saqlib::SaqSingleEstimator<saqlib::DistType::IP>> estimator;
    float mean_score=0;

    Context(const saqlib::SaqData &data,const ours::SaqPcaRotation &pca,const saqlib::FloatVec &mean, const float *query, uint32_t dim,
            size_t record_bytes)
        : original(dim), wrapper(data.quant_plan) {
      pca.ApplyRotation(query,dim,original);
      saqlib::SAQuantizerSingle transformer(&data);
      transformer.transform(original, &transformed);
      if(pca.centered()) mean_score=transformed.dot(mean);
      void *raw = nullptr;
      if (posix_memalign(&raw, 64, ((record_bytes + 63) / 64) * 64) != 0)
        throw std::bad_alloc();
      scratch.reset(static_cast<uint8_t *>(raw));
      wrapper.set_memory_base(scratch.get());
      saqlib::SearcherConfig config;
      config.dist_type = saqlib::DistType::IP;
      estimator =
          std::make_unique<saqlib::SaqSingleEstimator<saqlib::DistType::IP>>(
              data, config, original);
    }
  };

  SaqPrimary(const std::string &model_path, const std::string &codes_path)
      : codes_(codes_path) {
    std::ifstream input(model_path, std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open SAQ model: " + model_path);
    data_.load(input);pca_.LoadTrailer(input,data_.num_dim);
    if(pca_.centered()) {
      saqlib::SAQuantizerSingle transformer(&data_);
      transformer.transform(pca_.ProjectedMean(),&scorer_mean_);
    }
    if (codes_.bytes < sizeof(SaqCodeHeader))
      throw std::runtime_error("truncated SAQ codes");
    std::memcpy(&header_, codes_.p, sizeof(header_));
    if (std::memcmp(header_.magic, "SAQCODE1", 8) != 0 ||
        header_.version != 1 || header_.header_bytes != sizeof(SaqCodeHeader) ||
        header_.record_bytes == 0 ||
        header_.model_bytes != std::filesystem::file_size(model_path) ||
        codes_.bytes !=
            sizeof(SaqCodeHeader) + header_.rows * header_.record_bytes)
      throw std::runtime_error("invalid SAQ full-code file");
    const size_t expected =
        saqlib::SaqSingleDataWrapper::calculate_memory_size(data_.quant_plan);
    if (header_.record_bytes != expected)
      throw std::runtime_error("SAQ code/model record mismatch");
    code_begin_ =
        static_cast<const uint8_t *>(codes_.p) + sizeof(SaqCodeHeader);
  }
  uint64_t nodes() const { return header_.rows; }
  uint32_t original_dim() const { return data_.num_dim; }
  uint32_t scorer_dim() const { return data_.data_variance.cols(); }
  uint64_t storage_bytes() const { return codes_.bytes; }
  void PrefaultCodes() const { codes_.Prefault(); }
  std::unique_ptr<Context> Prepare(const float *query, uint32_t dim) const {
    if (dim != data_.num_dim)
      throw std::invalid_argument("SAQ query dimension mismatch");
    return std::make_unique<Context>(data_,pca_,scorer_mean_, query, dim, header_.record_bytes);
  }
  float Score(const std::unique_ptr<Context> &context, uint32_t id) const {
    std::memcpy(context->scratch.get(),
                code_begin_ + static_cast<uint64_t>(id) * header_.record_bytes,
                header_.record_bytes);
    const float score=context->estimator->compAccurateDist(context->wrapper);
    return pca_.centered()?score+context->mean_score:score;
  }
  void ScoreBatch(const std::unique_ptr<Context> &context,
                  const uint32_t *ids, size_t count, float *scores) const {
    for (size_t index = 0; index < count; ++index) {
      if (index + 8 < count)
        __builtin_prefetch(code_begin_ +
                               static_cast<uint64_t>(ids[index + 8]) *
                                   header_.record_bytes,
                           0, 1);
      scores[index] = Score(context, ids[index]);
    }
  }
  const float *Transformed(const std::unique_ptr<Context> &context) const {
    return context->transformed.data();
  }

private:
  saqlib::SaqData data_;
  ours::SaqPcaRotation pca_;
  saqlib::FloatVec scorer_mean_;
  Mapping codes_;
  SaqCodeHeader header_{};
  const uint8_t *code_begin_ = nullptr;
};

} // namespace remora_primary
