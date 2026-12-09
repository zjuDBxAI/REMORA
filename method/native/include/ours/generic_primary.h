#ifndef OURS_GENERIC_PRIMARY_H_
#define OURS_GENERIC_PRIMARY_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ours {

// Common code-native representation used by the reproducible OPQ-PQ,
// QAQ-PQ, and LeanVec-OOD adapters.  The model stores the query projection;
// database records are either byte PQ indices or packed locally affine scalar
// values (4-bit or 8-bit).
// Both graph construction and search consume these records directly.
class GenericPrimaryIndex {
 public:
  enum class Encoding : uint32_t {
    kCodebook8 = 1,
    kAffine8 = 2,
    kAffine4 = 3,
    // Version 2: codes exported from official SVS, distinct query/data
    // transforms and one shared projected-space LVQ centroid.
    kLvq4 = 4,
    kLvq8 = 5,
  };

  struct QueryContext {
    std::vector<float> transformed;
    std::vector<float> lut;
    // Query-only affine term, accumulated in the legacy coordinate order.
    float query_sum = 0.0f;
    float mean_score = 0.0f;
    // Construction-only view into the immutable centroid-pair table. Ordinary
    // query contexts keep this empty. A worker reuses the pointer allocation
    // between anchors instead of rebuilding groups x 256 floating-point LUTs.
    std::vector<const float*> base_pair_rows;
  };

  static GenericPrimaryIndex Load(const std::string& model_path,
                                  const std::string& codes_path);
  GenericPrimaryIndex(GenericPrimaryIndex&&) noexcept;
  GenericPrimaryIndex& operator=(GenericPrimaryIndex&&) noexcept;
  ~GenericPrimaryIndex();

  GenericPrimaryIndex(const GenericPrimaryIndex&) = delete;
  GenericPrimaryIndex& operator=(const GenericPrimaryIndex&) = delete;

  uint64_t nodes() const;
  uint32_t original_dim() const;
  uint32_t scorer_dim() const;
  uint32_t groups() const;
  uint64_t storage_bytes() const;
  Encoding encoding() const;
  const char* scoring_kernel() const;
  // Read-only PQ record view; its index owner must stay alive and not move.
  struct PQCodeView {
    const uint8_t* records;
    uint64_t nodes;
    uint32_t groups, record_bytes;
  };
  PQCodeView PqCodeView() const;
  // Opt-in hint for sparse training candidate access; scoring is unchanged.
  void AdviseRandomAccess() const;
  // Populate this mapping before timed SSD-cache experiments. All mapped
  // code bytes are charged to the experiment memory budget.
  void PrefaultCodes() const;

  // Construction-only PQ optimization. Prepare once before worker threads;
  // the immutable table is shared by all workers and is not stored on disk.
  // Non-PQ encodings leave it disabled. Scores use the same reconstruction
  // as Reconstruct(anchor) + PrepareTransformed + Score; Release -Ofast may
  // reassociate FP32 reductions without an accumulation-order override.
  void PrepareBasePairLookup();
  uint64_t BasePairLookupBytes() const;
  float BasePairScore(uint32_t candidate, uint32_t anchor) const;
  void PrepareBasePairAnchor(uint32_t anchor, QueryContext& context) const;

  QueryContext Prepare(const float* query, uint32_t dim) const;
  QueryContext PrepareTransformed(const float* query, uint32_t dim) const;
  float Score(const QueryContext& context, uint32_t id) const;
  void ScoreBatch(const QueryContext& context, const uint32_t* ids,
                  size_t count, float* scores) const;
  void Reconstruct(uint32_t id, float* output, uint32_t dim) const;

 private:
  class Impl;
  explicit GenericPrimaryIndex(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace ours

#endif  // OURS_GENERIC_PRIMARY_H_
