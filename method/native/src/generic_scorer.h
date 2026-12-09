#pragma once
namespace remora_primary {
class GenericPrimary {
public:
  using Context = ours::GenericPrimaryIndex::QueryContext;
  GenericPrimary(const std::string &model_path, const std::string &codes_path)
      : index_(ours::GenericPrimaryIndex::Load(model_path, codes_path)) {}
  uint64_t nodes() const { return index_.nodes(); }
  uint32_t original_dim() const { return index_.original_dim(); }
  uint32_t scorer_dim() const { return index_.scorer_dim(); }
  uint64_t storage_bytes() const { return index_.storage_bytes(); }
  const char *scoring_kernel() const { return index_.scoring_kernel(); }
  Context Prepare(const float *query, uint32_t dim) const {
    return index_.Prepare(query, dim);
  }
  float Score(const Context &context, uint32_t id) const {
    return index_.Score(context, id);
  }
  void ScoreBatch(const Context &context, const uint32_t *ids, size_t count,
                  float *scores) const {
    index_.ScoreBatch(context, ids, count, scores);
  }
  const float *Transformed(const Context &context) const {
    return context.transformed.data();
  }
private:
  ours::GenericPrimaryIndex index_;
};

}
