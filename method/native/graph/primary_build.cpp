#include "primary_decoder.h"
namespace {
struct Arguments {
  std::string primary_kind;
  std::string primary_model;
  std::string primary_codes;
  std::string rabitq_config = "exact";
  std::string ji_model;
  std::string ji_side_codes;
  std::string queries;
  std::string knn;
  std::string graph;
  std::string summary;
  uint64_t query_start = 0;
  uint64_t query_limit = 0;
  uint32_t topk = 100;
  uint32_t m_pjbp = 40;
  uint32_t l_pjpq = 500;
  uint32_t threads = 1;
  uint32_t score_batch = 4096;
  uint32_t self_check = 32;
  bool disable_ji = false;
  bool force_knn = false;
  bool validate_only = false;
  std::string projected_checkpoint_dir;
  bool stop_after_projection = false;
  std::string checkpoint_dir;
  double checkpoint_interval_s = 1800;
  uint64_t checkpoint_batch_nodes = 65536, checkpoint_stop_after_nodes = 0;
  bool disable_checkpoint = true;
  bool lazy_adjacency_allocation = false;
};

std::string Value(int argc, char **argv, int &index) {
  if (++index >= argc) throw std::invalid_argument("missing option value");
  return argv[index];
}

Arguments Parse(int argc, char **argv) {
  Arguments a;
  a.threads = std::max(1, omp_get_num_procs());
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--primary-kind") a.primary_kind = Value(argc, argv, i);
    else if (key == "--primary-model") a.primary_model = Value(argc, argv, i);
    else if (key == "--primary-codes") a.primary_codes = Value(argc, argv, i);
    else if (key == "--rabitq-config") a.rabitq_config = Value(argc, argv, i);
    else if (key == "--ji-model") a.ji_model = Value(argc, argv, i);
    else if (key == "--ji-side-codes") a.ji_side_codes = Value(argc, argv, i);
    else if (key == "--queries") a.queries = Value(argc, argv, i);
    else if (key == "--knn") a.knn = Value(argc, argv, i);
    else if (key == "--graph") a.graph = Value(argc, argv, i);
    else if (key == "--summary") a.summary = Value(argc, argv, i);
    else if (key == "--query-start") a.query_start = std::stoull(Value(argc, argv, i));
    else if (key == "--query-limit") a.query_limit = std::stoull(Value(argc, argv, i));
    else if (key == "--topk") a.topk = std::stoul(Value(argc, argv, i));
    else if (key == "--M_pjbp") a.m_pjbp = std::stoul(Value(argc, argv, i));
    else if (key == "--L_pjpq") a.l_pjpq = std::stoul(Value(argc, argv, i));
    else if (key == "--threads") a.threads = std::stoul(Value(argc, argv, i));
    else if (key == "--score-batch") a.score_batch = std::stoul(Value(argc, argv, i));
    else if (key == "--self-check") a.self_check = std::stoul(Value(argc, argv, i));
    else if (key == "--projected-checkpoint-dir") a.projected_checkpoint_dir = Value(argc, argv, i);
    else if (key == "--stop-after-projection") a.stop_after_projection = true;
    else if (key == "--checkpoint-dir") a.checkpoint_dir = Value(argc, argv, i);
    else if (key == "--checkpoint-interval-s") a.checkpoint_interval_s = std::stod(Value(argc, argv, i));
    else if (key == "--checkpoint-batch-nodes") a.checkpoint_batch_nodes = std::stoull(Value(argc, argv, i));
    else if (key == "--checkpoint-stop-after-nodes") a.checkpoint_stop_after_nodes = std::stoull(Value(argc, argv, i));
    else if (key == "--disable-checkpoint") a.disable_checkpoint = true;
    else if (key == "--lazy-adjacency-allocation") a.lazy_adjacency_allocation = true;
    else if (key == "--disable-ji") a.disable_ji = true;
    else if (key == "--force-knn") a.force_knn = true;
    else if (key == "--validate-only") a.validate_only = true;
    else if (key == "--help" || key == "-h") {
      std::cout << "Code-native primary + JI-Pure RoarGraph builder\n"
                   "Required: --primary-kind --primary-model --primary-codes "
                   "--queries --knn --graph --summary\n"
                   "Optional: --validate-only checks code/decode parity and exits\n"
                   "Optional: --projected-checkpoint-dir saves/restores the completed projection.\n"
                   "--stop-after-projection exits after that durable save (code 130).\n"
                   "Enhancement follows uninterrupted upstream execution without node checkpoints.\n"
                   "Legacy --checkpoint-dir/interval-s/batch-nodes arguments are ignored.\n";
      std::exit(0);
    } else throw std::invalid_argument("unknown option: " + key);
  }
  if (a.primary_kind.empty() || a.primary_model.empty() ||
      a.primary_codes.empty() || a.queries.empty() || a.knn.empty() ||
      a.graph.empty() || a.summary.empty() || a.query_limit == 0 ||
      a.topk == 0 || a.threads == 0 || a.score_batch == 0)
    throw std::invalid_argument("missing or invalid required arguments");
  if (!a.disable_ji && (a.ji_model.empty() || a.ji_side_codes.empty()))
    throw std::invalid_argument("JI files required unless --disable-ji is set");
  if (!std::isfinite(a.checkpoint_interval_s) || a.checkpoint_interval_s < 0 || !a.checkpoint_batch_nodes)
    throw std::invalid_argument("invalid graph checkpoint interval/batch");
  if (a.checkpoint_stop_after_nodes)
    throw std::invalid_argument("--checkpoint-stop-after-nodes is unavailable with upstream graph execution");
  if (a.stop_after_projection && a.projected_checkpoint_dir.empty())
    throw std::invalid_argument("--stop-after-projection requires --projected-checkpoint-dir");
  if (!a.checkpoint_dir.empty())
    std::cerr << "[graph-policy] ignoring legacy graph checkpoint options; "
                 "construction follows uninterrupted upstream scheduling\n";
  return a;
}

struct Scored {
  float score;
  uint32_t id;
};
bool Better(const Scored &a, const Scored &b) {
  return a.score > b.score || (a.score == b.score && a.id < b.id);
}
struct BetterComparator {
  bool operator()(const Scored &a, const Scored &b) const { return Better(a, b); }
};

void WriteKnn(const std::string &path, uint32_t rows, uint32_t cols,
              const std::vector<uint32_t> &ids) {
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  std::ofstream output(path, std::ios::binary);
  if (!output) throw std::runtime_error("cannot create KNN: " + path);
  output.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
  output.write(reinterpret_cast<const char *>(&cols), sizeof(cols));
  output.write(reinterpret_cast<const char *>(ids.data()),
               static_cast<std::streamsize>(ids.size() * sizeof(uint32_t)));
  if (!output) throw std::runtime_error("failed writing KNN");
}

template <class Primary>
double BuildKnn(const Primary &primary, const ours::JiOnlineIndex *ji,
                const ours::MappedFbin &queries, uint64_t query_start,
                uint32_t query_count, uint32_t topk, uint32_t batch,
                uint32_t threads, const std::string &path) {
  std::vector<uint32_t> result(static_cast<size_t>(query_count) * topk);
  omp_set_num_threads(static_cast<int>(threads));
  const auto started = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
  for (uint32_t qi = 0; qi < query_count; ++qi) {
    auto primary_query = primary.Prepare(queries.Row(query_start + qi),
                                         queries.dim());
    const std::optional<ours::JiQueryContext> ji_query =
        ji ? std::optional<ours::JiQueryContext>(ji->PrepareQuery(
                 primary.Transformed(primary_query), primary.scorer_dim()))
           : std::nullopt;
    std::priority_queue<Scored, std::vector<Scored>, BetterComparator> heap;
    std::vector<uint32_t> ids(batch);
    std::vector<float> scores(batch), corrections(batch);
    for (uint64_t begin = 0; begin < primary.nodes(); begin += batch) {
      const uint32_t count = static_cast<uint32_t>(
          std::min<uint64_t>(batch, primary.nodes() - begin));
      for (uint32_t i = 0; i < count; ++i) ids[i] = begin + i;
      primary.ScoreBatch(primary_query, ids.data(), count, scores.data());
      if (ji) {
        ji->ComputeCorrectionsBatch(*ji_query, ids.data(), count,
                                    corrections.data());
        for (uint32_t i = 0; i < count; ++i) scores[i] += corrections[i];
      }
      for (uint32_t i = 0; i < count; ++i) {
        const Scored value{scores[i], ids[i]};
        if (heap.size() < topk) heap.push(value);
        else if (Better(value, heap.top())) {
          heap.pop();
          heap.push(value);
        }
      }
    }
    std::vector<Scored> row;
    row.reserve(topk);
    while (!heap.empty()) {
      row.push_back(heap.top());
      heap.pop();
    }
    std::sort(row.begin(), row.end(), Better);
    for (uint32_t k = 0; k < topk; ++k)
      result[static_cast<size_t>(qi) * topk + k] = row[k].id;
  }
  const double seconds =
      std::chrono::duration<double>(Clock::now() - started).count();
  WriteKnn(path, query_count, topk, result);
  return seconds;
}

struct ParityCheck {
  uint32_t samples = 0;
  double query_max_abs_error = 0.0;
  double pair_max_abs_error = 0.0;
  double pair_lookup_max_abs_error = 0.0;
  uint32_t pair_lookup_bitwise_mismatches = 0;
};

template <class Primary>
ParityCheck CheckCodeSemantics(const Primary &primary,
                               const ours::JiOnlineIndex *ji,
                               const ours::MappedFbin &queries,
                               uint64_t query_start, uint32_t samples) {
  ParityCheck check;
  check.samples = samples;
  if (samples == 0) return check;
  std::mt19937_64 generator(20260915);
  std::uniform_int_distribution<uint32_t> nodes(
      0, static_cast<uint32_t>(primary.nodes() - 1));
  auto scratch = primary.MakeScratch();
  std::vector<float> decoded(primary.scorer_dim());
  std::vector<float> residual(primary.scorer_dim());
  std::vector<float> anchor(primary.scorer_dim());
  for (uint32_t sample = 0; sample < samples; ++sample) {
    const uint32_t node = nodes(generator);
    auto query = primary.Prepare(queries.Row(query_start + sample %
                                             (queries.rows() - query_start)),
                                 queries.dim());
    float code_score = primary.Score(query, node);
    primary.Reconstruct(node, decoded.data(), scratch);
    if (ji) {
      auto ji_query = ji->PrepareQuery(primary.Transformed(query),
                                       primary.scorer_dim());
      code_score += ji->Correction(ji_query, node);
      ji->ReconstructNode(node, residual.data(), primary.scorer_dim());
      for (uint32_t d = 0; d < primary.scorer_dim(); ++d)
        decoded[d] += residual[d];
    }
    double reconstructed_score = 0.0;
    for (uint32_t d = 0; d < primary.scorer_dim(); ++d)
      reconstructed_score += static_cast<double>(primary.Transformed(query)[d]) *
                             decoded[d];
    check.query_max_abs_error = std::max(
        check.query_max_abs_error,
        std::abs(static_cast<double>(code_score) - reconstructed_score));

    const uint32_t lhs = nodes(generator), rhs = nodes(generator);
    primary.Reconstruct(rhs, anchor.data(), scratch);
    if (ji) {
      ji->ReconstructNode(rhs, residual.data(), primary.scorer_dim());
      for (uint32_t d = 0; d < primary.scorer_dim(); ++d)
        anchor[d] += residual[d];
    }
    auto pair = primary.PreparePair(anchor.data());
    float pair_score = primary.PairScore(pair, scratch, lhs);
    if constexpr (std::is_same_v<Primary, GenericPrimary>) {
      if (!ji && primary.BasePairLookupBytes()) {
        const float lookup_score = primary.BasePairScore(lhs, rhs);
        check.pair_lookup_max_abs_error = std::max(
            check.pair_lookup_max_abs_error,
            std::abs(static_cast<double>(lookup_score) - pair_score));
        if (std::memcmp(&lookup_score, &pair_score, sizeof(float)) != 0)
          ++check.pair_lookup_bitwise_mismatches;
        typename Primary::PairContext shared_pair;
        primary.PrepareBasePairAnchor(rhs, shared_pair);
        const float shared_score = primary.PairScore(shared_pair, scratch, lhs);
        if (std::memcmp(&shared_score, &pair_score, sizeof(float)) != 0)
          ++check.pair_lookup_bitwise_mismatches;
        std::array<uint32_t, 9> candidates;
        for (auto &candidate : candidates) candidate = nodes(generator);
        std::array<float, 9> shared_batch, legacy_batch;
        primary.PairScoreBatch(shared_pair, scratch, candidates.data(), candidates.size(), shared_batch.data());
        primary.PairScoreBatch(pair, scratch, candidates.data(), candidates.size(), legacy_batch.data());
        for (size_t i = 0; i < candidates.size(); ++i)
          if (std::memcmp(&shared_batch[i], &legacy_batch[i], sizeof(float)) != 0)
            ++check.pair_lookup_bitwise_mismatches;
      }
    }
    if (ji) {
      auto ji_pair = ji->PrepareQuery(anchor.data(), primary.scorer_dim());
      pair_score += ji->Correction(ji_pair, lhs);
    }
    primary.Reconstruct(lhs, decoded.data(), scratch);
    if (ji) {
      ji->ReconstructNode(lhs, residual.data(), primary.scorer_dim());
      for (uint32_t d = 0; d < primary.scorer_dim(); ++d)
        decoded[d] += residual[d];
    }
    double pair_reconstructed = 0.0;
    for (uint32_t d = 0; d < primary.scorer_dim(); ++d)
      pair_reconstructed += static_cast<double>(anchor[d]) * decoded[d];
    check.pair_max_abs_error = std::max(
        check.pair_max_abs_error,
        std::abs(static_cast<double>(pair_score) - pair_reconstructed));
  }
  return check;
}

template <class Primary>
class BuildOracle final : public efanna2e::BaseBuildDistanceOracle {
 public:
  BuildOracle(const Primary &primary, const ours::JiOnlineIndex *ji,
              uint32_t threads)
      : primary_(primary), ji_(ji) {
    workspaces_.reserve(threads);
    for (uint32_t i = 0; i < threads; ++i)
      workspaces_.push_back(std::make_unique<Workspace>(primary_));
  }
  uint64_t NodeCount() const override { return primary_.nodes(); }
  uint32_t Dimension() const override { return primary_.scorer_dim(); }
  float Compare(uint32_t lhs, uint32_t rhs) const override {
    if constexpr (std::is_same_v<Primary, GenericPrimary>) {
      // The centroid-pair table is valid for primary-only PQ graphs. A JI
      // residual changes the reconstruction and must keep the legacy path.
      if (!ji_ && primary_.BasePairLookupBytes()) {
        ++Current().direct;
        ++Current().pair_lookup;
        return -primary_.BasePairScore(lhs, rhs);
      }
    }
    PrepareAnchor(rhs);
    ++Current().direct;
    return ComparePrepared(lhs, rhs);
  }
  void PrepareAnchor(uint32_t anchor) const override {
    Workspace &w = Current();
#ifndef REMORA_GENERIC_LEGACY_ANCHOR_LUT
    if constexpr (std::is_same_v<Primary, GenericPrimary>) {
      if (!ji_ && primary_.BasePairLookupBytes()) {
        if (!w.pair) w.pair.emplace();
        primary_.PrepareBasePairAnchor(anchor, *w.pair);
        w.ji_query.reset();
        w.anchor_id = anchor;
        ++w.anchors;
        return;
      }
    }
#endif
#ifndef REMORA_GENERIC_LEGACY_PAIRS
    if constexpr (std::is_same_v<Primary, GenericPrimary>) {
      if (!ji_ && primary_.AffinePairCacheEnabled()) {
        w.pair.emplace(primary_.PrepareCachedPair(anchor, w.primary_scratch));
        w.ji_query.reset();
        w.anchor_id = anchor;
        ++w.anchors;
        return;
      }
    }
#endif
    if constexpr (std::is_same_v<Primary, RabitqPrimary>) {
      if (!ji_) {
        w.pair.emplace(primary_.PrepareCachedPair(anchor, w.primary_scratch));
        w.ji_query.reset();
        w.anchor_id = anchor;
        ++w.anchors;
        return;
      }
    }
#ifndef REMORA_SAQ_LEGACY_PAIRS
    if constexpr(std::is_same_v<Primary,SaqPrimary>) {
      if(!ji_) {
        w.pair.emplace(primary_.PrepareCachedPair(anchor,w.primary_scratch));
        w.ji_query.reset();w.anchor_id=anchor;++w.anchors;
        ReportSaqProgress(w);
        return;
      }
    }
#endif
    ReconstructCombined(anchor, w.anchor.data(), w);
    w.pair.emplace(primary_.PreparePair(w.anchor.data()));
    if (ji_)
      w.ji_query.emplace(ji_->PrepareQuery(w.anchor.data(), Dimension()));
    else
      w.ji_query.reset();
    w.anchor_id = anchor;
    ++w.anchors;
  }
  float ComparePrepared(uint32_t candidate, uint32_t anchor) const override {
    Workspace &w = Current();
    CheckAnchor(w, anchor);
    ++w.prepared;
    float score = primary_.PairScore(*w.pair, w.primary_scratch, candidate);
    if (ji_) score += ji_->Correction(*w.ji_query, candidate);
    return -score;
  }
  void ComparePreparedBatch(const uint32_t *candidates, size_t count,
                            uint32_t anchor, float *distances) const override {
    Workspace &w = Current();
    CheckAnchor(w, anchor);
    primary_.PairScoreBatch(*w.pair, w.primary_scratch, candidates, count,
                            distances);
    if (ji_) {
      w.corrections.resize(count);
      ji_->ComputeCorrectionsBatch(*w.ji_query, candidates, count,
                                   w.corrections.data());
    }
    for (size_t i = 0; i < count; ++i)
      distances[i] = -(distances[i] + (ji_ ? w.corrections[i] : 0.0f));
    w.prepared += count;
  }
  uint32_t FindEntryPoint() const override {
    // Follow upstream's node-ID order and float centroid arithmetic on the
    // quantized reconstruction. A double/parallel reduction can change the
    // selected entry for near-tied vectors.
    std::vector<float> mean(Dimension(), 0.0f);
    Workspace &serial = Current();
    std::cout << "[build-stage] phase=centroid-sum completed=0/" << NodeCount() << std::endl;
    for (uint64_t node = 0; node < NodeCount(); ++node) {
      ReconstructCombined(static_cast<uint32_t>(node), serial.anchor.data(), serial);
      for (uint32_t d = 0; d < Dimension(); ++d) mean[d] += serial.anchor[d];
      if ((node + 1) % (1ULL << 24) == 0)
        std::cout << "[build-stage] phase=centroid-sum completed=" << node + 1
                  << "/" << NodeCount() << std::endl;
    }
    std::cout << "[build-stage] phase=centroid-sum completed=" << NodeCount() << "/" << NodeCount() << std::endl;
    for (float &value : mean) value /= static_cast<float>(NodeCount());
    uint32_t best = 0;
    float best_distance = std::numeric_limits<float>::infinity();
    std::cout << "[build-stage] phase=centroid-nearest completed=0/" << NodeCount() << std::endl;
#pragma omp parallel
    {
      Workspace &w = Current();
      uint32_t local_best = 0;
      float local_distance = std::numeric_limits<float>::infinity();
#pragma omp for schedule(static)
      for (uint64_t node = 0; node < NodeCount(); ++node) {
        ReconstructCombined(static_cast<uint32_t>(node), w.anchor.data(), w);
        float distance = 0.0f;
        for (uint32_t d = 0; d < Dimension(); ++d) {
          const float delta = mean[d] - w.anchor[d];
          distance += delta * delta;
        }
        if (distance < local_distance ||
            (distance == local_distance && node < local_best)) {
          local_distance = distance;
          local_best = static_cast<uint32_t>(node);
        }
      }
#pragma omp critical
      if (local_distance < best_distance ||
          (local_distance == best_distance && local_best < best)) {
        best_distance = local_distance;
        best = local_best;
      }
    }
    entry_distance_ = best_distance;
    std::cout << "[build-stage] phase=centroid-nearest completed=" << NodeCount() << "/" << NodeCount() << std::endl;
    return best;
  }
  uint64_t Anchors() const { return Sum(&Workspace::anchors); }
  uint64_t Prepared() const { return Sum(&Workspace::prepared); }
  uint64_t Direct() const { return Sum(&Workspace::direct); }
  uint64_t PairLookup() const { return Sum(&Workspace::pair_lookup); }
  uint64_t AnchorCacheHits() const {
    uint64_t total = 0;
    if constexpr (std::is_same_v<Primary, RabitqPrimary> || std::is_same_v<Primary,SaqPrimary> || std::is_same_v<Primary,GenericPrimary>)
      for (const auto &w : workspaces_) total += w->primary_scratch.cache_hits;
    return total;
  }
  uint64_t AnchorCacheMisses() const {
    uint64_t total = 0;
    if constexpr (std::is_same_v<Primary, RabitqPrimary> || std::is_same_v<Primary,SaqPrimary> || std::is_same_v<Primary,GenericPrimary>)
      for (const auto &w : workspaces_) total += w->primary_scratch.cache_misses;
    return total;
  }
  uint64_t PairCacheHits() const {
    uint64_t total=0;if constexpr(std::is_same_v<Primary,SaqPrimary> || std::is_same_v<Primary,GenericPrimary>) for(const auto &w:workspaces_) total+=w->primary_scratch.pair_hits;return total;
  }
  uint64_t PairCacheMisses() const {
    uint64_t total=0;if constexpr(std::is_same_v<Primary,SaqPrimary> || std::is_same_v<Primary,GenericPrimary>) for(const auto &w:workspaces_) total+=w->primary_scratch.pair_misses;return total;
  }
  uint64_t CandidateCacheHits() const {
    uint64_t total=0;if constexpr(std::is_same_v<Primary,SaqPrimary>) for(const auto &w:workspaces_) total+=w->primary_scratch.candidate_hits;return total;
  }
  uint64_t CandidateCacheMisses() const {
    uint64_t total=0;if constexpr(std::is_same_v<Primary,SaqPrimary>) for(const auto &w:workspaces_) total+=w->primary_scratch.candidate_misses;return total;
  }
  uint64_t SimdDecodes() const {
    uint64_t total=0;if constexpr(std::is_same_v<Primary,SaqPrimary>) for(const auto &w:workspaces_) total+=w->primary_scratch.simd_decodes;return total;
  }
  double entry_distance() const { return entry_distance_; }

 private:
  struct Workspace {
    explicit Workspace(const Primary &primary)
        : primary_scratch(primary.MakeScratch()),
          anchor(primary.scorer_dim()), residual(primary.scorer_dim()) {}
    typename Primary::Scratch primary_scratch;
    std::vector<float> anchor;
    std::vector<float> residual;
    std::vector<float> corrections;
    std::optional<typename Primary::PairContext> pair;
    std::optional<ours::JiQueryContext> ji_query;
    uint32_t anchor_id = std::numeric_limits<uint32_t>::max();
    uint64_t anchors = 0, prepared = 0, direct = 0;
    uint64_t pair_lookup = 0;
    uint64_t last_score_report = 0;
  };
  void ReportSaqProgress(Workspace &w) const {
    if constexpr(std::is_same_v<Primary,SaqPrimary>) {
      if(primary_.FourBitFastPathEnabled() && w.prepared-w.last_score_report >= (1ULL<<24)) {
        w.last_score_report=w.prepared;
        if(!omp_in_parallel() || omp_get_thread_num()==0) {
          // Read only this thread's counters; no synchronization of searches.
          std::ostringstream out;
          out<<"\n[saq-score-stats] thread=0 targets="<<w.anchors-w.direct
             <<" search_scores="<<w.prepared-w.direct<<" total_scores="<<w.prepared
             <<" candidate_hits="<<w.primary_scratch.candidate_hits
             <<" candidate_misses="<<w.primary_scratch.candidate_misses
             <<" pair_hits="<<w.primary_scratch.pair_hits
             <<" pair_misses="<<w.primary_scratch.pair_misses<<'\n';
          std::cout<<out.str()<<std::flush;
        }
      }
    }
  }
  Workspace &Current() const {
    const uint32_t thread = omp_in_parallel() ? omp_get_thread_num() : 0;
    if (thread >= workspaces_.size()) throw std::runtime_error("workspace overflow");
    return *workspaces_[thread];
  }
  void CheckAnchor(const Workspace &w, uint32_t anchor) const {
    if (!w.pair || w.anchor_id != anchor)
      throw std::runtime_error("prepared anchor mismatch");
  }
  void ReconstructCombined(uint32_t node, float *output, Workspace &w) const {
    primary_.Reconstruct(node, output, w.primary_scratch);
    if (ji_) {
      ji_->ReconstructNode(node, w.residual.data(), Dimension());
      for (uint32_t d = 0; d < Dimension(); ++d) output[d] += w.residual[d];
    }
  }
  uint64_t Sum(uint64_t Workspace::*member) const {
    uint64_t total = 0;
    for (const auto &w : workspaces_) total += (*w).*member;
    return total;
  }
  const Primary &primary_;
  const ours::JiOnlineIndex *ji_;
  mutable std::vector<std::unique_ptr<Workspace>> workspaces_;
  mutable double entry_distance_ = 0.0;
};

uint64_t PeakRss() {
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
  return static_cast<uint64_t>(usage.ru_maxrss) * 1024ULL;
}

std::string Escape(const std::string &s) {
  std::string out;
  for (char c : s) {
    if (c == '\\' || c == '"') out += '\\';
    out += c;
  }
  return out;
}

template <class Primary>
int Run(const Arguments &a, Primary &primary) {
  ours::MappedFbin queries(a.queries);
  if (queries.dim() != primary.original_dim() ||
      a.query_start + a.query_limit > queries.rows())
    throw std::invalid_argument("query range/dimension mismatch");
  std::optional<ours::JiOnlineIndex> ji;
  if (!a.disable_ji) {
    ji.emplace(ours::JiOnlineIndex::Load(a.ji_model, a.ji_side_codes));
    if (ji->node_count() != primary.nodes() || ji->dim() != primary.scorer_dim())
      throw std::invalid_argument("JI and primary metadata mismatch");
  }

  uint64_t pair_lookup_bytes = 0;
  double pair_lookup_seconds = 0.0;
  if constexpr (std::is_same_v<Primary, GenericPrimary>) {
    if (!ji) {
      const auto started = Clock::now();
      primary.PrepareBasePairLookup();
      pair_lookup_seconds = std::chrono::duration<double>(Clock::now() - started).count();
      pair_lookup_bytes = primary.BasePairLookupBytes();
    }
  }
  const ParityCheck parity = CheckCodeSemantics(
      primary, ji ? &*ji : nullptr, queries, a.query_start, a.self_check);
  // The code scorers use float reductions while the audit uses a double dot
  // product.  This tolerance catches layout/decoder errors without rejecting
  // harmless reduction-order differences.
  if (parity.query_max_abs_error > 1e-4 || parity.pair_max_abs_error > 1e-4 ||
      parity.pair_lookup_bitwise_mismatches != 0)
    throw std::runtime_error(
        "code-native scorer/reconstruction parity failed: query=" +
        std::to_string(parity.query_max_abs_error) + " pair=" +
        std::to_string(parity.pair_max_abs_error) + " pair_lookup_mismatches=" +
        std::to_string(parity.pair_lookup_bitwise_mismatches));
  if (a.validate_only) {
    std::cout << std::setprecision(17)
              << "{\"validated\":true,\"samples\":" << parity.samples
              << ",\"query_max_absolute_error\":"
              << parity.query_max_abs_error
              << ",\"base_pair_max_absolute_error\":"
              << parity.pair_max_abs_error
              << ",\"base_pair_lookup_bytes\":" << pair_lookup_bytes
              << ",\"base_pair_lookup_max_absolute_error\":" << parity.pair_lookup_max_abs_error
              << ",\"base_pair_lookup_bitwise_mismatches\":" << parity.pair_lookup_bitwise_mismatches
              << "}" << std::endl;
    return 0;
  }

  double knn_seconds = 0.0;
  if (a.force_knn || !std::filesystem::exists(a.knn) ||
      std::filesystem::file_size(a.knn) == 0) {
    knn_seconds = BuildKnn(primary, ji ? &*ji : nullptr, queries, a.query_start,
                           static_cast<uint32_t>(a.query_limit), a.topk,
                           a.score_batch, a.threads, a.knn);
  }

  BuildOracle<Primary> oracle(primary, ji ? &*ji : nullptr, a.threads);
  std::cout << "base-pair lookup bytes: " << pair_lookup_bytes
            << "; preparation seconds: " << pair_lookup_seconds << std::endl;
  omp_set_num_threads(static_cast<int>(a.threads));
  efanna2e::Parameters parameters;
  parameters.Set<uint32_t>("M_sq", a.topk);
  parameters.Set<uint32_t>("M_pjbp", a.m_pjbp);
  parameters.Set<uint32_t>("L_pjpq", a.l_pjpq);
  parameters.Set<uint32_t>("num_threads", a.threads);
  efanna2e::IndexBipartite graph(primary.scorer_dim(),
      primary.nodes() + a.query_limit, efanna2e::INNER_PRODUCT, nullptr);
  graph.SetBaseBuildDistanceOracle(&oracle);
  graph.SetEagerAdjacencyAllocation(!a.lazy_adjacency_allocation);
  if (!a.projected_checkpoint_dir.empty()) {
    efanna2e::RoarBuildCheckpointOptions checkpoint;
    checkpoint.directory = a.projected_checkpoint_dir;
    checkpoint.stop_after_projection = a.stop_after_projection;
    checkpoint.identity = efanna2e::RoarBuildInputIdentity(
        {a.primary_model, a.primary_codes, a.queries, a.knn,
         a.disable_ji ? "" : a.ji_model, a.disable_ji ? "" : a.ji_side_codes},
        "upstream-projected-only-ofast-v1:" + a.primary_kind + ":" + a.rabitq_config +
            ":query-start=" + std::to_string(a.query_start) +
            ":query-limit=" + std::to_string(a.query_limit) +
            ":ji=" + (a.disable_ji ? "disabled" : "enabled"));
    graph.SetRoarBuildCheckpoint(checkpoint);
  }
  graph.LoadLearnBaseKNN(a.knn.c_str());
  const auto graph_started = Clock::now();
  graph.BuildRoarGraph(a.query_limit, nullptr, primary.nodes(), nullptr,
                       parameters);
  const double graph_seconds =
      std::chrono::duration<double>(Clock::now() - graph_started).count();
  std::filesystem::create_directories(std::filesystem::path(a.graph).parent_path());
  graph.SaveProjectionGraph(a.graph.c_str());

  std::filesystem::create_directories(std::filesystem::path(a.summary).parent_path());
  std::ofstream out(a.summary);
  const bool saq_fast_path=[&]() {
    if constexpr(std::is_same_v<Primary,SaqPrimary>) return primary.FourBitFastPathEnabled();
    return false;
  }();
  out << std::setprecision(17)
      << "{\n  \"version\": 1,\n"
      << "  \"method\": \"code_native_primary_ji_pure_roargraph_build\",\n"
      << "  \"primary_kind\": \"" << Escape(a.primary_kind) << "\",\n"
      << "  \"representation\": \"" << (ji ? "primary+ji-pure" : "primary") << "\",\n"
      << "  \"query_base_relation\": \"direct_primary_and_ji_code_scoring\",\n"
      << "  \"base_base_comparison\": \""
      << (pair_lookup_bytes ? "shared_centroid_pair_rows_for_search_plus_precomputed_centroid_pair_lookup_for_pruning"
                            : (std::is_same_v<Primary, RabitqPrimary> && !ji)
                                ? "thread_local_cached_anchor_full_ip_without_unused_query_quantization"
                            : (std::is_same_v<Primary,SaqPrimary> && !ji)
                                ? saq_fast_path
                                    ? "thread_local_cached_anchor_pair_and_candidate_codes_avx512_four_bit_decode_and_parallel_fma"
                                    : "thread_local_cached_anchor_and_repeated_pair_scores_same_arithmetic"
                            : "on_demand_anchor_decode_then_direct_candidate_code_scoring")
      << "\",\n"
      << "  \"saq_four_bit_avx512_decode\": " << (saq_fast_path ? "true" : "false") << ",\n"
      << "  \"saq_inner_product_kernel\": \"" << (saq_fast_path ? "avx512-four-accumulator-fma-reduction" : "backend_default") << "\",\n"
      << "  \"saq_candidate_cache_slots_per_thread\": " << (saq_fast_path ? 4096 : 0) << ",\n"
      << "  \"base_pair_lookup_bytes\": " << pair_lookup_bytes << ",\n"
      << "  \"base_vectors_loaded\": false,\n"
      << "  \"materialized_base_vectors\": false,\n"
      << "  \"code_native_construction\": true,\n"
      << "  \"nodes\": " << primary.nodes() << ",\n"
      << "  \"original_dim\": " << primary.original_dim() << ",\n"
      << "  \"scorer_dim\": " << primary.scorer_dim() << ",\n"
      << "  \"build_queries\": " << a.query_limit << ",\n"
      << "  \"query_start\": " << a.query_start << ",\n"
      << "  \"query_base_topk\": " << a.topk << ",\n"
      << "  \"threads\": " << a.threads << ",\n"
      << "  \"checkpoint\": {\"enabled\": " << (a.projected_checkpoint_dir.empty() ? "false" : "true")
      << ", \"policy\": \"completed-projection-only\", \"directory\": "
      << (a.projected_checkpoint_dir.empty() ? "null" : "\"" + Escape(a.projected_checkpoint_dir) + "\"")
      << ", \"resumed\": " << (graph.GetRoarBuildCheckpoint()->resumed() ? "true" : "false")
      << ", \"resume_next_node\": 0, \"resume_phase\": "
      << (graph.GetRoarBuildCheckpoint()->resumed() ? "\"enhancement\"" : "null")
      << ", \"seconds_before_resume\": "
      << (graph.GetRoarBuildCheckpoint()->resumed() ? graph.GetRoarBuildCheckpoint()->resume_state().elapsed_seconds : 0)
      << ", \"enhancement_node_resume\": false},\n"
      << "  \"execution_policy\": \"upstream-dynamic-2048-unbatched-v1\",\n"
      << "  \"adjacency_allocation\": \"" << (a.lazy_adjacency_allocation ? "projection-first-write-M-supply-2M-release-after-merge" : "upstream-eager-reserve") << "\",\n"
      << "  \"upstream_candidate_behavior\": true,\n"
      << "  \"extra_adjacency_read_locks\": false,\n"
      << "  \"peak_rss_bytes\": " << PeakRss() << ",\n"
      << "  \"primary_storage_bytes\": " << primary.storage_bytes() << ",\n"
      << "  \"ji_storage_bytes\": " << (ji ? ji->storage_bytes() : 0) << ",\n"
      << "  \"graph_bytes\": " << std::filesystem::file_size(a.graph) << ",\n"
      << "  \"entry_point\": " << graph.GetProjectionEntryPoint() << ",\n"
      << "  \"entry_selection\": \"upstream_float_centroid_squared_l2\",\n"
      << "  \"construction_flow\": \"upstream_roargraph_supply_only\",\n"
      << "  \"upstream_commit\": \"7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e\",\n"
      << "  \"post_build_connectivity_repair\": false,\n"
      << "  \"known_reverse_update_atomicity_issue\": true,\n"
      << "  \"connectivity\": {\"added_edges\": 0, \"verified_before_save\": false},\n"
      << "  \"parity\": {\"samples\": " << parity.samples
      << ", \"query_max_absolute_error\": " << parity.query_max_abs_error
      << ", \"base_pair_max_absolute_error\": "
      << parity.pair_max_abs_error << "},\n"
      << "  \"pair_lookup_parity\": {\"max_absolute_error\": " << parity.pair_lookup_max_abs_error
      << ", \"bitwise_mismatches\": " << parity.pair_lookup_bitwise_mismatches << "},\n"
      << "  \"comparisons\": {\"prepared_anchors\": " << oracle.Anchors()
      << ", \"prepared\": " << oracle.Prepared() << ", \"direct\": "
      << oracle.Direct() << ", \"pair_lookup\": " << oracle.PairLookup()
      << ", \"anchor_cache_hits\": " << oracle.AnchorCacheHits()
      << ", \"anchor_cache_misses\": " << oracle.AnchorCacheMisses()
      << ", \"pair_score_cache_hits\": " << oracle.PairCacheHits()
      << ", \"pair_score_cache_misses\": " << oracle.PairCacheMisses()
      << ", \"candidate_decode_cache_hits\": " << oracle.CandidateCacheHits()
      << ", \"candidate_decode_cache_misses\": " << oracle.CandidateCacheMisses()
      << ", \"avx512_decodes\": " << oracle.SimdDecodes()
      << ", \"search_targets\": " << oracle.Anchors()-oracle.Direct()
      << ", \"search_candidate_scores\": " << oracle.Prepared()-oracle.Direct() << "},\n"
      << "  \"seconds\": {\"query_base_knn\": " << knn_seconds
      << ", \"base_pair_lookup_prepare\": " << pair_lookup_seconds
      << ", \"roargraph_build\": " << graph_seconds << "},\n"
      << "  \"files\": {\"primary_model\": \"" << Escape(a.primary_model)
      << "\", \"primary_codes\": \"" << Escape(a.primary_codes)
      << "\", \"ji_model\": \"" << Escape(a.ji_model)
      << "\", \"ji_side_codes\": \"" << Escape(a.ji_side_codes)
      << "\", \"query_base_knn\": \"" << Escape(a.knn)
      << "\", \"graph\": \"" << Escape(a.graph) << "\"}\n}\n";
  std::cout << "code-native " << (ji ? "primary+JI-Pure" : "primary")
            << " graph built: " << a.graph << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const Arguments args = Parse(argc, argv);
    if (args.primary_kind == "extended-rabitq") {
      RabitqPrimary primary(args.primary_model, args.rabitq_config);
      return Run(args, primary);
    }
    if (args.primary_kind == "saq") {
      SaqPrimary primary(args.primary_model, args.primary_codes);
      return Run(args, primary);
    }
    if (args.primary_kind == "opq-pq" || args.primary_kind == "qaq" ||
        args.primary_kind == "leanvec-ood") {
      GenericPrimary primary(args.primary_model, args.primary_codes);
      return Run(args, primary);
    }
    throw std::invalid_argument(
        "unsupported code-native primary kind");
  } catch (const efanna2e::RoarBuildStopped &error) {
    std::cerr << error.what() << std::endl;
    return 130;
  } catch (const std::exception &error) {
    std::cerr << "code-native build failed: " << error.what() << std::endl;
    return 1;
  }
}
