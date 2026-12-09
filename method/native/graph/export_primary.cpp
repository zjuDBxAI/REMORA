// Stream the existing graph builder's exact primary decoder and query map.
#include "primary_decoder.h"
#include <map>

namespace {
void Parent(const std::filesystem::path &path) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
}

template<class Function>
void WriteMatrix(const std::string &name, uint32_t rows, uint32_t dim,
                 uint32_t batch, Function fill) {
  const std::filesystem::path path(name), temporary(name + ".tmp");
  if (std::filesystem::exists(path) || std::filesystem::exists(temporary))
    throw std::invalid_argument("output already exists; choose a new path: " + name);
  Parent(path);
  std::ofstream out(temporary, std::ios::binary);
  if (!out) throw std::runtime_error("cannot create: " + temporary.string());
  out.write(reinterpret_cast<const char*>(&rows), 4);
  out.write(reinterpret_cast<const char*>(&dim), 4);
  std::vector<float> buffer(uint64_t(std::min(batch, rows)) * dim);
  for (uint64_t begin = 0; begin < rows; begin += batch) {
    const uint32_t count = std::min<uint64_t>(batch, rows - begin);
    fill(begin, count, buffer.data());
    out.write(reinterpret_cast<const char*>(buffer.data()), uint64_t(count) * dim * 4);
    if (!out) throw std::runtime_error("matrix write failed: " + name);
    std::cout << "[primary-export] " << path.filename() << ' ' << begin + count
              << '/' << rows << std::endl;
  }
  out.close();
  if (!out) throw std::runtime_error("matrix close failed: " + name);
  std::filesystem::rename(temporary, path);
}

template<class Primary>
int Export(const std::map<std::string,std::string> &a, Primary &primary) {
  const uint32_t threads = std::stoul(a.at("--threads"));
  const uint32_t batch = a.count("--batch-rows") ? std::stoul(a.at("--batch-rows")) : 65536;
  if (!threads || !batch || !primary.nodes() || primary.nodes() > UINT32_MAX)
    throw std::invalid_argument("invalid rows, threads or batch");
  omp_set_num_threads(threads);
  ours::MappedFbin queries(a.at("--queries"));
  if (queries.dim() != primary.original_dim()) throw std::invalid_argument("raw query dimension mismatch");
  if (a.at("--out-base") == a.at("--out-queries"))
    throw std::invalid_argument("base and query outputs must differ");
  // Check both destinations before writing either file.
  for (const auto *key : {"--out-base", "--out-queries"})
    if (std::filesystem::exists(a.at(key)) || std::filesystem::exists(a.at(key)+".tmp"))
      throw std::invalid_argument("output exists: " + a.at(key));
  std::vector<typename Primary::Scratch> scratch;
  for (uint32_t t = 0; t < threads; ++t) scratch.push_back(primary.MakeScratch());
  WriteMatrix(a.at("--out-base"), primary.nodes(), primary.scorer_dim(), batch,
    [&](uint64_t begin, uint32_t count, float *out) {
#pragma omp parallel for schedule(static)
      for (uint32_t row = 0; row < count; ++row)
        primary.Reconstruct(begin + row, out + uint64_t(row) * primary.scorer_dim(), scratch[omp_get_thread_num()]);
    });
  WriteMatrix(a.at("--out-queries"), queries.rows(), primary.scorer_dim(), batch,
    [&](uint64_t begin, uint32_t count, float *out) {
#pragma omp parallel for schedule(static)
      for (uint32_t row = 0; row < count; ++row) {
        auto context = primary.Prepare(queries.Row(begin + row), queries.dim());
        std::memcpy(out + uint64_t(row) * primary.scorer_dim(), primary.Transformed(context), primary.scorer_dim() * 4);
      }
    });
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    std::map<std::string,std::string> a;
    for (int i = 1; i < argc; i += 2) {
      if (std::string(argv[i]) == "--help") {
        std::cout << "Primary scorer-space export for offline KNN\n"
          "--primary-kind --primary-model --primary-codes --queries --out-base --out-queries --threads [--batch-rows]\n";
        return 0;
      }
      if (i + 1 == argc) throw std::invalid_argument("missing option value");
      a[argv[i]] = argv[i+1];
    }
    const auto &kind = a.at("--primary-kind");
    if (kind == "extended-rabitq") {
      RabitqPrimary primary(a.at("--primary-model"), "exact"); return Export(a, primary);
    }
    if (kind == "saq") {
      SaqPrimary primary(a.at("--primary-model"), a.at("--primary-codes")); return Export(a, primary);
    }
    if (kind == "opq-pq" || kind == "qaq" || kind == "leanvec-ood") {
      GenericPrimary primary(a.at("--primary-model"), a.at("--primary-codes")); return Export(a, primary);
    }
    throw std::invalid_argument("unsupported primary kind: " + kind);
  } catch (const std::exception &e) {
    std::cerr << "primary export failed: " << e.what() << std::endl; return 1;
  }
}
