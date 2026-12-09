#include "roar_build_checkpoint.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

namespace efanna2e {
namespace {
constexpr uint32_t kBlockBytes = 8U << 20;
constexpr char kMagic[8] = {'R','G','R','C','K','P','1','\0'};
// v4 restores upstream centroid entry and supply-only enhancement. Earlier
// files belong to a different construction revision and must not be resumed
// implicitly, including projected files with a training-query entry point.
constexpr uint32_t kFormatVersion = 4;

void Transfer(int fd, void *data, size_t bytes, bool write) {
    char *cursor = static_cast<char *>(data);
    while (bytes) {
        const ssize_t count = write ? ::write(fd, cursor, bytes) : ::read(fd, cursor, bytes);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error(write ? "checkpoint write failed" : "truncated checkpoint");
        cursor += count; bytes -= static_cast<size_t>(count);
    }
}
uint32_t Checksum(const uint8_t *data, size_t size) {
    uint32_t value = 0;
#if defined(__SSE4_2__)
    while (size >= 8) {
        uint64_t word; std::memcpy(&word, data, 8);
        value = static_cast<uint32_t>(_mm_crc32_u64(value, word));
        data += 8; size -= 8;
    }
    while (size--) value = _mm_crc32_u8(value, *data++);
#else
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> result{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t v = i;
            for (unsigned bit = 0; bit < 8; ++bit) v = (v >> 1) ^ ((v & 1) ? 0x82f63b78U : 0);
            result[i] = v;
        }
        return result;
    }();
    while (size--) value = table[(value ^ *data++) & 255] ^ (value >> 8);
#endif
    return value;
}
void SyncDirectory(const std::filesystem::path& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) throw std::runtime_error("cannot open checkpoint directory for fsync");
    const int result = fsync(fd); close(fd);
    if (result) throw std::runtime_error("checkpoint directory fsync failed");
}
class Writer {
 public:
    explicit Writer(const std::string& path) : path_(path), temporary_(path + ".tmp"), buffer_(kBlockBytes) {
        fd_ = open(temporary_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) throw std::runtime_error("cannot create checkpoint: " + temporary_);
    }
    ~Writer() { if (fd_ >= 0) close(fd_); }
    void Append(const void *input, size_t bytes) {
        const auto *data = static_cast<const uint8_t *>(input);
        while (bytes) {
            const size_t take = std::min(bytes, buffer_.size() - used_);
            std::memcpy(buffer_.data() + used_, data, take);
            used_ += take; data += take; bytes -= take;
            if (used_ == buffer_.size()) Flush();
        }
    }
    template <typename T> void Value(T value) { Append(&value, sizeof(value)); }
    void Commit() {
        Flush();
        if (fsync(fd_)) throw std::runtime_error("checkpoint file fsync failed");
        if (close(fd_)) { fd_ = -1; throw std::runtime_error("checkpoint close failed"); }
        fd_ = -1;
        if (rename(temporary_.c_str(), path_.c_str())) throw std::runtime_error("checkpoint atomic rename failed");
        SyncDirectory(std::filesystem::path(path_).parent_path());
    }
 private:
    void Flush() {
        if (!used_) return;
        uint32_t count = static_cast<uint32_t>(used_), crc = Checksum(buffer_.data(), used_);
        Transfer(fd_, &count, 4, true); Transfer(fd_, &crc, 4, true);
        Transfer(fd_, buffer_.data(), used_, true); used_ = 0;
    }
    std::string path_, temporary_;
    std::vector<uint8_t> buffer_;
    size_t used_ = 0;
    int fd_ = -1;
};
class Reader {
 public:
    explicit Reader(const std::string& path) : buffer_(kBlockBytes) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("cannot read checkpoint: " + path);
    }
    ~Reader() { if (fd_ >= 0) close(fd_); }
    void Read(void *output, size_t bytes) {
        auto *data = static_cast<uint8_t *>(output);
        while (bytes) {
            if (at_ == used_) {
                uint32_t count, expected;
                Transfer(fd_, &count, 4, false); Transfer(fd_, &expected, 4, false);
                if (!count || count > kBlockBytes) throw std::runtime_error("invalid checkpoint block length");
                Transfer(fd_, buffer_.data(), count, false);
                if (Checksum(buffer_.data(), count) != expected) throw std::runtime_error("checkpoint block checksum mismatch");
                used_ = count; at_ = 0;
            }
            const size_t take = std::min(bytes, used_ - at_);
            std::memcpy(data, buffer_.data() + at_, take);
            data += take; at_ += take; bytes -= take;
        }
    }
    template <typename T> T Value() { T value; Read(&value, sizeof(value)); return value; }
    void Finish() {
        uint8_t tail;
        if (at_ != used_ || ::read(fd_, &tail, 1) != 0) throw std::runtime_error("checkpoint has trailing bytes");
    }
 private:
    std::vector<uint8_t> buffer_;
    size_t at_ = 0, used_ = 0;
    int fd_ = -1;
};
void WriteGraph(const std::string& path, const std::string& identity,
                const RoarBuildCheckpointState& state, const RoarBuildCheckpoint::Graph& graph) {
    Writer out(path);
    out.Append(kMagic, 8); out.Value(kFormatVersion); out.Value(uint32_t(identity.size()));
    out.Append(identity.data(), identity.size());
    out.Value(state.nodes); out.Value(state.queries); out.Value(state.dimension); out.Value(state.metric);
    out.Value(state.topk); out.Value(state.degree); out.Value(state.beam); out.Value(state.entry_point);
    out.Value(static_cast<uint32_t>(state.phase)); out.Value(state.next_node); out.Value(state.elapsed_seconds);
    if (graph.size() != state.nodes) throw std::runtime_error("checkpoint graph size mismatch");
    for (const auto& row : graph) {
        if (row.size() > UINT32_MAX) throw std::runtime_error("checkpoint degree overflow");
        out.Value(static_cast<uint32_t>(row.size()));
        out.Append(row.data(), row.size() * sizeof(uint32_t));
    }
    out.Commit();
}
RoarBuildCheckpointState ReadGraph(const std::string& path, const std::string& identity,
                                   const RoarBuildCheckpointState& expected, RoarBuildCheckpoint::Graph& graph) {
    Reader in(path);
    char magic[8]; in.Read(magic, 8);
    const uint32_t version = in.Value<uint32_t>();
    if (std::memcmp(magic, kMagic, 8))
        throw std::runtime_error("invalid checkpoint format/version");
    if (version != kFormatVersion)
        throw std::runtime_error("checkpoint construction revision mismatch; keep the old files and use a new checkpoint directory for upstream centroid/supply-only construction");
    const uint32_t length = in.Value<uint32_t>();
    if (length > 4096) throw std::runtime_error("invalid checkpoint identity length");
    std::string saved(length, '\0'); in.Read(saved.data(), length);
    if (saved != identity) throw std::runtime_error("checkpoint inputs/scorer identity mismatch; use a new checkpoint directory");
    RoarBuildCheckpointState s;
    s.nodes = in.Value<uint64_t>(); s.queries = in.Value<uint64_t>(); s.dimension = in.Value<uint32_t>();
    s.metric = in.Value<uint32_t>(); s.topk = in.Value<uint32_t>(); s.degree = in.Value<uint32_t>();
    s.beam = in.Value<uint32_t>(); s.entry_point = in.Value<uint32_t>();
    s.phase = static_cast<RoarBuildPhase>(in.Value<uint32_t>()); s.next_node = in.Value<uint64_t>();
    s.elapsed_seconds = in.Value<double>();
    if (s.nodes != expected.nodes || s.queries != expected.queries || s.dimension != expected.dimension ||
        s.metric != expected.metric || s.topk != expected.topk || s.degree != expected.degree || s.beam != expected.beam ||
        s.entry_point >= s.nodes || s.next_node > s.nodes || static_cast<uint32_t>(s.phase) > 3 ||
        !std::isfinite(s.elapsed_seconds) || s.elapsed_seconds < 0)
        throw std::runtime_error("checkpoint dimensions/parameters/state mismatch");
    graph.resize(s.nodes);
    const uint64_t max_degree = std::max<uint64_t>(1024, uint64_t(s.degree) * 4 + s.topk);
    for (auto& row : graph) {
        const uint32_t degree = in.Value<uint32_t>();
        if (degree > max_degree || degree > s.nodes) throw std::runtime_error("invalid checkpoint row degree");
        row.resize(degree); in.Read(row.data(), row.size() * sizeof(uint32_t));
        for (uint32_t id : row) if (id >= s.nodes) throw std::runtime_error("invalid checkpoint neighbor ID");
    }
    in.Finish(); return s;
}
}  // namespace

std::string RoarBuildInputIdentity(const std::vector<std::string>& inputs, const std::string& scorer_options) {
    uint64_t hash = 14695981039346656037ULL;
    auto add = [&](const void *data, size_t size) {
        const auto *p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; ++i) { hash ^= p[i]; hash *= 1099511628211ULL; }
    };
    const std::string version = "remora-roargraph-upstream-centroid-supply-only-v1:" + scorer_options;
    add(version.data(), version.size());
    for (const auto& input : inputs) {
        if (input.empty()) continue;
        const auto path = std::filesystem::canonical(input);
        const std::string name = path.string(); add(name.data(), name.size());
        struct stat info{};
        if (stat(path.c_str(), &info)) throw std::runtime_error("cannot stat checkpoint input: " + name);
        add(&info.st_size, sizeof(info.st_size)); add(&info.st_mtim.tv_sec, sizeof(info.st_mtim.tv_sec));
        add(&info.st_mtim.tv_nsec, sizeof(info.st_mtim.tv_nsec));
        std::ifstream stream(path, std::ios::binary);
        std::array<char, 65536> data{};
        stream.read(data.data(), data.size()); add(data.data(), stream.gcount());
        if (info.st_size > static_cast<off_t>(data.size())) {
            stream.clear(); stream.seekg(info.st_size - data.size());
            stream.read(data.data(), data.size()); add(data.data(), stream.gcount());
        }
        if (stream.bad()) throw std::runtime_error("cannot fingerprint checkpoint input: " + name);
    }
    std::ostringstream out; out << std::hex << std::setfill('0') << std::setw(16) << hash; return out.str();
}
const char *RoarBuildPhaseName(RoarBuildPhase phase) {
    switch (phase) {
        case RoarBuildPhase::Projected: return "projected";
        case RoarBuildPhase::Enhancement: return "enhancement";
        case RoarBuildPhase::DegreeCheck: return "degree-check";
        case RoarBuildPhase::Merge: return "merge";
    }
    return "invalid";
}
RoarBuildCheckpoint::RoarBuildCheckpoint(const RoarBuildCheckpointOptions& options, const RoarBuildCheckpointState& expected)
    : options_(options), state_(expected), started_(std::chrono::steady_clock::now()), last_saved_(started_) {
    if (!enabled()) return;
    if (options_.identity.empty() || options_.identity.size() > 4096 || !options_.batch_nodes ||
        !std::isfinite(options_.interval_seconds) || options_.interval_seconds < 0)
        throw std::invalid_argument("invalid graph checkpoint options");
    std::filesystem::create_directories(options_.directory);
    lock_fd_ = open((options_.directory + "/build.lock").c_str(), O_RDWR | O_CREAT, 0644);
    if (lock_fd_ < 0 || flock(lock_fd_, LOCK_EX | LOCK_NB)) {
        if (lock_fd_ >= 0) close(lock_fd_);
        lock_fd_ = -1;
        throw std::runtime_error("checkpoint directory is already in use or cannot be locked");
    }
}
RoarBuildCheckpoint::~RoarBuildCheckpoint() { if (lock_fd_ >= 0) close(lock_fd_); }
bool RoarBuildCheckpoint::Resume(Graph& projected, Graph& supply) {
    if (!enabled()) return false;
    const std::string base = options_.directory + "/projected.bin", latest = options_.directory + "/snapshot.bin";
    if (!std::filesystem::exists(base)) {
        if (std::filesystem::exists(latest)) throw std::runtime_error("checkpoint is missing projected.bin");
        return false;
    }
    const auto fixed = ReadGraph(base, options_.identity, state_, projected);
    if (fixed.phase != RoarBuildPhase::Projected || fixed.next_node != 0) throw std::runtime_error("invalid projected checkpoint");
    if (std::filesystem::exists(latest)) {
        state_ = ReadGraph(latest, options_.identity, state_, supply);
        if (state_.phase == RoarBuildPhase::Projected || state_.entry_point != fixed.entry_point)
            throw std::runtime_error("inconsistent checkpoint graph pair");
    } else {
        supply = projected; state_ = fixed; state_.phase = RoarBuildPhase::Enhancement;
    }
    resumed_ = true; resume_state_ = state_; previous_seconds_ = state_.elapsed_seconds;
    std::cout << "[graph-resume] phase=" << RoarBuildPhaseName(state_.phase) << " next_node=" << state_.next_node
              << "/" << state_.nodes << " (durable completed prefix)" << std::endl;
    WriteStatus(); return true;
}
void RoarBuildCheckpoint::SaveProjected(const Graph& projected, uint32_t entry_point) {
    if (!enabled()) return;
    const auto began = std::chrono::steady_clock::now();
    std::cout << "[graph-checkpoint] saving phase=projected path="
              << options_.directory + "/projected.bin" << std::endl;
    state_.entry_point = entry_point; state_.phase = RoarBuildPhase::Projected; state_.next_node = 0;
    state_.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    WriteGraph(options_.directory + "/projected.bin", options_.identity, state_, projected);
    state_.phase = RoarBuildPhase::Enhancement; last_saved_ = std::chrono::steady_clock::now(); WriteStatus();
    std::cout << "[graph-checkpoint] committed phase=projected; save_seconds="
              << std::chrono::duration<double>(last_saved_ - began).count() << std::endl;
}
bool RoarBuildCheckpoint::ResumeProjected(Graph& projected) {
    if (!enabled()) return false;
    if (std::filesystem::exists(options_.directory + "/snapshot.bin"))
        throw std::runtime_error("upstream projected-only resume cannot consume a batched enhancement snapshot; use a separate checkpoint directory");
    const std::string path = options_.directory + "/projected.bin";
    if (!std::filesystem::exists(path)) return false;
    std::cout << "[graph-resume] loading phase=projected path=" << path << std::endl;
    const auto saved = ReadGraph(path, options_.identity, state_, projected);
    if (saved.phase != RoarBuildPhase::Projected || saved.next_node != 0)
        throw std::runtime_error("invalid projected checkpoint");
    state_ = saved;
    state_.phase = RoarBuildPhase::Enhancement;
    resumed_ = true; resume_state_ = state_; previous_seconds_ = saved.elapsed_seconds;
    std::cout << "[graph-resume] phase=enhancement next_node=0/" << state_.nodes
              << " (completed projection restored; full upstream enhancement restarts)" << std::endl;
    WriteStatus(); return true;
}
void RoarBuildCheckpoint::Save(const Graph& supply, RoarBuildPhase phase, uint64_t next_node) {
    if (!enabled()) return;
    const auto began = std::chrono::steady_clock::now();
    state_.phase = phase; state_.next_node = next_node;
    state_.elapsed_seconds = previous_seconds_ + std::chrono::duration<double>(began - started_).count();
    std::cout << "[graph-checkpoint] saving phase=" << RoarBuildPhaseName(phase) << " next_node=" << next_node << std::endl;
    WriteGraph(options_.directory + "/snapshot.bin", options_.identity, state_, supply);
    last_saved_ = std::chrono::steady_clock::now(); WriteStatus();
    std::cout << "[graph-checkpoint] committed phase=" << RoarBuildPhaseName(phase) << " next_node=" << next_node
              << "; save_seconds=" << std::chrono::duration<double>(last_saved_ - began).count() << std::endl;
}
bool RoarBuildCheckpoint::Due() const {
    return enabled() && options_.interval_seconds > 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - last_saved_).count() >= options_.interval_seconds;
}
bool RoarBuildCheckpoint::StopRequested(RoarBuildPhase phase, uint64_t next_node) const {
    return enabled() && ((options_.stop_requested && *options_.stop_requested) ||
        (phase == RoarBuildPhase::Enhancement && options_.stop_after_nodes && next_node >= options_.stop_after_nodes));
}
void RoarBuildCheckpoint::WriteStatus() const {
    const std::string path = options_.directory + "/status.json", tmp = path + ".tmp";
    std::ofstream out(tmp);
    out << std::setprecision(17) << "{\n  \"version\": 1,\n  \"phase\": \"" << RoarBuildPhaseName(state_.phase)
        << "\",\n  \"nodes\": " << state_.nodes << ",\n  \"next_node\": " << state_.next_node
        << ",\n  \"completed_enhancement_nodes\": " << (state_.phase == RoarBuildPhase::Enhancement ? state_.next_node : state_.nodes)
        << ",\n  \"elapsed_seconds\": " << state_.elapsed_seconds << ",\n  \"resumed\": " << (resumed_ ? "true" : "false") << "\n}\n";
    out.close();
    if (!out || rename(tmp.c_str(), path.c_str())) throw std::runtime_error("cannot publish checkpoint status JSON");
    // This human-readable view is advisory; binary snapshots are authoritative.
}
}  // namespace efanna2e
