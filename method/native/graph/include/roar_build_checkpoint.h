#pragma once

#include <chrono>
#include <csignal>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace efanna2e {

enum class RoarBuildPhase : uint32_t { Projected = 0, Enhancement = 1, DegreeCheck = 2, Merge = 3 };

struct RoarBuildCheckpointOptions {
    std::string directory;
    std::string identity;
    double interval_seconds = 1800;
    uint64_t batch_nodes = 65536;
    uint64_t stop_after_nodes = 0;  // Controlled interruption for validation.
    bool stop_after_projection = false;  // No interruption inside OpenMP loops.
    const volatile std::sig_atomic_t *stop_requested = nullptr;
};

struct RoarBuildCheckpointState {
    uint64_t nodes = 0, queries = 0, next_node = 0;
    uint32_t dimension = 0, metric = 0, topk = 0, degree = 0, beam = 0, entry_point = 0;
    RoarBuildPhase phase = RoarBuildPhase::Projected;
    double elapsed_seconds = 0;
};

class RoarBuildStopped : public std::runtime_error {
 public:
    RoarBuildStopped() : std::runtime_error("Graph build stopped after saving a durable checkpoint; rerun to resume") {}
};

// Fingerprints include canonical path, size, nanosecond mtime, and the first
// and last 64 KiB. No full scan of the billion-vector input is required.
std::string RoarBuildInputIdentity(const std::vector<std::string>& inputs,
                                   const std::string& scorer_options);
const char *RoarBuildPhaseName(RoarBuildPhase phase);

class RoarBuildCheckpoint {
 public:
    using Graph = std::vector<std::vector<uint32_t>>;
    RoarBuildCheckpoint(const RoarBuildCheckpointOptions& options,
                        const RoarBuildCheckpointState& expected);
    ~RoarBuildCheckpoint();
    RoarBuildCheckpoint(const RoarBuildCheckpoint&) = delete;
    RoarBuildCheckpoint& operator=(const RoarBuildCheckpoint&) = delete;
    bool enabled() const { return !options_.directory.empty(); }
    bool resumed() const { return resumed_; }
    const RoarBuildCheckpointState& resume_state() const { return resume_state_; }
    const RoarBuildCheckpointState& state() const { return state_; }
    uint64_t batch_nodes() const { return enabled() ? options_.batch_nodes : state_.nodes; }
    bool Resume(Graph& projected, Graph& supply);
    // Restore the completed immutable projection only. The entire upstream
    // enhancement loop runs again, without batch barriers or node snapshots.
    bool ResumeProjected(Graph& projected);
    void SaveProjected(const Graph& projected, uint32_t entry_point);
    void Save(const Graph& supply, RoarBuildPhase phase, uint64_t next_node);
    bool Due() const;
    bool StopRequested(RoarBuildPhase phase, uint64_t next_node) const;
 private:
    void WriteStatus() const;
    RoarBuildCheckpointOptions options_;
    RoarBuildCheckpointState state_, resume_state_;
    bool resumed_ = false;
    int lock_fd_ = -1;
    double previous_seconds_ = 0;
    std::chrono::steady_clock::time_point started_, last_saved_;
};
}  // namespace efanna2e
