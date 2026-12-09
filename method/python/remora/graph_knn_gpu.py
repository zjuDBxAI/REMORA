"""Exhaustive multi-GPU FP32 IP KNN with deterministic ties and durable resume.

Database blocks are sharded across all requested GPUs. A completed block is
merged for every query and committed atomically. No graph is built or modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import fcntl
import json
import mmap
import os
from pathlib import Path
import signal
import struct
import sys
import time

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import faiss
import numpy as np

from .graph_io import file_id, identity, matrix, matrix_header
from .graph_knn_cpu import INVALID_ID, _load_checkpoint, _save_checkpoint, validate_topk

ALGORITHM = "faiss-gpu-flat-ip-v1-base-outer-deterministic-topk"


def implementation(devices):
    if (not hasattr(faiss, "GpuIndexFlatIP") or not devices or len(set(devices)) != len(devices)
            or any(d < 0 or d >= faiss.get_num_gpus() for d in devices)):
        raise ValueError("Requested Faiss GPUs are not available")
    return dict(faiss_version=faiss.__version__, faiss_compile_options=faiss.get_compile_options().strip(),
                devices=list(devices), scoring="Exhaustive FP32 Flat IP; useFloat16=false; NVIDIA_TF32_OVERRIDE=0",
                cutoff_ties="ascending global node ID; GPU probe expansion and GPU full-score fallback",
                merge="Faiss native ResultHeap; one union merge per base block with boundary-tie repair")


def sorted_topk(ids, scores, k):
    order = np.lexsort((ids, -scores), axis=1)[:, :k]
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(scores, order, axis=1)


def merge_topk(parts, k, *, threads=8, batch_size=1024):
    """Native merge; repair only rows with competing cutoff ties.

    Faiss ResultHeap alone can discard the smaller ID at a cutoff tie. A
    candidate count certifies when this happened; only those rows are sorted
    across all input lists. Thus no ID-sign tricks or score perturbations.
    """
    faiss.omp_set_num_threads(threads)
    nq = len(parts[0][0])
    ids = np.empty((nq, k), dtype=np.uint32); scores = np.empty((nq, k), dtype=np.float32)
    for begin in range(0, nq, batch_size):
        end = min(begin + batch_size, nq)
        heap = faiss.ResultHeap(end - begin, k, keep_max=True)
        sliced = [(np.asarray(i[begin:end]), np.asarray(s[begin:end])) for i, s in parts]
        for local_ids, local_scores in sliced:
            heap.add_result(local_scores, local_ids)
        heap.finalize()
        invalid = heap.I < 0
        heap.I[invalid] = INVALID_ID; heap.D[invalid] = -np.inf
        output_i, output_s = sorted_topk(heap.I, heap.D, k)
        cutoff = output_s[:, -1:]
        available = sum(((s == cutoff) & (i != INVALID_ID)).sum(axis=1) for i, s in sliced)
        retained = ((output_s == cutoff) & (output_i != INVALID_ID)).sum(axis=1)
        tied = np.flatnonzero(available > retained)
        if len(tied):
            candidate_i = np.concatenate([i[tied] for i, _ in sliced], axis=1)
            candidate_s = np.concatenate([s[tied] for _, s in sliced], axis=1)
            output_i[tied], output_s[tied] = sorted_topk(candidate_i, candidate_s, k)
        ids[begin:end] = output_i; scores[begin:end] = output_s
    return ids, scores


class Shard:
    def __init__(self, base, begin, end, device, stop):
        self.begin, self.end, self.device, self.stop = begin, end, device, stop
        self.completed_queries = 0; self.tie_queries = 0; self.full_score_queries = 0
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.ready = self.executor.submit(self._load, base)

    def _load(self, base):
        faiss.omp_set_num_threads(1)
        self.resources = faiss.StandardGpuResources()
        self.resources.setTempMemory(1536 * 1024**2); self.resources.setPinnedMemory(64 * 1024**2)
        config = faiss.GpuIndexFlatConfig(); config.device = self.device; config.useFloat16 = False
        self.index = faiss.GpuIndexFlatIP(self.resources, base.shape[1], config)
        self._replace_values(base)

    def _replace_values(self, base):
        faiss.omp_set_num_threads(1)
        self.index.reset()
        self.values = np.ascontiguousarray(base[self.begin:self.end], dtype=np.float32)
        if not np.isfinite(self.values).all():
            raise ValueError(f"Nonfinite base vectors near {self.begin}")
        self.index.add(self.values)

    def reload(self, base, begin, end):
        # The preceding search has finished before this is called. Reuse the
        # same GPU context, resources, index and executor for the next block.
        self.begin, self.end = begin, end
        self.completed_queries = 0; self.tie_queries = 0; self.full_score_queries = 0
        self.ready = self.executor.submit(self._replace_values, base)
        return self.ready

    def _select(self, queries, k):
        count = min(k, self.end - self.begin)
        probe = min(count + 1, self.end - self.begin)
        distances, local = self.index.search(queries, probe)
        if not np.isfinite(distances).all() or np.any(local < 0):
            raise ValueError("Invalid Faiss GPU FP32 scores/IDs")
        ids, scores = sorted_topk(local, distances, count)
        bad = np.flatnonzero(distances[:, count - 1] == distances[:, count]) if probe > count else np.empty(0, dtype=np.int64)
        self.tie_queries += len(bad)
        while len(bad) and probe < min(2048, self.end - self.begin):
            probe = min(max(probe * 2, count + 1), 2048, self.end - self.begin)
            d, i = self.index.search(np.ascontiguousarray(queries[bad]), probe)
            if not np.isfinite(d).all() or np.any(i < 0):
                raise ValueError("Invalid GPU expanded tie probe")
            ids[bad], scores[bad] = sorted_topk(i, d, count)
            bad = bad[np.flatnonzero(d[:, count - 1] == d[:, -1])] if probe < self.end - self.begin else np.empty(0, dtype=np.int64)
        # This rare path still computes all inner products using Faiss GPU.
        self.full_score_queries += len(bad)
        for begin in range(0, len(bad), 8):
            selected = bad[begin:begin + 8]
            dense = faiss.pairwise_distance_gpu(self.resources, np.ascontiguousarray(queries[selected]),
                                               self.values, metric=faiss.METRIC_INNER_PRODUCT, device=self.device)
            if not np.isfinite(dense).all():
                raise ValueError("Nonfinite full-score GPU tie repair")
            for offset, row in enumerate(dense):
                candidates = np.argpartition(-row, count - 1)[:count]
                cutoff = row[candidates].min()
                higher = np.flatnonzero(row > cutoff)
                equal = np.flatnonzero(row == cutoff)[:count - len(higher)]
                chosen = np.concatenate((higher, equal))
                order = np.lexsort((chosen, -row[chosen]))
                ids[selected[offset]] = chosen[order]; scores[selected[offset]] = row[chosen[order]]
        return (ids + self.begin).astype(np.uint32), scores

    def _search(self, queries, k, batch_size, zero_queries=None):
        faiss.omp_set_num_threads(1)
        count = min(k, self.end - self.begin)
        ids = np.empty((len(queries), count), dtype=np.uint32)
        scores = np.empty((len(queries), count), dtype=np.float32)
        for begin in range(0, len(queries), batch_size):
            if self.stop:
                raise InterruptedError(self.stop[0])
            q = queries[begin:begin + batch_size]
            # A finite database has exact zero scores for a zero query.
            zero = np.all(q == 0, axis=1) if zero_queries is None else zero_queries[begin:begin+len(q)]
            if not np.any(zero):
                # The usual case is already contiguous: avoid copying every
                # query again for each GPU and each database block.
                i, s = self._select(np.ascontiguousarray(q), k)
                ids[begin:begin+len(q)] = i; scores[begin:begin+len(q)] = s
            else:
                active = np.flatnonzero(~zero)
                if len(active):
                    i, s = self._select(np.ascontiguousarray(q[active]), k)
                    ids[begin + active] = i; scores[begin + active] = s
                locations = begin + np.flatnonzero(zero)
                ids[locations] = self.begin + np.arange(count, dtype=np.uint32); scores[locations] = 0
            self.completed_queries = begin + len(q)
        return ids, scores

    def search(self, queries, k, batch_size, zero_queries=None):
        return self.executor.submit(self._search, queries, k, batch_size, zero_queries)

    def close(self):
        def release():
            for name in ("index", "resources", "values"):
                if hasattr(self, name):
                    delattr(self, name)
        self.executor.submit(release).result(); self.executor.shutdown()


def validate_chunked(ids, scores, seen, k):
    for begin in range(0, len(ids), 10000):
        validate_topk(ids[begin:begin + 10000], scores[begin:begin + 10000], seen, k)


def memory_status(cgroup_root=Path("/sys/fs/cgroup"), meminfo_path=Path("/proc/meminfo")):
    """Estimate allocatable memory without treating clean inactive cache as RAM in use.

    memory.current includes Linux file cache. Only clean inactive file pages
    are discounted; dirty/writeback pages and shared memory remain charged.
    Host MemAvailable also bounds the estimate when the host is under pressure.
    """
    cgroup_root = Path(cgroup_root)
    limit_text = (cgroup_root / "memory.max").read_text().strip()
    current = int((cgroup_root / "memory.current").read_text())
    stats = dict((key, int(value)) for key, value in
                 (line.split() for line in (cgroup_root / "memory.stat").read_text().splitlines()))
    # Conservatively charge all dirty/writeback/shared pages to the inactive
    # subset: memory.stat does not expose their exact overlap with that subset.
    nonreclaimable = (stats.get("shmem", 0) + stats.get("file_dirty", 0)
                      + stats.get("file_writeback", 0))
    clean_file = max(0, stats.get("file", 0) - nonreclaimable)
    clean_inactive = max(0, stats.get("inactive_file", 0) - nonreclaimable)
    reclaimable = max(0, min(current, clean_inactive, clean_file))
    limit = None if limit_text == "max" else int(limit_text)
    host_available = None
    for line in Path(meminfo_path).read_text().splitlines():
        if line.startswith("MemAvailable:"):
            host_available = int(line.split()[1]) * 1024
            break
    headroom = None if limit is None else max(0, limit - current + reclaimable)
    estimates = [value for value in (headroom, host_available) if value is not None]
    return dict(cgroup_limit_bytes=limit, cgroup_current_bytes=current,
        cgroup_raw_headroom_bytes=None if limit is None else max(0, limit-current),
        clean_inactive_file_bytes=reclaimable,
        cgroup_working_set_bytes=max(0, current-reclaimable),
        cgroup_available_bytes=headroom, host_available_bytes=host_available,
        available_bytes=min(estimates) if estimates else None,
        anonymous_bytes=stats.get("anon", 0), file_cache_bytes=stats.get("file", 0))


MINIMUM_HEADROOM_BYTES = 96 * 1024**3


def memory_guard(minimum_headroom=None):
    if minimum_headroom is None:
        minimum_headroom = MINIMUM_HEADROOM_BYTES
    status = memory_status()
    available = status["available_bytes"]
    if available is not None and available < minimum_headroom:
        raise MemoryError("GPU KNN has insufficient allocatable memory after accounting for "
                          "clean inactive file cache: " + json.dumps(status))
    return status


def scan(base, queries, k, *, devices, block_rows, query_batch_size, signature,
         checkpoint_path, progress=None, stop=None, base_fd=None, checkpoint_interval_s=300,
         merge_threads=8):
    impl = implementation(devices)
    if (base.ndim != 2 or queries.ndim != 2 or base.shape[1] != queries.shape[1]
            or not len(queries) or not 0 < k <= min(2047, len(base)) or len(base) > INVALID_ID
            or min(block_rows, query_batch_size) <= 0 or block_rows < len(devices)):
        raise ValueError("Invalid exhaustive GPU scan shapes/limits")
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    zero_queries = np.empty(len(queries), dtype=np.bool_)
    for begin in range(0, len(queries), 65536):
        chunk = queries[begin:begin + 65536]
        if not np.isfinite(chunk).all():
            raise ValueError("Nonfinite construction queries")
        zero_queries[begin:begin+len(chunk)] = np.all(chunk == 0, axis=1)
    checkpoint_path = Path(checkpoint_path); nq, total = len(queries), len(base)
    if checkpoint_path.exists():
        seen, ids, scores, repaired = _load_checkpoint(checkpoint_path, signature, nq, k, total, block_rows)
    else:
        seen, repaired = 0, 0
        ids = np.full((nq, k), INVALID_ID, dtype=np.uint32)
        scores = np.full((nq, k), -np.inf, dtype=np.float32)
    stopped = stop if stop is not None else []
    started = time.monotonic(); resume_from = seen; full_repairs = 0
    workers = []
    try:
        for begin in range(seen, total, block_rows):
            if stopped:
                raise InterruptedError(stopped[0])
            memory_guard()
            end = min(begin + block_rows, total); count = end - begin
            used = devices[:min(len(devices), count)]
            if not workers:
                for n, device in enumerate(used):
                    workers.append(Shard(base, begin + count * n // len(used),
                                         begin + count * (n + 1) // len(used), device, stopped))
            else:
                for n in range(len(used)):
                    workers[n].reload(base, begin + count * n // len(used),
                                      begin + count * (n + 1) // len(used))
            shards = workers[:len(used)]
            for shard in shards:
                shard.ready.result()
            if base_fd is not None and hasattr(base, "_mmap"):
                base._mmap.madvise(mmap.MADV_DONTNEED)
                os.posix_fadvise(base_fd, 8 + begin * base.shape[1] * 4, count * base.shape[1] * 4,
                                 os.POSIX_FADV_DONTNEED)
            futures = [s.search(queries, k, query_batch_size, zero_queries) for s in shards]
            while True:
                _, pending = wait(futures, timeout=15)
                for future in futures:
                    if future.done() and future.exception() is not None:
                        raise future.exception()
                memory_guard()
                if progress:
                    done = [s.completed_queries for s in shards]
                    work = begin * nq + sum(q * (s.end - s.begin) for q, s in zip(done, shards))
                    progress(dict(phase="scoring", completed_rows=begin, total_rows=total,
                                  queries=nq, k=k, work_percent=100 * work / (nq * total),
                                  current_block_query_counts=done, checkpoint_rows=seen,
                                  checkpoint_written=False, elapsed_s=time.monotonic()-started,
                                  resume_from=resume_from, tie_repair_queries=repaired + sum(s.tie_queries for s in shards)))
                if not pending:
                    break
            parts = [f.result() for f in futures]
            if stopped:
                raise InterruptedError(stopped[0])
            # TopK of the union is associative under the same score/ID order.
            # Merge the prior prefix and all GPUs together, removing the old
            # local-merge -> prefix-merge pass and its full-size intermediates.
            ids, scores = merge_topk([(ids, scores), *parts], k, threads=merge_threads)
            repaired += sum(s.tie_queries for s in shards)
            full_repairs += sum(s.full_score_queries for s in shards)
            del parts, futures
            seen = end
            validate_chunked(ids, scores, seen, k)
            # Each fully processed block is durable; never claim a partial block.
            _save_checkpoint(checkpoint_path, signature, seen, ids, scores, repaired)
            if progress:
                progress(dict(phase="checkpoint", completed_rows=seen, total_rows=total, queries=nq, k=k,
                              work_percent=100 * seen / total, current_block_query_counts=[], checkpoint_rows=seen,
                              checkpoint_written=True, elapsed_s=time.monotonic()-started, resume_from=resume_from,
                              tie_repair_queries=repaired))
    except BaseException as error:
        if not stopped:
            stopped.append(str(error))
        raise
    finally:
        for worker in workers:
            worker.close()
    validate_chunked(ids, scores, total, k)
    return ids, scores, dict(resume_from=resume_from, checkpoint_rows=seen,
                            tie_repair_queries=repaired, full_score_tie_queries_this_attempt=full_repairs, **impl)


def write_streaming_matrix(path, values, dtype):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(struct.pack("<II", *values.shape))
        for begin in range(0, len(values), 65536):
            stream.write(memoryview(np.ascontiguousarray(values[begin:begin + 65536], dtype=dtype)))
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path); matrix_header(path, dtype)

