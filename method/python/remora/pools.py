"""Fixed query--beam candidate pools used for training."""
import numpy as np
class Pools:
    def __init__(
        self,
        query_ids: np.ndarray,
        beams: np.ndarray,
        offsets: np.ndarray,
        node_ids: np.ndarray,
        targets: np.ndarray,
        exact_scores: np.ndarray,
        primary_scores: np.ndarray,
    ) -> None:
        self.query_ids = np.asarray(query_ids, dtype=np.int64)
        self.beams = np.asarray(beams, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.node_ids = np.asarray(node_ids, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.float32)
        self.exact_scores = np.asarray(exact_scores, dtype=np.float32)
        self.primary_scores = np.asarray(primary_scores, dtype=np.float32)
        pools = self.query_ids.size
        events = self.node_ids.size
        if not (
            pools > 0
            and self.beams.shape == (pools,)
            and self.offsets.shape == (pools + 1,)
            and int(self.offsets[0]) == 0
            and int(self.offsets[-1]) == events
            and np.all(self.offsets[1:] > self.offsets[:-1])
            and self.targets.shape == (events,)
            and self.exact_scores.shape == (events,)
            and self.primary_scores.shape == (events,)
        ):
            raise ValueError("invalid terminal pool cache")

    @property
    def pool_count(self) -> int:
        return int(self.query_ids.size)

    @property
    def event_count(self) -> int:
        return int(self.node_ids.size)

    def bounds(self, pool: int) -> tuple[int, int]:
        return int(self.offsets[pool]), int(self.offsets[pool + 1])


def centered(error, offsets, weights=None):
    lengths = np.diff(offsets)
    error = np.asarray(error, np.float64)
    if weights is None:
        means = np.add.reduceat(error, offsets[:-1]) / lengths
    else:
        means = (np.add.reduceat(weights*error, offsets[:-1])
                 / np.add.reduceat(weights, offsets[:-1]))
    return error - np.repeat(means, lengths)

