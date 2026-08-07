from __future__ import annotations

import numpy as np


class TemporalActionAggregator:
    """Recency-weighted aggregation of overlapping ACT chunks."""

    def __init__(
        self,
        chunk_size=60,
        action_dim=14,
        decay=0.01,
    ):
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.decay = float(decay)
        self._chunks: dict[int, np.ndarray] = {}

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")

        if self.decay < 0:
            raise ValueError("decay must be nonnegative")

    def reset(self):
        self._chunks.clear()

    @property
    def stored_chunk_count(self):
        return len(self._chunks)

    def add_chunk(self, query_step, actions):
        query_step = int(query_step)

        if query_step < 0:
            raise ValueError("query_step must be nonnegative")

        actions = np.asarray(
            actions,
            dtype=np.float32,
        )

        expected_shape = (
            self.chunk_size,
            self.action_dim,
        )

        if actions.shape != expected_shape:
            raise ValueError(
                f"Expected actions shape {expected_shape}, "
                f"got {actions.shape}"
            )

        if not np.isfinite(actions).all():
            raise ValueError(
                "Action chunk contains NaN or Inf"
            )

        self._chunks[query_step] = actions.copy()

        # A chunk older than this can no longer contribute to
        # the current or any future timestep.
        earliest_useful_step = (
            query_step - self.chunk_size + 1
        )

        expired = [
            source_step
            for source_step in self._chunks
            if source_step < earliest_useful_step
        ]

        for source_step in expired:
            del self._chunks[source_step]

    def action_for_step(self, current_step):
        current_step = int(current_step)

        if current_step < 0:
            raise ValueError(
                "current_step must be nonnegative"
            )

        candidates = []
        ages = []
        source_steps = []

        for source_step in sorted(self._chunks):
            offset = current_step - source_step

            if not 0 <= offset < self.chunk_size:
                continue

            candidates.append(
                self._chunks[source_step][offset]
            )
            ages.append(current_step - source_step)
            source_steps.append(source_step)

        if not candidates:
            raise RuntimeError(
                f"No prediction is available for step "
                f"{current_step}"
            )

        candidates_array = np.stack(
            candidates,
            axis=0,
        ).astype(np.float64)

        ages_array = np.asarray(
            ages,
            dtype=np.float64,
        )

        # Newer chunks have smaller ages and receive more weight.
        weights = np.exp(
            -self.decay * ages_array
        )
        weights /= weights.sum()

        aggregated = np.sum(
            candidates_array
            * weights[:, None],
            axis=0,
        ).astype(np.float32)

        if aggregated.shape != (self.action_dim,):
            raise RuntimeError(
                f"Bad aggregated shape: {aggregated.shape}"
            )

        if not np.isfinite(aggregated).all():
            raise RuntimeError(
                "Aggregated action contains NaN or Inf"
            )

        metadata = {
            "current_step": current_step,
            "prediction_count": len(candidates),
            "source_steps": source_steps,
            "ages": ages_array.tolist(),
            "weights": weights.tolist(),
        }

        return aggregated, metadata
