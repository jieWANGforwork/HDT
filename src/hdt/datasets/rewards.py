from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pad_to_length(values: Sequence[float], length: int, pad_value: float) -> list[float]:
    values = list(values)
    if len(values) >= length:
        return values[:length]
    return values + [pad_value] * (length - len(values))


def compute_inter_returns(
    sessions: Sequence[Sequence[int]], item_embeddings: np.ndarray, state_size: int
) -> np.ndarray:
    """Eq. 2. Return values before each completed session and before the next one.

    Use the fixed item vectors used for reward construction. The squared norm
    of the sum of unit vectors gives all pairwise cosines without a dense matrix.
    """
    total = np.zeros(item_embeddings.shape[1], dtype=np.float64)
    count = 0
    returns = [2.0]
    for items in sessions:
        # Match the replay window, including the final action.
        ids = np.asarray(items[-(state_size + 1):], dtype=np.int64)
        if len(ids) < 2 or ids.min() < 0 or ids.max() >= len(item_embeddings):
            raise ValueError("Invalid completed session or missing reward vectors")
        vectors = np.asarray(item_embeddings[ids], dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Expected finite, non-zero reward vectors")
        total += (vectors / norms).sum(axis=0)
        count += len(ids)
        mean_cosine = (total @ total - count) / (count * (count - 1))
        returns.append(2.0 - (1.0 - mean_cosine))
    return np.asarray(returns, dtype=np.float32)


def novelty_suffixes(actions: np.ndarray, tail: np.ndarray, pad_item: int) -> np.ndarray:
    """Eq. 7. Count long-tail actions at and after t, excluding padding."""
    valid = actions != pad_item
    flags = np.zeros(actions.shape, dtype=np.float32)
    flags[valid] = tail[actions[valid]]
    return np.cumsum(flags[..., ::-1], axis=-1)[..., ::-1].copy()


def compute_novelty_returns(
    history: Sequence[int],
    actions: Sequence[int],
    less_popular_items: set[int] | Sequence[int],
    pad_item: int,
    state_size: int = 20,
) -> tuple[list[int], list[float]]:
    """Action-aligned novelty indicators and suffix counts. The initial item is a state."""
    del history  # Retain the public helper signature.
    observed = [item for item in actions if item != pad_item][-state_size:]
    ids = np.asarray(pad_to_length(observed, state_size, pad_item), dtype=np.int64)
    tail = np.zeros(pad_item + 1, dtype=bool)
    tail[list(less_popular_items)] = True
    tail[pad_item] = False
    return tail[ids].astype(int).tolist(), novelty_suffixes(ids, tail, pad_item).tolist()


def compute_diversity_returns(
    history: Sequence[int],
    actions: Sequence[int],
    similarity_matrix: np.ndarray,
    pad_item: int,
    state_size: int = 20,
) -> tuple[list[float], list[float]]:
    """Eq. 8. Regress final dissimilarity minus dissimilarity of the observed prefix."""

    sequence = list(history)
    valid_actions = [item for item in actions if item != pad_item]
    if valid_actions:
        sequence = sequence[: len(valid_actions)]
        sequence.append(valid_actions[-1])
        sequence = sequence[-(state_size + 1):]
    valid_len = sum(1 for item in sequence if item != pad_item)
    if valid_len <= 1:
        return [-1.0] * state_size, [-1.0] * state_size

    sims = similarity_matrix.take(sequence[:valid_len], 0).take(sequence[:valid_len], 1)
    scores: list[float] = []
    for j in range(1, valid_len):
        prefix_sum = sims.take(range(j + 1), 0).take(range(j + 1), 1).sum() - (j + 1)
        avg_sim = prefix_sum / float(j * (j + 1))
        scores.append(float(1 - avg_sim))

    returns = [scores[valid_len - 2]]
    for j in range(1, valid_len - 1):
        returns.append(scores[valid_len - 2] - scores[j - 1])

    return (
        pad_to_length(scores, state_size, -1.0),
        pad_to_length(returns, state_size, -1.0),
    )
