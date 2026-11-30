"""Calendar CPCV for one DIB configuration, on integer UTC milliseconds.

Sample arrays stay in their own asset's DIB order. Training exclusions use
the pooled test-event union, while checking input prices in each local tape.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


LOOKBACK = 96
GROUPS = tuple(range(1, 9))
SPLITS = tuple(combinations(GROUPS, 2))
# Canonical pair order is the same as in SPLITS, including for pairs involving G8.
PATHS = (
    ((1, 8), (2, 7), (3, 6), (4, 5)),
    ((2, 8), (1, 3), (4, 7), (5, 6)),
    ((3, 8), (2, 4), (1, 5), (6, 7)),
    ((4, 8), (3, 5), (2, 6), (1, 7)),
    ((5, 8), (4, 6), (3, 7), (1, 2)),
    ((6, 8), (5, 7), (1, 4), (2, 3)),
    ((7, 8), (1, 6), (2, 5), (3, 4)),
)


def validate_design():
    """Check both the test-pair partition and the group partition within each path."""
    all_pairs = [pair for path in PATHS for pair in path]
    if len(PATHS) != 7 or len(SPLITS) != 28 or sorted(all_pairs) != list(SPLITS):
        raise ValueError("paths must partition the 28 distinct pairs")
    for path in PATHS:
        if len(path) != 4 or sorted(g for pair in path for g in pair) != list(GROUPS):
            raise ValueError("each path must use each test group exactly once")


def calendar_edges(start_ms, holdout_ms):
    """Eight half-open periods with widths differing by at most one millisecond."""
    if not all(isinstance(t, (int, np.integer)) and not isinstance(t, bool)
               for t in (start_ms, holdout_ms)):
        raise TypeError("calendar bounds require integer UTC epoch milliseconds")
    start, stop = int(start_ms), int(holdout_ms)
    if stop - start < 8:
        raise ValueError("development calendar must have eight nonempty millisecond intervals")
    return np.asarray([start + (g * (stop - start)) // 8 for g in range(9)], dtype=np.int64)


def _int_vector(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


def _mask(values, length, name):
    array = np.asarray(values)
    if array.shape != (length,) or array.dtype != np.bool_:
        raise ValueError(f"{name} must be a boolean mask with {length} entries")
    return array


@dataclass
class Prepared:
    close_times: np.ndarray
    decision_indices: np.ndarray
    decision_time: np.ndarray
    edges: np.ndarray
    group: np.ndarray
    long_valid: np.ndarray
    short_valid: np.ndarray
    long_censored: np.ndarray
    short_censored: np.ndarray
    event_end: np.ndarray
    complete_window: np.ndarray
    eligible: np.ndarray
    dib_config: str


def prepare_stream(close_times, decision_indices, long_valid, short_valid,
                   long_end, short_end, edges, *, complete_window=None, dib_config=None):
    """Apply task-specific holdout restrictions before deriving candidate event unions.

    All task starts must already have been verified as decision close times.
    End times are int64 with arbitrary integer fill values allowed for invalid
    tasks. Group 0 marks a holdout decision. Its original masks are retained
    for a separately isolated evaluation. Source history is never sliced.
    """
    times = _int_vector(close_times, "close_times")
    decision = _int_vector(decision_indices, "decision_indices")
    edges = _int_vector(edges, "edges")
    if len(edges) != 9 or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("eight ordered calendar groups are required")
    if np.any(times[1:] < times[:-1]):
        raise ValueError("DIB close timestamps decrease")
    if (np.any(decision[1:] <= decision[:-1]) or np.any(decision < 0) or np.any(decision >= len(times))):
        raise ValueError("invalid decision bar indices")
    decision_time = times[decision]
    if np.any(decision_time < edges[0]):
        raise ValueError("decision precedes the development calendar")
    group = np.searchsorted(edges, decision_time, side="right").astype(np.uint8)
    development = group <= len(GROUPS)
    group[~development] = 0
    history = decision >= LOOKBACK - 1
    if complete_window is not None:
        history &= _mask(complete_window, len(decision), "complete_window")

    def head(valid, endings, name):
        valid = _mask(valid, len(decision), name + "_valid")
        end = _int_vector(endings, name + "_end")
        if end.shape != decision.shape or np.any(end[valid] < decision_time[valid]):
            raise ValueError(f"missing or reversed {name} event end")
        censored = development & valid & (end >= edges[-1])
        return valid & ~censored, censored, end

    lv, lc, le = head(long_valid, long_end, "long")
    sv, sc, se = head(short_valid, short_end, "short")
    # The two valid intervals have a common start even when they end on
    # different trades. Their union is exactly [decision, last valid end].
    event_end = np.maximum(np.where(lv, le, decision_time), np.where(sv, se, decision_time))
    return Prepared(times, decision, decision_time, edges, group, lv, sv, lc, sc,
                    event_end, history, history & (lv | sv), dib_config)


def _test_intervals(streams, test):
    starts = np.concatenate([stream.decision_time[test[key]] for key, stream in streams.items()])
    ends = np.concatenate([stream.event_end[test[key]] for key, stream in streams.items()])
    if len(starts) == 0:
        return starts, ends
    order = np.argsort(starts, kind="stable")
    starts = starts[order]
    running_end = np.maximum.accumulate(ends[order])
    next_start = np.flatnonzero(starts[1:] > running_end[:-1]) + 1
    return starts[np.r_[0, next_start]], running_end[np.r_[next_start - 1, len(starts) - 1]]


def _overlaps(starts, ends, left, right):
    """Closed interval search, including an event or input on either endpoint."""
    if len(starts) == 0:
        return np.zeros(len(left), dtype=bool)
    index = np.searchsorted(ends, left, side="left")
    return (index < len(starts)) & (starts[np.minimum(index, len(starts) - 1)] <= right)


@dataclass
class SplitMasks:
    train: np.ndarray
    test: np.ndarray
    purged: np.ndarray
    embargoed: np.ndarray


def split_masks(streams, pair):
    """Use one configuration's assets. Reason flags may both be true on one row.

    The test calendar protects all local input observations in its two groups,
    even when there are no eligible test decisions there. Event overlap uses
    only actual eligible test events. Each training window is queried via the
    prefix count of protected closes, preserving exact bar membership.
    """
    pair = tuple(sorted(pair))
    if pair not in SPLITS or not streams:
        raise ValueError("a valid test pair and at least one asset are required")
    if len({s.dib_config for s in streams.values()}) != 1:
        raise ValueError("cannot pool assets from different DIB configurations")
    edges = next(iter(streams.values())).edges
    if any(not np.array_equal(s.edges, edges) for s in streams.values()):
        raise ValueError("assets must use common calendar edges")
    g, h = pair
    test = {key: s.eligible & ((s.group == g) | (s.group == h)) for key, s in streams.items()}
    starts, ends = _test_intervals(streams, test)
    result = {}
    for key, s in streams.items():
        candidate = s.eligible & (s.group != 0) & ~test[key]
        purged = candidate & _overlaps(starts, ends, s.decision_time, s.event_end)
        # Only close observations are direct model inputs. A slow DIB may
        # span a whole protected interval without contributing a close in it.
        times = s.close_times
        protected = _overlaps(starts, ends, times, times)
        for group in pair:
            protected |= (times >= edges[group - 1]) & (times < edges[group])
        prefix = np.empty(len(times) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(protected, dtype=np.int64, out=prefix[1:])
        after = s.decision_indices + 1
        embargoed = candidate & (prefix[after] > prefix[np.maximum(0, after - LOOKBACK)])
        result[key] = SplitMasks(candidate & ~purged & ~embargoed, test[key], purged, embargoed)
    return result


def reconstruct_path(path_number, group_members, fold_predictions):
    """Route keyed OOS predictions for one configuration/model/head into calendar order.

    group_members maps all eight group numbers to sequences of sample keys in
    chronological order (including deterministic asset/bar-index tie breaks).
    Predictions for each canonical fold pair must exactly cover the expected
    keys in those two groups. A prediction value can be a vector or scalar.
    """
    if path_number not in range(1, 8) or set(group_members) != set(GROUPS):
        raise ValueError("specify a path number from 1 through 7 and all eight groups")
    members = {g: tuple(group_members[g]) for g in GROUPS}
    keys = [key for group in GROUPS for key in members[group]]
    if len(set(keys)) != len(keys):
        raise ValueError("sample key occurs more than once in the path")
    pair_for = {}
    for pair in PATHS[path_number - 1]:
        g, h = pair
        if pair not in fold_predictions or set(fold_predictions[pair]) != set(members[g] + members[h]):
            raise ValueError(f"fold predictions differ from expected test membership: {pair}")
        pair_for[g] = pair_for[h] = pair
    return [(key, fold_predictions[pair_for[g]][key], pair_for[g])
            for g in GROUPS for key in members[g]]
