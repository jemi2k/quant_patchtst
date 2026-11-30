"""Fold-local event uniqueness and accounting for the actual minibatch loss."""

from dataclasses import dataclass

import numpy as np
import pyarrow.compute as pc


def interval_uniqueness(starts, ends):
    """Mean reciprocal concurrency on each closed interval of execution ordinals.

    Work and storage depend on the number of supervised events, irrespective
    of the number of underlying executions. Events may share endpoints.
    """
    starts, ends = np.asarray(starts), np.asarray(ends)
    if starts.ndim != 1 or ends.shape != starts.shape:
        raise ValueError("interval starts and ends must be aligned one-dimensional arrays")
    if not starts.size:
        return np.empty(0, dtype=np.float64)
    if starts.dtype.kind not in "iu" or ends.dtype.kind not in "iu":
        raise ValueError("execution ordinals must be integers")
    if np.any(starts < 0) or np.any(ends < starts) or np.any(ends >= np.iinfo(np.int64).max):
        raise ValueError("invalid closed execution interval")
    start = starts.astype(np.int64, copy=False)
    past_end = ends.astype(np.int64, copy=False) + 1
    boundaries, locations = np.unique(np.concatenate((start, past_end)), return_inverse=True)
    left, right = np.split(locations.reshape(-1), 2)
    arrivals = np.bincount(left, minlength=len(boundaries))
    departures = np.bincount(right, minlength=len(boundaries))
    concurrent = np.cumsum(arrivals - departures)[:-1]
    # Extended precision limits cancellation for a short late event after
    # billions of ordinals. An uncovered span contributes zero area.
    area = np.zeros(len(concurrent), dtype=np.longdouble)
    np.divide(np.diff(boundaries).astype(np.longdouble), concurrent, where=concurrent > 0, out=area)
    integral = np.empty(len(boundaries), dtype=np.longdouble)
    integral[0] = 0
    np.cumsum(area, out=integral[1:])
    result = ((integral[right] - integral[left]) / (past_end - start)).astype(np.float64)
    if not np.all(np.isfinite(result) & (result > 0) & (result <= 1.000000001)):
        raise ArithmeticError("execution-interval uniqueness is outside (0, 1]")
    return np.minimum(result, 1.0)


@dataclass(frozen=True)
class FoldWeights:
    assets: tuple
    tasks: tuple
    asset_codes: np.ndarray
    uniqueness: np.ndarray
    weights: np.ndarray


def fold_weights(table, tasks):
    """Compute weights using only the retained training rows of ONE read_fold call.

    Rows are in the input table's order; columns are in model.tasks order.
    Original labels are deliberately not consulted. Each represented asset
    has total weight one for each head with at least one retained event.
    """
    tasks = tuple(tasks)
    if tasks not in (("long",), ("short",), ("long", "short")) or not len(table):
        raise ValueError("expected a nonempty training fold and a supported task order")
    for field in ("asset", "generation", "dib_config", "decision_bar_index", "decision_ordinal"):
        if table[field].null_count:
            raise ValueError("missing training sample identity: " + field)
    if len(pc.unique(table["dib_config"])) != 1:
        raise ValueError("cannot pool DIB configurations when computing fold weights")
    asset_values = table["asset"].to_numpy()
    names, codes = np.unique(asset_values, return_inverse=True)
    codes = codes.reshape(-1).astype(np.int32)
    generation = table["generation"].to_numpy()
    indices = table["decision_bar_index"].to_numpy()
    decision = table["decision_ordinal"].to_numpy()
    unique = np.zeros((len(table), len(tasks)), dtype=np.float64)
    weights = np.zeros_like(unique, dtype=np.float32)
    members = [np.flatnonzero(codes == code) for code in range(len(names))]
    for rows in members:
        if np.any(generation[rows] != generation[rows[0]]) or len(np.unique(indices[rows])) != len(rows):
            raise ValueError("multiple generations or repeated decisions in training stream")
    for col, task in enumerate(tasks):
        valid_col, end_col = table[task + "_valid"], table[task + "_end_ordinal"]
        start_col = table[task + "_start_ordinal"]
        valid = valid_col.to_numpy()
        if valid_col.null_count or valid.dtype != np.bool_ or not np.array_equal(valid, pc.is_valid(end_col).to_numpy()):
            raise ValueError("effective mask and event end ordinals disagree")
        if start_col.null_count or not np.array_equal(start_col.to_numpy(), decision):
            raise ValueError("event starts must equal the decision execution")
        end = pc.fill_null(end_col, -1).to_numpy()
        for rows in members:
            active = rows[valid[rows]]
            if active.size:
                u = interval_uniqueness(decision[active], end[active])
                unique[active, col] = u
                weights[active, col] = u / u.sum()
    if np.any(~weights.any(axis=1)):
        raise ValueError("training table contains a row with no active requested head")
    return FoldWeights(tuple(map(str, names)), tasks, codes, unique, weights)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


class EpochWeightAudit:
    """Account for coefficients and weighted, unreduced BCEs from the same forward.

    Both arrays passed to add are zero at masked positions. The coefficient
    of a valid row is its training weight divided by the sum of the active
    head's weights in the actual batch. Weighted BCEs add to each head's
    scalar minibatch loss. PCGrad acts after these losses have been formed.
    """

    def __init__(self, fold):
        self.fold = fold
        self.seen = np.zeros(len(fold.asset_codes), dtype=bool)
        shape = (len(fold.assets), len(fold.tasks))
        self.coefficients = np.zeros(shape, dtype=np.float64)
        self.coefficients_squared = np.zeros(shape, dtype=np.float64)
        self.contributions = np.zeros(shape, dtype=np.float64)
        self.active_updates = np.zeros(len(fold.tasks), dtype=np.int64)
        self.batches = 0

    def add(self, indices, coefficients, loss_contributions):
        rows = np.asarray(indices)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows):
            raise ValueError("expected nonempty batch row indices")
        if np.any(rows < 0) or np.any(rows >= len(self.seen)):
            raise ValueError("training row index out of bounds")
        if np.any(self.seen[rows]) or len(np.unique(rows)) != len(rows):
            raise ValueError("repeated training sample within epoch")
        coeff = np.asarray(coefficients, dtype=np.float64)
        contribution = np.asarray(loss_contributions, dtype=np.float64)
        w = self.fold.weights[rows].astype(np.float64)
        if coeff.shape != w.shape or contribution.shape != w.shape:
            raise ValueError("expected batch by task loss coefficients and weighted BCE")
        if (not np.all(np.isfinite(coeff)) or not np.all(np.isfinite(contribution))
                or np.any(contribution < 0) or np.any(contribution[w == 0] != 0)
                or np.any(coeff[w == 0] != 0)):
            raise ValueError("nonfinite, negative, or unmasked loss contribution")
        sums = w.sum(axis=0)
        expected = np.divide(w, sums, out=np.zeros_like(w), where=sums > 0)
        if not np.allclose(coeff, expected, rtol=2e-6, atol=0):
            raise ValueError("actual loss coefficients differ from fold-local minibatch weighting")
        self.seen[rows] = True
        self.batches += 1
        self.active_updates += sums > 0
        group = self.fold.asset_codes[rows]
        for col in range(len(self.fold.tasks)):
            c = coeff[:, col]
            for target, values in ((self.coefficients, c), (self.coefficients_squared, c*c),
                                   (self.contributions, contribution[:, col])):
                target[:, col] += np.bincount(group, weights=values, minlength=len(self.fold.assets))

    def finish(self):
        if not np.all(self.seen):
            raise ValueError("incomplete epoch: missing training decisions")
        result = {"batches": self.batches, "sample_visits": int(self.seen.sum()), "tasks": {}}
        for col, task in enumerate(self.fold.tasks):
            w = self.fold.weights[:, col].astype(np.float64)
            u = self.fold.uniqueness[:, col]
            sums = self.coefficients[:, col]
            squares = self.coefficients_squared[:, col]
            losses = self.contributions[:, col]
            n = int(np.count_nonzero(w))
            updates = int(self.active_updates[col])
            summary = dict(active_updates=updates, valid_visits=n,
                           planned_ess=_ratio(w.sum()**2, np.dot(w, w)),
                           realized_ess=_ratio(sums.sum()**2, squares.sum()),
                           mean_step_bce=_ratio(losses.sum(), updates), assets={})
            total_w, total_u, total_c, total_l = w.sum(), u.sum(), sums.sum(), losses.sum()
            for a, asset in enumerate(self.fold.assets):
                rows = self.fold.asset_codes == a
                aw, au = w[rows], u[rows]
                num = int(np.count_nonzero(aw))
                sw, su = aw.sum(), au.sum()
                summary["assets"][asset] = dict(valid_visits=num, unweighted_sample_share=_ratio(num, n),
                    uniqueness_sum=float(su), uniqueness_share=_ratio(su, total_u),
                    planned_weight_sum=float(sw), planned_weight_share=_ratio(sw, total_w),
                    planned_ess=_ratio(sw**2, np.dot(aw, aw)), realized_coefficient_sum=float(sums[a]),
                    realized_weight_share=_ratio(sums[a], total_c), realized_ess=_ratio(sums[a]**2, squares[a]),
                    weighted_bce_sum=float(losses[a]), realized_bce_share=_ratio(losses[a], total_l),
                    contribution_to_mean_step_bce=_ratio(losses[a], updates))
            result["tasks"][task] = summary
        return result
