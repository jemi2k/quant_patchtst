"""Small tapes exercise exact CPCV endpoint and bar-window semantics."""

import unittest

import numpy as np

from data_engine.cpcv_split import (
    GROUPS, PATHS, SPLITS, calendar_edges, prepare_stream, reconstruct_path, split_masks, validate_design,
)


EDGES = calendar_edges(0, 800)


def stream(tape, indices, le, se, *, edges=EDGES, cfg="fixed5k", complete=None):
    lv, sv = [np.array([end is not None for end in values], dtype=bool) for values in (le, se)]
    le, se = [[-1 if end is None else end for end in values] for values in (le, se)]
    return prepare_stream(tape, indices, lv, sv, le, se, edges, complete_window=complete, dib_config=cfg)


class CalendarTests(unittest.TestCase):
    def test_prescribed_paths_and_exact_membership(self):
        validate_design()
        self.assertEqual(len(SPLITS), 28)
        # Read columns in the user's P1-P7 table, preserving the partner of G8.
        for p in range(1, 8):
            self.assertIn((p, 8), PATHS[p-1])
            partners = [((p - 1 + j) % 7 + 1, (p - 1 - j) % 7 + 1) for j in range(1, 4)]
            self.assertEqual(PATHS[p-1][1:], tuple(tuple(sorted(pair)) for pair in partners))
        self.assertEqual({pair for path in PATHS for pair in path}, set(SPLITS))

    def test_only_designated_fold_contributes_a_group_prediction(self):
        groups = {g: [(g, "A"), (g, "B")] if g % 3 else [] for g in GROUPS}
        preds = {pair: {key: (pair, key) for g in pair for key in groups[g]} for pair in SPLITS}
        for path in range(1, 8):
            routed = reconstruct_path(path, groups, preds)
            self.assertEqual([row[0] for row in routed], [key for g in GROUPS for key in groups[g]])
            for key, prediction, fold in routed:
                self.assertIn(fold, PATHS[path-1])
                self.assertIn(key[0], fold)
                self.assertEqual(prediction, (fold, key))
        corrupt = dict(preds)
        corrupt[(1, 8)] = dict(preds[(1, 8)], leaked=1)
        with self.assertRaisesRegex(ValueError, "membership"):
            reconstruct_path(1, groups, corrupt)
        corrupt[(1, 8)] = {}
        with self.assertRaisesRegex(ValueError, "membership"):
            reconstruct_path(1, groups, corrupt)
        with self.assertRaisesRegex(ValueError, "more than once"):
            reconstruct_path(1, {**groups, 2: groups[1]}, preds)

    def test_half_open_boundaries_and_unequal_inceptions(self):
        edges = calendar_edges(100, 911)
        self.assertEqual((edges[0], edges[-1]), (100, 911))
        self.assertLessEqual(np.ptp(np.diff(edges)), 1)
        events = [int(edges[0]), int(edges[1]-1), int(edges[1]), int(edges[-1]-1),
                  int(edges[-1]), int(edges[-1])+1]
        a = stream([100]*95 + events, range(95, 101), events, events, edges=edges)
        b = stream([int(edges[4])]*96, [95], [edges[4]], [edges[4]], edges=edges)
        self.assertEqual(a.group.tolist(), [1, 1, 2, 8, 0, 0])
        self.assertEqual(b.group.tolist(), [5])
        out = split_masks({"early": a, "late": b}, (5, 6))
        self.assertEqual(out["early"].test.sum(), 0)
        self.assertEqual(out["late"].test.sum(), 1)


class ProtectionTests(unittest.TestCase):
    def test_cross_asset_union_and_touching_endpoints(self):
        # Test A's short stays open beyond its calendar group after its Long ends.
        a = stream([10]*95 + [165], [95], [205], [275])
        b = stream([10]*95 + [80, 90, 225, 275, 305], range(95, 100),
                   [160, 91, None, 275, 305], [165, None, 225, None, 305])
        out = split_masks({"A": a, "B": b}, (2, 6))
        self.assertEqual(out["A"].test.tolist(), [True])
        self.assertEqual(out["B"].purged.tolist(), [True, False, True, True, False])
        self.assertEqual(out["B"].embargoed.tolist(), [False, False, True, True, True])
        self.assertEqual(out["B"].train.tolist(), [False, True, False, False, False])
        # B@90 shares older pre-test history with A's input but remains trainable.

    def test_exact_depth_first_and_last_close_and_insufficient_history(self):
        tape = [50]*95 + [150] + list(range(220, 316))
        ends = [50, 150, 314, 315]
        a = stream(tape, [94, 95, 190, 191], ends, ends)
        self.assertEqual(a.complete_window.tolist(), [False, True, True, True])
        flags = split_masks({"A": a}, (2, 6))["A"]
        self.assertEqual(flags.test.tolist(), [False, True, False, False])
        self.assertEqual(flags.embargoed.tolist(), [False, False, True, False])
        self.assertEqual(flags.train.tolist(), [False, False, False, True])

    def test_no_closes_in_protected_interval_and_actual_extension(self):
        a = stream([20]*95+[150], [95], [250], [160])
        b = stream([30]*95+[350], [95], [355], [360])  # spans all of G2 without a close there
        c = stream([30]*94+[250, 350], [95], [355], [360])  # right endpoint of test event
        d = stream([30]*94+[251, 350], [95], [355], [360])
        out = split_masks({"A": a, "B": b, "C": c, "D": d}, (2, 6))
        self.assertTrue(out["B"].train[0])
        self.assertTrue(out["C"].embargoed[0])
        self.assertTrue(out["D"].train[0])

    def test_empty_test_region_still_protects_its_raw_observations(self):
        a = stream([0]*94+[199, 350], [95], [350], [None])
        b = stream([0]*94+[200, 350], [95], [350], [None])
        # No supervised test decisions. The raw G2 close at 199 stays protected.
        flags = split_masks({"A": a, "B": b}, (2, 6))
        self.assertTrue(flags["A"].embargoed[0])
        self.assertTrue(flags["B"].train[0])
        self.assertFalse(flags["A"].purged[0])
        empty = stream([], [], [], [])
        self.assertEqual(len(split_masks({"A": empty}, (1, 2))["A"].train), 0)

    def test_holdout_isolation_separate_censoring_and_preholdout_context(self):
        tape = [710]*95 + [750, 760, 770, 800, 810]
        a = stream(tape, range(95, 100), [800, 790, 802, 810, 812], [775, 805, None, 820, None])
        self.assertEqual(a.long_censored.tolist(), [True, False, True, False, False])
        self.assertEqual(a.short_censored.tolist(), [False, True, False, False, False])
        self.assertEqual(a.long_valid.tolist(), [False, True, False, True, True])
        self.assertEqual(a.short_valid.tolist(), [True, False, False, True, False])
        self.assertEqual(a.event_end[:3].tolist(), [775, 790, 770])
        self.assertTrue(a.complete_window[3])
        self.assertLess(a.close_times[a.decision_indices[3]-95], EDGES[-1])
        for pair in SPLITS:
            f = split_masks({"A": a}, pair)["A"]
            for mask in (f.train, f.test, f.purged, f.embargoed):
                self.assertFalse(np.any(mask[2:]))  # one both-invalid and two holdout decisions
            self.assertEqual(sum(f.train[:2]) + sum(f.test[:2]), 2)

    def test_events_and_windows_cannot_cross_stream_or_config_contract(self):
        with self.assertRaisesRegex(ValueError, "event end"):
            stream([10]*96, [95], [5], [11])
        with self.assertRaisesRegex(ValueError, "timestamps decrease"):
            stream([10]*95+[5], [95], [10], [10])
        a = stream([10]*97, [95, 96], [11, None], [None, None], complete=np.array([False, True]))
        self.assertFalse(np.any(a.eligible))
        b = stream([10]*96, [95], [10], [10], cfg="fixed28k")
        with self.assertRaisesRegex(ValueError, "different DIB"):
            split_masks({"A": a, "B": b}, (1, 2))
        b = stream([10]*96, [95], [10], [10], edges=calendar_edges(1, 800))
        with self.assertRaisesRegex(ValueError, "common calendar"):
            split_masks({"A": a, "B": b}, (1, 2))

    def test_vectorized_masks_match_independent_head_and_96_close_oracle(self):
        # Compare explicit scalar interval scans with pooled vectorized masks in all 28 splits.
        random = np.random.RandomState(31)
        rows, prepared = {}, {}
        for asset, origin in (("A", 0), ("B", 98), ("C", 210)):
            tape = np.cumsum(random.randint(0, 7, size=225)) + origin
            index = np.arange(92, len(tape), 7)
            le, se = [[int(tape[i] + random.randint(0, 80)) if random.rand() > .3 else None
                       for i in index] for _ in range(2)]
            rows[asset] = (tape, index, le, se)
            prepared[asset] = stream(tape, index, le, se)
        for pair in SPLITS:
            protected = []
            for tape, index, long_end, short_end in rows.values():
                for i, le, se in zip(index, long_end, short_end):
                    t = tape[i]
                    if i >= 95 and t < 800 and int(t//100+1) in pair:
                        protected.extend((t, end) for end in (le, se) if end is not None and end < 800)
            result = split_masks(prepared, pair)
            for asset, (tape, index, long_end, short_end) in rows.items():
                flags = result[asset]
                for row, (i, le, se) in enumerate(zip(index, long_end, short_end)):
                    t = tape[i]
                    endings = [e for e in (le, se) if e is not None and e < 800]
                    eligible = i >= 95 and t < 800 and bool(endings)
                    test = eligible and int(t//100+1) in pair
                    candidate = eligible and not test
                    purge = candidate and any(t <= b and e >= a for e in endings for a, b in protected)
                    embargo = candidate and any(
                        int(close//100+1) in pair or any(a <= close <= b for a, b in protected)
                        for close in tape[i-95:i+1])
                    self.assertEqual((flags.train[row], flags.test[row], flags.purged[row], flags.embargoed[row]),
                                     (candidate and not (purge or embargo), test, purge, embargo))


if __name__ == "__main__":
    unittest.main()
