"""Synthetic tests of matrix evidence, attribution, and incomplete-attempt handling."""

import unittest

from training.matrix_report import _attempts, _path_medians, _weight_summary


class MatrixReportTests(unittest.TestCase):
    def test_path_medians_require_seven_matched_paths_and_count_strict_wins(self):
        base = dict(unit="path",dib_config="c",head="long",scope="asset",asset="A",prevalence=".25",
                    n="12",positive="3",negative="9")
        paths = []
        for i, delta in enumerate((0, 1, -1, -1, 1, -1, 1), 1):
            r = dict(base, membership=f"P{i}")
            for metric in ("average_precision","log_loss","brier"):
                for prefix, value in (("shared",.5+delta/10),("independent",.5),("delta",delta/10)):
                    r[f"{prefix}_{metric}"] = str(value)
            paths.append(r)
        result, = _path_medians(paths)
        self.assertEqual((result["shared_ap_wins"],result["ap_ties"],result["ap_defined_paths"]), (3,1,7))
        self.assertEqual(result["delta_average_precision_median"], 0)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            _path_medians(paths[1:])
        with self.assertRaisesRegex(ValueError,"support"):
            _path_medians([dict(paths[0], n="11"),*paths[1:]])

    def test_attempts_include_interruption_and_retry_and_bind_actual_checkpoint(self):
        key = ("c", "G1-G2", "shared")
        base = dict(zip(("dib_config","split","condition"),key), utc="2026-01-01T00:00:00Z")
        records = [dict(base, mode="train", attempt="first", event=e) for e in ("start","interrupted")]
        records += [dict(base, mode="resume", attempt="second", event="start"),
                    dict(base, mode="resume", attempt="second", event="pass", checkpoint_sha256="actual",
                         elapsed_seconds=1.25, utc="2026-01-01T01:00:00Z")]
        counts = _attempts(records, {key:"actual"})
        self.assertEqual(counts["terminal_events"], {"pass":1,"interrupted":1})
        self.assertEqual(counts["fits_recovered_after_failure"], 1)
        self.assertEqual(counts["resumed_fits"], 1)
        self.assertEqual(counts["summed_recorded_attempt_seconds"], 1.25)
        self.assertEqual(counts["calendar_span_seconds"], 3600)
        with self.assertRaisesRegex(ValueError, "ledger checkpoint"):
            _attempts(records, {key:"different"})
        with self.assertRaisesRegex(ValueError, "passing ledger"):
            _attempts(records[:2], {key:"actual"})
        with self.assertRaisesRegex(ValueError, "orphan"):
            _attempts(records[-1:], {key:"actual"})

    def test_weight_distortion_and_ess_use_effective_cohort(self):
        base = dict(dib_config="c", task="long", asset="A", condition="shared", split="G1-G2", epoch="1",
                    valid_visits="100", weight_share_minus_plan="-0.1", planned_weight_share="0.5",
                    realized_weight_share="0.4", partial="True", final_valid_rows="1", final_weight_share=".3",
                    final_batch_size="2", final_coefficient_fraction_of_asset_epoch=".02")
        rows = [base, dict(base, asset="B",weight_share_minus_plan=".2", realized_weight_share=".7",
                           final_coefficient_fraction_of_asset_epoch=".13"), dict(base, asset="invalid",valid_visits="0")]
        epochs = [dict(dib_config="c",long_realized_ess="32",long_valid_visits="128"),
                  dict(dib_config="c",long_realized_ess="80",long_valid_visits="160",short_realized_ess="")]
        result, = _weight_summary(rows,epochs)
        self.assertEqual(result["worst_epoch_weight_deviation"]["asset"],"B")
        self.assertEqual(result["largest_partial_fraction_of_asset_epoch"]["fraction"],.13)
        self.assertEqual(result["realized_task_ess"]["median"],56)
        self.assertEqual(result["realized_task_ess_over_valid_visits"]["median"],.375)


if __name__ == "__main__":
    unittest.main()
