"""Synthetic 28-fold publication through the real CPCV and OOS file interfaces."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_engine.cpcv import _method, path_membership, read_fold
from data_engine.cpcv_split import SPLITS, calendar_edges
from training.matrix_paths import (
    BASE,
    CONDITIONS,
    HEADS,
    ORDER,
    QUALIFIED_PROTOCOL,
    _fold_inputs,
    _route,
    write_paths,
)
from training.predictions import KEY, _digest, _json, write_predictions


CFG = "fixed5k"
ASSETS = ["A", "B"]


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def build_development(root):
    directory = root / "development"
    directory.mkdir(parents=True)
    rows = []
    for g in range(1, 9):
        for asset, count in (("B", 1), ("A", 3)):
            for i in range(count):
                long = i != 1
                short = asset == "B" or i != 0
                rows.append(
                    dict(
                        asset=asset,
                        dib_config=CFG,
                        generation="gen-" + asset,
                        decision_bar_index=95 + 3 * g + i,
                        decision_time=10 * (g - 1) + i // 2,
                        group=g,
                        complete_window=True,
                        test_splits=sum(1 << k for k, pair in enumerate(SPLITS) if g in pair),
                        long_valid=long,
                        short_valid=short,
                        long_label=int(asset == "A" and (g + i) % 2) if long else None,
                        short_label=(g + i) % 2 if short else None,
                    )
                )
    table = pa.Table.from_pylist(rows)
    for h in HEADS:
        name = h + "_label"
        table = table.set_column(table.schema.get_field_index(name), name, table[name].cast(pa.int8()))
    filename = "development/" + CFG + ".parquet"
    pq.write_table(table, root / filename)
    manifest = _method(calendar_edges(0, 80), [CFG])
    manifest.update(
        sources=[dict(asset=a, dib_config=CFG, history_start_ms=0) for a in ASSETS],
        files={filename: _digest(root / filename)},
    )
    file = root / "manifest.json"
    file.write_text(_json(manifest))
    (root / "manifest.sha256").write_text(_digest(file) + "  manifest.json\n")
    return _digest(file)


def build_folds(root, cpcv, sha):
    for k, pair in enumerate(SPLITS, 1):
        split = "G%d-G%d" % pair
        for condition, tasks in CONDITIONS.items():
            folder = root / CFG / split / condition
            folder.mkdir(parents=True)
            fit = dict(
                dib_config=CFG,
                split=split,
                condition=condition,
                manifest_sha256=sha,
                protocol_sha256=QUALIFIED_PROTOCOL,
            )
            fit["fit_hash"] = hashlib.sha256(_json(fit).encode()).hexdigest()
            (folder / "fit.json").write_text(_json(fit))
            (folder / "last.pt").write_bytes(fit["fit_hash"].encode())
            identity = dict(fit, checkpoint_sha256=_digest(folder / "last.pt"))
            rows = read_fold(cpcv, CFG, pair, "test", tasks=tasks)
            scores = []
            for head in tasks:
                labels = pc.fill_null(rows[head + "_label"], 0).to_numpy()
                scores.append(k + labels * 0.1 * (1 if condition == "shared" else -1))
            logits = np.column_stack(scores).astype(np.float32)
            keys = rows.select([*KEY, "decision_time"])
            oos = write_predictions(
                folder / "oos", rows, tasks, [(keys, logits)], identity=identity, assets=ASSETS
            )
            (folder / "completion.json").write_text(_json(dict(identity, status="PASS", oos=oos)))


class MatrixPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.cpcv = cls.root / "calendar"
        cls.sha = build_development(cls.cpcv)
        (cls.root / "matrix.json").write_text(
            _json(dict(protocol_sha256=QUALIFIED_PROTOCOL, manifest_sha256=cls.sha))
        )
        build_folds(cls.root, cls.cpcv, cls.sha)
        cls.report = write_paths(cls.root, cpcv_root=cls.cpcv)

    def test_matches_designated_fold_for_every_path_and_task(self):
        self.assertEqual(self.report["fits"], 84)
        self.assertEqual(self.report["path_files"], 7)
        for num in range(1, 8):
            route = path_membership(self.cpcv, CFG, num)
            path = pq.read_table(self.root / "paths" / CFG / f"P{num}.parquet")
            self.assertEqual(path.schema.metadata[b"path"], f"P{num}".encode())
            self.assertTrue(route.equals(path.select(route.column_names), check_metadata=False))
            self.assertEqual(len(set(path["oos_split"].to_pylist())), 4)
            for head in HEADS:
                mask = path[head + "_valid"].to_numpy()
                self.assertTrue(
                    np.array_equal(mask, pc.is_valid(path["independent_" + head + "_logit"]).to_numpy())
                )
                self.assertTrue(mask.any() and not mask.all())
                for split in set(path["oos_split"].to_pylist()):
                    part = path.filter(pc.equal(path["oos_split"], split))
                    k = ["G%d-G%d" % p for p in SPLITS].index(split) + 1
                    label = pc.fill_null(part[head + "_label"], 0).to_numpy()
                    np.testing.assert_array_equal(
                        part["shared_" + head + "_logit"].to_numpy(), (k + label * 0.1).astype(np.float32)
                    )

    def test_paired_comparisons_denominators_and_digests(self):
        report = self.root / "paths/report"
        rows = csv_rows(report / "comparisons.csv")
        self.assertEqual(len(rows), (28 + 7) * 2 * (len(ASSETS) + 2))
        long = [r for r in rows if (r["head"], r["scope"], r["membership"]) == ("long", "macro", "P1")][0]
        self.assertEqual(long["average_precision_assets"], "A")
        self.assertEqual(long["prevalence_assets"], "A|B")
        self.assertAlmostEqual(
            float(long["delta_average_precision"]),
            float(long["shared_average_precision"]) - float(long["independent_average_precision"]),
        )
        self.assertGreater(float(long["delta_average_precision"]), 0)
        self.assertEqual(self.report, write_paths(self.root, cpcv_root=self.cpcv))
        target = self.root / "paths" / CFG / "P1.parquet"
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"corruption")
            with self.assertRaisesRegex(ValueError, "existing path results differ"):
                write_paths(self.root, cpcv_root=self.cpcv)
        finally:
            target.write_bytes(original)

    def test_rejects_mismatched_fold_route_and_missing_single_task_row(self):
        expected = path_membership(self.cpcv, CFG, 1)
        splits = sorted(set(expected["oos_split"].to_pylist()))
        tables = {
            c: [
                pq.read_table(self.root / CFG / s / c / "oos/predictions.parquet").replace_schema_metadata(
                    None
                )
                for s in splits
            ]
            for c in CONDITIONS
        }
        label_fields = [h + "_label" for h in HEADS]
        labels = pa.concat_tables(tables["shared"]).select(BASE + label_fields).sort_by(ORDER)
        wrong = expected.set_column(
            expected.schema.get_field_index("oos_split"), "oos_split", pa.array([splits[0]] * len(expected))
        )
        with self.assertRaisesRegex(ValueError, "designated split"):
            _route(wrong, labels, tables)
        label = pc.if_else(
            pc.is_valid(labels["long_label"]), pa.scalar(0, pa.int8()), pa.scalar(None, pa.int8())
        )
        broken = labels.set_column(labels.schema.get_field_index("long_label"), "long_label", label)
        with self.assertRaisesRegex(ValueError, "development labels"):
            _route(expected, broken, tables)
        tables["short"][0] = tables["short"][0].slice(1)
        with self.assertRaisesRegex(ValueError, "independent path differs"):
            _route(expected, labels, tables)

    def test_rejects_unqualified_source_protocol_or_changed_checkpoint(self):
        split = "G1-G2"
        folder = self.root / CFG / split / "shared"
        dirs = {(split, "shared"): folder}
        ckpt = folder / "last.pt"
        fitfile = folder / "fit.json"
        for name in (fitfile, ckpt):
            with self.subTest(path=name.name):
                original = name.read_bytes()
                try:
                    if name == fitfile:
                        obj = json.loads(original)
                        obj["protocol_sha256"] = "another protocol"
                        name.write_text(_json(obj))
                    else:
                        name.write_bytes(original + b"changed")
                    with self.assertRaisesRegex(ValueError, "unverified input fit"):
                        _fold_inputs(dirs, CFG, self.sha)
                finally:
                    name.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
