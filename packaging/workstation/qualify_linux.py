"""Run with the installed workstation interpreter from outside the source checkout.

Uses a fresh state directory, the January 2020 recording and a real Qt/QProcess
frontend. Stops one backend with QProcess.kill() while a DIB is open.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

from PySide6.QtCore import QProcess, QSettings, QTimer
from PySide6.QtWidgets import QApplication
from quant_patchtst.workstation import archive
from quant_patchtst.workstation.desktop import PAGES, Workstation


def qualify(root, bundle, output):
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    samples = []
    clock = QTimer()
    clock.timeout.connect(lambda: samples.append(time.monotonic()))
    clock.start(40)

    def until(fn, duration=180):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            app.processEvents()
            if w.proc.state() == QProcess.NotRunning and "Backend stopped" in w.status.text() and not getattr(w, "_qualifying_kill", False):
                raise RuntimeError("backend exited: "+w.diagnostics.toPlainText())
            result = fn()
            if result:
                return result
            time.sleep(0.012)
        raise TimeoutError(
            f"desktop acceptance timed out: {w.status.text()} {w.diagnostics.toPlainText()}"
        )

    def row(db, sql):
        return db.execute(sql).fetchone()[0]

    def run(name, crash):
        nonlocal w
        w = Workstation(str(root / name), str(bundle), "archive")
        w.show()
        until(lambda: w.ready and len(w.models) == 15)
        w.selector.setCurrentIndex(w.selector.findText("fixed5k / shared"))
        w.apply_model()
        until(lambda: w.model)
        preview = []
        w.call("preview", preview.append)
        until(lambda: preview)
        db = sqlite3.connect(root / name / "archive" / "workstation.sqlite3", timeout=5)
        w.start_session()
        if crash:

            def midbar():
                r = db.execute("select done,tail from stream where active=1").fetchone()
                if r and 208000 <= r[0] < 236579:
                    tail = json.loads(r[1])["fixed5k"]
                    if tail["count"] and 0 < tail["completed"] < 96:
                        return dict(
                            trades=r[0],
                            open_trades=tail["count"],
                            completed=tail["completed"],
                        )

            cut = until(midbar)
            w._qualifying_kill = True
            w.proc.kill()
            until(lambda: w.proc.state() == QProcess.NotRunning and not w.ready)
            cut["persisted_after_kill"] = row(
                db, "select done from stream where active=1"
            )
            assert cut["persisted_after_kill"] < 236579
            w.switch("archive")
            w._qualifying_kill = False
            until(lambda: w.ready and w.model)
            w.start_session()
        else:
            cut = None
        count = archive.example()["records"]

        def complete():
            r = db.execute("select done,tail from stream where active=1").fetchone()
            if r and r[0] == count:
                c = json.loads(r[1])["fixed5k"]["completed"]
                if c >= 96 and row(db, "select count(*) from signal") == c - 95:
                    return c
            if w.view.get("error"):
                raise RuntimeError(w.view["error"])

        completed = until(complete)
        w.refresh()
        until(
            lambda: len(w.view.get("signals", [])) and w.view["markets"][0]["eligible"]
        )
        assert len(w.view["markets"]) == 7
        for i, page in enumerate(PAGES):
            w.nav.setCurrentRow(i)
            app.processEvents()
            assert w.title.text() == page
        signals = []
        for (text,) in db.execute("select body from signal order by idx"):
            r = json.loads(text)
            assert r["quality"] == "continuous" and r["origin"] == "archive"
            signals.append(
                {
                    k: r[k]
                    for k in (
                        "idx",
                        "cfg",
                        "asset",
                        "window_sha256",
                        "weight_sha256",
                        "bundle_sha256",
                        "decision_time",
                        "last_agg_id",
                        "logits",
                        "scores",
                    )
                }
            )
        assert signals[0]["idx"] == 95
        assert signals[0]["scores"] == preview[0]["scores"]
        assert signals[0]["last_agg_id"] == preview[0]["last_agg_id"]
        bars = list(db.execute("select cfg,idx,sha from bar order by cfg,idx"))
        tails = row(db, "select tail from stream where active=1")
        assert row(db, "select count(*) from raw where feed='archive'") == count
        assert row(db, "select count(*) from tape") == count
        assert db.execute("pragma integrity_check").fetchone()[0] == "ok"
        summary = dict(
            accepted=count,
            bars_per_config={k: v["completed"] for k, v in json.loads(tails).items()},
            fixed5k_bars=completed,
            predictions=len(signals),
            first_decision=signals[0],
            midbar=cut,
        )
        w.close()
        until(lambda: w.proc.state() == QProcess.NotRunning and not w.isVisible())
        db.close()
        return (signals, bars, tails), summary

    w = None
    first, a = run("uninterrupted", False)
    second, b = run("restart", True)
    assert first == second, (
        "recovery changed historical bars, tails, window hashes or predictions"
    )
    delays = sorted((y - x) * 1000 for x, y in zip(samples, samples[1:]))
    assert len(delays) > 50
    report = dict(
        continuous=a,
        recovered=b,
        model_count=15,
        pages=list(PAGES),
        qt_platform=app.platformName(),
        frontend_ticks=len(samples),
        frontend_interval_p95_ms=round(delays[int(0.95 * len(delays))], 1),
        frontend_interval_max_ms=round(max(delays), 1),
        package=str(archive.__file__),
        elapsed_seconds=round(samples[-1] - samples[0], 2),
        compared_bar_rows=len(first[1]),
        compared_signal_rows=len(first[0]),
        all_compared_fields_equal=True,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    base = Path(sys.prefix).parent
    assert sys.flags.isolated and Path(archive.__file__).is_relative_to(base)
    with tempfile.TemporaryDirectory(prefix="quant-desktop-qualification-") as d:
        root = Path(d)
        os.environ["XDG_CONFIG_HOME"] = str(root / "config")
        if os.name == "nt":
            QSettings.setDefaultFormat(QSettings.IniFormat)
            QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(root / "config"))
        qualify(root, base / "models/final-v1", args.output)
