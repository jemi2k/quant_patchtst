"""Native observation workstation. The UI sees small read models over private pipes."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from PySide6.QtCore import Qt, QProcess, QTimer, QSettings, QPointF, QStandardPaths
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QFont
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QListWidget,
    QStackedWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QFileDialog,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QAbstractItemView,
)

from .protocol import frame, decode, LIMIT
from .store import ASSETS

PAGES = (
    "Dashboard",
    "Markets",
    "DIB Monitor",
    "Models",
    "Signals",
    "Monitoring",
    "Research",
    "Settings",
)


def utc(t):
    return (
        datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[
            :-3
        ]
        if t is not None
        else "—"
    )


def fmt(n):
    return "—" if n is None else f"{float(n):,.6g}"


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setMinimumHeight(115)

    def set_values(self, values):
        self.values = [float(x) for x in values]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#142128"))
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(QPen(QColor("#2b3b44")))
        for i in (1, 2, 3):
            p.drawLine(10, i * h // 4, w - 10, i * h // 4)
        v = self.values
        if not v:
            p.setPen(QColor("#b5c4c8"))
            p.drawText(self.rect(), Qt.AlignCenter, "Waiting for observations")
            return
        lo, hi = min(v), max(v)
        pts = QPolygonF(
            [
                QPointF(
                    12 + i * (w - 28) / max(len(v) - 1, 1),
                    h - 18 - (h - 38) * ((x - lo) / (hi - lo) if hi > lo else 0.5),
                )
                for i, x in enumerate(v)
            ]
        )
        p.setPen(QPen(QColor("#6ed3b7"), 2))
        p.drawPolyline(pts)
        p.drawText(14, 15, fmt(hi))
        p.drawText(14, h - 3, fmt(lo))


class Table(QTableWidget):
    def __init__(self, headers):
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels(headers)
        self.verticalHeader().hide()
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(True)
        self.previous = None

    def rows(self, values):
        if values == self.previous:
            return
        self.previous = values
        self.setUpdatesEnabled(False)
        self.setRowCount(len(values))
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                item = self.item(i, j)
                value = str(value) if value is not None else "—"
                if item is None:
                    self.setItem(i, j, QTableWidgetItem(value))
                elif item.text() != value:
                    item.setText(value)
        self.setUpdatesEnabled(True)


class Workstation(QMainWindow):
    def __init__(self, state, bundle, mode):
        super().__init__()
        self.prefs = QSettings(QSettings.defaultFormat(), QSettings.UserScope, "QuantPatchTST", "Workstation")
        self.root = Path(
            state
            or self.prefs.value("root")
            or QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
        )
        self.bundle = (
            bundle
            or self.prefs.value("bundle")
            or os.getenv("QUANT_PATCHTST_OFFICIAL_BUNDLE", "")
        )
        self.mode = mode
        self.pending = {}
        self.serial = 0
        self.ready = False
        self.closing = False
        self.next_mode = None
        self.before = None
        self.last_page = None
        self.view = {}
        self.model = None
        self.models = []
        self.proc = QProcess(self)
        self.proc.readyReadStandardOutput.connect(self.reply)
        self.proc.readyReadStandardError.connect(self.diagnostic)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(lambda _: self.alert(self.proc.errorString()))
        self.data = bytearray()
        self.setWindowTitle("Quant Futures Workstation")
        self.resize(1170, 760)
        shell = QWidget()
        self.setCentralWidget(shell)
        outer = QHBoxLayout(shell)
        self.nav = QListWidget()
        self.nav.addItems(PAGES)
        self.nav.setFixedWidth(160)
        outer.addWidget(self.nav)
        right = QVBoxLayout()
        outer.addLayout(right, 1)
        bar = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("title")
        bar.addWidget(self.title, 1)
        self.asset = QComboBox()
        self.asset.addItems(ASSETS)
        self.asset.setCurrentText(self.prefs.value("asset", "ETHUSDT"))
        self.asset.currentTextChanged.connect(self.change_asset)
        bar.addWidget(self.asset)
        self.mode_box = QComboBox()
        self.mode_box.addItem("Recorded ETH · January 2020", "archive")
        self.mode_box.addItem("Synthetic two-instrument replay", "demo")
        self.mode_box.addItem("Live · Binance USD-M", "live")
        self.mode_box.setCurrentIndex(self.mode_box.findData(mode))
        self.mode_box.currentIndexChanged.connect(
            lambda _: self.switch(self.mode_box.currentData())
        )
        bar.addWidget(self.mode_box)
        right.addLayout(bar)
        self.status = QLabel("Starting local backend and DIB worker…")
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.stack = QStackedWidget()
        right.addWidget(self.stack, 1)
        self.layouts = {}
        for name in PAGES:
            widget = QWidget()
            self.stack.addWidget(widget)
            self.layouts[name] = QVBoxLayout(widget)
        self.nav.currentRowChanged.connect(self.navigate)

        def label(page, text):
            q = QLabel(text)
            q.setWordWrap(True)
            self.layouts[page].addWidget(q)
            return q

        def tbl(page, headers):
            t = Table(headers)
            self.layouts[page].addWidget(t, 1)
            return t

        def buttons(page, items):
            bx = QHBoxLayout()
            for caption, fn in items:
                b = QPushButton(caption)
                b.clicked.connect(fn)
                bx.addWidget(b)
            bx.addStretch()
            self.layouts[page].addLayout(bx)

        self.overview = label("Dashboard", "")
        buttons(
            "Dashboard",
            [
                ("Start observation", self.start_session),
                ("Preview recorded window", self.preview),
                ("Pause feed", lambda: self.call("stop")),
                ("Choose model", lambda: self.nav.setCurrentRow(3)),
            ],
        )
        self.latest = label("Dashboard", "Uncalibrated predictive scores")
        self.latest.setObjectName("scores")
        self.dashboard = tbl(
            "Dashboard",
            [
                "Instrument",
                "Trade sequence",
                "Accepted trades processed",
                "Completed bars",
                "Window eligible",
            ],
        )
        self.market = tbl(
            "Markets",
            [
                "Instrument",
                "Last trade",
                "Bid",
                "Ask",
                "Mark",
                "Funding rate",
                "Next funding UTC",
                "Trade UTC",
                "Exchange event UTC",
                "Received UTC",
                "Depth state",
            ],
        )
        self.market.cellClicked.connect(
            lambda r, _: self.asset.setCurrentText(self.market.item(r, 0).text())
        )
        label("Markets", "Selected instrument · completed DIB closes in bar order")
        self.chart = Plot()
        self.layouts["Markets"].addWidget(self.chart)
        self.partial = label("DIB Monitor", "")
        self.bars = tbl(
            "DIB Monitor",
            ["Bar", "Close UTC", "Close", "Trades", "Signed imbalance", "Threshold"],
        )
        buttons(
            "DIB Monitor", [("Start new generation after unresolved gap", self.reseed)]
        )
        buttons("Models", [("Open model bundle…", self.choose_bundle)])
        self.model_path = label("Models", self.bundle or "Choose a local model bundle.")
        row = QHBoxLayout()
        self.selector = QComboBox()
        self.device = QComboBox()
        self.device.addItems(["cpu", "cuda"])
        row.addWidget(self.selector, 1)
        row.addWidget(self.device)
        apply = QPushButton("Load model")
        apply.clicked.connect(self.apply_model)
        row.addWidget(apply)
        self.layouts["Models"].addLayout(row)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.layouts["Models"].addWidget(self.detail)
        self.selector.currentIndexChanged.connect(self.show_model)
        label(
            "Signals",
            "Uncalibrated predictive scores. Times are UTC; a single-task model supplies one head.",
        )
        buttons("Signals", [("Latest", self.newest), ("Older records", self.older)])
        self.signals = tbl(
            "Signals",
            [
                "Decision UTC",
                "Model",
                "Long score",
                "Short score",
                "Origin",
                "Quality",
                "Bar",
            ],
        )
        self.signals.cellClicked.connect(self.signal_detail)
        self.monitor = label("Monitoring", "")
        self.alerts = tbl("Monitoring", ["UTC", "Source", "Incident"])
        self.diagnostics = QPlainTextEdit()
        self.diagnostics.setReadOnly(True)
        self.diagnostics.setMaximumBlockCount(200)
        self.layouts["Monitoring"].addWidget(self.diagnostics)
        buttons("Monitoring", [("Restart backend", lambda: self.switch(self.mode))])
        buttons("Research", [("Open Phase 7 report directory…", self.report)])
        self.report_info = label(
            "Research",
            "Open a saved historical simulation to inspect its execution mode, costs, equity and fills.",
        )
        self.equity = Plot()
        self.layouts["Research"].addWidget(self.equity)
        self.fills = tbl(
            "Research", ["Fill UTC", "Instrument", "Contracts", "Price", "Fee"]
        )
        label("Settings", "Public Binance USD-M market data · UTC · local storage")
        self.storage = label("Settings", str(self.root))
        buttons(
            "Settings",
            [
                ("Choose storage directory…", self.choose_root),
                ("Choose model bundle…", self.choose_bundle),
            ],
        )
        label("Settings", "Optional expected manifest SHA-256 for a custom bundle")
        self.pin = QLineEdit(self.prefs.value("pin", ""))
        self.layouts["Settings"].addWidget(self.pin)
        self.pin.editingFinished.connect(
            lambda: self.prefs.setValue("pin", self.pin.text().strip())
        )
        label("Settings", "Local diagnostics")
        self.logging = QComboBox()
        self.logging.addItems(["Errors and incidents", "Include backend status"])
        self.logging.setCurrentIndex(int(self.prefs.value("logging", 0)))
        self.logging.currentIndexChanged.connect(
            lambda i: self.prefs.setValue("logging", i)
        )
        self.layouts["Settings"].addWidget(self.logging)
        self.layouts["Settings"].addStretch()
        self.nav.setCurrentRow(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(450)
        self.boot()

    def navigate(self, i):
        self.stack.setCurrentIndex(i)
        self.title.setText(PAGES[i])

    def change_asset(self, a):
        self.prefs.setValue("asset", a)
        self.before = None
        self.refresh()

    def boot(self):
        self.ready = False
        self.data.clear()
        self.pending.clear()
        self.model = None
        self.view = {}
        self.render({})
        self.status.setText("Starting local backend and DIB worker…")
        self.proc.start(
            str(Path(sys.executable).with_name("python.exe"))
            if os.name == "nt"
            else sys.executable,
            [
                "-IB" if sys.flags.isolated else "-B",
                "-m",
                "quant_patchtst.workstation.backend",
                "--state",
                str(self.root),
                "--mode",
                self.mode,
            ],
        )

    def call(self, op, callback=None, **fields):
        if not self.ready:
            return
        self.serial += 1
        self.pending[self.serial] = (op, callback)
        self.proc.write(frame(dict(id=self.serial, op=op, **fields)))

    def refresh(self):
        if self.ready and not any(op == "view" for op, _ in self.pending.values()):
            self.call(
                "view",
                self.render,
                asset=self.asset.currentText(),
                cfg=(self.model or {}).get("cfg", "fixed5k"),
                before=self.before,
            )

    def reply(self):
        self.data.extend(bytes(self.proc.readAllStandardOutput()))
        while b"\n" in self.data:
            pos = self.data.index(10) + 1
            msg = decode(bytes(self.data[:pos]))
            del self.data[:pos]
            if msg.get("type") == "ready":
                self.ready = True
                self.model = msg.get("model")
                if self.bundle:
                    self.catalog()
                self.refresh()
                continue
            op, cb = self.pending.pop(msg["id"], ("", None))
            if msg.get("error"):
                self.alert(msg["error"])
            elif cb:
                cb(msg["result"])
        if len(self.data) > LIMIT:
            self.proc.kill()
            self.alert("Backend frame exceeds protocol limit")

    def diagnostic(self):
        self.diagnostics.appendPlainText(
            bytes(self.proc.readAllStandardError()).decode(errors="replace")[-4000:]
        )

    def alert(self, text):
        self.status.setText(str(text))
        self.diagnostics.appendPlainText(str(text))
        self.statusBar().showMessage(str(text), 20000)

    def switch(self, mode):
        self.next_mode = mode
        self.halt()

    def halt(self):
        self.timer.stop()
        if self.ready:
            self.call("shutdown")
        self.ready = False
        if self.proc.state() == QProcess.NotRunning:
            self.finished()
        else:
            pid = self.proc.processId()
            QTimer.singleShot(
                10000,
                lambda: self.proc.kill()
                if self.proc.processId() == pid and pid
                else None,
            )

    def finished(self, *args):
        self.ready = False
        if self.closing:
            QTimer.singleShot(0, self.close)
        elif self.next_mode:
            self.mode, self.next_mode = self.next_mode, None
            self.boot()
            self.timer.start()
        else:
            self.status.setText("Backend stopped · use Monitoring to restart")
            self.latest.setText("Live scores unavailable")
            self.market.rows([])

    def closeEvent(self, event):
        if self.proc.state() != QProcess.NotRunning:
            self.closing = True
            self.halt()
            event.ignore()
        else:
            event.accept()

    def choose_root(self):
        path = QFileDialog.getExistingDirectory(
            self, "Local storage directory", str(self.root)
        )
        if path:
            self.root = Path(path)
            self.storage.setText(path)
            self.prefs.setValue("root", path)
            self.switch(self.mode)

    def choose_bundle(self):
        path = QFileDialog.getExistingDirectory(
            self, "Model bundle directory", self.bundle
        )
        if path:
            self.bundle = path
            self.catalog()

    def catalog(self):
        def listed(rows):
            self.models = rows
            self.selector.clear()
            for m in rows:
                self.selector.addItem(m["dib_config"] + " / " + m["condition"])
            self.model_path.setText(self.bundle)
            self.prefs.setValue("bundle", self.bundle)
            self.show_model()

        self.call(
            "models", listed, path=self.bundle, sha256=self.pin.text().strip() or None
        )

    def show_model(self, *_):
        i = self.selector.currentIndex()
        if 0 <= i < len(self.models):
            m = self.models[i]
            self.detail.setPlainText(
                json.dumps(
                    {
                        k: m.get(k)
                        for k in (
                            "model_id",
                            "tasks",
                            "training_assets",
                            "dib_parameters",
                            "input_contract",
                            "architecture",
                            "export_sha256",
                        )
                    },
                    indent=2,
                )
            )

    def apply_model(self, after=None):
        i = self.selector.currentIndex()
        if i < 0:
            self.alert("Open a model bundle first")
            return
        m = self.models[i]

        def loaded(model):
            self.model = model
            self.before = None
            self.refresh()
            if callable(after):
                after()

        self.call(
            "select",
            loaded,
            path=self.bundle,
            cfg=m["dib_config"],
            condition=m["condition"],
            device=self.device.currentText(),
            sha256=self.pin.text().strip() or None,
        )

    def preview(self):
        if self.mode != "archive":
            self.alert("Select the January 2020 recording for this preview.")
            return

        def show(r):
            scores = "    ".join(
                f"{k.title()}  {v:.6f}" for k, v in r["scores"].items()
            )
            QMessageBox.information(
                self,
                "Recorded ETH window",
                f"{r['model_id']}\n{utc(r['decision_time'])} UTC\n{scores}\nUncalibrated scores · first 96 completed historical fixed5k bars",
            )

        idx = self.selector.findText("fixed5k / shared")
        if self.model and self.model["cfg"] == "fixed5k":
            self.call("preview", show)
        elif idx >= 0:
            self.selector.setCurrentIndex(idx)
            self.apply_model(lambda: self.call("preview", show))
        else:
            self.alert("Open a bundle containing a fixed5k model.")

    def start_session(self):
        if not self.ready:
            return
        if self.model:
            self.call("start")
        elif self.mode != "live" and self.models:
            # Fixed illustrative demo selection is visible in the launcher and model header.
            index = self.selector.findText("fixed5k / shared")
            if index >= 0:
                self.selector.setCurrentIndex(index)
                self.apply_model(lambda: self.call("start"))
            else:
                self.nav.setCurrentRow(3)
        else:
            self.nav.setCurrentRow(3)
            self.alert("Load a model before connecting")

    def reseed(self):
        if (
            QMessageBox.question(
                self,
                "Seal incomplete generation",
                "Seal this discontinuous generation and begin full warm-up on the next verified trade?",
            )
            == QMessageBox.Yes
        ):
            self.call("new_generation", asset=self.asset.currentText())

    def newest(self):
        self.before = None
        self.refresh()

    def older(self):
        if self.last_page:
            self.before = self.last_page
            self.refresh()

    def signal_detail(self, i, _):
        rows = self.view.get("signals", [])
        if i < len(rows):
            box = QMessageBox(self)
            box.setWindowTitle("Prediction provenance")
            box.setText(rows[i]["model_id"])
            box.setDetailedText(json.dumps(rows[i], indent=2))
            box.exec()

    def render(self, v):
        self.view = v
        rows = v.get("markets", [])
        self.model = v.get("model", self.model)
        model = self.model or {}
        a = self.asset.currentText()
        m = next((x for x in rows if x["asset"] == a), {})
        cfg = model.get("cfg", "—")
        session = "OFFLINE REPLAY" if self.mode != "live" else "LIVE OBSERVATION"
        self.status.setText(
            f"{session}   ·   {model.get('model_id', 'No model loaded')}   ·   {v.get('error') or v.get('feed', {}).get('market', v.get('demo') if self.mode != 'live' else 'disconnected') or 'starting'}"
        )
        self.overview.setText(
            f"{a}   ·   Trade sequence {m.get('trade_sequence', 'waiting')}   ·   Trade feed {'fresh' if m.get('feed_fresh') else 'offline or stale'}   ·   {m.get('backlog', 0)} trades pending"
        )
        self.dashboard.rows(
            [
                [
                    x["asset"],
                    x["trade_sequence"],
                    x.get("trades", 0),
                    x.get("bars", 0),
                    "Yes" if x["eligible"] else "Waiting",
                ]
                for x in rows
            ]
        )
        self.market.rows(
            [
                [
                    x["asset"],
                    x.get("price"),
                    x.get("bid"),
                    x.get("ask"),
                    x.get("mark"),
                    x.get("rate"),
                    utc(x.get("next")),
                    utc(x.get("transaction")),
                    utc(x.get("exchange_event")),
                    utc(x.get("received")),
                    x.get("book_state"),
                ]
                for x in rows
            ]
        )
        bars = v.get("bars", [])
        self.chart.set_values([b["close"] for b in reversed(bars)])
        self.bars.rows(
            [
                [
                    b["idx"],
                    utc(b["close_time"]),
                    fmt(b["close"]),
                    b["num_trades"],
                    fmt(b["imbalance"]),
                    fmt(b["threshold"]),
                ]
                for b in bars
            ]
        )
        c = v.get("current") or {}
        self.partial.setText(
            f"{cfg}   ·   Warm-up {min(c.get('trades', 0), 20000):,} / 20,000 executions   ·   Window {min(c.get('completed', 0), 96)} / 96 closes\nOpen bar   {c.get('count', 0)} trades   ·   Imbalance {fmt(c.get('theta'))}   ·   Threshold {fmt(c.get('threshold'))}   ·   {c.get('reason', '')}"
        )
        sig = v.get("signals", [])
        self.last_page = sig[-1]["record"] if len(sig) == 100 else None
        self.signals.rows(
            [
                [
                    utc(s["decision_time"]),
                    s["model_id"],
                    fmt(s["scores"].get("long")),
                    fmt(s["scores"].get("short")),
                    s["origin"],
                    s["quality"],
                    s["idx"],
                ]
                for s in sig
            ]
        )
        latest = next(
            (
                s
                for s in sig
                if s["weight_sha256"] == model.get("weight")
                and s["bundle_sha256"] == model.get("sha256")
                and s["generation"] == m.get("generation")
            ),
            None,
        )
        if (
            latest
            and not self.before
            and m.get("eligible")
            and latest["idx"] == m.get("bars", 0) - 1
            and latest["quality"] == "continuous"
        ):
            self.latest.setText(
                f"Last {latest['origin']} scores    Long  {fmt(latest['scores'].get('long'))}     Short  {fmt(latest['scores'].get('short'))}\n{utc(latest['decision_time'])} UTC   ·   Uncalibrated"
            )
        else:
            self.latest.setText(
                "Awaiting an eligible window · previous records are available in Signals"
            )
        self.alerts.rows(
            [[utc(x["ts"]), x["asset"], x["message"]] for x in v.get("alerts", [])]
        )
        self.monitor.setText(
            f"Capture   {v.get('path', self.root)}\nFeed state   {v.get('feed', {})}\nLast receipt (UTC ms)   {v.get('last_event', {})}\nReconnects   {v.get('retries', {})}"
        )
        if (
            self.logging.currentIndex()
            and getattr(self, "_last_status", None) != self.status.text()
        ):
            self.diagnostics.appendPlainText(self.status.text())
            self._last_status = self.status.text()

    def report(self):
        path = QFileDialog.getExistingDirectory(self, "Phase 7 simulation report")
        if not path:
            return

        def show(r):
            s = r["summary"]
            self.report_info.setText(
                f"Historical simulation  ·  {s['execution_mode']}  ·  {s['data_origin']}\nFinal equity {s['final_equity']}   ·   Net PnL {s['net_pnl']}   ·   Fees {s['fees']}   ·   Funding {s['funding_cashflow']}   ·   Drawdown {s['maximum_drawdown']}\n"
                + "; ".join(s["limitations"])
            )
            self.equity.set_values([x[1] for x in r["curve"]])
            self.fills.rows(
                [
                    [utc(x["ts"]), x["asset"], x["contracts"], x["price"], x["fee"]]
                    for x in r["fills"]
                ]
            )

        self.call("report", show, path=path)


def main():
    p = argparse.ArgumentParser(description="Quant Futures Workstation")
    p.add_argument("--state")
    p.add_argument("--bundle")
    p.add_argument("--mode", choices=["archive", "demo", "live"], default="archive")
    args = p.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Quant Futures Workstation")
    app.setStyle("Fusion")
    app.setFont(QFont("Inter", 10))
    app.setStyleSheet("""
    QWidget { background:#10191f; color:#e5edef; }
    QMainWindow { background:#10191f; } QLabel { padding:5px; }
    QLabel#title { font-size:24px; font-weight:600; }
    QLabel#scores { color:#91e1c6; font-size:17px; padding:14px; background:#172a2b; }
    QListWidget, QPlainTextEdit, QTableWidget, QLineEdit { background:#152229; border:1px solid #32424b; border-radius:4px; }
    QListWidget::item { padding:12px 8px; } QListWidget::item:selected { background:#21443f; color:#b5f1da; }
    QTableWidget { gridline-color:#293942; } QHeaderView::section { background:#22333c;color:#cbd9dc;padding:6px; border:0; }
    QPushButton, QComboBox { background:#263a44; padding:7px 11px; border:1px solid #465961; border-radius:4px; }
    QPushButton:hover { background:#35505b; } QPushButton:focus,QComboBox:focus { border:1px solid #86d6bc; }
    """)
    w = Workstation(args.state, args.bundle, args.mode)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
