"""Windows chart workstation. All scores and market state originate in the child backend."""

import argparse
import json
import os
from pathlib import Path
import sys

from PySide6.QtCore import (
    QObject,
    QProcess,
    QSignalBlocker,
    QStandardPaths,
    Qt,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineSettings,
    QWebEngineUrlRequestInterceptor,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QGroupBox,
    QGridLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..protocol import LIMIT, decode, frame
from .service import INTERVALS

ASSETS = Path(__file__).with_name("assets")
CFG = {
    "fixed5k": "Fixed 5k",
    "fixed10k": "Fixed 10k",
    "fixed20k": "Fixed 20k",
    "fixed28k": "Fixed 28k",
    "dynema28k": "Adaptive 28k",
}
HEAD = {"shared": "Shared", "long": "Long only", "short": "Short only"}


class LocalRequests(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        u = info.requestUrl()
        local = (
            u.isLocalFile()
            and Path(u.toLocalFile()).resolve().parent == ASSETS.resolve()
        )
        if not (
            local
            or u.toString() == "qrc:///qtwebchannel/qwebchannel.js"
            or u.toString() == "about:blank"
            or u.scheme() == "data"
        ):
            info.block(True)


class Page(QWebEnginePage):
    def acceptNavigationRequest(self, url, kind, main):
        if (
            kind == QWebEnginePage.NavigationType.NavigationTypeLinkClicked
            and url.host() == "www.tradingview.com"
        ):
            QDesktopServices.openUrl(QUrl("https://www.tradingview.com/"))
        return (
            url == QUrl.fromLocalFile(str(ASSETS / "index.html"))
            or url.toString() == "about:blank"
        )


class Viewport(QObject):
    config = Signal(str)
    frame = Signal(str)
    levels = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window

    @Slot()
    def ready(self):
        self.window.web_ready = True
        self.window.reset()

    @Slot(int, str, float)
    def page(self, epoch, side, key):
        if (
            epoch == self.window.epoch
            and side in ("older", "newer")
            and key.is_integer()
            and 0 <= key < 2**53
        ):
            self.window.fetch(side, int(key))

    @Slot(int)
    def latest(self, epoch):
        if epoch == self.window.epoch:
            self.window.reset()


def label(text, name=""):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(name)
    return w


def column(title, control):
    layout = QVBoxLayout()
    layout.setSpacing(4)
    layout.addWidget(label(title, "caption"))
    layout.addWidget(control)
    return layout


def populate(combo, items, selected=None):
    with QSignalBlocker(combo):
        combo.clear()
        for text, value in items:
            combo.addItem(text, value)
        pos = combo.findData(selected)
        if pos >= 0:
            combo.setCurrentIndex(pos)


def attach_chart(owner, profile):
    view = QWebEngineView(owner)
    view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
    page = Page(profile, view)
    for attr in (
        "JavascriptCanOpenWindows",
        "LocalContentCanAccessRemoteUrls",
        "FullScreenSupportEnabled",
        "ScreenCaptureEnabled",
        "LocalStorageEnabled",
    ):
        page.settings().setAttribute(
            getattr(QWebEngineSettings.WebAttribute, attr), False
        )
    channel = QWebChannel(page)
    owner.viewport = Viewport(owner)
    channel.registerObject("viewport", owner.viewport)
    page.setWebChannel(channel)
    view.setPage(page)
    owner.channel, owner.webpage = channel, page
    return view


class SecondChart(QWidget):
    """An independent viewport on the same capture, model and backend process."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.web_ready = False
        self.epoch = 0
        self.key = self.cursor = self.generation = None
        self.busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        self.axis, self.period, self.style = QComboBox(), QComboBox(), QComboBox()
        populate(self.axis, [("Time bars", "time"), ("DIB bars", "dib")])
        populate(self.style, [(x, x) for x in ("Candles", "Line", "Area")])
        for combo in (self.axis, self.period, self.style):
            controls.addWidget(combo)
        layout.addLayout(controls)
        self.view = attach_chart(self, main.profile)
        layout.addWidget(self.view, 1)
        self.axis.currentIndexChanged.connect(self.change_axis)
        self.period.currentIndexChanged.connect(self.reset)
        self.style.currentIndexChanged.connect(self.reset)
        self.change_axis()
        self.view.renderProcessTerminated.connect(self.reload)
        self.view.load(QUrl.fromLocalFile(str(ASSETS / "index.html")))

    def reload(self, *_):
        self.web_ready = False
        QTimer.singleShot(700, self.view.reload)

    def change_axis(self):
        if self.axis.currentData() == "time":
            populate(self.period, [(k, k) for k in INTERVALS])
        else:
            populate(
                self.period,
                [(CFG[c], c) for c in self.main.configs],
                self.main.model_cfg.currentData(),
            )
        self.reset()

    def reset(self):
        self.epoch += 1
        self.cursor = self.key = self.generation = None
        self.busy = False
        if self.web_ready:
            self.viewport.config.emit(
                json.dumps(
                    dict(
                        epoch=self.epoch,
                        axis=self.axis.currentData(),
                        seconds=INTERVALS.get(self.period.currentData(), 60),
                        style=self.style.currentData(),
                        levels=self.main.applied,
                    )
                )
            )
            self.fetch()

    def fetch(self, kind="latest", key=None):
        w = self.main
        if (
            not self.web_ready
            or self.isHidden()
            or not w.backend_ready
            or not w.configs
            or w.next_session
            or w.closing
            or (kind == "latest" and self.busy)
        ):
            return
        epoch = self.epoch
        latest = kind == "latest"
        if latest:
            self.busy = True
        axis = self.axis.currentData()
        cfg = self.period.currentData() if axis == "dib" else w.model_cfg.currentData()

        def failed(text):
            if epoch == self.epoch:
                self.busy = False
                w.failed(text)

        def update(data):
            if epoch != self.epoch:
                return
            if latest:
                self.busy = False
            sid = data["state"]["generation"]
            if self.generation and sid != self.generation:
                self.reset()
                return
            self.generation = sid
            if latest:
                self.cursor = data["signal_cursor"]
                if data["bars"]:
                    self.key = data["bars"][-1]["time"]
            self.viewport.frame.emit(
                json.dumps(
                    dict(
                        epoch=epoch,
                        kind=kind,
                        bars=data["bars"],
                        lastIdx=data["state"]["bars"] - 1,
                        signals=data["signals"],
                    )
                )
            )
            if data.get("more_signals"):
                self.marker_page(epoch, data["more_signals"])

        w.request(
            "second_frame",
            update,
            failed,
            cfg=cfg or "fixed5k",
            axis=axis,
            interval=self.period.currentData(),
            before=key if kind == "older" else None,
            after=key if kind == "newer" else self.key if latest else None,
            signal_cursor=self.cursor,
        )

    def marker_page(self, epoch, token):
        Window.marker_page(self, epoch, token)

    def request(self, *args, **kwargs):
        self.main.request(*args, **kwargs)


class Window(QMainWindow):
    def __init__(self, state, bundle, mode="archive"):
        super().__init__()
        self.root = (
            Path(
                state
                or QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
            )
            / "chart-v1"
        )
        self.bundle = bundle or os.environ.get("QUANT_PATCHTST_OFFICIAL_BUNDLE", "")
        self.symbol = "ETHUSDT"  # The recorded file's instrument. Live selection uses exchangeInfo.
        self.mode = mode
        self.companion = None
        self.applied = {}
        self.active_id = None
        self.available_levels = {}
        self.panel_identity = None
        self.proc = None
        self.serial = self.epoch = self.version = 0
        self.pending = {}
        self.preferred = ("shared", "fixed5k")
        self.models = []
        self.roster = []
        self.configs = []
        self.selected = None
        self.web_ready = self.backend_ready = self.loading = self.closing = False
        self.next_session = None
        self.chart_key = self.signal_cursor = self.last_score = self.generation = None
        self.style_name = "Candles"
        self.last_state = {}
        self.error_text = ""
        self.setWindowTitle("Quant PatchTST")
        self.resize(1140, 780)
        self.setMinimumSize(710, 530)
        canvas = QWidget()
        self.setCentralWidget(canvas)
        outer = QVBoxLayout(canvas)
        outer.setContentsMargins(22, 16, 22, 15)
        outer.setSpacing(9)
        header = QHBoxLayout()
        header.addWidget(label("QUANT PATCHTST", "brand"))
        self.connection = label("Starting", "badge")
        header.addWidget(self.connection)
        header.addStretch()
        self.source = QComboBox()
        populate(
            self.source,
            [("Recorded ETH replay", "archive"), ("Binance USD-M · Live", "live")],
            self.mode,
        )
        header.addWidget(self.source)
        outer.addLayout(header)
        market = QHBoxLayout()
        self.instrument = QComboBox()
        self.instrument.setEditable(True)
        self.instrument.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.instrument.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.axis = QComboBox()
        populate(self.axis, [("DIB bars", "dib"), ("Time bars", "time")])
        self.period = QComboBox()
        self.period.setMinimumWidth(140)
        self.instrument.setMinimumWidth(145)
        for title, w in (
            ("Instrument", self.instrument),
            ("Chart", self.axis),
            ("Configuration", self.period),
        ):
            market.addLayout(column(title, w))
        market.addStretch()
        style_row = QHBoxLayout()
        style_row.setSpacing(2)
        self.styles = QButtonGroup(self)
        for name in ("Candles", "Line", "Area"):
            b = QPushButton(name)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setChecked(name == self.style_name)
            self.styles.addButton(b)
            style_row.addWidget(b)
        market.addLayout(style_row)
        outer.addLayout(market)
        chart_header = QHBoxLayout()
        self.heading = label("ETHUSDT", "chartTitle")
        self.origin = label("Recorded replay", "caption")
        chart_header.addWidget(self.heading)
        chart_header.addStretch()
        chart_header.addWidget(self.origin)
        outer.addLayout(chart_header)
        self.add_chart = QPushButton("+")
        self.add_chart.setFixedWidth(32)
        self.add_chart.setToolTip("Open a second chart")
        self.add_chart.clicked.connect(self.toggle_chart)
        chart_header.addWidget(self.add_chart)
        self.profile = QWebEngineProfile(self)
        self.guard = LocalRequests(self.profile)
        self.profile.setUrlRequestInterceptor(self.guard)
        self.view = attach_chart(self, self.profile)
        self.view.renderProcessTerminated.connect(self.renderer_lost)
        self.chart_row = QHBoxLayout()
        self.chart_row.addWidget(self.view, 1)
        outer.addLayout(self.chart_row, 1)
        controls = QHBoxLayout()
        self.condition = QComboBox()
        self.model_cfg = QComboBox()
        self.model_cfg.setMinimumWidth(140)
        self.condition.setMinimumWidth(122)
        self.device = QComboBox()
        populate(self.device, [("CPU", "cpu"), ("CUDA", "cuda")])
        for title, w in (
            ("Model", self.condition),
            ("DIB configuration", self.model_cfg),
            ("Device", self.device),
        ):
            controls.addLayout(column(title, w))
        controls.addStretch()
        bundle_btn = QPushButton("Model bundle…")
        bundle_btn.clicked.connect(self.pick_bundle)
        controls.addWidget(bundle_btn, alignment=Qt.AlignmentFlag.AlignBottom)
        outer.addLayout(controls)
        self.warning = label("", "warning")
        self.warning.setVisible(False)
        outer.addWidget(self.warning)
        self.status = label("Loading recorded market data…", "muted")
        self.status.setWordWrap(True)
        feedback = QHBoxLayout()
        feedback.addWidget(self.status, 1)
        self.recover = QPushButton("Restart DIB warm-up")
        self.recover.setVisible(False)
        self.recover.clicked.connect(self.recover_stream)
        feedback.addWidget(self.recover)
        outer.addLayout(feedback)
        footer = QHBoxLayout()
        self.toggle = QPushButton("GENERATE SIGNALS")
        self.toggle.setObjectName("action")
        self.toggle.setEnabled(False)
        feedback.insertWidget(0, self.toggle)
        self.panels = {}
        for head in ("long", "short"):
            panel = QGroupBox(head.upper())
            panel.setObjectName(head + "Panel")
            grid = QGridLayout(panel)
            grid.setVerticalSpacing(2)
            score = label("—", head + "Score")
            entry, target, stop = label("—"), label("—"), label("—")
            for i, (title, field) in enumerate(
                (
                    ("Model Score", score),
                    ("Entry Price", entry),
                    ("Take Profit", target),
                    ("Stop Loss", stop),
                )
            ):
                grid.addWidget(label(title, "caption"), i, 0)
                grid.addWidget(field, i, 1, Qt.AlignmentFlag.AlignRight)
            apply = QPushButton("APPLY " + head.upper())
            apply.setEnabled(False)
            apply.setToolTip("Draw these price levels on the chart")
            apply.clicked.connect(
                lambda checked=False, side=head: self.apply_levels(side)
            )
            outcome = label("", "caption")
            grid.addWidget(apply, 4, 0)
            grid.addWidget(outcome, 4, 1, Qt.AlignmentFlag.AlignRight)
            self.panels[head] = (score, entry, target, stop, apply, outcome)
            footer.addWidget(panel, 1)
        self.long, self.short = (self.panels[h][0] for h in ("long", "short"))
        outer.addLayout(footer)
        self.source.currentIndexChanged.connect(self.switch_source)
        self.instrument.activated.connect(self.pick_instrument)
        self.instrument.lineEdit().returnPressed.connect(self.typed_instrument)
        self.axis.currentIndexChanged.connect(self.axis_changed)
        self.period.currentIndexChanged.connect(self.period_changed)
        self.styles.buttonClicked.connect(self.change_style)
        self.condition.currentIndexChanged.connect(self.choose_condition)
        self.model_cfg.currentIndexChanged.connect(self.choose_cfg)
        self.device.currentIndexChanged.connect(self.load_model)
        self.toggle.clicked.connect(self.generate_signal)
        self.timer = QTimer(self)
        self.timer.setInterval(450)
        self.timer.timeout.connect(self.fetch)
        self.view.load(QUrl.fromLocalFile(str(ASSETS / "index.html")))
        self.boot()
        self.timer.start()

    def toggle_chart(self):
        if self.companion is None:
            self.companion = SecondChart(self)
            self.chart_row.addWidget(self.companion, 1)
            self.timer.timeout.connect(self.companion.fetch)
            visible = True
        else:
            visible = self.companion.isHidden()
        self.companion.setVisible(visible)
        if visible:
            self.companion.reset()
        self.add_chart.setText("−" if visible else "+")
        self.add_chart.setToolTip(
            "Close the second chart" if visible else "Open a second chart"
        )

    def send_levels(self):
        payload = json.dumps(self.applied)
        for chart in (self, self.companion):
            if chart and chart.web_ready:
                chart.viewport.levels.emit(payload)

    def apply_levels(self, head):
        if head in self.applied:
            del self.applied[head]
        elif head in self.available_levels:
            self.applied[head] = self.available_levels[head]
        self.panels[head][4].setText(
            ("HIDE " if head in self.applied else "APPLY ") + head.upper()
        )
        self.send_levels()

    def display_event(self, event):
        previous = self.applied.copy()
        new_id = event["id"] if event else None
        if new_id != self.active_id:
            self.applied.clear()
        self.active_id = new_id
        self.available_levels.clear()
        self.last_score = event["score"] if event else None
        descriptions = {
            "waiting": "Awaiting entry",
            "active": "Active",
            "target": "Take profit reached",
            "stop": "Stop loss reached",
            "expiry": "Expired · 8 bars",
            "recording_end": "Recording ended",
            "data_gap": "Data gap",
            "invalid_barriers": "Invalid price levels",
            "no_entry": "No entry",
        }
        for head, (field, entry, target, stop, button, outcome) in self.panels.items():
            h = event["heads"].get(head) if event else None
            val = self.last_score["scores"].get(head) if h else None
            field.setText(f"{val:.1%}" if val is not None else "—")
            field.setToolTip(
                "Uncalibrated model score"
                + (f" · DIB #{self.last_score['idx']}" if h else "")
            )
            active = bool(h and h["status"] == "active")
            pair = {}
            if active:
                pair = dict(
                    entry=event["entry"],
                    entry_time=event["entry_time"],
                    entry_id=event["entry_id"],
                    tp=h["tp"],
                    sl=h["sl"],
                )
                self.available_levels[head] = pair
            else:
                self.applied.pop(head, None)
            for widget, key in ((entry, "entry"), (target, "tp"), (stop, "sl")):
                widget.setText("$" + format(pair[key], ".10g") if active else "—")
            button.setEnabled(active)
            button.setText(
                ("HIDE " if head in self.applied else "APPLY ") + head.upper()
            )
            outcome.setText(descriptions.get(h["status"], h["status"]) if h else "")
        if previous != self.applied:
            self.send_levels()

    def renderer_lost(self, *args):
        self.web_ready = False
        self.status.setText("Chart renderer stopped. Reloading chart history…")
        QTimer.singleShot(700, self.view.reload)

    def request(self, op, done=None, failed=None, **data):
        if not self.backend_ready:
            return
        self.serial += 1
        self.pending[self.serial] = (op, done, failed)
        self.proc.write(frame(dict(id=self.serial, op=op, **data)))

    def boot(self):
        self.backend_ready = False
        self.roster = []
        self.models = []
        self.configs = []
        self.selected = None
        self.loading = False
        self.last_state = {}
        self.error_text = ""
        self.pending.clear()
        self.buffer = bytearray()
        self.reset()
        self.show_roster()
        self.toggle.setEnabled(False)
        self.recover.hide()
        self.toggle.setText("GENERATE SIGNALS")
        self.connection.setText("Starting")
        self.status.setText(
            "Opening verified ETH recording…"
            if self.mode == "archive"
            else "Checking Binance instruments…"
        )
        self.proc = QProcess(self)
        p = self.proc
        p.readyReadStandardOutput.connect(self.reply)
        p.readyReadStandardError.connect(lambda: self.backend_log(p))
        p.finished.connect(lambda *_: self.ended(p))
        p.errorOccurred.connect(lambda err: self.failed(p.errorString()))
        exe = (
            str(Path(sys.executable).with_name("python.exe"))
            if os.name == "nt"
            else sys.executable
        )
        p.start(
            exe,
            [
                "-IB" if sys.flags.isolated else "-B",
                "-m",
                "quant_patchtst.workstation.windows.service",
                "--state",
                str(self.root),
                "--mode",
                self.mode,
                "--asset",
                self.symbol,
            ],
        )

    def backend_log(self, p):
        text = bytes(p.readAllStandardError()).decode(errors="replace").strip()
        if text:
            self.last_diagnostic = text[-1200:]

    def reply(self):
        self.buffer.extend(bytes(self.proc.readAllStandardOutput()))
        while b"\n" in self.buffer:
            i = self.buffer.index(10) + 1
            msg = decode(bytes(self.buffer[:i]))
            del self.buffer[:i]
            if self.next_session or self.closing:
                continue
            if msg.get("type") == "ready":
                self.backend_ready = True
                self.request("configs", self.set_configs)
                if self.bundle:
                    self.catalog()
                self.request("discover", self.discovered)
            else:
                _, ok, bad = self.pending.pop(msg["id"], ("", None, None))
                if "error" in msg:
                    (bad or self.failed)(msg["error"])
                elif ok:
                    ok(msg["result"])
        if len(self.buffer) > LIMIT:
            self.failed("Backend frame exceeds protocol limit")
            self.proc.kill()

    def failed(self, message):
        self.error_text = str(message)
        self.status.setText(self.error_text)
        self.status.setToolTip(self.error_text)

    def switch_session(self, mode, symbol):
        self.next_session = (mode, symbol)
        self.connection.setText("Switching")
        self.toggle.setEnabled(False)
        self.timer.stop()
        self.reset()
        self.stop_process()

    def stop_process(self):
        p = self.proc
        if p.state() == QProcess.ProcessState.NotRunning:
            self.ended(p)
            return
        if self.backend_ready:
            self.request("shutdown")
        else:
            # Initialization may still be verifying the recording. EOF requests clean shutdown.
            p.closeWriteChannel()
        self.backend_ready = False
        QTimer.singleShot(
            18000,
            lambda: p.kill()
            if self.proc is p and p.state() != QProcess.ProcessState.NotRunning
            else None,
        )

    def ended(self, p):
        if p is not self.proc:
            return
        self.backend_ready = False
        if self.closing:
            QTimer.singleShot(0, self.close)
        elif self.next_session:
            self.mode, self.symbol = self.next_session
            self.next_session = None
            self.boot()
            self.timer.start()
        else:
            self.toggle.setEnabled(False)
            self.connection.setText("Disconnected")
            self.failed(getattr(self, "last_diagnostic", "Local backend stopped"))
            self.reset()

    def closeEvent(self, event):
        if self.proc and self.proc.state() != QProcess.ProcessState.NotRunning:
            event.ignore()
            if not self.closing:
                self.closing = True
                self.timer.stop()
                self.stop_process()
        else:
            event.accept()

    def switch_source(self):
        self.switch_session(
            self.source.currentData(),
            self.symbol if self.source.currentData() == "live" else "ETHUSDT",
        )

    def recover_stream(self):
        if self.mode != "live" or not self.generation:
            return
        result = QMessageBox.question(
            self,
            "Restart DIB warm-up",
            "Seal the interrupted generation and begin a fresh warm-up for "
            + self.symbol
            + "? Existing bars and predictions remain in history.",
        )
        if result == QMessageBox.StandardButton.Yes:
            self.request(
                "new_generation", lambda _: self.reset(), generation=self.generation
            )

    def discovered(self, values):
        self.roster = values
        if self.mode == "live" and self.symbol not in values:
            self.switch_session("live", values[0])
            return
        self.show_roster()
        if self.mode == "live":
            self.request("connect")

    def show_roster(self):
        trained = (self.selected or {}).get("assets", ())
        rows = sorted(self.roster, key=lambda a: (a not in trained, a))
        choices = [(a, a) for a in rows]
        if self.mode == "live" and trained:
            choices = []
            for group, members in [
                ("Model training instruments", [a for a in rows if a in trained]),
                ("Other eligible instruments", [a for a in rows if a not in trained]),
            ]:
                if members:
                    choices.append((group, None))
                    choices.extend((a, a) for a in members)
        populate(self.instrument, choices, self.symbol)
        for i, (_, sym) in enumerate(choices):
            if sym is None:
                self.instrument.model().item(i).setEnabled(False)
                continue
            self.instrument.setItemData(
                i,
                "Training instrument"
                if sym in trained
                else "Outside model training roster",
                Qt.ItemDataRole.ToolTipRole,
            )
        self.instrument.setEnabled(len(rows) > 1)
        warn = bool(self.selected and self.symbol not in trained)
        self.warning.setText(
            f"{self.symbol} is outside this model’s training roster. Performance is unverified."
            if warn
            else ""
        )
        self.warning.setVisible(warn)

    def typed_instrument(self):
        value = self.instrument.currentText().strip().upper()
        if value in self.roster and value != self.symbol:
            self.switch_session(self.mode, value)
        elif value not in self.roster:
            self.show_roster()

    def pick_instrument(self, i):
        value = self.instrument.itemData(i)
        if value in self.roster and value != self.symbol:
            self.switch_session(self.mode, value)

    def pick_bundle(self):
        path = QFileDialog.getExistingDirectory(
            self, "Open a ModelCatalog bundle", self.bundle
        )
        if path:
            self.bundle = path
            self.catalog()

    def catalog(self):
        self.version += 1
        version = self.version
        self.selected = None
        self.toggle.setEnabled(False)
        self.toggle.setText("GENERATE SIGNALS")
        self.request("clear_selection")
        self.models = []
        populate(self.condition, [])
        populate(self.model_cfg, [])
        self.reset()

        def found(items):
            if version != self.version:
                return
            self.models = items
            heads = list(dict.fromkeys(m["condition"] for m in items))
            populate(self.condition, [(HEAD[h], h) for h in heads], self.preferred[0])
            self.choose_condition()

        self.request("models", found, path=self.bundle)

    def set_configs(self, items):
        self.configs = items
        self.axis_changed()

    def choose_condition(self):
        cfg = self.model_cfg.currentData() or self.preferred[1]
        cfgs = [
            m["dib_config"]
            for m in self.models
            if m["condition"] == self.condition.currentData()
        ]
        populate(self.model_cfg, [(CFG[c], c) for c in cfgs], cfg)
        self.choose_cfg()

    def choose_cfg(self):
        cfg = self.model_cfg.currentData()
        if self.axis.currentData() == "dib" and cfg:
            with QSignalBlocker(self.period):
                self.period.setCurrentIndex(self.period.findData(cfg))
        self.load_model()

    def load_model(self):
        if not self.model_cfg.currentData():
            return
        self.version += 1
        version = self.version
        self.selected = None
        self.error_text = ""
        self.toggle.setText("GENERATE SIGNALS")
        self.toggle.setEnabled(False)
        self.reset()
        self.show_roster()

        def loaded(s):
            if version != self.version:
                return
            self.selected = s
            self.preferred = (s["condition"], s["cfg"])
            self.show_roster()
            self.reset()
            self.fetch()

        self.request(
            "select",
            loaded,
            path=self.bundle,
            cfg=self.model_cfg.currentData(),
            condition=self.condition.currentData(),
            device=self.device.currentData(),
        )

    def axis_changed(self):
        if self.axis.currentData() == "time":
            populate(self.period, [(s, s) for s in INTERVALS])
        else:
            populate(
                self.period,
                [(CFG[c], c) for c in self.configs],
                self.model_cfg.currentData(),
            )
        self.reset()

    def period_changed(self):
        cfg = self.period.currentData()
        if (
            self.axis.currentData() == "dib"
            and cfg
            and cfg != self.model_cfg.currentData()
        ):
            idx = self.model_cfg.findData(cfg)
            if idx >= 0:
                self.model_cfg.setCurrentIndex(idx)
                return
            match = next((m for m in self.models if m["dib_config"] == cfg), None)
            if match:
                with QSignalBlocker(self.condition):
                    self.condition.setCurrentIndex(
                        self.condition.findData(match["condition"])
                    )
                with QSignalBlocker(self.model_cfg):
                    self.model_cfg.clear()
                self.preferred = (match["condition"], cfg)
                self.choose_condition()
            else:
                self.version += 1
                self.request("clear_selection")
                self.selected = None
                self.toggle.setText("GENERATE SIGNALS")
                self.toggle.setEnabled(False)
                self.failed(
                    "This bundle has no model for the selected DIB configuration."
                )
                with QSignalBlocker(self.model_cfg):
                    self.model_cfg.setCurrentIndex(-1)
        self.reset()

    def change_style(self, button):
        self.style_name = button.text()
        self.reset()

    def reset(self):
        self.epoch += 1
        self.generation = None
        self.chart_key = None
        self.signal_cursor = None
        identity = (
            self.symbol,
            self.mode,
            self.version,
            self.backend_ready,
            self.next_session,
        )
        if self.panel_identity != identity:
            self.panel_identity = identity
            self.display_event(None)
            self.applied.clear()
            self.send_levels()
            if self.companion:
                self.companion.reset()
        axis = self.axis.currentData()
        period = self.period.currentText()
        self.heading.setText(
            self.symbol
            + "  ·  "
            + ("DIB " + period.removeprefix("Fixed ") if axis == "dib" else period)
        )
        if self.web_ready:
            self.viewport.config.emit(
                json.dumps(
                    dict(
                        epoch=self.epoch,
                        axis=axis,
                        style=self.style_name,
                        levels=self.applied,
                        seconds=INTERVALS.get(self.period.currentData(), 60),
                    )
                )
            )
        self.fetch()

    def marker_page(self, epoch, token):
        def receive(data):
            if epoch != self.epoch:
                return
            self.viewport.frame.emit(
                json.dumps(
                    dict(epoch=epoch, kind="markers", bars=[], signals=data["signals"])
                )
            )
            if data["more_signals"]:
                self.marker_page(epoch, data["more_signals"])

        self.request("marker_page", receive, token=token)

    def generate_signal(self):
        version = self.version
        self.loading = True
        self.toggle.setEnabled(False)
        self.display_event(None)

        def done(event):
            self.loading = False
            if self.version == version:
                self.error_text = ""
                self.display_event(event)
                self.fetch()

        def failed(text):
            self.loading = False
            self.failed(text)
            self.fetch()

        self.request("generate", done, failed)

    def fetch(self, kind="latest", key=None):
        cfg = (
            self.period.currentData()
            if self.axis.currentData() == "dib"
            else self.model_cfg.currentData()
        ) or "fixed5k"
        if (
            not self.backend_ready
            or not self.web_ready
            or self.next_session
            or self.closing
            or not self.configs
        ):
            return
        if kind == "latest" and any(
            op == "frame" for op, _, _ in self.pending.values()
        ):
            return
        epoch = self.epoch

        def update(data):
            if epoch != self.epoch:
                return
            s = data["state"]
            previous = self.last_state
            self.last_state = s
            if (self.generation and self.generation != s["generation"]) or (
                previous.get("verified") and not s["verified"]
            ):
                self.panel_identity = None
                self.reset()
                return
            self.generation = s["generation"]
            self.toggle.setEnabled(
                bool(
                    self.selected
                    and not self.loading
                    and s["bars"] >= 96
                    and s["verified"]
                    and (self.mode == "archive" or s["fresh"])
                )
            )
            if self.mode == "archive":
                self.connection.setText("Offline replay")
                self.origin.setText("RECORDED  ·  BINANCE USD-M")
            else:
                self.connection.setText(
                    "Connected" if s["connected"] else "Disconnected"
                )
                self.origin.setText(
                    "LIVE"
                    if s["fresh"] and s["verified"] and not data["chart_error"]
                    else "AWAITING VERIFIED LIVE DATA"
                )
            error = s["error"] or data["chart_error"] or self.error_text
            if error:
                status = error
            elif s.get("history"):
                status = s["history"]
            elif self.mode == "live" and not s["fresh"]:
                status = "Waiting for fresh public trades"
            elif not s["verified"]:
                status = "Waiting for verified trade continuity"
            elif s["bars"] < 96:
                status = f"Warming up · {s['bars']} of 96 completed DIB bars"
            elif not s["caught_up"]:
                status = "Verifying current DIB history"
            elif not self.selected:
                status = "Select a compatible model"
            elif s["finished"]:
                status = "Replay complete"
            else:
                status = "Ready"
            self.recover.setVisible(
                self.mode == "live" and s["sequence"] in ("recovering", "quarantined")
            )
            if s.get("history_notice"):
                status += " · " + s["history_notice"]
            self.status.setText(status)
            self.status.setToolTip(status)
            if kind == "latest" and data["bars"]:
                self.chart_key = data["bars"][-1]["time"]
            if kind == "latest":
                self.signal_cursor = data["signal_cursor"]
                if not self.loading:
                    self.display_event(
                        data.get("event")
                        if self.selected and (s["fresh"] or self.mode == "archive")
                        else None
                    )
            if (
                self.last_score
                and self.last_score["origin"] == "catch-up"
                and not error
            ):
                self.status.setText(status + " · Last score from catch-up")
            if data.get("more_signals"):
                self.marker_page(epoch, data["more_signals"])
            self.viewport.frame.emit(
                json.dumps(
                    dict(
                        epoch=epoch,
                        kind=kind,
                        bars=data["bars"],
                        lastIdx=data["state"]["bars"] - 1,
                        signals=data["signals"],
                    )
                )
            )

        self.request(
            "frame",
            update,
            cfg=cfg,
            axis=self.axis.currentData(),
            interval=self.period.currentData(),
            before=key if kind == "older" else None,
            after=key
            if kind == "newer"
            else self.chart_key
            if kind == "latest"
            else None,
            signal_cursor=self.signal_cursor,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state")
    parser.add_argument("--bundle")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Quant PatchTST")
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet((ASSETS / "window.qss").read_text())
    window = Window(args.state, args.bundle, mode="live")
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
