"""Exercise the installed chart and real recorded ETH decisions on a graphical desktop."""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from quant_patchtst.workstation.windows.desktop import ASSETS, Window


def wait(app, predicate, description, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        QTest.qWait(25)
    raise TimeoutError(description)


def javascript(app, window, expression):
    result = []
    window.webpage.runJavaScript("JSON.stringify(" + expression + ")", 0, result.append)
    wait(app, lambda: bool(result), expression, 5)
    return json.loads(result[0])


def qualify(bundle, output, screenshot=None, custom=None, cuda=False):
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet((ASSETS / "window.qss").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        window = Window(tmp, str(bundle))
        window.show()
        try:
            wait(
                app,
                lambda: window.selected and window.last_state.get("ready"),
                "96-bar replay warm-up",
            )
            assert len(window.models) == 15 and window.long.text() == "—"
            if cuda:
                window.device.setCurrentIndex(window.device.findData("cuda"))
                wait(
                    app,
                    lambda: window.selected
                    and window.selected["device"] == "cuda"
                    and window.toggle.isEnabled(),
                    "CUDA model",
                )
            window.toggle.click()
            wait(
                app,
                lambda: window.long.text() != "—" and window.short.text() != "—",
                "real shared scores",
            )
            wait(
                app,
                lambda: javascript(app, window, "glyphs.size") >= 2,
                "marker projection",
            )
            snapshot = javascript(
                app,
                window,
                "({bars:ordered.length,markers:glyphs.size,decision:[...decisions.values()][0]})",
            )
            s = snapshot["decision"]
            assert s["device"] == ("cuda" if cuda else "cpu")
            assert (
                s["idx"] == 95
                and s["decision_time"] == 1578351925927
                and s["first_bar"] == 0
            )
            assert (
                s["window_sha256"]
                == "e455a60252a22daf0298a9a36ec13db948bb50efed4086b05b0b33edb8b74e11"
            )
            assert (
                javascript(app, window, "markerKey([...decisions.values()][0])") == 95
            )
            # Find the actual marker hit target through Qt mouse events on Chromium's view.
            geometry = javascript(
                app,
                window,
                "({x:chart.timeScale().timeToCoordinate(95),"
                "y:series.priceToCoordinate(byKey.get(95).low)})",
            )
            target = window.view.focusProxy() or window.view
            for offset in range(5, 40, 2):
                pos = QPoint(round(geometry["x"]), round(geometry["y"]) + offset)
                QTest.mouseMove(target, pos)
                QTest.mouseClick(
                    target,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                    pos,
                )
                QTest.qWait(40)
                if javascript(app, window, "!$('detail').hidden"):
                    break
            assert javascript(
                app,
                window,
                "$('fields').textContent.includes(''+decisions.values().next().value.window_sha256)",
            ), "marker detail hit test"
            if screenshot:
                window.grab().save(str(screenshot))
            # A historical viewport stays anchored when the next real DIB is appended.
            javascript(
                app,
                window,
                "(chart.timeScale().setVisibleLogicalRange({from:16,to:45}), true)",
            )
            wait(
                app,
                lambda: window.last_state.get("finished"),
                "end of verified recording",
            )
            wait(
                app,
                lambda: javascript(app, window, "ordered.length") == 97,
                "incremental DIB append",
            )
            assert (
                abs(
                    javascript(
                        app, window, "chart.timeScale().getVisibleLogicalRange().from"
                    )
                    - 16
                )
                < 0.1
            )
            first_event = window.active_id
            window.toggle.click()
            wait(app, lambda: window.active_id and window.active_id != first_event, "Regenerate setup")
            window.axis.setCurrentIndex(window.axis.findData("time"))
            for interval in ("1m", "5m", "15m", "1h"):
                window.period.setCurrentIndex(window.period.findData(interval))
                wait(
                    app, lambda: javascript(app, window, "ordered.length") > 0, interval
                )
                wait(
                    app,
                    lambda: javascript(app, window, "glyphs.size") >= 2,
                    "time-candle marker",
                )
                assert javascript(
                    app,
                    window,
                    "markerKey([...decisions.values()][0])===Math.floor("
                    + str(s["decision_time"])
                    + "/(seconds*1000))*seconds",
                )
            window.period.setCurrentIndex(window.period.findData("1m"))
            wait(
                app,
                lambda: javascript(app, window, "ordered.length") >= 300,
                "initial time history",
            )
            first = javascript(app, window, "ordered[0].time")
            javascript(
                app,
                window,
                "(chart.timeScale().setVisibleLogicalRange({from:1,to:55}),true)",
            )
            wait(
                app,
                lambda: javascript(app, window, "ordered[0].time") < first,
                "load older candles",
            )
            for button in window.styles.buttons():
                button.click()
                wait(
                    app,
                    lambda: javascript(app, window, "ordered.length") > 0,
                    button.text(),
                )
                assert javascript(app, window, "style") == button.text()
            window.axis.setCurrentIndex(window.axis.findData("dib"))
            configs = [window.period.itemData(i) for i in range(window.period.count())]
            for cfg in configs:
                window.period.setCurrentIndex(window.period.findData(cfg))
                wait(
                    app,
                    lambda: window.selected
                    and window.selected["cfg"] == cfg
                    and window.last_state.get("bars", 0) > 0,
                    cfg,
                )
            window.period.setCurrentIndex(window.period.findData("fixed5k"))
            for condition in ("long", "short"):
                window.condition.setCurrentIndex(window.condition.findData(condition))
                wait(
                    app,
                    lambda: window.selected
                    and window.selected["condition"] == condition
                    and window.toggle.isEnabled(),
                    condition,
                )
                window.toggle.click()
                widget = window.long if condition == "long" else window.short
                wait(app, lambda: widget.text() != "—", condition + " score")
                assert set(window.last_score["scores"]) == {condition}
            official_count = len(window.models)
            if custom:
                window.bundle = str(custom)
                window.catalog()
                wait(
                    app,
                    lambda: window.selected
                    and window.selected["bundle"] == str(custom.resolve())
                    and window.toggle.isEnabled(),
                    "load external model",
                )
                assert window.warning.isVisible()
                window.toggle.click()
                wait(
                    app,
                    lambda: window.last_score
                    and window.last_score["bundle_sha256"] == window.selected["sha256"],
                    "custom model prediction",
                )
            result = dict(
                system=platform.platform(),
                qt_platform=app.platformName(),
                backend=window.mode,
                models=official_count,
                custom_tested=bool(custom),
                cuda_selected=cuda,
                historical_view_anchored=True,
                older_page_loaded=True,
                styles=["Candles", "Line", "Area"],
                intervals=["1m", "5m", "15m", "1h"],
                configs=configs,
                marker_click=True,
                first_decision=s,
            )
        finally:
            window.close()
            wait(app, lambda: not window.isVisible(), "Window and backend shutdown", 25)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--bundle",
        type=Path,
        default=Path(os.getenv("QUANT_PATCHTST_OFFICIAL_BUNDLE", "models/final-v1")),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--screenshot", type=Path)
    p.add_argument(
        "--custom",
        type=Path,
        help="Optional external fixed5k bundle with an unseen ETH instrument",
    )
    p.add_argument(
        "--cuda",
        action="store_true",
        help="Test device selection in a CUDA-enabled installation",
    )
    a = p.parse_args()
    qualify(a.bundle.resolve(), a.output, a.screenshot, a.custom, a.cuda)
