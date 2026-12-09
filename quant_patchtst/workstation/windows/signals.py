"""Manual Windows chart decisions. Capture and DIB construction have no dependency on this module."""

import json
import math

import numpy as np

from quant_patchtst.training.common import ref
from ..store import digest, wire


def decision_window(db, row, cfg, idx):
    records = db.execute(
        "SELECT idx,body,sha FROM bar WHERE stream=? AND cfg=? AND idx BETWEEN ? AND ? ORDER BY idx",
        (row["id"], cfg, idx - 95, idx),
    ).fetchall()
    if len(records) != 96:
        raise ValueError("A complete 96-bar decision window is required")
    bars = []
    for i, (number, body, sha) in enumerate(records, idx - 95):
        b = json.loads(body)
        if (
            digest(body) != sha
            or number != i
            or b["idx"] != i
            or b["last_ordinal"] - b["first_ordinal"] + 1 != b["num_trades"]
            or (
                bars
                and (
                    b["first_ordinal"] != bars[-1]["last_ordinal"] + 1
                    or b["open_time"] < bars[-1]["close_time"]
                )
            )
        ):
            raise ValueError("Unverified DIB decision window")
        bars.append(b)
    closes = [b["close"] for b in bars]
    times = [b["close_time"] for b in bars]
    conf = ref("data_engine.labels").APPROVED_CONFIG
    returns = np.diff([math.log(p) for p in closes[-(conf.volatility_window + 1) :]])
    weights = np.exp2(
        -np.arange(conf.volatility_window - 1, -1, -1) / conf.volatility_halflife
    )
    weights /= weights.sum()
    sigma = float(np.sqrt(np.dot(weights, returns * returns)))
    meta = dict(
        asset=row["asset"],
        dib_config=cfg,
        generation=row["id"],
        decision_bar_index=idx,
        decision_time=times[-1],
        bar_indices=list(range(idx - 95, idx + 1)),
        close_times=times,
    )
    info = dict(
        first_time=times[0],
        first_bar=idx - 95,
        first_agg_id=row["first"] + bars[0]["first_ordinal"],
        last_agg_id=row["first"] + bars[-1]["last_ordinal"],
        window_sha256=digest(wire([r["sha"] for r in records])),
    )
    return closes, meta, info, sigma


def pending(event):
    return any(h["status"] in ("waiting", "active") for h in event["heads"].values())


def finish(event, reason, ts=None, agg=None):
    for h in event["heads"].values():
        if h["status"] in ("waiting", "active"):
            h.update(status=reason, end_time=ts, end_id=agg)


def advance_event(event, trades, deadline):
    """Each trade is (aggregate ID, T, price). The eighth close participates in first touch."""
    for a, t, p in trades:
        if not pending(event):
            return
        if a != event["cursor"] + 1 or t < event["cursor_time"]:
            raise ValueError("Discontinuous signal evaluation")
        event.update(cursor=a, cursor_time=t)
        if event["entry_id"] is None:
            if deadline == a:
                finish(event, "no_entry", t, a)
                return
            event.update(entry_id=a, entry_time=t, entry=p)
            try:
                st, ls, ss, lt = (
                    p * math.exp(k * event["sigma"]) for k in (-2, -1, 1, 2)
                )
            except OverflowError:
                finish(event, "invalid_barriers", t, a)
                return
            if not (0 < st < ls < p < ss < lt and math.isfinite(lt)):
                finish(event, "invalid_barriers", t, a)
                return
            for head, h in event["heads"].items():
                tp, sl = (lt, ls) if head == "long" else (st, ss)
                h.update(status="active", tp=tp, sl=sl)
            continue
        for head, h in event["heads"].items():
            if h["status"] != "active":
                continue
            target = p >= h["tp"] if head == "long" else p <= h["tp"]
            stop = p <= h["sl"] if head == "long" else p >= h["sl"]
            reason = (
                "target"
                if target
                else "stop"
                if stop
                else "expiry"
                if a == deadline
                else None
            )
            if reason:
                h.update(status=reason, end_time=t, end_id=a)
        if a == deadline:
            return


def update_event(service, row, event, through=None):
    """Only read through the worker's committed cursor, even when capture runs ahead."""
    if not pending(event):
        return False
    if (
        not row
        or row["id"] != event["score"]["generation"]
        or row["status"] == "quarantined"
    ):
        finish(event, "data_gap")
        return True
    if row["status"] != "verified":
        return False
    recording = service.recording
    observed = row["first"] + (recording.cursor if recording else row["done"] - 1)
    if through is not None:
        observed = min(observed, through)
    deadline = None
    bar = service.s.db.execute(
        "SELECT body,sha FROM bar WHERE stream=? AND cfg=? AND idx=?",
        (row["id"], event["score"]["cfg"], event["deadline_bar"]),
    ).fetchone()
    if bar:
        if digest(bar["body"]) != bar["sha"]:
            raise ValueError("Damaged horizon bar")
        last = row["first"] + json.loads(bar["body"])["last_ordinal"]
        if last <= observed:
            deadline = last
    end = min(
        observed, deadline if deadline is not None else observed, event["cursor"] + 2048
    )
    start = event["cursor"] + 1
    changed = False
    if start <= end:
        if recording:
            trades = (
                (
                    a,
                    int(recording.times[a - row["first"]]),
                    float(recording.prices[a - row["first"]]),
                )
                for a in range(start, end + 1)
            )
        else:
            rows = service.s.db.execute(
                "SELECT * FROM tape WHERE stream=? AND a BETWEEN ? AND ? ORDER BY a",
                (row["id"], start, end),
            ).fetchall()
            if len(rows) != end - start + 1:
                raise ValueError("Missing evaluation trade")

            def executions():
                for r in rows:
                    if digest(wire(tuple(r)[:-1])) != r["sha"]:
                        raise ValueError("Damaged evaluation trade")
                    stamp, price, *_ = json.loads(r["signature"])
                    yield r["a"], stamp, float(price)

            trades = executions()
        advance_event(event, trades, deadline)
        changed = True
    if (
        recording
        and recording.cursor == len(recording.times) - 1
        and event["cursor"] == row["first"] + recording.cursor
        and pending(event)
    ):
        finish(event, "recording_end")
        changed = True
    return changed
