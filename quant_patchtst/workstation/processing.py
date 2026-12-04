"""Ordered DIB advancement, checkpoint replay and durable inference work."""

from collections import OrderedDict
import json
from pathlib import Path
import zlib

from quant_patchtst.inference import ModelCatalog
from .store import Store, wire, digest, now


def selection(bundle, cfg, condition, device="cpu", expected=None):
    path = Path(bundle).resolve(strict=True)
    pin = digest((path / "manifest.json").read_bytes())
    catalog = ModelCatalog.open(path, expected_sha256=expected or pin)
    info = catalog.describe(dib_config=cfg, condition=condition)
    return dict(
        bundle=str(path),
        sha256=pin,
        cfg=cfg,
        condition=condition,
        device=device,
        weight=info["export_sha256"],
        model_id=info["model_id"],
        assets=info["training_assets"],
    )


class Processor:
    """Owned by one thread. The capture writer can continue during JIT and inference."""

    def __init__(self, path, worker):
        self.store = Store(path)
        self.worker = worker
        self.offset = {}
        self.models = OrderedDict()

    def model(self, s):
        key = (s["sha256"], s["weight"], s["device"])
        if key not in self.models:
            cat = ModelCatalog.open(s["bundle"], expected_sha256=s["sha256"])
            m = cat.load(
                dib_config=s["cfg"], condition=s["condition"], device=s["device"]
            )
            if m.metadata["export_sha256"] != s["weight"]:
                raise ValueError("model weight identity changed")
            self.models[key] = m
            if len(self.models) > 2:
                self.models.popitem(last=False)
        self.models.move_to_end(key)
        return self.models[key]

    def select(self, s):
        self.model(s)
        with self.store.db:
            self.store.put("model", s)

    def restore(self, r):
        sid = r["id"]
        if not 0 <= r["checkpoint_n"] <= r["done"] <= r["last"] - r[
            "first"
        ] + 1 or bool(r["checkpoint_n"]) != (r["checkpoint"] is not None):
            raise ValueError("invalid durable DIB ordinal")
        states = {}
        if r["kernel"] and r["kernel"] != self.worker.info["kernel"]:
            raise ValueError("DIB kernel changed; existing generation cannot continue")
        if r["checkpoint"] is not None:
            tag = wire([sid, r["first"], r["checkpoint_n"], r["kernel"]]).encode()
            if digest(tag + r["checkpoint"]) != r["checkpoint_hash"]:
                raise ValueError("DIB checkpoint checksum mismatch")
            states = json.loads(zlib.decompress(r["checkpoint"]))
        self.worker.call(
            "restore", sid, states=states, kernel=self.worker.info["kernel"]
        )
        self.offset[sid] = r["checkpoint_n"]

    def advance(self, batch=1024):
        db = self.store.db
        progress = 0
        active = {r[0] for r in db.execute("SELECT id FROM stream WHERE active=1")}
        for obsolete in set(self.offset) - active:
            self.worker.call("drop", obsolete)
            del self.offset[obsolete]
        for r in db.execute(
            "SELECT id,asset,first,last,status,done,kernel,tail,checkpoint_n FROM stream WHERE active=1 AND status='verified' ORDER BY asset"
        ).fetchall():
            sid = r["id"]
            if sid not in self.offset:
                self.restore(
                    db.execute("SELECT * FROM stream WHERE id=?", (sid,)).fetchone()
                )
            start = self.offset[sid]
            remaining = r["last"] - r["first"] + 1 - start
            if remaining <= 0:
                continue
            rebuilding = start < r["done"]
            count = min(batch, remaining, r["done"] - start if rebuilding else batch)
            rows = db.execute(
                "SELECT stream,a,t,signature,raw_id,origin,sha FROM tape WHERE stream=? AND a>=? ORDER BY a LIMIT ?",
                (sid, r["first"] + start, count),
            ).fetchall()
            if len(rows) != count or rows[-1]["a"] != r["first"] + start + count - 1:
                raise ValueError("stored tape discontinuity")
            values = []
            for row in rows:
                if digest(wire(tuple(row)[:-1])) != row["sha"]:
                    raise ValueError("canonical trade checksum mismatch")
                t, p, q, m, _, _ = json.loads(row["signature"])
                values.append([p, q, m, t])
            end = start + count
            checkpoint = not rebuilding and end - r["checkpoint_n"] >= 8192
            result = self.worker.call(
                "apply", sid, trades=values, checkpoint=checkpoint
            )
            tails = {}
            selected = self.store.setting("model")
            try:
                db.execute("BEGIN IMMEDIATE")
                current = self.store.current(r["asset"])
                if current["id"] != sid or current["status"] != "verified":
                    self.offset.pop(sid, None)
                    db.rollback()
                    continue
                for cfg, part in result["output"].items():
                    out = part.pop("bars")
                    if part["trades"] != end:
                        raise ValueError("worker ordinal mismatch")
                    for b in out:
                        i = b["idx"]
                        text = wire(b)
                        if rebuilding:
                            saved = db.execute(
                                "SELECT sha FROM bar WHERE stream=? AND cfg=? AND idx=?",
                                (sid, cfg, i),
                            ).fetchone()
                            if not saved or digest(text) != saved[0]:
                                raise ValueError(
                                    "replayed DIB differs at committed ordinal"
                                )
                            continue
                        db.execute(
                            "INSERT INTO bar VALUES(?,?,?,?,?)",
                            (sid, cfg, i, text, digest(text)),
                        )
                        if selected and selected["cfg"] == cfg and i >= 95:
                            origin = rows[b["last_ordinal"] - start]["origin"]
                            if origin == "live" and now() - b["close_time"] > 10000:
                                origin = "catch-up"
                            db.execute(
                                "INSERT INTO job VALUES(?,?,?,?,?,?)",
                                (
                                    sid,
                                    cfg,
                                    i,
                                    digest(
                                        wire([selected["sha256"], selected["weight"]])
                                    ),
                                    wire(selected),
                                    origin,
                                ),
                            )
                    tails[cfg] = part
                if rebuilding and end == r["done"] and wire(tails) != r["tail"]:
                    raise ValueError("replayed DIB tail differs from durable commit")
                if not rebuilding:
                    db.execute(
                        "UPDATE stream SET done=?,tail=?,kernel=? WHERE id=?",
                        (end, wire(tails), self.worker.info["kernel"], sid),
                    )
                    if checkpoint:
                        blob = zlib.compress(wire(result["states"]).encode(), 1)
                        tag = wire(
                            [sid, r["first"], end, self.worker.info["kernel"]]
                        ).encode()
                        db.execute(
                            "UPDATE stream SET checkpoint=?,checkpoint_n=?,checkpoint_hash=? WHERE id=?",
                            (blob, end, digest(tag + blob), sid),
                        )
                db.commit()
                self.offset[sid] = end
                progress += count
            except BaseException:
                db.rollback()
                self.offset.pop(sid, None)
                raise
        return progress

    def predict(self, limit=64):
        db = self.store.db
        jobs = db.execute(
            """SELECT j.*,s.asset,s.first FROM job j JOIN stream s ON s.id=j.stream
                          WHERE s.active=1 AND s.status='verified' ORDER BY j.idx,j.stream LIMIT ?""",
            (limit,),
        ).fetchall()
        if not jobs:
            return 0
        first = jobs[0]
        jobs = [j for j in jobs if j["selection"] == first["selection"]]
        spec = json.loads(first["selection"])
        windows = []
        metas = []
        provenance = []
        for j in jobs:
            history = db.execute(
                "SELECT idx,body,sha FROM bar WHERE stream=? AND cfg=? AND idx BETWEEN ? AND ? ORDER BY idx",
                (j["stream"], j["cfg"], j["idx"] - 95, j["idx"]),
            ).fetchall()
            if len(history) != 96 or any(
                digest(row["body"]) != row["sha"] for row in history
            ):
                raise ValueError("damaged 96-bar history")
            bars = [json.loads(row["body"]) for row in history]
            if any(
                b["idx"] != row["idx"]
                or b["last_ordinal"] - b["first_ordinal"] + 1 != b["num_trades"]
                for b, row in zip(bars, history)
            ) or any(
                b["first_ordinal"] != a["last_ordinal"] + 1
                or b["open_time"] < a["close_time"]
                for a, b in zip(bars, bars[1:])
            ):
                raise ValueError("96-bar window has discontinuous execution provenance")
            times = [b["close_time"] for b in bars]
            metas.append(
                dict(
                    asset=j["asset"],
                    dib_config=j["cfg"],
                    generation=j["stream"],
                    decision_bar_index=j["idx"],
                    decision_time=times[-1],
                    bar_indices=[r["idx"] for r in history],
                    close_times=times,
                )
            )
            windows.append([b["close"] for b in bars])
            provenance.append(
                dict(
                    first_time=times[0],
                    first_bar=j["idx"] - 95,
                    first_agg_id=j["first"] + bars[0]["first_ordinal"],
                    last_agg_id=j["first"] + bars[-1]["last_ordinal"],
                    window_sha256=digest(wire([r["sha"] for r in history])),
                )
            )
        # A fixed forward shape makes a replay independent of arrival and batch boundaries.
        predictor = self.model(spec)
        predictions = [
            predictor.predict_from_closes(closes=w, metadata=m)
            for w, m in zip(windows, metas)
        ]
        with db:
            db.execute("BEGIN IMMEDIATE")
            for j, meta, info, pred in zip(jobs, metas, provenance, predictions):
                stream = self.store.current(j["asset"])
                if stream["id"] != j["stream"] or stream["status"] != "verified":
                    continue
                computed = now()
                origin = j["origin"]
                if origin == "live" and computed - meta["decision_time"] > 10000:
                    origin = "catch-up"
                record = dict(
                    **info,
                    asset=j["asset"],
                    cfg=j["cfg"],
                    generation=j["stream"],
                    idx=j["idx"],
                    decision_time=meta["decision_time"],
                    computed_time=computed,
                    quality="continuous",
                    model_id=pred.model_id,
                    weight_sha256=spec["weight"],
                    bundle_sha256=spec["sha256"],
                    device=spec["device"],
                    origin=origin,
                    logits={k: float(a[0]) for k, a in pred.logits.items()},
                    scores={k: float(a[0]) for k, a in pred.scores.items()},
                )
                key = (j["stream"], j["cfg"], j["idx"], j["model"])
                db.execute("INSERT INTO signal VALUES(?,?,?,?,?)", (*key, wire(record)))
                db.execute(
                    "DELETE FROM job WHERE stream=? AND cfg=? AND idx=? AND model=?",
                    key,
                )
        return len(jobs)

    def close(self):
        self.worker.close()
        self.store.db.close()
