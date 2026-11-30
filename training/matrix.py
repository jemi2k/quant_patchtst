"""Execute the approved 420-fit matrix, adopting the six immutable qualifications."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
import traceback
from uuid import uuid4

import torch

from data_engine.cpcv import _read_manifest, read_fold
from data_engine.cpcv_split import SPLITS
from data_engine.label_source import _sha256
from training.data import load_development_closes
from training.engine import deterministic_runtime
from training.matrix_audit import audit_fit
from training.matrix_fit import execute_fit, verify_fit
from training.predictions import verify_paired_predictions
from training.qualify import (CONDITIONS, CONFIGS as QUALIFIED, CPCV, MANIFEST_SHA, ROOT as QUALIFICATION,
                              _atomic, _bytes, _freeze, _protocol)


ROOT = Path("runs/primary-v1")
CONFIGS = ("dynema28k", "fixed28k", "fixed20k", "fixed10k", "fixed5k")
PROTOCOL = "409a2e047fc308c334521de0fd9a486c7f620dab46f8f591f9298eaf487b8f4d"
REPLAY = "0b22633253e1a2d5e4a13c6b248792be8909eab7e369edd45538b681fc02b86d"


def utc():
    return datetime.now(timezone.utc).isoformat()


def pair_id(pair):
    return f"G{pair[0]}-G{pair[1]}"


def adopted(cfg, pair):
    return cfg in QUALIFIED and tuple(pair) == (1, 2)


def members():
    return [(cfg, pair, cond) for cfg in CONFIGS for pair in SPLITS for cond in CONDITIONS]


def bind_qualified(path, source):
    if not (source / "completion.json").is_file():
        raise ValueError(f"absent original qualification: {source}")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists() and not path.is_symlink():
        path.symlink_to(os.path.relpath(source, path.parent), target_is_directory=True)
    if not path.is_symlink() or path.resolve() != source.resolve():
        raise ValueError(f"invalid qualification reference: {path}")


def freeze_plan(root):
    manifest = _read_manifest(CPCV)
    if _sha256(CPCV/"manifest.json") != MANIFEST_SHA or set(manifest["configs"]) != set(CONFIGS):
        raise ValueError("unapproved development matrix")
    if _sha256(QUALIFICATION/"protocol.json") != PROTOCOL or _sha256(QUALIFICATION/"replay.json") != REPLAY:
        raise ValueError("original qualification or inference replay changed")
    if _protocol(root, manifest) != PROTOCOL:
        raise ValueError("live engine, settings or runtime differ from qualification")
    roster = members()
    if len(set(roster)) != 420 or sum(adopted(c,p) for c,p,_ in roster) != 6:
        raise ValueError("invalid primary roster")
    plan = dict(protocol_sha256=PROTOCOL, manifest_sha256=MANIFEST_SHA, qualification_replay_sha256=REPLAY,
                holdout_start_utc=manifest["holdout_start_utc"], configs=list(CONFIGS),
                conditions=list(CONDITIONS), splits=manifest["splits"], paths=manifest["paths"],
                development_sha256={c:manifest["files"][f"development/{c}.parquet"] for c in CONFIGS},
                inputs=[{k:r[k] for k in ("asset","dib_config","generation","dib_sha256","label_sha256","audit_sha256")}
                        for r in manifest["sources"]],
                fits=[dict(dib_config=c, split=pair_id(p), condition=t, adopted=adopted(c,p)) for c,p,t in roster])
    _freeze(root/"matrix.json", _bytes(plan))
    for name in ("matrix.py", "matrix_fit.py", "matrix_audit.py"):
        path=Path("training")/name
        _freeze(root/"source"/path,path.read_bytes())
    return manifest


class Journal:
    def __init__(self, root):
        self.root = root
        self.path = root/"attempts.jsonl"
        self.passed = set()
        open_attempts = {}
        if self.path.exists():
            # Repair only a torn trailing append. Every acknowledged record has a newline and fsync.
            with self.path.open("rb+") as f:
                previous = 0
                for line in f:
                    if not line.endswith(b"\n"):
                        f.truncate(previous)
                        break
                    event = json.loads(line)
                    previous += len(line)
                    aid = event["attempt"]
                    if event["event"] == "start":
                        open_attempts[aid] = event
                    else:
                        open_attempts.pop(aid,None)
                        if event["event"] in ("pass","adopt"):
                            self.passed.add(self.key(event))
        for e in open_attempts.values():
            self.record({**e, "event":"interrupted", "utc":utc(), "start_utc":e["utc"]})

    @staticmethod
    def key(e):
        return (e["dib_config"],e["split"],e["condition"])

    def record(self, event):
        with self.path.open("ab") as f:
            f.write((json.dumps(event,sort_keys=True, allow_nan=False)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())

    def progress(self, state, **info):
        _atomic(self.root/"progress.json", _bytes(dict(status=state, validated=len(self.passed), total=420,
                 adopted=sum(c in QUALIFIED and p=="G1-G2" for c,p,t in self.passed),
                 worker_pid=os.getpid(), utc=utc(), **info)))

    @contextmanager
    def attempt(self, cfg, pair, cond, mode):
        item=dict(dib_config=cfg,split=pair_id(pair),condition=cond,mode=mode,attempt=uuid4().hex)
        self.progress("RUNNING",active=item)
        self.record(dict(item,event="start",utc=utc()))
        start=perf_counter()
        result={}
        try:
            yield result
        except BaseException:
            self.record(dict(item,event="fail",utc=utc(),elapsed_seconds=perf_counter()-start,error=traceback.format_exc()))
            self.progress("FAILED",active=item)
            raise
        self.record(dict(item,event="adopt" if mode=="adopt" else "pass",utc=utc(),
                         elapsed_seconds=perf_counter()-start,**result))
        self.passed.add(self.key(item))
        self.progress("RUNNING")
        print(f"Verified {len(self.passed)}/420: {cfg}/{pair_id(pair)}/{cond} ({mode})",flush=True)


def run_split(root, journal, cfg, pair, sources, assets):
    train = read_fold(CPCV,cfg,pair,"train")
    test = read_fold(CPCV,cfg,pair,"test")
    split = pair_id(pair)
    group = root/cfg/split
    for cond in CONDITIONS:
        dest = group/cond
        original = adopted(cfg,pair)
        if original:
            bind_qualified(dest,QUALIFICATION/cfg/split/cond)
        mode = ("adopt" if original else "verify" if (dest/"completion.json").exists() else
                "resume" if (dest/"last.pt").exists() else "train")
        with journal.attempt(cfg,pair,cond,mode) as result:
            if original:
                receipt=verify_fit(dest,cfg,pair,cond,train,test,PROTOCOL,assets=assets)
            else:
                receipt=execute_fit(dest,cfg,pair,cond,sources,train,test,PROTOCOL)
            audit_fit(train,dest,root/"audits"/cfg/split/cond,require_observed=not original)
            result["checkpoint_sha256"]=receipt["checkpoint_sha256"]
    shared = json.loads((group/"shared"/"initialization.json").read_bytes())
    paired={}
    for head in ("long","short"):
        init=json.loads((group/head/"initialization.json").read_bytes())
        if any(init[k]!=shared[k] for k in ("backbone_sha256","backbone_seed","dropout_seed")) or any(
                init[k][head]!=shared[k][head] for k in ("head_sha256","head_seeds")):
            raise ValueError(f"unmatched initialization for {cfg}/{split}/{head}")
        paired[head]=verify_paired_predictions(group/"shared/oos",group/head/"oos",head)
    _freeze(root/"pairing"/cfg/(split+".json"),_bytes(paired))


def run(root):
    manifest=freeze_plan(root)
    journal=Journal(root)
    try:
        for cfg in QUALIFIED:
            assets=[r["asset"] for r in manifest["sources"] if r["dib_config"]==cfg]
            run_split(root,journal,cfg,(1,2),None,assets)
        for cfg in CONFIGS:
            sources=load_development_closes(manifest,cfg)
            for pair in SPLITS:
                if not adopted(cfg,pair):
                    run_split(root,journal,cfg,pair,sources,sorted(sources))
            del sources
            from training.matrix_paths import write_paths
            write_paths(root,configs=[cfg])
        if len(journal.passed)!=420:
            raise ValueError("incomplete primary matrix")
        journal.progress("REPORTING")
        from training.matrix_audit import consolidate_matrix
        from training.matrix_report import write_report
        audits=[root/"audits"/c/pair_id(p)/t for c,p,t in members()]
        consolidate_matrix(audits,root/"weights")
        write_paths(root)
        write_report(root)
        journal.progress("COMPLETE")
    except BaseException:
        _atomic(root/"last_failure.json",_bytes(dict(utc=utc(),error=traceback.format_exc())))
        raise


def main():
    deterministic_runtime()
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/".matrix.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(ROOT)


if __name__=="__main__":
    main()
