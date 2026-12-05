"""Synthetic seven-instrument load and model-selection/device qualification."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np
import torch
from quant_patchtst.inference import ModelCatalog
from quant_patchtst.workstation import archive
from quant_patchtst.workstation.processing import Processor, selection
from quant_patchtst.workstation.store import ASSETS, wire
from quant_patchtst.workstation.worker import Worker


def qualify(official, custom, device):
    torch.set_num_threads(1)
    info = archive.example()
    with TemporaryDirectory() as tmp:
        proc = Processor(Path(tmp) / "workstation", Worker())
        try:
            start = monotonic()
            with gzip.open(archive.ROOT / "demo.jsonl.gz", "rt") as f:
                batch = []
                for line in f:
                    e = json.loads(line)
                    if e["s"] != "ETHUSDT":
                        continue
                    for a in ASSETS:
                        batch.append(("demo", e["E"], wire(dict(e, s=a))))
                    if len(batch) >= 1000:
                        proc.store.capture(batch)
                        proc.store.drain()
                        proc.advance()
                        batch.clear()
                proc.store.capture(batch)
                proc.store.drain()
            while proc.advance():
                pass
            elapsed = monotonic() - start
            tails = {
                r["asset"]: json.loads(r["tail"])
                for r in proc.store.db.execute("select * from stream")
            }
            assert set(tails) == set(ASSETS)
            assert all(
                len(c) == 5 and all(v["trades"] == 24000 for v in c.values())
                for c in tails.values()
            )
            values = []
            for bundle_name, bundle in (("official", official), ("custom", custom)):
                catalog = ModelCatalog.open(bundle)
                for cfg, head in catalog.list_models():
                    spec = selection(bundle, cfg, head)
                    proc.select(spec)
                    cpu = proc.model(spec).predict_from_closes(closes=info["closes"])
                    alt = selection(bundle, cfg, head, device)
                    proc.select(alt)
                    out = proc.model(alt).predict_from_closes(closes=info["closes"])
                    assert out.tasks == (
                        ("long", "short") if head == "shared" else (head,)
                    )
                    cpu_logits = [float(cpu.logits[k][0]) for k in cpu.tasks]
                    other = [float(out.logits[k][0]) for k in out.tasks]
                    np.testing.assert_allclose(cpu_logits, other, atol=2e-4, rtol=2e-5)
                    values.append(
                        dict(
                            bundle=bundle_name,
                            config=cfg,
                            head=head,
                            sha256=alt["weight"],
                            max_logit_delta=float(
                                np.max(np.abs(np.subtract(cpu_logits, other)))
                            ),
                        )
                    )
            return dict(
                device=device,
                hardware=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
                synthetic_instruments=len(tails),
                streams=sum(map(len, tails.values())),
                accepted_trades=168000,
                capture_and_dib_seconds=round(elapsed, 2),
                trade_events_per_second=round(168000 / elapsed),
                cpu_comparison_atol=2e-4,
                cpu_comparison_rtol=2e-5,
                models=values,
            )
        finally:
            proc.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--official", required=True, type=Path)
    p.add_argument("--custom", required=True, type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = qualify(a.official, a.custom, a.device)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        result["hardware"],
        result["trade_events_per_second"],
        "events/s",
        len(result["models"]),
        "models",
    )
