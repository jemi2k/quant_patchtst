"""External install smoke test. Use the installed interpreter and an extracted official bundle."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import numpy as np
from quant_patchtst.inference import ModelCatalog


def verify(bundle):
    catalog = ModelCatalog.open(bundle)
    roster = catalog.list_models()
    assert len(roster) == 15
    outputs = {}
    window = np.linspace(100.0, 101.0, 96)
    for cfg, cond in roster:
        model = catalog.load(dib_config=cfg, condition=cond)
        r = model.predict_from_closes(closes=window)
        tasks = ("long", "short") if cond == "shared" else (cond,)
        assert tuple(r.scores) == tasks
        scores = {head: float(r.scores[head][0]) for head in tasks}
        assert all(np.isfinite(v) and 0 <= v <= 1 for v in scores.values())
        outputs[cfg + "/" + cond] = scores
    return dict(
        library=version("quant-patchtst"),
        manifest_sha256=hashlib.sha256(
            (bundle / "manifest.json").read_bytes()
        ).hexdigest(),
        scores=outputs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(verify(a.bundle), indent=2) + "\n"
    if a.output:
        a.output.write_text(result)
    print(result)
