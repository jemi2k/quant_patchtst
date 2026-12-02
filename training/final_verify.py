"""Independent post-publication audit. Reads saved outputs; never loads models or runs inference."""
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from data_engine.cpcv import STRUCTURAL, IDENTITY
from data_engine.label_source import _sha256
from training.matrix_audit import _write_json
from training.qualify import CPCV, MANIFEST_SHA

ROOT = Path('runs/final-v1')
MEASURES = ('average_precision', 'prevalence', 'log_loss', 'brier')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stats(y, z):
    n = len(y)
    if not n:
        return dict.fromkeys(MEASURES)
    p = expit(z)
    # sklearn clips probabilities for log loss. Recover unbounded logit loss
    # for saturated observations only, where the two conventions differ.
    eps = np.finfo(p.dtype).eps
    clipped = (p <= eps) | (p >= 1-eps)
    ll = log_loss(y, p, labels=[0, 1])
    if clipped.any():
        sat = np.where(y[clipped], -z[clipped], z[clipped])
        ll += clipped.mean() * (np.logaddexp(0., sat).mean()-log_loss(y[clipped], p[clipped], labels=[0,1]))
    return dict(average_precision=average_precision_score(y, z) if np.any(y) else None,
                prevalence=y.mean(), log_loss=ll, brier=brier_score_loss(y, p))


def verify(root=ROOT):
    output = root/'holdout'
    receipt = json.loads((output/'completion.json').read_bytes())
    check(receipt['status'] == 'PASS', 'holdout must already be published')
    for k, name in [('protocol_sha256','protocol.json'), ('checkpoints_sha256','checkpoints.json'),
                    ('journal_sha256','holdout_started.json')]:
        check(receipt[k] == _sha256(root/name), 'receipt mismatch: ' + name)
    check(_sha256(CPCV/'manifest.json') == MANIFEST_SHA, 'CPCV seal mismatch')
    m = json.loads((CPCV/'manifest.json').read_bytes())
    for name, digest in receipt['files'].items():
        check(_sha256(output/name) == digest, 'output digest mismatch: ' + name)
    with (output/'metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    metrics = {(r['dib_config'],r['condition'],r['head'],r['scope'],r['asset']):r for r in rows}
    check(len(metrics) == len(rows) == 180, 'metric roster size')
    def check_row(key, expected, y=None):
        r = metrics.pop(key)
        for k,v in expected.items():
            check((r[k] == '') if v is None else np.isclose(float(r[k]), v, rtol=1e-10, atol=1e-12), f'{key}: {k}')
        if y is not None:
            check((int(r['n']),int(r['positive']),int(r['negative'])) == (len(y),int(y.sum()),len(y)-int(y.sum())), f'{key}: class count')
    total = 0
    for cfg in m['configs']:
        name = cfg + '.parquet'
        check(_sha256(CPCV/'holdout'/name) == m['files']['holdout/'+name], 'source index checksum')
        ref = pq.ParquetFile(CPCV/'holdout'/name).read()
        saved = pq.ParquetFile(output/name).read()
        total += len(saved)
        for field in IDENTITY:
            check(not saved[field].null_count, 'null key')
        check(len(set(zip(*(saved[k].to_pylist() for k in IDENTITY)))) == len(saved), 'duplicate key')
        check(np.all(saved['decision_time'].to_numpy() >= m['holdout_start_ms']), 'development decision in holdout')
        # Direct keyed join to structural CPCV membership and each original label source.
        assets = sorted(r['asset'] for r in m['sources'] if r['dib_config'] == cfg)
        for asset in assets:
            a = saved.filter(pc.equal(saved['asset'], asset)); b = ref.filter(pc.equal(ref['asset'], asset))
            check(a.select(STRUCTURAL).equals(b.select(STRUCTURAL),check_metadata=False), 'holdout catalog mismatch')
            source, = (r for r in m['sources'] if (r['asset'],r['dib_config']) == (asset,cfg))
            check(_sha256(Path(source['label_path'])) == source['label_sha256'], 'original label digest mismatch')
            fields = [*IDENTITY, 'decision_time', *[h+'_'+s for h in ('long','short') for s in ('reason','valid','label')]]
            label = pq.read_table(source['label_path'], columns=fields, filters=[('decision_time','>=',m['holdout_start_ms'])])
            check(a.select(fields).equals(label,check_metadata=False), 'original label or sample key differs')
        check(len(saved) == len(ref) and set(saved['asset'].to_pylist()) <= set(assets), 'sample/asset coverage')
        complete = saved['complete_window'].to_numpy()
        for h in ('long','short'):
            valid = saved[h+'_valid'].to_numpy()
            check(not (valid & ~complete).any(), 'scored task lacks valid input')
            y = pc.fill_null(saved[h+'_label'], -1).to_numpy()[valid].astype(int)
            names = saved['asset'].to_numpy()[valid]
            for cond in ('shared',h):
                col = cond+'_'+h
                raw = saved[col+'_logit']; pred = saved[col+'_probability']
                check(np.array_equal(pc.is_valid(raw).to_numpy(), complete) and
                      np.array_equal(pc.is_valid(pred).to_numpy(), complete), 'prediction alignment mismatch')
                z = raw.to_numpy().astype(np.float64); p = pred.to_numpy()
                check(np.all(np.isfinite(z[complete])) and np.allclose(expit(z[complete]), p[complete],rtol=1e-13,atol=1e-15), 'invalid probability')
                z = z[valid]; prefix = (cfg,cond,h)
                check_row((*prefix,'pooled',''),stats(y,z),y)
                groups = []
                for asset in assets:
                    use = names == asset
                    rec = stats(y[use],z[use]); groups.append(rec)
                    check_row((*prefix,'asset',asset),rec,y[use])
                macro = {k:[r[k] for r in groups if r[k] is not None] for k in MEASURES}
                check_row((*prefix,'macro',''),{k:np.mean(v) if v else None for k,v in macro.items()})
    check(not metrics, 'unconsumed metric rows')
    report = dict(status='PASS', predictions=total, metric_rows=len(rows), all_original_keys_and_labels_match=True,
                  checkpoint_manifest_sha256=receipt['checkpoints_sha256'], holdout_completion_sha256=_sha256(output/'completion.json'),
                  verifier_sha256=_sha256(Path(__file__)), metrics='Independent sklearn AP, Brier, BCE, prevalence, paired rows across both architectures; no inference.')
    _write_json(root/'independent_holdout_audit.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    verify()
