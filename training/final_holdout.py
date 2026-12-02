"""Single-use chronological evaluation of the sealed full-development models."""

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from configs import Config
from data_engine.config import SYMBOLS
from data_engine.cpcv import STRUCTURAL, _read_manifest
from data_engine.cpcv_samples import _array, load_stream
from data_engine.label_source import _sha256
from data_engine.labels import INPUT_CLOSES, TASKS
from training.engine import MODELS, deterministic_runtime
from training.final_protocol import PRIMARY, PRIMARY_SHA
from training.final_refit import CONDITIONS, CONFIGS, ROOT, SPLIT, _check_matching, _read, _verify_files
from training.matrix_audit import _write_json
from training.matrix_paths import _comparisons, _score_rows, _write_csv
from training.predictions import _metrics, _probability
from training.qualify import CPCV, MANIFEST_SHA


CENSORED = ('data_gap', 'no_entry', 'incomplete_future')
INVALID = ('insufficient_history', 'invalid_volatility', 'invalid_barriers')
VALID = ('target', 'stop', 'expiry')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sealed(root, stem):
    digest = _sha256(root / (stem + '.json'))
    _require((root / (stem + '.sha256')).read_text().strip().split()[:1] == [digest],
             'seal digest mismatch: ' + stem)
    return digest, _read(root / (stem + '.json'))


def _preflight(root):
    protocol_hash, protocol = _sealed(root, 'protocol')
    seal_hash, seal = _sealed(root, 'checkpoints')
    manifest = _read_manifest(CPCV)
    _require(protocol['primary_protocol_sha256'] == PRIMARY_SHA == _sha256(PRIMARY / 'protocol.json') and
             protocol['cpcv_manifest_sha256'] == MANIFEST_SHA == _sha256(CPCV / 'manifest.json') and
             protocol['cpcv_matrix_sha256'] == _sha256(PRIMARY / 'matrix.json') and
             protocol['development_path_medians_sha256'] == _sha256(PRIMARY / 'path_medians.csv') and
             protocol['sources'] == manifest['sources'] and protocol['conditions'] == list(CONDITIONS) and
             protocol['holdout_start_ms'] == manifest['holdout_start_ms'] == 1759276800000 and
             set(manifest['configs']) == set(CONFIGS) == set(protocol['development']) and
             protocol['phase'] == 'final-v1' and protocol['split'] == seal['split'] == SPLIT and
             seal['matched_initialization'] and seal['development_reload_verified'] and
             seal['protocol_sha256'] == protocol_hash, 'protocol, seal, or frozen sources disagree')
    for name, digest in protocol['source_sha256'].items():
        _require(_sha256(Path(name)) == digest == _sha256(root / 'source' / name), 'source mismatch: ' + name)
    fits = seal['fits']
    _require(len(fits) == 15 and {(r['dib_config'], r['condition']) for r in fits} ==
             {(cfg, cond) for cfg in CONFIGS for cond in CONDITIONS}, 'incomplete final checkpoint matrix')
    _check_matching(fits)
    models = {}
    for record in fits:
        cfg, cond = record['dib_config'], record['condition']
        directory = Path('fits') / cfg / cond
        for stem, name in [('checkpoint', 'last.pt'), ('epochs', 'epochs.json'), ('fit', 'fit.json'),
                           ('initialization', 'initialization.json')]:
            _require(record[stem + '_path'] == (directory / name).as_posix(), 'unexpected sealed artifact path')
        _verify_files(root, record)
        _require(record == _read(root / directory / 'completion.json') and record['status'] == 'PASS' and
                 record['development_probe']['bitwise_equal'] and record['split'] == SPLIT and
                 record['protocol_sha256'] == protocol_hash and record['cpcv_manifest_sha256'] == MANIFEST_SHA,
                 'unverified fit completion')
        checkpoint = torch.load(root / record['checkpoint_path'], map_location='cpu', weights_only=False)
        spec = checkpoint['spec']
        _require(spec['condition'] == cond and spec['config'] == cfg and spec['split'] == SPLIT and
                 spec['identity'] == record['fit_hash'] and spec['architecture'] == protocol['architecture'] and
                 checkpoint['epoch'] == protocol['training']['epochs'] == 12 and
                 spec['train_rows'] == protocol['development'][cfg][cond] and
                 checkpoint['initialization'] == record['initialization'], 'checkpoint identity mismatch')
        model = MODELS[cond](Config()).float().eval()
        model.load_state_dict(checkpoint['model'], strict=True)
        models[cfg, cond] = model
    _require(len(manifest['sources']) == 35 and {(r['asset'], r['dib_config']) for r in manifest['sources']} ==
             {(asset, cfg) for asset in SYMBOLS for cfg in CONFIGS}, 'incomplete frozen source roster')
    return manifest, protocol_hash, seal_hash, models


def _claim(root, protocol_hash, seal_hash):
    path = root / 'holdout_started.json'
    with path.open('x') as handle:
        json.dump(dict(started_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=protocol_hash,
                       checkpoints_sha256=seal_hash, evaluator_sha256=_sha256(Path(__file__))), handle)
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)
    descriptor = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _support(rows, record):
    counts = []
    complete = _array(rows, 'complete_window')
    for head in TASKS:
        reasons = Counter(rows[head + '_reason'].to_pylist())
        valid = _array(rows, head + '_valid')
        _require(set(reasons) <= set(VALID + CENSORED + INVALID) and
                 sum(reasons[k] for k in VALID) == int(valid.sum()) and not (valid & ~complete).any(),
                 'unrecognized reason or invalid effective mask')
        counts.append(dict(asset=record['asset'], dib_config=record['dib_config'], head=head,
                           decisions=len(rows), complete_windows=int(complete.sum()),
                           incomplete_windows=int((~complete).sum()), valid=int(valid.sum()),
                           invalid=sum(reasons[k] for k in INVALID), censored=sum(reasons[k] for k in CENSORED),
                           **{k: reasons[k] for k in VALID + CENSORED + INVALID}))
    return counts


def _score_stream(stream, expected, models):
    record = stream.record
    rows = stream.index.filter(pc.greater_equal(stream.index['decision_time'], 1759276800000))
    _require(rows.select(STRUCTURAL).equals(expected.select(STRUCTURAL), check_metadata=False) and
             np.all(_array(expected, 'group') == 0), 'holdout key, chronology, or input metadata mismatch')
    support = _support(rows, record)
    table = rows.select([*STRUCTURAL, *[h+'_'+k for h in TASKS for k in ('valid', 'label', 'reason')]])
    complete = _array(rows, 'complete_window')
    decisions = _array(rows, 'decision_bar_index')[complete]
    offsets = np.arange(1 - INPUT_CLOSES, 1, dtype=np.int64)
    for cond, model in models.items():
        values = np.empty((len(decisions), len(model.tasks)), np.float32)
        for start in range(0, len(decisions), 256):
            selected = decisions[start:start+256]
            windows = stream.log_closes[selected[:, None] + offsets].astype(np.float32)[:, :, None]
            logits = model(torch.from_numpy(windows).to('cuda')).cpu().numpy()
            _require(logits.shape == (len(selected), len(model.tasks)) and logits.dtype == np.float32 and
                     np.isfinite(logits).all(), 'invalid inference output')
            values[start:start+len(selected)] = logits
        for column, head in enumerate(model.tasks):
            full = np.zeros(len(rows), np.float32)
            full[complete] = values[:, column]
            table = table.append_column(cond+'_'+head+'_logit', pa.array(full, mask=~complete))
            table = table.append_column(cond+'_'+head+'_probability', pa.array(_probability(full.astype(np.float64)),
                                                                             mask=~complete))
    return table, support


def _compare_cpcv(paired):
    with (PRIMARY / 'path_medians.csv').open(newline='') as handle:
        source = list(csv.DictReader(handle))
    keys = ('dib_config', 'head', 'scope', 'asset')
    index = {tuple(r[k] for k in keys): r for r in source}
    _require(len(index) == len(source) == len(paired), 'unexpected CPCV comparison roster')
    for row in paired:
        baseline = index.pop(tuple(row[k] for k in keys))
        for metric in ['prevalence'] + [p+'_'+m for p in ('shared','independent','delta')
                                       for m in ('average_precision','log_loss','brier')]:
            value = baseline[metric if metric == 'prevalence' else metric+'_median']
            ref = float(value) if value != '' else None
            row['cpcv_'+metric] = ref
            row['holdout_minus_cpcv_'+metric] = (row[metric] - ref if ref is not None and row[metric] is not None
                                               else None)


def evaluate(root=ROOT):
    root = Path(root)
    output = root / 'holdout'
    if (root / 'holdout_started.json').exists() or output.exists():
        raise FileExistsError('holdout already claimed; re-evaluation is forbidden')
    deterministic_runtime()
    manifest, protocol_hash, seal_hash, models = _preflight(root)
    _require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == _read(root/'protocol.json')['runtime']['gpu'],
             'qualified inference device is unavailable')
    _claim(root, protocol_hash, seal_hash)
    output.mkdir()
    scores, support = [], []
    with torch.inference_mode():
        for cfg in CONFIGS:
            name = 'holdout/' + cfg + '.parquet'
            _require(_sha256(CPCV / name) == manifest['files'][name], 'structural holdout index checksum mismatch')
            expected = pq.ParquetFile(CPCV / name).read()
            _require(set(expected['asset'].unique().to_pylist()) <= set(SYMBOLS), 'unexpected holdout asset')
            members = {cond: models.pop((cfg, cond)).to('cuda') for cond in CONDITIONS}
            results = []
            for record in manifest['sources']:
                if record['dib_config'] != cfg:
                    continue
                selected = expected.filter(pc.equal(expected['asset'], record['asset']))
                stream = load_stream(record)
                table, rows = _score_stream(stream, selected, members)
                results.append(table)
                support.extend(rows)
                del stream
            result = pa.concat_tables(results)
            _require(len(result) == len(expected), 'holdout prediction count mismatch')
            target = output / (cfg + '.parquet')
            pq.write_table(result, target, compression='zstd')
            _require(pq.ParquetFile(target).read().equals(result), 'saved predictions differ from keyed model outputs')
            for cond, model in members.items():
                view = result.select(['asset']+[h+'_'+k for h in model.tasks for k in ('valid','label')])
                for h in model.tasks:
                    view = view.append_column(h+'_logit', result[cond+'_'+h+'_logit'])
                scores.extend(_score_rows(cfg, 'holdout', 'chronological', cond, _metrics(view, model.tasks, sorted(SYMBOLS))))
            del members
    comparisons = _comparisons(scores)
    _compare_cpcv(comparisons)
    for name, rows in [('support',support), ('metrics',scores), ('comparisons',comparisons)]:
        _write_csv(output / (name+'.csv'), rows)
    _write_json(output/'completion.json', dict(status='PASS', completed_utc=datetime.now(timezone.utc).isoformat(),
                checkpoints_sha256=seal_hash, protocol_sha256=protocol_hash, journal_sha256=_sha256(root/'holdout_started.json'),
                files={p.name:_sha256(p) for p in sorted(output.iterdir()) if p.is_file()}))


if __name__ == '__main__':
    evaluate()
