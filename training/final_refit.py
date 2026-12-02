"""Final development-only refits. No holdout reader or prediction path lives here."""
import fcntl
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from configs import Config
from data_engine.cpcv import _development, _read_manifest
from data_engine.label_source import _sha256
from training.data import FoldData, load_development_closes
from training.engine import MODELS, Settings, deterministic_runtime, run_fit
from training.matrix_audit import _write_json, observe_final_batches
from training.qualify import CPCV, MANIFEST_SHA, _bytes, _freeze

ROOT = Path('runs/final-v1')
SPLIT = 'FULL-DEVELOPMENT'
CONDITIONS = ('shared', 'long', 'short')
CONFIGS = ('fixed5k', 'fixed10k', 'fixed20k', 'fixed28k', 'dynema28k')


def _read(path):
    return json.loads(path.read_bytes())


def _check_matching(rows):
    for cfg in CONFIGS:
        match = {r['condition']: r['initialization'] for r in rows if r['dib_config'] == cfg}
        if len(match) != 3 or any(match[h]['backbone_sha256'] != match['shared']['backbone_sha256'] or
                                  match[h]['head_sha256'][h] != match['shared']['head_sha256'][h]
                                  for h in ('long', 'short')):
            raise ValueError('unmatched starting weights in ' + cfg)


def _verify_files(root, record):
    for stem in ('checkpoint', 'epochs', 'fit', 'initialization'):
        if _sha256(root / record[stem + '_path']) != record[stem + '_sha256']:
            raise ValueError('artifact hash mismatch: ' + record[stem + '_path'])


def _one(root, cfg, condition, protocol_hash, union, sources):
    directory = root / 'fits' / cfg / condition
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(dib_config=cfg, condition=condition, split=SPLIT,
                protocol_sha256=protocol_hash, cpcv_manifest_sha256=MANIFEST_SHA)
    identity = hashlib.sha256(_bytes(spec)).hexdigest()
    _write_json(directory / 'fit.json', dict(**spec, fit_hash=identity))
    if (directory / 'completion.json').exists():
        record = _read(directory / 'completion.json')
        if record['fit_hash'] != identity:
            raise ValueError('completed fit identity mismatch')
        _verify_files(root, record)
        return record
    data = FoldData(sources, union, MODELS[condition].tasks, 'cuda')
    with observe_final_batches(directory):
        model, epochs = run_fit(directory, condition, cfg, SPLIT, data, identity=identity)
    settings = Settings()
    n = len(data)
    steps = math.ceil(n / settings.batch_size)
    if (len(epochs) != settings.epochs or any(e['epoch'] != i or e['sample_visits'] != n or
            e['optimizer_updates'] != steps or e['cumulative_updates'] != i * steps
            for i, e in enumerate(epochs, 1))):
        raise ValueError('incomplete refit training coverage')
    # Select evenly spaced eligible rows per asset; this does not inspect any outcome.
    codes = data.weights.asset_codes
    idxs = []
    for code in range(len(data.weights.assets)):
        rows = np.flatnonzero(codes == code)
        idxs.extend(rows[np.linspace(0, len(rows)-1, min(4, len(rows)), dtype=int)].tolist())
    inputs = data.x[idxs]
    model.eval()
    with torch.inference_mode():
        ref = model(inputs).detach().cpu()
    ckpt = directory / 'last.pt'
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    if (saved['epoch'] != settings.epochs or saved['spec']['identity'] != identity or
            saved['scheduler']['completed'] != steps * settings.epochs or
            saved['initialization'] != _read(directory / 'initialization.json')):
        raise ValueError('final checkpoint verification failed')
    replica = MODELS[condition](Config()).float().to('cuda').eval()
    replica.load_state_dict(saved['model'], strict=True)
    with torch.inference_mode():
        restored = replica(inputs).detach().cpu()
    if not torch.isfinite(ref).all() or not torch.equal(restored, ref):
        raise ValueError('checkpoint does not reproduce development probe logits')
    record = dict(**spec, fit_hash=identity, status='PASS', union_rows=len(union), training_rows=n,
                  optimizer_updates=steps*settings.epochs, sample_visits=n*settings.epochs,
                  gpu_seconds=sum(e['gpu_seconds'] for e in epochs),
                  training_epoch_wall_seconds=sum(e['wall_seconds'] for e in epochs),
                  peak_allocated_bytes=max(e['peak_allocated_bytes'] for e in epochs),
                  peak_reserved_bytes=max(e['peak_reserved_bytes'] for e in epochs),
                  runtime_device=torch.cuda.get_device_name(),
                  initialization=saved['initialization'],
                  development_probe=dict(rows=data.table.select(['asset', 'decision_bar_index']).take(idxs).to_pylist(),
                                         logits_sha256=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
                                         bitwise_equal=True))
    for stem, filename in [('checkpoint', 'last.pt'), ('epochs', 'epochs.json'),
                           ('fit', 'fit.json'), ('initialization', 'initialization.json')]:
        path = directory / filename
        record[stem + '_path'] = path.relative_to(root).as_posix()
        record[stem + '_sha256'] = _sha256(path)
    _write_json(directory / 'completion.json', record)
    print(f'PASS {cfg}/{condition}: {n:,} training decisions; checkpoint {record["checkpoint_sha256"]}', flush=True)
    return record


def train_all(root=ROOT):
    from training.final_protocol import prepare
    root = Path(root)
    prepare(root)
    protocol_hash = _sha256(root / 'protocol.json')
    manifest = _read_manifest(CPCV)
    if (_sha256(CPCV / 'manifest.json') != MANIFEST_SHA or set(manifest['configs']) != set(CONFIGS) or
            manifest['holdout_start_ms'] != 1759276800000):
        raise ValueError('CPCV source/configuration/cutoff mismatch')
    with (root / '.refit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = root / 'checkpoints.json'
        if frozen.exists():
            seal = _read(frozen)
            if seal['protocol_sha256'] != protocol_hash or len(seal['fits']) != 15:
                raise ValueError('invalid frozen checkpoint manifest')
            for r in seal['fits']:
                _verify_files(root, r)
            _check_matching(seal['fits'])
            _freeze(root / "checkpoints.sha256", (_sha256(frozen)+"\n").encode())
            return seal
        deterministic_runtime()
        if not torch.cuda.is_available():
            raise RuntimeError('qualified CUDA training runtime is unavailable')
        records = []
        for cfg in CONFIGS:
            union = _development(CPCV, cfg, ('long', 'short'))
            union = union.filter(union['complete_window'])
            sources = load_development_closes(manifest, cfg)
            if len(sources) != 7:
                raise ValueError('missing development source')
            for condition in CONDITIONS:
                records.append(_one(root, cfg, condition, protocol_hash, union, sources))
        _check_matching(records)
        for r in records:
            _verify_files(root, r)
        seal = dict(protocol_sha256=protocol_hash, fits=records, split=SPLIT,
                    matched_initialization=True, development_reload_verified=True)
        _write_json(frozen, seal)
        _freeze(root / "checkpoints.sha256", (_sha256(frozen)+"\n").encode())
        print('Frozen final checkpoint manifest:', frozen, _sha256(frozen), flush=True)
        return seal


if __name__ == '__main__':
    train_all()
