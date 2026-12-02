"""Bind chronological final fits to the qualified protocol and the five development catalogs."""
from dataclasses import asdict
from importlib import metadata
import json
from pathlib import Path
import sys

import pyarrow.compute as pc
import torch

from configs import Config
from data_engine.cpcv import _development, _read_manifest
from data_engine.label_source import _sha256
from training.engine import Settings, deterministic_runtime
from training.matrix_audit import _write_json
from training.qualify import CPCV, MANIFEST_SHA, _freeze

PRIMARY = Path('runs/primary-v1')
PRIMARY_SHA = '409a2e047fc308c334521de0fd9a486c7f620dab46f8f591f9298eaf487b8f4d'


def prepare(root):
    root = Path(root)
    torch.set_num_threads(1)
    deterministic_runtime()
    if _sha256(PRIMARY/'protocol.json') != PRIMARY_SHA or _sha256(CPCV/'manifest.json') != MANIFEST_SHA:
        raise ValueError('original protocol or CPCV identity mismatch')
    p = json.loads((PRIMARY/'protocol.json').read_bytes()); m = _read_manifest(CPCV)
    r = p['runtime']
    if (json.loads(json.dumps(asdict(Settings()))) != p['training'] or asdict(Config()) != p['architecture'] or
        any(metadata.version(k) != v for k,v in r['packages'].items()) or sys.version != r['python'] or
        torch.__version__ != r['torch'] or torch.version.cuda != r['cuda'] or torch.backends.cudnn.version()!=r['cudnn'] or
        torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!=r['gpu']):
        raise ValueError('qualified environment or model protocol mismatch')
    matrix = json.loads((PRIMARY/'matrix.json').read_bytes()); cohorts = {}
    for cfg in m['configs']:
        key = 'development/'+cfg+'.parquet'
        if m['files'][key] != matrix['development_sha256'][cfg]: raise ValueError(key)
        u = _development(CPCV,cfg,('long','short')); u=u.filter(u['complete_window'])
        counts = {h: int(pc.sum(u[h+'_valid']).as_py()) for h in ('long','short')}
        if any(pc.max(u[h+'_end_time']).as_py() >= 1759276800000 for h in counts): raise ValueError('development outcome crosses cutoff')
        cohorts[cfg] = dict(development_sha256=m['files'][key], shared=len(u), **counts)
    if any(_sha256(Path(k))!=v for k,v in p['source_sha256'].items()): raise ValueError('qualified source changed')
    sources = dict(p['source_sha256']); new = ['training/final_protocol.py','training/final_refit.py','training/matrix_audit.py','docs/FINAL_REFIT.md']
    for k in new: sources[k] = _sha256(Path(k))
    for k in sources: _freeze(root/'source'/k,Path(k).read_bytes())
    spec=dict(phase='final-v1',primary_protocol_sha256=PRIMARY_SHA,cpcv_manifest_sha256=MANIFEST_SHA,
        cpcv_matrix_sha256=_sha256(PRIMARY/'matrix.json'),development_path_medians_sha256=_sha256(PRIMARY/'path_medians.csv'),
        conditions=['shared','long','short'],sources=m['sources'],source_sha256=sources,development=cohorts,
        holdout_start_ms=m['holdout_start_ms'],holdout_start_utc=m['holdout_start_utc'],runtime=r,
        training=p['training'],architecture=p['architecture'],inputs=p['inputs'],weighting=p['weighting'],loss=p['loss'],
        optimizer=p['optimizer'],schedule=p['schedule'],sampling=p['sampling'],precision=p['precision'],epochs_policy=p['epochs_policy'],
        split='FULL-DEVELOPMENT',seed_policy='Qualified derivation with FULL-DEVELOPMENT as split key; matched initial encoder and corresponding heads.',
        selection='All development rows with complete gap-clean windows and at least one effective selected task; per-task ends strictly before holdout; no fold exclusions. Recompute per-asset per-task uniqueness.',
        evaluation='Once, after all 15 final-epoch checkpoints frozen and reload verified. All prespecified models; eligible same-stream 96-close windows; separate label masks, complete-window coverage and reason counts. Report independent and shared Long/Short per-asset, equal-asset macro and pooled AP (non-interpolated), prevalence, log loss and Brier, paired contrasts and descriptive comparison to seven-path medians. No thresholds, tuning, repeat fitting or model choice.')
    _write_json(root/'protocol.json',spec); _freeze(root/'protocol.sha256',(_sha256(root/'protocol.json')+'\n').encode())
    return spec
