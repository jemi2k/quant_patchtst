"""Report from sealed checkpoints and aggregate scores; never run inference here."""
import csv
import json
from pathlib import Path

from data_engine.label_source import _sha256
from training.final_refit import CONDITIONS, CONFIGS, ROOT
from training.matrix_audit import _write_json
from training.qualify import _freeze


def _json(path):
    return json.loads(path.read_bytes())


def _csv(path):
    with path.open(newline='', encoding='utf8') as handle:
        return list(csv.DictReader(handle))


def _display(value):
    return f'{float(value):.5f}' if value not in ('', None) else '—'


def _resources(fits):
    result = dict(fits=len(fits))
    for field in ('optimizer_updates', 'sample_visits', 'gpu_seconds', 'training_epoch_wall_seconds'):
        result[field] = sum(fit[field] for fit in fits)
    for field in ('peak_allocated_bytes', 'peak_reserved_bytes'):
        result[field] = max(fit[field] for fit in fits)
    return result


def write_report(root=ROOT):
    root = Path(root)
    holdout = root / 'holdout'
    receipt = _json(holdout / 'completion.json')
    seal = _json(root / 'checkpoints.json')
    if (receipt['status'] != 'PASS' or receipt['checkpoints_sha256'] != _sha256(root / 'checkpoints.json')
            or receipt['protocol_sha256'] != seal['protocol_sha256'] or seal['protocol_sha256'] != _sha256(root / 'protocol.json')
            or receipt['journal_sha256'] != _sha256(root / 'holdout_started.json')):
        raise ValueError('holdout completion does not match the sealed run')
    for filename in ('support.csv', 'metrics.csv', 'comparisons.csv'):
        if receipt['files'][filename] != _sha256(holdout / filename):
            raise ValueError('published aggregate changed: ' + filename)
    fits = seal['fits']
    if (len(fits) != 15 or {(fit['dib_config'], fit['condition']) for fit in fits} !=
            {(cfg, condition) for cfg in CONFIGS for condition in CONDITIONS} or any(fit['status'] != 'PASS' for fit in fits)):
        raise ValueError('incomplete final checkpoint roster')
    rows = _csv(holdout / 'comparisons.csv')
    macro = {(row['dib_config'], row['head']): row for row in rows if row['scope'] == 'macro'}
    if len(rows) != 90 or set(macro) != {(cfg, head) for cfg in CONFIGS for head in ('long', 'short')}:
        raise ValueError('incomplete holdout comparison roster')
    support = _csv(holdout / 'support.csv')
    protocol = _json(root / 'protocol.json')
    expected = {(source['dib_config'], source['asset'], head) for source in protocol['sources'] for head in ('long', 'short')}
    if len(support) != len(expected) or {(row['dib_config'], row['asset'], row['head']) for row in support} != expected:
        raise ValueError('incomplete holdout support roster')
    coverage = []
    for cfg in CONFIGS:
        for head in ('long', 'short'):
            selected = [row for row in support if (row['dib_config'], row['head']) == (cfg, head)]
            counts = {field: sum(int(row[field]) for row in selected) for field in (
                'decisions', 'complete_windows', 'incomplete_windows', 'valid', 'invalid', 'censored')}
            coverage.append(dict(dib_config=cfg, head=head, **counts))
    totals = _resources(fits)
    groups = {cfg: _resources([fit for fit in fits if fit['dib_config'] == cfg]) for cfg in CONFIGS}
    lines = ['# Final chronological confirmation', '',
             f"The 15 models trained on eligible development decisions and retained epoch {protocol['training']['epochs']}. "
             f"All were frozen before the single evaluation starting {protocol['holdout_start_utc']}. "
             'All prespecified conditions are reported; no model or threshold was selected.', '',
             '## Equal-asset macro average precision', '',
             '| DIB | Head | Assets with positives | Holdout prevalence | Holdout shared AP | Holdout independent AP | '
             'Holdout paired Δ | CPCV shared median | CPCV independent median | CPCV paired Δ median | Change in Δ |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cfg in CONFIGS:
        for head in ('long', 'short'):
            row = macro[cfg, head]
            values = [_display(row[field]) for field in ('prevalence', 'shared_average_precision', 'independent_average_precision',
                      'delta_average_precision', 'cpcv_shared_average_precision', 'cpcv_independent_average_precision',
                      'cpcv_delta_average_precision', 'holdout_minus_cpcv_delta_average_precision')]
            lines.append('| ' + ' | '.join([cfg, head, row['average_precision_denominator'], *values]) + ' |')
    lines += ['', 'Δ is shared minus independent on identical task-valid decisions. CPCV paired Δ is the median of '
              'seven within-path differences. Change in Δ subtracts that median from the chronological Δ. '
              'The development paths reuse observations; the single later period has different observations and prevalence. '
              'These are descriptive comparisons.', '', '## Holdout coverage', '',
              '| DIB | Head | Decisions | Complete windows | Incomplete windows | Valid | Invalid | Censored |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in coverage:
        lines.append('| ' + ' | '.join([row['dib_config'], row['head'], *[f'{row[field]:,}' for field in (
            'decisions', 'complete_windows', 'incomplete_windows', 'valid', 'invalid', 'censored')]]) + ' |')
    lines += ['', 'Each decision appears once per head. Window coverage and label status describe the same decisions; '
              'the two sets of counts must not be added together.', '', '## Final refit resources', '',
              '| DIB | Fits | Optimizer updates | Sample visits | GPU hours | Epoch wall hours | Peak allocated GiB | Peak reserved GiB |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for cfg, group in (*groups.items(), ('All', totals)):
        lines.append(f"| {cfg} | {group['fits']} | {group['optimizer_updates']:,} | {group['sample_visits']:,} | "
                     f"{group['gpu_seconds']/3600:.3f} | {group['training_epoch_wall_seconds']/3600:.3f} | "
                     f"{group['peak_allocated_bytes']/2**30:.3f} | {group['peak_reserved_bytes']/2**30:.3f} |")
    lines += ['', 'Hours cover training epochs; memory is the maximum across fits. The six qualification fits '
              'already counted in the 420 CPCV fits are separate from these 15 fresh refits.', '',
              '[Score and support by asset, pooled and macro](holdout/metrics.csv) · '
              '[Paired AP, log loss and Brier with CPCV comparisons](holdout/comparisons.csv) · '
              '[Coverage and censoring reasons](holdout/support.csv)', '',
              '[Frozen protocol](protocol.json) · [Checkpoint identities and resource receipts](checkpoints.json) · '
              '[Evaluation receipt and prediction file checksums](holdout/completion.json)', '',
              'Execution costs, trading returns, PBO and the deflated Sharpe ratio require a separate trading evaluation.', '']
    _freeze(root / 'REPORT.md', '\n'.join(lines).encode())
    result = dict(status='PASS', protocol_sha256=seal['protocol_sha256'], checkpoints_sha256=receipt['checkpoints_sha256'],
                  holdout_completion_sha256=_sha256(holdout / 'completion.json'), report_sha256=_sha256(root / 'REPORT.md'),
                  development_path_medians_sha256=protocol['development_path_medians_sha256'], aggregate_files=receipt['files'],
                  resources=groups, totals=totals, coverage=coverage, macro_comparisons=[macro[cfg, head] for cfg in CONFIGS
                  for head in ('long', 'short')])
    _write_json(root / 'summary.json', result)
    return result


if __name__ == '__main__':
    write_report()
