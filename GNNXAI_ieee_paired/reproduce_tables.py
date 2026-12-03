"""Reproduce manuscript Tables 2--5 and B1--B3 from deposited aggregate results.

This checks reporting from the saved results. Fresh model training and raw-data
checks are separate commands documented in README.md.
"""
from pathlib import Path
from itertools import combinations
import os
import re
import sys
import argparse
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gnnxai-matplotlib'))
import numpy as np
import pandas as pd
from scipy import stats
from GNNXAI_ieee_paired import main as primary_check
from scripts.strict_ieee_normalized import write_scale_table, write_scale_figure
from scripts.strict_ieee_shortlists import summarize as shortlists, write_table as shortlist_table
from scripts.strict_ieee_auc import summarize as auc, write_table as auc_table
from scripts.render_ieee_stage_table import render as stages
from scripts.report_chronological import render as rolling
from scripts.plot_strict_ieee_comparisons import plot_estimates
from scripts.render_strict_ieee_table import ROWS


def seed_frame(path):
    frame = pd.read_csv(path).set_index('seed')
    if frame.index.tolist() != list(range(201, 221)) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f'Incomplete seed results: {path}')
    return frame


def primary_table(paired, out):
    lines = [r'\begin{tabular}{lrr}', r'\toprule', r'Comparison & Mean & 95\% interval\\', r'\midrule']
    archived = pd.read_csv(ROOT/'reference/intervals.csv').set_index('metric')
    for key, label, digits in ROWS:
        delta = paired[key]
        mean = delta.mean()
        half = stats.t.ppf(.975, len(delta)-1)*delta.sem()
        np.testing.assert_allclose([mean, mean-half, mean+half], archived.loc[key, ['mean','lower','upper']].to_numpy(dtype=float), atol=1e-12)
        lines.append(f'{label} & ${mean:+.{digits}f}$ & $[{mean-half:+.{digits}f},{mean+half:+.{digits}f}]$'+r'\\')
    out.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}','']))


def refit_table(out):
    expected = set(combinations(range(201,221), 2))
    rows = []
    for label, file, hybrid, gaussian in [
        ('IEEE-CIS', ROOT/'elliptic_refits/ieee_reference/graph_pairs.csv', 'fraction', 'gaussian_fraction'),
        ('Elliptic', ROOT/'elliptic_refits/reference/seed_pairs.csv', 'graph_change', 'gaussian_change')]:
        data = pd.read_csv(file)
        if len(data) != len(expected) or set(zip(data.a,data.b)) != expected:
            raise ValueError(f'Invalid seed pairs: {label}')
        if not np.isfinite(data[[hybrid,gaussian]]).all().all() or not data[[hybrid,gaussian]].apply(lambda x:x.between(0,1).all()).all():
            raise ValueError(f'Invalid change rates: {label}')
        delta = data[hybrid]-data[gaussian]
        # Pairs share fits: delete one seed and all its pairs for each jackknife value.
        loo = np.array([delta[(data.a!=s)&(data.b!=s)].mean() for s in range(201,221)])
        se = np.sqrt(19*np.mean((loo-loo.mean())**2))
        half = stats.t.ppf(.975,19)*se
        rows.append((label, data[hybrid].mean()*100, data[gaussian].mean()*100,
                     delta.mean()*100, (delta.mean()-half)*100, (delta.mean()+half)*100))
    lines = [r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
             r' & \multicolumn{2}{c}{Leading field changed (\%)} & \multicolumn{2}{c}{Hybrid minus Gaussian (pp)} \\',
             r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
             r'Dataset & Hybrid & Gaussian & Difference & 95\% interval \\', r'\midrule']
    for label,h,g,d,lo,hi in rows:
        lines.append(f'{label} & {h:.1f} & {g:.1f} & {d:+.1f} & [{lo:+.1f}, {hi:+.1f}] '+r'\\')
    out.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}','']))


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    ref = ROOT/'reference'
    primary_check()
    paired = seed_frame(ref/'paired.csv')
    scale = seed_frame(ref/'wasserstein_by_seed.csv')
    context = seed_frame(ref/'context_by_seed.csv')
    write_scale_table(scale, output, context.common_scale)
    primary_table(paired, output/'strict_ieee_rows.tex')
    shortlist_table(shortlists(pd.read_csv(ref/'shortlists_by_seed.csv'),ref),output/'strict_ieee_shortlists.tex')
    stages(ref,output/'strict_ieee_stages.tex')
    auc_table(auc(ref,ref,pd.read_csv(ref/'cat_auc_block_draws.csv')),output/'strict_ieee_auc.tex')
    (output/'rolling_table.tex').write_text(rolling(pd.read_csv(ref/'rolling_fits.csv')))
    refit_table(output/'refit_table.tex')
    files = ['strict_ieee_scale.tex','strict_ieee_rows.tex','strict_ieee_shortlists.tex',
             'strict_ieee_stages.tex','strict_ieee_auc.tex','rolling_table.tex','refit_table.tex']
    for name in files:
        # Formatting and labels may evolve; every displayed number must agree.
        numbers = lambda s: re.findall(r'[-+]?\d+(?:\.\d+)?',s)
        if numbers((output/name).read_text()) != numbers((ROOT/'submission/source/sections'/name).read_text()):
            raise ValueError(f'Manuscript table mismatch: {name}')
    figs = output/'figures'
    figs.mkdir(exist_ok=True)
    plot_estimates(paired,seed_frame(ref/'plot_comparisons_by_seed.csv'),figs)
    write_scale_figure(scale,figs)
    print(f'Tables 2--5 and B1--B3 match the manuscript. Tables and three figures written to {output}')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/reference_check')
    main(parser.parse_args().output)
