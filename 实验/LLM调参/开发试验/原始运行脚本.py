"""Run one reviewable NEMURO trial without changing existing course results."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'NEMURO独立首轮'))
from run_parameter_search import read_sites
from run_first_trial import simulation, metrics, SOURCE
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True)
parser.add_argument('--vmax-small', type=float, default=.4)
parser.add_argument('--vmax-large', type=float, default=.8)
parser.add_argument('--grazing-small', type=float, default=.4)
parser.add_argument('--reason', required=True)
args = parser.parse_args()
assert .3 <= args.vmax_small <= .5
assert .6 <= args.vmax_large <= 1.
assert .3 <= args.grazing_small <= .5
protocol = json.loads((HERE / '实验规则.json').read_text(encoding='utf-8'))
out = HERE / args.name
out.mkdir(exist_ok=False)
proposal = vars(args) | {'created_at': datetime.now().astimezone().isoformat()}
(out / '运行前提案.json').write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding='utf-8')
start = perf_counter()
sites = read_sites()
read_seconds = perf_counter() - start
# Compile with the first 12 forcing months. No scores from this warmup are used.
_, (forcing, dates, observed) = next(iter(sites.items()))
warm = perf_counter()
simulation(forcing[:12], dates[:12], .8)
warm_seconds = perf_counter() - warm
run_start = perf_counter()
scores, monthly = [], []
for site, (forcing, dates, observed) in sites.items():
    model, check = simulation(forcing, dates, args.vmax_large,
                             ecology=(args.vmax_small, 1., 3., args.grazing_small))
    model.to_csv(out / f'{site}_states.csv', encoding='utf-8-sig', index_label='month')
    for stage, low, high in [('calibration', '2002', '2014'), ('development', '2015', '2019')]:
        score = metrics(model.chlorophyll.loc[low:high], observed.loc[low:high])
        scores.append({'site': site, 'stage': stage, **score, **check})
    valid = model.loc['2015':'2019'].copy()
    joined = valid[['chlorophyll', 'gpp_ps', 'gpp_pl', 'grazing_ps']].join(observed).dropna()
    joined['site'] = site
    monthly.append(joined.reset_index(names='month'))
runtime = perf_counter() - run_start
scores = pd.DataFrame(scores)
scores.to_csv(out / '逐点评分.csv', index=False, encoding='utf-8-sig')
pd.concat(monthly, ignore_index=True).to_csv(out / '开发期配对.csv', index=False, encoding='utf-8-sig')
validation = scores[scores.stage == 'development'].set_index('site')
if args.name == 'baseline':
    ratios = np.ones(len(validation))
    improvement = 0.
    decision = 'baseline'
else:
    ref = pd.read_csv(HERE / 'baseline' / '逐点评分.csv')
    ref = ref[ref.stage == 'development'].set_index('site').loc[validation.index]
    assert np.array_equal(ref.n, validation.n)
    ratios = validation.rmse / ref.rmse
    previous_name = protocol.get('current_retained', 'baseline')
    previous = json.loads((HERE / previous_name / 'summary.json').read_text(encoding='utf-8'))
    improvement = 1 - float(np.mean(ratios)) / previous['normalized_rmse']
    safe = bool(np.all(validation.rmse / ref.rmse <= 1.10))
    decision = 'retain' if improvement >= .01 and safe and runtime <= 180 else 'revert'
    if decision == 'retain':
        protocol['current_retained'] = args.name
        (HERE / '实验规则.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
summary = {'name': args.name, 'parameters': {'vmax_small': args.vmax_small,
    'vmax_large': args.vmax_large, 'grazing_small': args.grazing_small},
    'normalized_rmse': float(np.mean(ratios)), 'paired_months': int(validation.n.sum()),
    'relative_gain_over_retained': improvement, 'max_site_ratio': float(np.max(ratios)),
    'evaluation_seconds': runtime, 'read_seconds': read_seconds,
    'jit_warmup_seconds': warm_seconds, 'total_seconds': perf_counter() - start,
    'decision': decision, 'completed_at': datetime.now().astimezone().isoformat(),
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'numerical': {'minimum_state': float(scores.min_state.min()),
    'max_budget_residual': float(scores.max_monthly_budget_residual.max())},
    'site_ratios': dict(zip(validation.index, map(float, ratios)))}
(out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
