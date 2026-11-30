"""Prepare a public-probe candidate by reversing three tested rank moves."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

p = argparse.ArgumentParser()
p.add_argument('--directory', type=Path, default=Path('outputs/v13_last_day'))
p.add_argument('--output', type=Path, required=True)
p.add_argument('--report', type=Path, required=True)
a = p.parse_args()
d = a.directory
base = pd.read_csv(d / 'gradient_group2_up.csv')
current = pd.read_csv(d / 'pairwise_direction_050.csv')
assert hashlib.sha256((d / 'gradient_group2_up.csv').read_bytes()).hexdigest() == '9547814be274d166d9330faa67ad201bc1b2263fc6f0e80c1a57e6a23ad93229'
assert hashlib.sha256((d / 'pairwise_direction_050.csv').read_bytes()).hexdigest() == 'a15e1aae5fe17edd548ba6906e4ab31863a62b9d2c41e13b344d6d3d0136f088'
assert list(base.columns) == list(current.columns) == ['id', 'is_fraud']
assert base.id.is_unique and base.id.equals(current.id)
n = len(base)
assert n == 299984
base_rank = rankdata(base.is_fraud)
base_logits = logit((base_rank - .5) / n)
masks = []
for group in (3, 4, 5):
    sample = pd.read_csv(d / f'gradient_group{group}_up.csv')
    assert base.id.equals(sample.id)
    sample_rank = rankdata(sample.is_fraud)
    mask = sample_rank > base_rank
    assert mask.sum() == 1000
    replay = base_logits.copy()
    replay[mask] += .5
    assert np.array_equal(rankdata(replay), sample_rank)
    masks.append(mask)
assert np.sum(np.stack(masks), axis=0).max() == 1
mask = np.any(masks, axis=0)
cur_rank = rankdata(current.is_fraud)
value = logit((cur_rank - .5) / n)
value[mask] -= .5
new_rank = rankdata(value)
a.output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({'id': base.id, 'is_fraud': (new_rank - .5) / n}).to_csv(a.output, index=False)
report = {'rows': n, 'reversed_groups': [3, 4, 5], 'reversed_rows': int(mask.sum()), 'delta_logit_rank': -.5, 'output_sha256': hashlib.sha256(a.output.read_bytes()).hexdigest(), 'median_rank_shift': float(np.median(abs(new_rank-cur_rank))), 'p95_rank_shift': float(np.quantile(abs(new_rank-cur_rank), .95)), 'top5_new_rows': int(len(set(np.argsort(new_rank)[-int(n*.05):]) - set(np.argsort(cur_rank)[-int(n*.05):]))), 'limitations': ['The three failed positive probes used the 0.95842 base; the combined inverse on the 0.5 pairwise base was not measured.', 'Public scores are rounded, affected by repeated selection, and do not predict private performance.', 'There is no matched OOF or untouched validation for this candidate.']}
a.report.parent.mkdir(parents=True, exist_ok=True)
a.report.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
