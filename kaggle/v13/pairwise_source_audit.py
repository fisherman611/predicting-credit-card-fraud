"""Recheck the upstream pairwise direction on its own held-out stack scores."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap=argparse.ArgumentParser()
    for k in ('source','train','output'):ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest()!='685d5afbffb7254297f8a8d8dea072f412e4d55e75d744d397373888f08fcf41':
        raise ValueError('Unexpected upstream pairwise artifact')
    z=np.load(args.source,allow_pickle=False)
    train=pd.read_csv(args.train,usecols=['id','is_fraud']).set_index('id',verify_integrity=True)
    if len(np.unique(z['hold_id']))!=len(z['hold_id']):raise ValueError('Duplicate held-out IDs')
    y=train.loc[z['hold_id'],'is_fraud'].to_numpy();base=z['hold_margin'];shift=z['hold_shift']
    if not (len(y)==len(base)==len(shift)==139992):raise ValueError('Incorrect held-out lengths')
    if not np.isfinite(base).all() or not np.isfinite(shift).all():raise ValueError('Invalid held-out scores')
    positives=np.flatnonzero(y==1);negatives=np.flatnonzero(y==0);new=base+shift
    rng=np.random.default_rng(611); diff=[]
    for _ in range(300):
        rows=np.r_[rng.choice(positives,len(positives),replace=True),rng.choice(negatives,len(negatives),replace=True)]
        diff.append(roc_auc_score(y[rows],new[rows])-roc_auc_score(y[rows],base[rows]))
    report={'rows':len(y),'frauds':len(positives),'base_auc':float(roc_auc_score(y,base)),
            'pairwise_auc':float(roc_auc_score(y,new)),
            'delta':float(roc_auc_score(y,new)-roc_auc_score(y,base)),
            'bootstrap_95_fixed_predictions':np.quantile(diff,[.025,.975]).tolist(),
            'limits':['This held-out comparison is for the upstream stack, not the 0.95842 submission.',
              'The source fits the level-2 model and pairwise weights without these rows; upstream fixed OOF base models may have shared training rows.',
              'Fixed-prediction bootstrap excludes uncertainty from training and model selection.']}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
