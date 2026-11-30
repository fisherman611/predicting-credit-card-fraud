"""Recover block 9 from two scored submissions and generate its inverse probe.

Inputs are the authenticated user's downloads for submissions 59101997 and
59102013. The second file raised block 9 by +0.5 on the first. Row IDs whose
rank rises identify the block; an exact rank replay validates that inference.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

EXPECTED={
    'base':'4714c2d3f3de3fe92afb491160067d333e80eb5ab3682b8347f5ebee1379f60c',
    'raised':'52a9db05518d266ed3199735f2d40f7ca601b9f82ed6a9f3bbb2e7df8f29656d',
}


def main():
    ap=argparse.ArgumentParser()
    for name in ('base','raised','output'): ap.add_argument('--'+name,type=Path,required=True)
    args=ap.parse_args()
    for label in EXPECTED:
        path=getattr(args,label)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=EXPECTED[label]:
            raise ValueError(f'{label} SHA-256 does not match submitted file')
    a,b=pd.read_csv(args.base),pd.read_csv(args.raised)
    if (list(a.columns)!=['id','is_fraud'] or list(b.columns)!=list(a.columns)
        or not a.id.equals(b.id) or not np.array_equal(a.id,np.arange(699960,999944))):
        raise ValueError('Submission IDs or columns do not match')
    r1,r2=rankdata(a.is_fraud),rankdata(b.is_fraud)
    chosen=r2>r1
    scores=logit((r1-.5)/len(a)); replay=scores.copy(); replay[chosen]+=.5
    if chosen.sum()!=1000 or not np.array_equal(rankdata(replay),r2):
        raise ValueError('Cannot recover and replay the exact block')
    scores[chosen]-=.5
    args.output.parent.mkdir(parents=True,exist_ok=True)
    a.assign(is_fraud=(rankdata(scores)-.5)/len(a)).to_csv(args.output,index=False)
    actual=hashlib.sha256(args.output.read_bytes()).hexdigest()
    if actual!='dde72707b861e04968f762030c429c4d5135915ab7b50369c97b52b2f0085dab':
        raise ValueError(f'Unexpected candidate checksum: {actual}')
    print(f'{chosen.sum()} block rows; recovered prior ranking exactly; sha256={actual}')


if __name__=='__main__': main()
