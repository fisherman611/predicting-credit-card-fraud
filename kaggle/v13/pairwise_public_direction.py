"""Prepare a small public pairwise-reranking direction on our best prediction.

Direction is the logit-rank difference of Kaliden Aiarys's public 0.95801
output and Areeb Ali's 0.95799 reference. It is not a model refit and its
effect on our complete ensemble has no matched OOF validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

EXPECTED={
 'base':'9547814be274d166d9330faa67ad201bc1b2263fc6f0e80c1a57e6a23ad93229',
 'reference':'f161437d63aec7acbcbd87556bc8d6018cbb99456530b64b84fdd0411cf974ff',
 'pairwise':'b2b96eef8357a3f20e80bec4a2d8635288996de14f9420521580d0452f0b1252'}
FLAGS=['is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch',
       'billing_shipping_mismatch','is_ai_generated_scam_attempt']


def main():
    ap=argparse.ArgumentParser()
    for k in ('base','reference','pairwise','test','output','report'):
        ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--weight',type=float,default=.5)
    args=ap.parse_args()
    if not 0<args.weight<=1: raise ValueError('Weight must be between 0 and 1')
    inputs={}
    for key,expected in EXPECTED.items():
        path=getattr(args,key)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected: raise ValueError(key+' checksum mismatch')
        inputs[key]=pd.read_csv(path)
    t=pd.read_csv(args.test); ids=np.arange(699960,999944)
    if not np.array_equal(t.id,ids): raise ValueError('Test IDs mismatch')
    for key,d in inputs.items():
        if list(d.columns)!=['id','is_fraud'] or not np.array_equal(d.id,ids): raise ValueError(key+' IDs or columns mismatch')
        if not np.isfinite(d.is_fraud).all() or not d.is_fraud.between(0,1).all(): raise ValueError(key+' bad predictions')
    def rank(x):return (rankdata(x)-.5)/len(x)
    def lr(x):return logit(rank(x))
    clean=t.cvv_retry_count.eq(0)&t.prior_disputes.eq(0)&~t[FLAGS].astype(bool).any(axis=1)
    r,v=t.merchant_risk_score,t.velocity_score
    zone=((r<13.1)|((v<=4.1)&(r<=20))|(clean&(((v<=4.1)&(r<=33.8))|((v<=6)&(r<=25))))).to_numpy()
    base=lr(inputs['base'].is_fraud); delta=lr(inputs['pairwise'].is_fraud)-lr(inputs['reference'].is_fraud)
    cap=float(np.quantile(np.abs(delta[~zone]),.985))
    candidate=base.copy();candidate[~zone]+=args.weight*np.clip(delta[~zone],-cap,cap)
    # Keep low-risk rows in their original within-zone order, below other rows.
    candidate[zone]-=100
    if not candidate[zone].max()<candidate[~zone].min(): raise ValueError('Zone ordering failure')
    np.testing.assert_array_equal(rankdata(candidate[zone]),rankdata(base[zone]))
    out=rank(candidate); args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'id':ids,'is_fraud':out}).to_csv(args.output,index=False)
    re=pd.read_csv(args.output)
    if not re.id.equals(t.id) or not re.is_fraud.between(0,1).all(): raise ValueError('Invalid export')
    before=rankdata(base);after=rankdata(re.is_fraud);shift=np.abs(after-before);n=len(ids)
    report={'rows':n,'weight':args.weight,'clip_quantile':.985,'clip_cap':cap,'zones':int(zone.sum()),
      'output_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),
      'spearman_vs_base':float(spearmanr(before,after).statistic),'median_rank_shift':float(np.median(shift)),
      'p95_rank_shift':float(np.quantile(shift,.95)),'top5_new_rows':int(((after>.95*n)&(before<=.95*n)).sum()),
      'limitations':['The complete blend against 0.95842 has no matching OOF or untouched holdout.',
       'The public reference and pairwise output were selected through public leaderboard feedback.',
       'The source holdout improvement belongs to its own stack, not this blend.']}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
