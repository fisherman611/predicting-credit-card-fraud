"""Describe an approved failed probe without assuming test labels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

PAIRS=[('59031870','59034804'),('59034804','59034818'),('59034818','59034843'),
 ('59034818','59034859'),('59034859','59075451'),('59075451','59075487'),
 ('59075451','59075523'),('59075451','59075565'),('59075451','59075607'),('59101997','59102013')]
FLAGS=['is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch',
       'billing_shipping_mismatch','is_ai_generated_scam_attempt']
COLS=['cvv_retry_count','is_new_merchant','is_foreign_transaction','used_vpn',
      'ip_country_mismatch','merchant_risk_score','velocity_score','amount_usd']


def main():
    p=argparse.ArgumentParser()
    for k in ('base','probe','test','bank','report','output'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); base=pd.read_csv(a.base);probe=pd.read_csv(a.probe);test=pd.read_csv(a.test)
    ids=np.arange(699960,999944)
    for frame in (base,probe,test):
        if not np.array_equal(frame.id,ids): raise ValueError('Unexpected IDs')
    rb,rp=rankdata(base.is_fraud),rankdata(probe.is_fraud); n=len(ids)
    selection=rp>rb
    check=logit((rb-.5)/n);check[selection]+=.5
    if selection.sum()!=1000 or not np.array_equal(rankdata(check),rp):
        raise ValueError('Probe does not replay from base')
    visited=np.zeros(n,bool)
    for left,right in PAIRS:
        a0=pd.read_csv(a.bank/(left+'.raw'));a1=pd.read_csv(a.bank/(right+'.raw'))
        if not np.array_equal(a0.id,ids) or not np.array_equal(a1.id,ids): raise ValueError('Bank IDs mismatch')
        x,y=rankdata(a0.is_fraud),rankdata(a1.is_fraud); chosen=y>x
        v=logit((x-.5)/n);v[chosen]+=.5
        if chosen.sum()!=1000 or not np.array_equal(rankdata(v),y): raise ValueError('Prior probe does not replay')
        visited|=chosen
    clean=test.cvv_retry_count.eq(0)&test.prior_disputes.eq(0)&~test[FLAGS].astype(bool).any(axis=1)
    r,v=test.merchant_risk_score,test.velocity_score
    zone=((r<13.1)|((v<=4.1)&(r<=20))|(clean&(((v<=4.1)&(r<=33.8))|((v<=6)&(r<=25))))).to_numpy()
    rank_fraction=(rb-.5)/n
    eligible=(rank_fraction>=.2)&(rank_fraction<.8)&~zone&~visited
    if (selection&~eligible).any(): raise ValueError('Changed rows outside expected eligible set')
    rank_shift=rp-rb
    ref=json.loads(a.report.read_text());history=ref['historical'];nonzero=[x for x in history if x['score_delta']!=0]
    result={'rows':n,'selected_rows':int(selection.sum()),'eligible_rows':int(eligible.sum()),
        'rank_percentile_q05_median_q95':np.quantile(rb[selection]/n,[.05,.5,.95]).tolist(),
        'selected_rank_movement_q05_median_q95':np.quantile(rank_shift[selection],[.05,.5,.95]).tolist(),
        'nonselected_rows_with_rank_change':int(((~selection)&(rank_shift!=0)).sum()),
        'features':{c:{'selected':float(test.loc[selection,c].mean()),
                       'eligible':float(test.loc[eligible,c].mean())} for c in COLS},
        'forecast_delta':ref['forecast_delta'],'observed_public_delta':-.00003,
        'historical_chronological_rmse':ref['historical_rmse'],
        'historical_sign_correct':sum((x['forecast']>0)==(x['score_delta']>0) for x in nonzero),
        'historical_nonzero_count':len(nonzero),
        'limitations':['No test labels or public/private membership are available.',
          'Public scores are rounded to five decimals.',
          'Historical probes share files and blocks, and are not independent.',
          'Group features are descriptive; they do not establish why public AUC changed.']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
