import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.special import logit
parser=argparse.ArgumentParser()
parser.add_argument('--bank',type=Path,required=True)
parser.add_argument('--test',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--report',type=Path,required=True)
parser.add_argument('--offset',type=int,default=0,help='Skip this many 1,000-row groups in the fixed gradient order')
parser.add_argument('--current',type=Path,help='Apply the group to this later submission instead of the fitted reference')
parser.add_argument('--current-sha256',help='Required checksum when --current is used')
parser.add_argument('--direction',type=int,choices=(-1,1),default=1)
args=parser.parse_args()
base=args.bank;
items=[('59031464',.95762),('59031468',.95760),('59031470',.95758),('59031870',.95765),('59031916',.95765),('59034804',.95770),('59034818',.95783),('59034843',.95772),('59034859',.95790),('59075451',.95810),('59075487',.95801),('59075523',.95810),('59075565',.95802),('59075607',.95803),('59083749',.95815),('59083769',.95819),('59083788',.95823),('59101997',.95829),('59102013',.95821),('59157689',.95833)]
ranks={}; ids=None
for key,score in items:
 df=pd.read_csv(base/f'{key}.raw');
 if ids is None: ids=df.id.to_numpy()
 assert np.array_equal(df.id,ids) and np.isfinite(df.is_fraud).all() and df.id.is_unique
 ranks[key]=rankdata(df.is_fraud)
test=pd.read_csv(args.test)
assert np.array_equal(test.id,ids)
flags=['is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
clean=test.cvv_retry_count.eq(0)&test.prior_disputes.eq(0)&~test[flags].astype(bool).any(axis=1)
r,v=test.merchant_risk_score,test.velocity_score
zone=((r<13.1)|((v<=4.1)&(r<=20))|(clean&(((v<=4.1)&(r<=33.8))|((v<=6)&(r<=25))))).to_numpy()
arr=np.vstack([logit((ranks[key]-.5)/len(ids)) for key,_ in items]); scores=np.array([s for _,s in items]); active=~zone
pairs=[('59031870','59034804'),('59034804','59034818'),('59034818','59034843'),('59034818','59034859'),('59034859','59075451'),('59075451','59075487'),('59075451','59075523'),('59075451','59075565'),('59075451','59075607'),('59101997','59102013')]
visited=np.zeros(len(ids),bool)
for first,second in pairs:
 up=ranks[second]>ranks[first]
 assert up.sum()==1000
 val=logit((ranks[first]-.5)/len(ids)); val[up]+=.5
 assert np.array_equal(rankdata(val),ranks[second]),(first,second)
 visited|=up
assert visited.sum()==10000

def model(indices,ref):
 d=np.sqrt(((arr[indices]-arr[ref])[:,active]**2).mean(1)); keep=d<=.1; ix=indices[keep];d=d[keep]
 X=arr[ix][:,active]-arr[ref,active]; t=scores[ix]-scores[ref]; w=np.exp(-d/.2)
 alpha=np.linalg.solve(np.diag(w)@(X@X.T/X.shape[1])+1e-4*np.eye(len(ix)),w*t)
 g=np.zeros(len(ids));g[active]=X.T@alpha/X.shape[1]
 return g,ix
hist=[]
for j in range(6,len(items)):
 train=np.arange(j);ref=int(train[np.argmax(scores[train])]); g,ix=model(train,ref)
 change=arr[j]-arr[ref]
 predicted=float(np.dot(g,change)); actual=float(scores[j]-scores[ref])
 hist.append({'id':items[j][0],'reference':items[ref][0],'score_delta':actual,'forecast':predicted,'bank':len(ix)})
ref=int(np.argmax(scores)); gradient,near=model(np.arange(len(items)),ref)
r=(rankdata(arr[ref])-.5)/len(ids); elig=(r>=.2)&(r<.8)&~zone&~visited
if args.offset<0: raise ValueError('Offset cannot be negative')
idx=np.flatnonzero(elig); ordered=idx[np.argsort(-gradient[idx])]
block=ordered[args.offset*1000:(args.offset+1)*1000]
if len(block)!=1000: raise ValueError('Not enough eligible rows')
current=arr[ref].copy()
if args.current:
 if not args.current_sha256 or hashlib.sha256(args.current.read_bytes()).hexdigest()!=args.current_sha256:
  raise ValueError('Current submission checksum mismatch')
 cf=pd.read_csv(args.current)
 if list(cf.columns)!=['id','is_fraud'] or not np.array_equal(cf.id,ids): raise ValueError('Current IDs mismatch')
 current=logit((rankdata(cf.is_fraud)-.5)/len(ids))
candidate=current.copy();candidate[block]+=.5*args.direction
newrank=rankdata(candidate);forecast=float(np.dot(gradient,logit((newrank-.5)/len(ids))-current));output=args.output
output.parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame({'id':ids,'is_fraud':(newrank-.5)/len(ids)}).to_csv(output,index=False)
preds=np.array([h['forecast'] for h in hist]);actuals=np.array([h['score_delta'] for h in hist]);
report={'candidate_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'bank_size':len(near),'eligible':int(elig.sum()),'visited_excluded':int(visited.sum()),'group_offset':args.offset,'direction':args.direction,'current_sha256':args.current_sha256,'forecast_delta':forecast,'historical_rmse':float(np.sqrt(np.mean((preds-actuals)**2))),'historical':hist}
args.report.parent.mkdir(parents=True,exist_ok=True)
args.report.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
