"""Paired day bootstrap: descriptive conditional on fixed actors and historical days."""
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;O=P/'full_future_results';cols=['IAE','Energy_proxy','IAVU_timeweighted','Safety_violation_sum']
raw=pd.read_csv(O/'episodes.csv').query('partition=="evaluation"');bench=pd.read_csv(O/'benchmark.csv').query('partition=="evaluation"').set_index('method');daily=raw.groupby(['method','date'])[cols].mean().reset_index();g={m:v.set_index('date')[cols].sort_index() for m,v in daily.groupby('method')};pid=pd.read_csv(P/'results/daily.csv').query('partition=="evaluation" and method=="PID"').set_index('date')[cols].sort_index();assert all(v.index.equals(pid.index) for v in g.values());rng=np.random.default_rng(20261209);i=rng.integers(0,len(pid),(10000,len(pid)));ref=pid.to_numpy()[i].mean(1)
def J(v,r):return v[:,0]/r[:,0]+.25*v[:,1]/r[:,1]+.25*v[:,2]/r[:,2]+2*(1+v[:,3])/(1+r[:,3])
c={m:J(v.to_numpy()[i].mean(1),ref) for m,v in g.items()};rows=[]
for m in g:
 if m=='NB12_original':continue
 for b in ['NB12_original']+([m+'_masked'] if m+'_masked' in g else []):
  x=c[m]-c[b];rows.append(dict(method=m,reference=b,delta_J=bench.loc[m,'J_PID']-bench.loc[b,'J_PID'],lo95=np.quantile(x,.025),hi95=np.quantile(x,.975),gain_pct=100*(1-bench.loc[m,'J_PID']/bench.loc[b,'J_PID']),days=len(pid),resamples=len(i)))
pd.DataFrame(rows).to_csv(O/'paired_bootstrap.csv',index=False)
p=raw.groupby(['method','seed','date'])[cols+['D_min','Energy_proxy_full','changed','delta']].mean().groupby(['method','seed']).mean().reset_index();p['J_PID']=J(p[cols].to_numpy(),pid.mean().to_numpy()[None]);p.to_csv(O/'by_seed.csv',index=False);print(bench[['D_min','IAE','Energy_proxy','IAVU_timeweighted','J_PID','worse','changed_decisions']].to_string());print(pd.DataFrame(rows).to_string(index=False));print(p[['method','seed','D_min','J_PID']].to_string(index=False))
