"""Consolidated NB12: frozen PID/hold + causal Transformer + dedicated predictive TD3.
No access to independent TEST. EVALUATION is historical/exploratory.
"""
import copy,argparse,sys
import numpy as np,pandas as pd,torch
import hold_core as n
import transformer_forecast as tf
from pathlib import Path
from torch import nn
A=n.A; OUT=n.OUT; DIM=44; AD=2; BASE_E=1.5; BASE_M=5.; H=9
COLD=n.TRAIN[A['t'][n.TRAIN.start.to_numpy()-12]<22]
F=None

def init():
 global F
 F=tf.cache(tf.load())
def fc(ids,extension):
 if extension=='transformer':return F[ids]
 return n.future(ids,extension)[:,:9]
def observe(s,extension='transformer',mask=False):
 f=fc(s.idx,extension);t=s.t.copy();u=s.u.copy();mi=t.copy();ma=t.copy();snap=[]
 for h in range(9):
  u=n.actuator(u,0,f[:,h]);t=n.thermal(t,f[:,h],u,A['coeff'][0]);mi=np.minimum(mi,t);ma=np.maximum(ma,t)
  if h in (1,5,8):snap.extend([(mi-22)/3,(ma-22)/3])
 z=np.column_stack([*snap,(t-22)/3]);base=s.base();avg=(f.mean(1)-A['mean'])/A['std'];trend=(f[:,-1]-f[:,0])/A['std'];x=np.column_stack([base,avg,trend,z]).astype('float32');
 if mask:x[:,17:]=0
 # common risk gate from the archived NB14 (Ridge 60m no-heat rollout), not a learned quantity.
 _,guard=n.context(s,'forecast','ridge');return x,guard

def stage(s,a,guard,cold,extension='transformer'):
 a=np.asarray(a).reshape(s.n,2);auth=np.clip((guard-21.2)/.4,0,1);ew=.7*np.exp((np.log(BASE_E/.7)+np.log(3)*a[:,0])*auth);mw=BASE_M*np.exp(np.log(3)*a[:,1]*auth)
 d=np.zeros(s.n);cost=np.zeros(s.n);active=np.zeros(s.n);hmean=np.zeros(s.n)
 for _ in range(6):
  safe=(s.t>=20.9)&(auth>0);h=np.where(safe,H,6);e=np.where(safe,ew,.7);m=np.where(safe,mw,5.);f=fc(s.idx,extension);v=n.mh_hold(s,h,e,m,f);r,_=n.req(s.t,s.I,s.d,*s.cfg[:3]);old=s.u.copy();k=s.k;s.step((v-r)/30)
  d+=5*((s.t<20)|(s.t>24));cost+=abs(s.t-22)/12/np.where(cold,1.082102,1.992585)+.25*(s.u/100)**2/12/np.where(cold,.542163,.037493)+.25*k/12*abs(s.u-old)/np.where(cold,24.467262,2.922437)
  active+=safe*(np.abs(a).max(1)>1e-6);hmean+=h*5
 return d,cost,active/6,hmean/6

def evaluate(ep,agent=None,seed=11,extension='transformer',noises=n.NOISE,constant=(0,0),mask=False):
 rows=[]
 for noise in noises:
  s=n.Env(ep.start.to_numpy(),n.CONFIG['PID'],noise);cold=s.t<22;n.prepare(s);acts=[];active=[];hs=[]
  for p in range(2):
   x,guard=observe(s,extension,mask);a=agent.act(x) if agent is not None else np.broadcast_to(constant,(s.n,2));_,_,rate,h=stage(s,a,guard,cold,extension);acts.append(a);active.append(rate);hs.append(h)
  rows.append(pd.DataFrame(dict(date=ep.date.to_numpy(),start=ep.start.to_numpy(),seed=seed,noise=noise,active_rate=np.mean(active,0),action_abs=np.abs(acts).mean((0,2)),horizon_min=np.mean(hs,0),**s.metrics())))
 return pd.concat(rows,ignore_index=True)

def fit(seed,epochs=12,updates=40,batch=128):
 init();rng=np.random.default_rng(seed);torch.manual_seed(seed);np.random.seed(seed);a=n.TD3(DIM,AD);rb=n.Replay(DIM,AD,seed);best=None;keybest=None;hist=[];cb=n.old_eval(n.CAL);tb=n.old_eval(COLD,noises=[1701]);cr=n.summary(n.run_policy(COLD,n.CONFIG['PID'],seed,'normal',noise_seeds=[1701]));vr=n.REF.query('partition=="calibration" and method=="normal"').iloc[0]
 def select(epoch,reward,loss):
  nonlocal best,keybest
  v=evaluate(n.CAL,a,seed);t=evaluate(COLD,a,seed,noises=[1701]);vs=n.summary(v);ts=n.summary(t);gap=int((v.D_min.to_numpy()>cb.D_min.to_numpy()).sum()+(t.D_min.to_numpy()>tb.D_min.to_numpy()).sum());score=n.relative_cost(vs,vr)+n.relative_cost(ts,cr);key=(gap,score)
  if keybest is None or key<keybest:keybest=key;best=copy.deepcopy(a.checkpoint());torch.save(best,OUT/f'td3_{seed}.pt')
  hist.append(dict(epoch=epoch,updates=a.updates,transitions=rb.n,reward=reward,loss=loss,cal_D=vs.D_min,cal_J=n.relative_cost(vs,vr),cold_D=ts.D_min,cold_J=n.relative_cost(ts,cr),worse=gap,selection_cost=score,selected_updates=best['updates']));pd.DataFrame(hist).to_csv(OUT/f'td3_training_{seed}.csv',index=False);print(seed,epoch,a.updates,key,'best',keybest,flush=True)
 # Warm start critic and actor with train-only counterfactual labels, not EVALUATION.
 xs=[];ys=[];weights=[];grid=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1],[1,1],[1,-1],[-1,1],[-1,-1]],np.float32)
 for ids in np.array_split(rng.permutation(n.TRAIN.start.to_numpy()),8):
  s=n.Env(ids,n.CONFIG['PID'],1701);cold=s.t<22;n.prepare(s)
  for p in range(2):
   x,g=observe(s);scores=[];candidates=[];ds=[]
   for ac in grid:
    b=copy.deepcopy(s);d,c,_,_=stage(b,np.broadcast_to(ac,(s.n,2)),g,cold);scores.append(c);ds.append(d);candidates.append(b)
   score=np.array(scores)+10*np.maximum(np.array(ds)-ds[0],0);ix=score.argmin(0);gain=score[0]-score[ix,np.arange(s.n)];xs.append(x);ys.append(grid[ix]);weights.append(np.maximum(gain,0));stage(s,np.zeros((s.n,2)),g,cold)
 X=torch.tensor(np.concatenate(xs),device=n.DEVICE);Y=torch.tensor(np.concatenate(ys),device=n.DEVICE);W=torch.tensor(np.concatenate(weights),device=n.DEVICE,dtype=torch.float32);opt=torch.optim.Adam(a.actor.parameters(),lr=.001)
 for _ in range(30):
  for ix in torch.randperm(len(X)).split(256):
   w=(W[ix]*100).clamp(0,5);loss=((a.actor(X[ix])-Y[ix]).square().mean(1)*w).mean()+.02*a.actor(X[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
 a.at.load_state_dict(a.actor.state_dict());print(seed,'warmstart',float(W.mean()),flush=True)
 # TD3 from paired baseline reward and constrained comfort.
 for epoch in range(1,epochs+1):
  rewards=[];loss=[]
  for ids in np.array_split(rng.permutation(n.TRAIN.start.to_numpy()),int(np.ceil(len(n.TRAIN)/batch))):
   s=n.Env(ids,n.CONFIG['PID'],int(rng.integers(1,2**31-1)));cold=s.t<22;n.prepare(s);x,g=observe(s)
   for p in range(2):
    ac=np.clip(a.act(x)+rng.normal(0,max(.12,.45*(1-epoch/(epochs+1))),(s.n,AD)),-1,1).astype(np.float32);b=copy.deepcopy(s);db,bc,_,_=stage(b,np.zeros_like(ac),g,cold);d,c,_,_=stage(s,ac,g,cold);r=20*(bc-c)-5*np.maximum(d-db,0);nx,ng=observe(s) if p==0 else (np.zeros_like(x),None);rb.add(x,ac,r.astype(np.float32),nx,p==1);x,g=nx,ng;rewards.extend(r)
    if rb.n>=256:
     for _ in range(updates):loss.append(a.update(rb))
  if epoch==1 or epoch%2==0 or epoch==epochs:select(epoch,np.mean(rewards),np.mean(loss))
 return best

def run_benchmark():
 init();rows=[];forecast=[]
 for part,ep,noises in [('calibration',n.CAL,n.NOISE),('train_cold',COLD,[1701]),('evaluation',n.EV,n.NOISE)]:
  old=n.old_eval(ep,noises);rows.append(old.assign(method='NB11bis_no_actor',partition=part,seed=0));rows.append(n.run_policy(ep,n.CONFIG['PID'],11,'normal',noise_seeds=noises).assign(method='PID',partition=part,seed=0))
  if part!='train_cold':
   ids=np.unique((ep.start.to_numpy()[:,None]+np.arange(12)).ravel());ids=tf.valid_ids(ids);j=ids[:,None]+np.arange(6,9);ok=np.isin(j,ids).all(1);ids=ids[ok];true=A['x'][ids[:,None]+np.arange(6,9)]
   for ext in ['transformer','ridge','persistence']:
    err=(fc(ids,ext)[:,6:]-true)/A['std'];forecast.append(dict(partition=part,model=ext,n=len(ids),MAE=np.abs(err).mean(),RMSE=np.sqrt((err**2).mean())))
  for ext in ['ridge','transformer','persistence']:
   rows.append(evaluate(ep,extension=ext,noises=noises).assign(method='Hold45_'+ext,partition=part,seed=0))
  for seed in [11,23]:
   a=n.TD3(DIM,AD);a.restore(torch.load(OUT/f'td3_{seed}.pt',map_location=n.DEVICE,weights_only=False));rows.append(evaluate(ep,a,seed,noises=noises).assign(method='Transformer_TD3',partition=part));rows.append(evaluate(ep,a,seed,noises=noises,mask=True).assign(method='TD3_future_masked_diagnostic',partition=part))
 raw=pd.concat(rows,ignore_index=True);ref=raw[raw.method=='NB11bis_no_actor'][['partition','date','start','noise','D_min']].rename(columns={'D_min':'D_ref'});raw=raw.merge(ref,on=['partition','date','start','noise'],validate='many_to_one');raw['gap']=raw.D_min-raw.D_ref;raw.to_csv(OUT/'episodes.csv',index=False);cols=['D_min','IAE','Energy_proxy','Energy_proxy_full','IAVU_timeweighted','Safety_violation_sum','active_rate','action_abs','horizon_min'];day=raw.groupby(['partition','method','date'])[cols].mean().reset_index();day.to_csv(OUT/'daily.csv',index=False);z=day.groupby(['partition','method'])[cols].mean().reset_index();refs={p:z[(z.partition==p)&(z.method=='PID')].iloc[0] for p in z.partition.unique()};z['J_PID']=[n.relative_cost(r,refs[r.partition]) for _,r in z.iterrows()];g=raw.groupby(['partition','method']).gap.agg(n='size',worse=lambda x:(x>0).sum(),max_gap='max').reset_index();z=z.merge(g,on=['partition','method']);z.to_csv(OUT/'benchmark.csv',index=False);pd.DataFrame(forecast).to_csv(OUT/'forecast_accuracy.csv',index=False);print(z[z.partition=='evaluation'].to_string(index=False),flush=True);return z
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11);p.add_argument('--epochs',type=int,default=12);p.add_argument('--updates',type=int,default=40);p.add_argument('--benchmark',action='store_true');args=p.parse_args();run_benchmark() if args.benchmark else fit(args.seed,args.epochs,args.updates)
