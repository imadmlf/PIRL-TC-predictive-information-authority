"""Local pilot: residual TD3 weight adaptation; TRAIN gradients, CAL and TRAIN-cold selection. TEST not evaluated."""
import argparse,copy
from pathlib import Path
import numpy as np,pandas as pd,torch
import hold_core as n
import nb12_final as base
OUT=Path(__file__).resolve().parent/'full_future_results';OUT.mkdir(exist_ok=True)
DIM=137;AD=2;MODES=('severity_priority',)
def frozen(seed):
 a=n.TD3(44,2);a.restore(torch.load(n.OUT/f'td3_{seed}.pt',map_location=n.DEVICE,weights_only=False));return a

def observe(s,old,masked=False):
 x,g=base.observe(s);a=old.act(x);auth=np.clip((g-21.2)/.4,0,1);f=np.clip((base.fc(s.idx,'transformer')-n.A['mean'])/n.A['std'],-8,8).reshape(s.n,-1);z=np.column_stack([x,a,f,auth]).astype(np.float32)
 if masked:z[:,17:44]=0;z[:,46:136]=0
 return z,g,a

def stage(s,a,g,cold):
 start=len(s.ts);d,*_=base.stage(s,a,g,cold);t=np.array(s.ts[start:]);u=np.array(s.us[start:]);du=np.abs(np.diff(u,axis=0,prepend=np.array(s.us[start-1:start])));k=np.arange(s.k-6,s.k)[:,None]
 return np.stack([abs(t-22).sum(0)/12,((u/100)**2).sum(0)/12,(k/12*du).sum(0),d,(np.maximum(20-t,0)+np.maximum(t-24,0)).sum(0)/12,(np.maximum(18-t,0)+np.maximum(t-32,0)).sum(0)],1),u

def cost(v,den):return v[:,0]/den[0]+.25*v[:,1]/den[1]+.25*v[:,2]/den[2]
def reward(v,b,den,mode):
 r=100*(cost(b,den)-cost(v,den))-20*np.maximum(v[:,3]-b[:,3],0)/5-20*np.maximum(v[:,5]-b[:,5],0)
 if mode=='severity_priority':r-=30*np.maximum(v[:,4]-b[:,4],0);r+=3*(b[:,4]-v[:,4])
 return r.astype(np.float32)
class ActiveReplay(n.Replay):
 def __init__(self,seed,prior):super().__init__(DIM,AD,seed);self.prior=prior;self.p=np.zeros(100000,dtype=bool)
 def add(self,s,a,r,ns,d):
  ix=(self.pos+np.arange(len(s)))%len(self.p);self.p[ix]=(s[:,-1]>.05)&(np.abs(r)>1e-5);super().add(s,a,r,ns,d)
 def sample(self):
  pool=np.flatnonzero(self.p[:self.n]);ix=self.rng.integers(self.n,size=256)
  if self.prior and len(pool):ix[:128]=self.rng.choice(pool,128,replace=True)
  return tuple(torch.from_numpy(x[ix]) for x in self.arr)
def action(agent,z,kind):
 a=agent.act(z)
 if kind=='direct':return a
 c=np.stack([np.zeros_like(a),.25*a,.5*a,a]);zz=np.concatenate([np.broadcast_to(z,(4,*z.shape)),c],axis=2).reshape(-1,DIM+AD)
 with torch.no_grad():
  x=torch.as_tensor(zz,device=n.DEVICE,dtype=torch.float32);q1=agent.q1(x).cpu().numpy().reshape(4,-1);q2=agent.q2(x).cpu().numpy().reshape(4,-1)
 score=np.minimum(q1,q2)-.25*abs(q1-q2);return c[score.argmax(0),np.arange(len(z))]
def evaluate(ep,old,agent,seed,noises=n.NOISE,kind='direct',masked=False):
 rows=[]
 for noise in noises:
  s=n.Env(ep.start.to_numpy(),n.CONFIG['PID'],noise);cold=s.t<22;n.prepare(s);changes=[];deltas=[]
  for p in range(2):
   z,g,a=observe(s,old,masked);b=copy.deepcopy(s);_,ub=stage(b,a,g,cold);ac=action(agent,z,kind) if agent is not None else np.zeros_like(a);_,u=stage(s,np.clip(a+.75*ac,-1,1),g,cold);changes.append(abs(u-ub)>1e-7);deltas.append(abs(u-ub))
  rows.append(pd.DataFrame(dict(date=ep.date.to_numpy(),start=ep.start.to_numpy(),noise=noise,seed=seed,changed=np.concatenate(changes).sum(0),delta=np.concatenate(deltas).mean(0),**s.metrics())))
 return pd.concat(rows,ignore_index=True)
def fit(seed,mode,epochs,updates):
 base.init();rng=np.random.default_rng(seed+820);torch.manual_seed(seed+820);old=frozen(seed);a=n.TD3(DIM,AD);rb=ActiveReplay(seed,mode=='severity_priority');p=n.summary(n.run_policy(n.TRAIN,n.CONFIG['PID'],11,'normal',noise_seeds=[1701]));den=np.maximum(p[['IAE','Energy_proxy','IAVU_timeweighted']].to_numpy(dtype=float),1e-5);np.save(OUT/f'train_den_{seed}.npy',den);hist=[];best={};cold_ep=base.COLD
 eps=[(n.CAL,n.NOISE),(cold_ep,[1701])];refs=[evaluate(ep,old,None,seed,noises) for ep,noises in eps];denoms=[n.REF.query('partition=="calibration" and method=="normal"').iloc[0],n.summary(n.run_policy(cold_ep,n.CONFIG['PID'],seed,'normal',noise_seeds=[1701]))]
 for epoch in range(1,epochs+1):
  rs=[];ls=[];counts=[]
  for ids in np.array_split(rng.permutation(n.TRAIN.start.to_numpy()),6):
   s=n.Env(ids,n.CONFIG['PID'],int(rng.integers(1,2**31-1)));cold=s.t<22;n.prepare(s);z,g,oa=observe(s,old)
   for p in range(2):
    ac=np.clip(a.act(z)+rng.normal(0,max(.12,.5-.045*epoch),(s.n,AD)),-1,1).astype(np.float32);exp=rng.random(s.n)<.15;ac[exp]=rng.uniform(-1,1,(exp.sum(),AD));b=copy.deepcopy(s);bv,bu=stage(b,oa,g,cold);v,u=stage(s,np.clip(oa+.75*ac,-1,1),g,cold);r=reward(v,bv,den,mode)
    if p==0:nz,ng,noa=observe(s,old)
    else:nz=np.zeros_like(z)
    rb.add(z,ac,r,nz,p==1);rs.extend(r);counts.extend((abs(u-bu)>1e-7).sum(0));z=nz
    if p==0:g,oa=ng,noa
    if rb.n>=256:
     for _ in range(updates):ls.append(a.update(rb))
  for kind in ['direct','critic']:
   vals=[evaluate(ep,old,a,seed,noises,kind) for ep,noises in eps];gaps=sum(int((v.D_min.to_numpy()>r.D_min.to_numpy()).sum()) for v,r in zip(vals,refs));scores=[n.relative_cost(n.summary(v),d) for v,d in zip(vals,denoms)];key=(gaps,sum(scores))
   if kind not in best or key<best[kind]:best[kind]=key;torch.save(a.checkpoint(),OUT/f'{mode}_{kind}_{seed}.pt')
   hist.append(dict(epoch=epoch,mode=mode,kind=kind,updates=a.updates,transitions=epoch*len(n.TRAIN)*2,mean_reward=np.mean(rs),critic_loss=np.mean(ls),train_changed=np.mean(counts)/6,cal_D=n.summary(vals[0]).D_min,cal_J=scores[0],cold_D=n.summary(vals[1]).D_min,cold_J=scores[1],worse=gaps,selection_cost=sum(scores)))
   print(mode,seed,epoch,kind,a.updates,key,'changed',np.mean(counts)/6,flush=True)
  pd.DataFrame(hist).to_csv(OUT/f'{mode}_{seed}_training.csv',index=False)
def benchmark():
 base.init();rows=[]
 for part,ep,noises in [('calibration',n.CAL,n.NOISE),('evaluation',n.EV,n.NOISE)]:
  for seed in [11,23]:
   old=frozen(seed);ref=evaluate(ep,old,None,seed,noises);rows.append(ref.assign(method='NB12_original',partition=part,gap=0))
   for mode in MODES:
    for kind in ['direct','critic']:
     p=OUT/f'{mode}_{kind}_{seed}.pt';a=n.TD3(DIM,AD);a.restore(torch.load(p,map_location=n.DEVICE,weights_only=False))
     for masked in (False,True):
      v=evaluate(ep,old,a,seed,noises,kind,masked);rows.append(v.assign(method=f'{mode}_{kind}'+('_masked' if masked else ''),partition=part,gap=v.D_min.to_numpy()-ref.D_min.to_numpy()))
 raw=pd.concat(rows,ignore_index=True);raw.to_csv(OUT/'episodes.csv',index=False);cols=['D_min','IAE','Energy_proxy','Energy_proxy_full','IAVU_timeweighted','Safety_violation_sum','changed','delta'];day=raw.groupby(['partition','method','date'])[cols].mean().reset_index();day.to_csv(OUT/'daily.csv',index=False);z=day.groupby(['partition','method'])[cols].mean().reset_index();z['J_PID']=[n.relative_cost(r,n.REF.query('partition==@r.partition and method=="normal"').iloc[0]) for _,r in z.iterrows()];z=z.merge(raw.groupby(['partition','method']).gap.agg(n='size',worse=lambda x:(x>0).sum(),max_gap='max').reset_index());z=z.merge(raw.groupby(['partition','method']).changed.sum().rename('changed_decisions').reset_index());z.to_csv(OUT/'benchmark.csv',index=False);print(z.to_string(index=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11);p.add_argument('--mode',choices=MODES,default='aligned');p.add_argument('--epochs',type=int,default=4);p.add_argument('--updates',type=int,default=40);p.add_argument('--benchmark',action='store_true');a=p.parse_args();benchmark() if a.benchmark else fit(a.seed,a.mode,a.epochs,a.updates)
