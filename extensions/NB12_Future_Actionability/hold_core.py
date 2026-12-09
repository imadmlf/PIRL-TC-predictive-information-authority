"""NB14: causal multi-horizon Hold; isolated from NB13 and the frozen engine."""
from pathlib import Path
import sys, argparse, copy, os
import numpy as np,pandas as pd,torch
from scipy.special import expit
HERE=Path(__file__).resolve().parent; ROOT=HERE/'reference';sys.path.insert(0,str(ROOT))
from train import Env,req,actuator,thermal,CONFIG,TRAIN,CAL,EV,NOISE,Replay,A,run_policy
from enhancement import hold
from td3 import TD3 as CPU_TD3
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
class TD3(CPU_TD3):
 def __init__(self,dim,actdim):
  super().__init__(dim,actdim)
  for net in (self.actor,self.at,self.q1,self.q2,self.t1,self.t2):net.to(DEVICE)
 def act(self,x,stochastic=False):
  with torch.no_grad():v=self.actor(torch.as_tensor(x,dtype=torch.float32,device=DEVICE)).cpu().numpy()
  return np.clip(v,-1,1).astype(np.float32)
 def update(self,replay):
  class OnDevice:
   def sample(self):return tuple(x.to(DEVICE) for x in replay.sample())
  return super().update(OnDevice())
from notebook_engine import relative_cost
OUT=HERE/'results';OUT.mkdir(exist_ok=True);DIM=44;AD=3
HORIZONS=(2,4,6,9,12); REF=pd.read_csv(ROOT/'results/ALL_METHODS_PID.csv')

def features(ids):
 x=A['x']; prev=np.maximum(ids-3,0);valid=(A['seg'][prev]==A['seg'][ids])&(A['split'][prev]==A['split'][ids]);p=np.where(valid[:,None],x[prev],x[ids]);f=A['forecast'][ids];mu=A['mean'];sd=A['std'];return np.column_stack([np.ones(len(ids)),(x[ids]-mu)/sd,(x[ids]-p)/sd,(f[:,-1]-mu)/sd,(f.mean(1)-mu)/sd])

def fit_extension():
 ids=np.where(A['split']=='train')[0]; X=features(ids); cs=[]; mu=A['mean'];sd=A['std'];bounds=np.stack([A['x'][ids].min(0),A['x'][ids].max(0)])
 for h in range(6,12):
  j=np.minimum(ids+h,len(A['t'])-1);ok=(A['seg'][j]==A['seg'][ids])&(A['split'][j]=='train')&(j==ids+h); z=X[ok]; y=(A['x'][j[ok]]-mu)/sd; reg=np.eye(z.shape[1])*20;reg[0,0]=0;cs.append(np.linalg.solve(z.T@z+reg,z.T@y))
 np.savez(OUT/'extension.npz',coef=np.stack(cs),bounds=bounds)
 return np.stack(cs),bounds
if (OUT/'extension.npz').exists():
 _e=np.load(OUT/'extension.npz');COEF,BOUNDS=_e['coef'],_e['bounds']
else: COEF,BOUNDS=fit_extension()

def future(ids,kind='ridge'):
 f=A['forecast'][ids].copy();f[:,0]=A['x'][ids];tail=np.repeat(f[:,-1:],6,axis=1)
 if kind=='ridge':
  tail=np.einsum('nf,hfd->nhd',features(ids),COEF)*A['std']+A['mean'];tail=np.clip(tail,*BOUNDS);tail[:,:,8]=(tail[:,:,8]>.5).astype(float)
 return np.concatenate([f,tail],1)

def mh_hold(s,hs,ew,mw,f):
 # exactly the frozen Hold's candidate set, robust scores, softmax and protection; varying horizon.
 hs=np.broadcast_to(hs,(s.n,)).astype(int); kp,ki,kd,tau=s.cfg;rho=tau/(tau+5);r0,_=req(s.t,s.I,s.d,kp,ki,kd);lo=np.maximum(0,s.u-15);hi=np.minimum(100,s.u+15);r=np.vstack([lo+(hi-lo)*q for q in np.linspace(0,1,9)]+[np.clip(r0,lo,hi),np.clip(r0,lo,hi),s.u]);n=s.n
 vals=[];vls=[];mins=[]
 for scale in [.75,1.,1.25]:
  co=A['coeff'][0].copy();co[2]*=scale;t=np.broadcast_to(s.t,(len(r),n)).copy();u=np.broadcast_to(s.u,t.shape).copy();bt=s.t.copy();bu=s.u.copy();bi=s.I.copy();bd=s.d.copy();mi=bt.copy();c=np.zeros_like(t);viol=np.zeros_like(t)
  for h in range(hs.max()):
   x=f[:,h];active=h<hs;bp,bi=req(bt,bi,bd,kp,ki,kd);bu=actuator(bu,bp,x);btn=thermal(bt,x,bu,co);bd=rho*bd+(1-rho)*(bt-btn)/(5/60);bt=btn;mi=np.where(active,np.minimum(mi,bt),mi);un=actuator(u,r,x);tn=thermal(t,x,un,co);elapsed=np.clip((s.k+h)/12,0,1);c+=active*(np.abs(tn-22)+ew*(un/100)**2+mw*elapsed*np.abs(un-u)/15);viol+=active*(np.maximum(np.minimum(bt,20+.6)-tn,0)+np.maximum(tn-np.maximum(bt,24-.6),0));t,u=tn,un
  vals.append(c);vls.append(viol);mins.append(mi)
 C=np.mean(vals,axis=0)+.2*np.std(vals,axis=0)+500*np.max(vls,axis=0);p=np.exp(-(C-C.min(0))/.03);p/=p.sum(0);v=(p*r).sum(0);applied=actuator(s.u,r0,f[:,0]);g=expit((np.min(mins,axis=0)-20-.8)/.1);return np.where(v<applied,applied+g*(v-applied),v)

def context(s,kind,extension='ridge'):
 f=future(s.idx,extension);t=s.t.copy();u=s.u.copy();mi=t.copy();ma=t.copy();snap=[]
 for h in range(12):
  u=actuator(u,0,f[:,h]);t=thermal(t,f[:,h],u,A['coeff'][0]);mi=np.minimum(mi,t);ma=np.maximum(ma,t)
  if h in (1,5,11):snap.extend([(mi-22)/3,(ma-22)/3])
 z=np.column_stack([*snap,(t-22)/3]);
 if kind=='reactive':z[:]=0
 return np.column_stack([s.obs('forecast' if kind=='forecast' else 'reactive'),z]).astype(np.float32),mi

def prepare(s):
 for _ in range(12):
  v=hold(s,None);r,_=req(s.t,s.I,s.d,*s.cfg[:3]);s.step((v-r)/30)

def stage(s,a,mi,cold,extension='ridge',fixed_h=None,neutral=False):
 a=np.asarray(a).reshape(s.n,3);auth=np.clip((mi-21.2)/.4,0,1); ew=.7*np.exp(np.log(8)*a[:,0]*auth);mw=5*np.exp(np.log(4)*a[:,1]*auth)
 hs=np.array(HORIZONS)[np.clip(np.rint((a[:,2]+1)*2).astype(int),0,4)] if fixed_h is None else np.full(s.n,fixed_h)
 d=np.zeros(s.n);cost=np.zeros(s.n);actual_h=[]
 # use old horizon and weights when forecast or current temperature signals cold risk.
 for _ in range(6):
  safe=(s.t>=20.9)&(auth>0); h=np.where(safe,hs,6); e=np.where(safe,ew,.7);m=np.where(safe,mw,5.);f=future(s.idx,extension);v=mh_hold(s,h,e,m,f);r,_=req(s.t,s.I,s.d,*s.cfg[:3]);old=s.u.copy();k=s.k;s.step((v-r)/30);actual_h.append(h)
  d+=5*((s.t<20)|(s.t>24));cost+=abs(s.t-22)/12/np.where(cold,1.082102,1.992585)+.25*(s.u/100)**2/12/np.where(cold,.542163,.1)+.25*k/12*abs(s.u-old)/np.where(cold,24.467262,3.427368)
 return d,cost,np.mean(actual_h,0)*5

def evaluate(ep,agent=None,kind='forecast',seed=11,constant=(0,0,0),fixed_h=None,extension='ridge',noises=NOISE):
 rows=[]
 for noise in noises:
  s=Env(ep.start.to_numpy(),CONFIG['PID'],noise);cold=s.t<22;prepare(s);hs=[]
  for _ in range(2):
   x,mi=context(s,kind,extension);ac=agent.act(x) if agent is not None else np.broadcast_to(constant,(s.n,3));_,_,h=stage(s,ac,mi,cold,extension,fixed_h);hs.append(h)
  rows.append(pd.DataFrame(dict(date=ep.date.to_numpy(),start=ep.start.to_numpy(),seed=seed,noise=noise,horizon_min=np.mean(hs,0),**s.metrics())))
 return pd.concat(rows,ignore_index=True)

def old_eval(ep,noises=NOISE):
 rows=[]
 for noise in noises:
  s=Env(ep.start.to_numpy(),CONFIG['PID'],noise);prepare(s)
  for _ in range(12):
   v=hold(s,None);r,_=req(s.t,s.I,s.d,*s.cfg[:3]);s.step((v-r)/30)
  rows.append(pd.DataFrame(dict(date=ep.date.to_numpy(),start=ep.start.to_numpy(),noise=noise,**s.metrics())))
 return pd.concat(rows,ignore_index=True)

def summary(raw):return raw.groupby('date').mean(numeric_only=True).mean()
def bound_stage(s):
 t0=s.t.copy();t1=s.t.copy();u0=s.u.copy();u1=s.u.copy();ds=[]
 for h in range(24):
  x=A['x'][s.idx+h];u0=actuator(u0,0,x);u1=actuator(u1,100,x);t0=thermal(t0,x,u0,A['coeff'][0])+s.noise[h];t1=thermal(t1,x,u1,A['coeff'][0])+s.noise[h]
  if h>=12:ds.append(5*((t0>24)|(t1<20)))
 return np.array(ds).reshape(2,6,s.n).sum(1)
def fit(seed,kind,epochs=12,updates=32,batch=128):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);np.random.seed(seed);a=TD3(DIM,AD);rb=Replay(DIM,AD,seed);best=None;keybest=None;hist=[];cold=TRAIN[A['t'][TRAIN.start.to_numpy()-12]<22.];cb=old_eval(CAL);tb=old_eval(cold,noises=[1701]);cr=summary(run_policy(cold,CONFIG['PID'],seed,'normal',noise_seeds=[1701]));vr=REF[(REF.partition=='calibration')&(REF.method=='normal')].iloc[0]
 for epoch in range(1,epochs+1):
  rewards=[];loss=[]
  for ids in np.array_split(rng.permutation(TRAIN.start.to_numpy()),int(np.ceil(len(TRAIN)/batch))):
   noise=int(rng.integers(1,2**31-1));s=Env(ids,CONFIG['PID'],noise);coldmask=s.t<22;db=bound_stage(s);prepare(s);x,mi=context(s,kind)
   for p in range(2):
    ac=np.clip(a.act(x)+rng.normal(0,max(.15,.5*(1-epoch/(epochs+1))),size=(s.n,AD)),-1,1).astype(np.float32);d,c,_=stage(s,ac,mi,coldmask);r=-c-2*np.maximum(d-db[p],0);nx,nmi=context(s,kind) if p==0 else (np.zeros_like(x),None);rb.add(x,ac,r.astype(np.float32),nx,p==1);x,mi=nx,nmi;rewards.extend(r)
    if rb.n>=256:
     for _ in range(updates):loss.append(a.update(rb))
  if epoch==1 or epoch%2==0 or epoch==epochs:
   v=evaluate(CAL,a,kind,seed);t=evaluate(cold,a,kind,seed,noises=[1701]);vs=summary(v);ts=summary(t);gap=float(np.maximum(v.D_min.to_numpy()-cb.D_min.to_numpy(),0).sum()+np.maximum(t.D_min.to_numpy()-tb.D_min.to_numpy(),0).sum());score=relative_cost(vs,vr)+relative_cost(ts,cr);key=(gap,score)
   if keybest is None or key<keybest:keybest=key;best=copy.deepcopy(a.checkpoint());torch.save(best,OUT/f'{kind}_{seed}.pt')
   hist.append(dict(epoch=epoch,updates=a.updates,transitions=epoch*len(TRAIN)*2,train_unique=len(TRAIN),reward=np.mean(rewards),loss=np.mean(loss),cal_D=vs.D_min,cal_J=relative_cost(vs,vr),cold_D=ts.D_min,selection_gap=gap,selection_cost=score,selected_updates=best['updates']));pd.DataFrame(hist).to_csv(OUT/f'train_{kind}_{seed}.csv',index=False);print(kind,seed,epoch,a.updates,key,'best',keybest,flush=True)
 return best

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11);p.add_argument('--kind',choices=['forecast','reactive'],default='forecast');p.add_argument('--epochs',type=int,default=12);p.add_argument('--updates',type=int,default=32);a=p.parse_args();fit(a.seed,a.kind,a.epochs,a.updates)
