"""PID-only TD3 training, Room D calibrated simulation. No TEST episodes used."""
import os,sys, argparse, time, copy
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from td3 import TD3
from physics_reference import load,thermal,evaluate,cost,DT
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'results'; CK=ROOT/'checkpoints'
torch.set_num_threads(1)
A,E=load(); TRAIN=E[E.partition=='train']; CAL=E[E.partition=='calibration']; EV=E[E.partition=='evaluation']; assert (len(TRAIN),len(CAL),len(EV))==(951,216,226)
CONFIG={'PID':(800.,5.,.5,30.)}
SEEDS=[11,23]; NOISE=[1701,1702,1703]; H=6
SEM=None
REP={}

def req(t,I,d,kp,ki,kd):
    e=22-t; q=np.clip(I+e/12,-10,10); raw=kp*e+ki*q+kd*d
    q=np.where(((raw>100)&(e>0))|((raw<0)&(e<0)),I,q)
    return np.clip(kp*e+ki*q+kd*d,0,100),q

def actuator(u,r,x):return np.where(x[...,8]>.5,0,np.clip(np.clip(r,u-15,u+15),0,100))

def dist(t):return np.maximum(20-t,0)+np.maximum(t-24,0)
class Env:
    def __init__(self,starts,cfg,noise_seed,lead=60):
        self.starts=np.asarray(starts,int);self.n=len(starts);self.cfg=cfg;self.k=-12;self.idx=self.starts-12;self.t=A['t'][self.idx].copy();self.u=A['u'][self.idx].copy();self.I=np.zeros(self.n);self.d=np.zeros(self.n);self.delta=np.zeros(self.n);self.lead=lead
        self.noise=np.vstack([np.random.default_rng((int(noise_seed)*100003+int(i))%(2**32)).normal(size=24)*A['sigma'][0] for i in starts]).T
        self.ts=[];self.us=[];self.gates=[];self.gains=[]
    def base(self):
        x=A['x'][self.idx]; z=(x-A['mean'])/A['std'];return np.column_stack([(self.t-22)/3,self.u/100,self.I/10,self.delta,np.full(self.n,self.k/12),np.ones(self.n),z,self.d/3]).astype('float32')
    def obs(self,kind):
        b=self.base();f=A['forecast'][self.idx]; avg=(f.mean(1)-A['mean'])/A['std'];trend=(f[:,-1]-f[:,0])/A['std']; fut=np.column_stack([avg,trend]).astype('float32'); 
        if kind in ('ae','csfr','hybrid'):
            with torch.no_grad():
                xb=torch.from_numpy(b); xf=torch.from_numpy(fut); z=REP[kind](xb,xf).numpy()
            fut=np.pad(z,((0,0),(0,20-z.shape[1])))
        if kind in ('semantic','oracle'):
            if kind=='oracle': v=self.semantic(True)
            else:
                with torch.no_grad():v=np.mean([m(torch.from_numpy(np.column_stack([b,fut]))).numpy() for m in SEM],axis=0)
            fut=np.pad(v,((0,0),(0,20-v.shape[1])))
        return np.column_stack([b,np.zeros_like(fut) if kind=='reactive' else fut]).astype('float32')
    def semantic(self,oracle=False):
        t=self.t.copy();u=self.u.copy();I=self.I.copy();d=self.d.copy();kp,ki,kd,tau=self.cfg;rho=tau/(tau+5);tr=[]
        for h in range(H):
            ids=np.minimum(self.idx+h,len(A['t'])-1);valid=(A['seg'][ids]==A['seg'][self.idx]) & (A['split'][ids]==A['split'][self.idx]);x=np.where(valid[:,None],A['x'][ids],A['forecast'][self.idx,h]) if oracle else A['forecast'][self.idx,h];r,I=req(t,I,d,kp,ki,kd);u=actuator(u,r,x);tn=thermal(t,x,u,A['coeff'][0]);d=rho*d+(1-rho)*(t-tn)/DT;t=tn;tr.append(t.copy())
        tr=np.stack(tr,axis=1);return np.column_stack([(tr.mean(1)-22)/3,(tr.min(1)-22)/3,(tr.max(1)-22)/3,dist(tr).max(1),((tr<20)|(tr>24)).mean(1),(tr[:,-1]-self.t)]).astype('float32')
    def step(self,act=None,kind='residual',authority=1.):
        kp,ki,kd,tau=self.cfg; x=A['x'][self.idx];old=self.t.copy();u0=self.u.copy()
        if kind=='gains' and act is not None:
            kp=kp*np.exp(np.log(4)*act[:,0]);ki=ki*np.exp(np.log(4)*act[:,1]);kd=np.maximum(.05,kd*np.exp(np.log(80)*act[:,2])) if kd>0 else 0.
        r,I=req(self.t,self.I,self.d,kp,ki,kd)
        if act is not None and kind=='residual':r=r+30*np.asarray(act).reshape(-1)*authority
        if act is not None and kind=='direct':r=self.u+15*np.asarray(act).reshape(-1); I=np.zeros_like(I)
        on=self.k>=-self.lead//5;self.I=I if on else self.I;r=r if on else A['u'][self.idx];self.u=actuator(self.u,r,x);self.t=thermal(self.t,x,self.u,A['coeff'][0])+self.noise[self.k+12];self.delta=self.t-old;rho=tau/(tau+5);self.d=rho*self.d+(1-rho)*(old-self.t)/DT
        self.ts.append(self.t.copy());self.us.append(self.u.copy());self.gains.append(np.broadcast_arrays(kp+np.zeros(self.n),ki+np.zeros(self.n),kd+np.zeros(self.n)))
        out=(self.t<20)|(self.t>24)
        # Original Room D comfort reward, with mild session and preparation energy and mobility penalties (same for both branches).
        r=np.where(self.k>=0,-5*out-.55*dist(self.t)-.04*abs(self.t-22),-.2*dist(self.t))-.025*(self.u/100)**2-.002*abs(self.u-u0)
        self.k+=1;self.idx+=1;return r.astype('float32')
    def metrics(self):
        t=np.array(self.ts)[12:];u=np.array(self.us)[12:];delta=np.diff(u,axis=0,prepend=u[:1]);return dict(IAE=abs(t-22).sum(0)*DT,Energy_proxy=((u/100)**2).sum(0)*DT,IAVU_timeweighted=(np.arange(12)[:,None]*DT*abs(delta)).sum(0),Safety_violation_sum=(np.maximum(18-t,0)+np.maximum(t-32,0)).sum(0),D_min=5*((t<20)|(t>24)).sum(0),Energy_proxy_full=((np.array(self.us)/100)**2).sum(0)*DT,above24_min=5*(t>24).sum(0),below20_min=5*(t<20).sum(0))
    def rollout_cost(self,acts,scale=1.,other=None):
        # first-step residual, then same P(I/D) continuation. Causal stored forecast only.
        acts=np.asarray(acts);n=acts.shape[0]; t=np.broadcast_to(self.t,(n,self.n)).copy();u=np.broadcast_to(self.u,t.shape).copy();I=np.broadcast_to(self.I,t.shape).copy();d=np.broadcast_to(self.d,t.shape).copy();kp,ki,kd,tau=self.cfg;rho=tau/(tau+5);co=A['coeff'][0].copy();co[2]*=scale;J=np.zeros_like(t);F=A['forecast'][self.idx]
        for h in range(H):
            x=F[:,h];r,I=req(t,I,d,kp,ki,kd);un=actuator(u,r+30*acts if h==0 else r,x);tn=thermal(t,x,un,co);outside=(tn<20)|(tn>24);J+=np.where(self.k+h>=0,5*outside+.55*dist(tn)+.04*abs(tn-22),.2*dist(tn))+.025*(un/100)**2+.002*abs(un-u);d=rho*d+(1-rho)*(t-tn)/DT;t=tn;u=un
        return J
class Replay:
    def __init__(self,dim,ad,seed):
        self.rng=np.random.default_rng(seed);self.arr=[np.zeros((100000,d),np.float32) for d in [dim,ad,1,dim,1]];self.n=0;self.pos=0
    def add(self,s,a,r,ns,d):
        ix=(self.pos+np.arange(len(s)))%len(self.arr[0]);self.pos=(self.pos+len(s))%len(self.arr[0]);self.n=min(len(self.arr[0]),self.n+len(s));
        for x,v in zip(self.arr,[s,a,r[:,None],ns,np.full((len(s),1),d)]):x[ix]=v
    def sample(self):
        ix=self.rng.integers(self.n,size=256);return tuple(torch.from_numpy(x[ix]) for x in self.arr)

def aggregate(df,ref):
    z=df.groupby('date').mean(numeric_only=True).mean();return dict(**z.to_dict(),J=z.IAE/ref.IAE+.25*z.Energy_proxy/ref.Energy_proxy+.25*z.IAVU_timeweighted/ref.IAVU_timeweighted+2*(1+z.Safety_violation_sum)/(1+ref.Safety_violation_sum))

def run_policy(ep,cfg,seed,mode,agent=None,react=None,head=None,noise_seeds=NOISE):
    rows=[]
    for noise in noise_seeds:
        s=Env(ep.start.to_numpy(),cfg,noise,lead=0 if mode=='normal' else 60); active=[]
        for k in range(24):
            if agent is None: s.step();continue
            kind=mode.removeprefix('direct_') if mode.startswith('direct_') else mode if mode in ('reactive','semantic','oracle','ae','csfr','hybrid') else 'forecast'; a=agent.act(s.obs(kind));
            if mode.startswith('direct_'): s.step(a,'direct');continue
            if mode=='gains': s.step(a,'gains');continue
            af=a.ravel()
            if mode in ('voi','actionability','smooth','learned_smooth','uncertainty'):
                ar=react.act(s.obs('reactive')).ravel();grid=np.stack([ar,af,np.zeros(s.n),*[np.full(s.n,v) for v in [-1,-.75,-.5,-.25,.25,.5,.75,1]]]);
                if mode=='voi': grid=grid[:2]
                if mode=='uncertainty':
                    with torch.no_grad():pred=np.stack([m(torch.from_numpy(s.obs('forecast'))).numpy() for m in SEM]);unc=np.mean(np.std(pred,axis=0),axis=1);af=ar+np.exp(-5*unc)*(af-ar)
                elif mode=='learned_smooth':
                    with torch.no_grad():pred=head(torch.from_numpy(np.column_stack([s.obs('forecast'),ar,af]).astype('float32'))).numpy();p=1/(1+np.exp(-np.clip(pred[:,0],-30,30)));aa=np.tanh(pred[:,1]);g=p*np.clip(pred[:,2],0,1);af=ar+g*np.clip(aa-ar,-.35,.35)
                else:
                    costs=np.stack([s.rollout_cost(grid,m) for m in [.8,1.,1.2]]);score=costs.mean(0)+.4*costs.std(0);score+=.02*abs(grid-ar);best=score.argmin(0);a_best=grid[best,np.arange(s.n)];gain=np.maximum(0,score[0]-score[best,np.arange(s.n)]);g=(gain>.002).astype(float)
                    if mode=='smooth':g=g*gain/(gain+.03);a_best=ar+np.clip(a_best-ar,-.35,.35)
                    af=ar+g*(a_best-ar)
                active.append(np.abs(af-ar)>1e-6)
            s.step(af)
        z=pd.DataFrame(dict(date=ep.date.to_numpy(),start=ep.start.to_numpy(),noise=noise,**s.metrics()));z['active_rate']=np.mean(active,axis=0) if active else 0.;rows.append(z)
    return pd.concat(rows,ignore_index=True)

def train(branch,mode,seed,updates):
    cfg=CONFIG[branch];rng=np.random.default_rng(seed);np.random.seed(seed);torch.manual_seed(seed);dim=37;ad=(3 if cfg[2]>0 else 2) if mode=='gains' else 1;agent=TD3(dim,ad);rb=Replay(dim,ad,seed);log=[];count=0;best=None;bestscore=None
    # fixed budget and common random draws across PI and PID; validation checkpoint selection by comfort then J.
    ref=evaluate(A,CAL,[cfg],0).iloc[0]; val=CAL
    while count<updates:
        starts=rng.choice(TRAIN.start.to_numpy(),64,replace=True);s=Env(starts,cfg,int(rng.integers(1,2**31-1)))
        for k in range(24):
            kind=mode.removeprefix('direct_') if mode.startswith('direct_') else mode if mode in ('reactive','semantic','oracle','ae','csfr','hybrid') else 'forecast';x=s.obs(kind);a=np.clip(agent.act(x)+rng.normal(0,.25,size=(len(x),ad)),-1,1).astype('float32');r=s.step(a,'gains' if mode=='gains' else 'direct' if mode.startswith('direct_') else 'residual');nx=np.zeros_like(x) if k==23 else s.obs(kind);rb.add(x,a,r,nx,k==23)
            if rb.n>=256 and count<updates:loss=agent.update(rb);count+=1
        if count>=updates or len(log)==0 or count//240>log[-1]['updates']//240:
            z=aggregate(run_policy(val,cfg,seed,mode,agent,noise_seeds=[1701]),ref);log.append(dict(updates=count,train_reward=float(r.mean()),critic_loss=loss,**z));key=(z['D_min'],z['J']);
            if bestscore is None or key<bestscore:bestscore=key;best=copy.deepcopy(agent.checkpoint());
    agent.restore(best);torch.save(dict(**best,branch=branch,mode=mode,seed=seed,config=cfg),CK/f'{branch}_{mode}_s{seed}.pt');pd.DataFrame(log).to_csv(OUT/f'train_{branch}_{mode}_{seed}.csv',index=False);print('TRAINED',branch,mode,seed,'updates',count,'selected',agent.updates,'cal',bestscore,flush=True);return agent

def train_semantic(branch,seed):
    global SEM
    rng=np.random.default_rng(seed+44);cfg=CONFIG[branch];xx=[];yy=[]
    for _ in range(8):
        s=Env(rng.choice(TRAIN.start.to_numpy(),64,replace=True),cfg,int(rng.integers(1,2**31-1)))
        for k in range(24):
            xx.append(s.obs('forecast'));yy.append(s.semantic(True));s.step(rng.uniform(-1,1,s.n))
    X=torch.tensor(np.concatenate(xx));Y=torch.tensor(np.concatenate(yy));SEM=[]
    for j in range(2):
        torch.manual_seed(seed+44+j);net=nn.Sequential(nn.Linear(37,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,6));opt=torch.optim.Adam(net.parameters(),lr=.001);ids=torch.randint(len(X),(len(X),));
        for _ in range(12):
            for ix in ids[torch.randperm(len(ids))].split(256):
                loss=nn.functional.mse_loss(net(X[ix]),Y[ix]);opt.zero_grad();loss.backward();opt.step()
        SEM.append(net.eval());torch.save(net.state_dict(),CK/f'{branch}_semantic_predictor_s{seed}_{j}.pt')
    print('SEMANTIC',branch,seed,'train labels',len(X),flush=True)

def train_head(branch,seed,react,forecast):
    rng=np.random.default_rng(seed+90);torch.manual_seed(seed+90);xs=[];ys=[];cfg=CONFIG[branch]
    for batch in range(8):
        s=Env(rng.choice(TRAIN.start.to_numpy(),64,replace=True),cfg,int(rng.integers(1,2**31-1)))
        for k in range(24):
            ar=react.act(s.obs('reactive')).ravel();af=forecast.act(s.obs('forecast')).ravel();grid=np.stack([ar,af,np.zeros(s.n),*[np.full(s.n,v) for v in [-1,-.75,-.5,-.25,.25,.5,.75,1]]]);costs=np.stack([s.rollout_cost(grid,m) for m in [.8,1.,1.2]]);score=costs.mean(0)+.4*costs.std(0)+.02*abs(grid-ar);best=score.argmin(0);gain=np.maximum(0,score[0]-score[best,np.arange(s.n)]);xs.append(np.column_stack([s.obs('forecast'),ar,af]));ys.append(np.column_stack([gain>.002,grid[best,np.arange(s.n)],gain/(gain+.03)]));s.step(np.clip(ar+rng.normal(0,.15,s.n),-1,1))
    x=torch.tensor(np.concatenate(xs),dtype=torch.float32);y=torch.tensor(np.concatenate(ys),dtype=torch.float32);net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3));opt=torch.optim.Adam(net.parameters(),lr=1e-3);log=[]
    for epoch in range(12):
        for ix in torch.randperm(len(x)).split(256):
            p=net(x[ix]);t=y[ix];loss=nn.functional.binary_cross_entropy_with_logits(p[:,0],t[:,0])+nn.functional.mse_loss(torch.tanh(p[:,1]),t[:,1])+nn.functional.mse_loss(torch.sigmoid(p[:,2]),t[:,2]);opt.zero_grad();loss.backward();opt.step()
        log.append(dict(epoch=epoch+1,loss=float(loss.detach())))
    # use sigmoid head 3 at inference, as during training
    class Wrap(nn.Module):
        def __init__(self,n):super().__init__();self.n=n
        def forward(self,x):
            p=self.n(x);return torch.stack([p[:,0],p[:,1],torch.sigmoid(p[:,2])],dim=1)
    torch.save(net.state_dict(),CK/f'{branch}_smooth_head_s{seed}.pt');pd.DataFrame(log).to_csv(OUT/f'head_{branch}_{seed}.csv',index=False);print('HEAD',branch,seed,'labels',len(x),flush=True);return Wrap(net)

