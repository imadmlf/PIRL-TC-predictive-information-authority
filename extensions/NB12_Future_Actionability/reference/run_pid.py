"""Aalborg PID-only chapter campaign. New representation/direct training and source-informed gates.
No independent TEST scores, no PI agents. Prior PID agents are reused with explicit provenance.
"""
import argparse, copy
import train as tr
from train import *
from enhancement import hold,load_agent
from scipy.special import expit
CFG=CONFIG['PID']; SCALES=[.5,.75,1.,1.25,1.5]
class AE(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(20,64),nn.ReLU(),nn.Linear(64,4));self.dec=nn.Sequential(nn.Linear(4,64),nn.ReLU(),nn.Linear(64,20))
 def forward(self,b,f):return self.enc(f)
class CSFR(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(37,96),nn.LayerNorm(96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,4));self.voi=nn.Sequential(nn.Linear(21,64),nn.ReLU(),nn.Linear(64,1));self.cls=nn.Sequential(nn.Linear(21,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,b,f):return self.enc(torch.cat([b,f],1))
 def heads(self,b,z):h=torch.cat([b,z],1);return self.voi(h),self.cls(h)
class Hybrid(nn.Module):
 def __init__(self,cs):super().__init__();self.cs=cs
 def forward(self,b,f):
  x=torch.cat([b,f],1); sem=torch.stack([m(x) for m in tr.SEM]).mean(0);return torch.cat([self.cs(b,f),sem],1)
def load_sem(seed):
 tr.SEM=[]
 for j in range(2):
  m=nn.Sequential(nn.Linear(37,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,6));m.load_state_dict(torch.load(CK/f'PID_semantic_predictor_s{seed}_{j}.pt',weights_only=True));tr.SEM.append(m.eval())
def load_head(seed):
 m=nn.Sequential(nn.Linear(39,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3));m.load_state_dict(torch.load(CK/f'PID_smooth_head_s{seed}.pt',weights_only=True))
 class Wrap(nn.Module):
  def forward(self,x):p=m(x);return torch.stack([p[:,0],p[:,1],torch.sigmoid(p[:,2])],1)
 return Wrap().eval()
def representation(seed,react,forecast,epochs=24):
 rng=np.random.default_rng(seed+91);torch.manual_seed(seed+91);xs=[];ys=[]
 for _ in range(8):
  s=Env(rng.choice(TRAIN.start.to_numpy(),64),CFG,int(rng.integers(1,2**31-1)))
  for k in range(24):
   ar=react.act(s.obs('reactive')).ravel();af=forecast.act(s.obs('forecast')).ravel();c=np.stack([s.rollout_cost(np.stack([ar,af]),m) for m in SCALES]).mean(0);v=c[0]-c[1];xs.append(s.obs('forecast'));ys.append(v);s.step(np.clip(ar+rng.normal(0,.15,s.n),-1,1))
 X=torch.tensor(np.concatenate(xs));Y=torch.tensor(np.concatenate(ys),dtype=torch.float32)[:,None];C=(Y>0).float();ym=Y.mean();ystd=Y.std().clamp_min(1e-6);Y=(Y-ym)/ystd;ae=AE();cs=CSFR();logs=[]
 for name,net in [('AE',ae),('CSFR',cs)]:
  opt=torch.optim.AdamW(net.parameters(),lr=.001)
  for e in range(epochs):
   losses=[]
   for ix in torch.randperm(len(X)).split(256):
    b,f=X[ix,:17],X[ix,17:];z=net(b,f)
    if name=='AE':loss=nn.functional.mse_loss(net.dec(z),f)+1e-4*z.square().mean()
    else:
     v,l=net.heads(b,z);loss=.55*nn.functional.smooth_l1_loss(v,Y[ix])+.4*nn.functional.binary_cross_entropy_with_logits(l,C[ix])+.05*z.square().mean()
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();losses.append(float(loss.detach()))
   logs.append(dict(model=name,epoch=e+1,loss=np.mean(losses)))
  torch.save({'state':net.state_dict(),'seed':seed,'ym':float(ym),'ystd':float(ystd),'train_examples':len(X)},CK/f'PID_{name}_encoder_s{seed}.pt')
 pd.DataFrame(logs).to_csv(OUT/f'representation_s{seed}.csv',index=False);tr.REP.update(ae=ae.eval(),csfr=cs.eval(),hybrid=Hybrid(cs).eval());return ae,cs

def gate_run(ep,seed,method,agents,head):
 rows=[]
 for noise in NOISE:
  s=Env(ep.start.to_numpy(),CFG,noise);active=[];prospective=[]
  for k in range(24):
   ar=agents['reactive'].act(s.obs('reactive')).ravel();af=agents['forecast'].act(s.obs('forecast')).ravel();zero=np.zeros(s.n)
   if method.startswith('hold'):
    v=hold(s,agents['forecast'] if method=='hold_actor' else None);r,_=req(s.t,s.I,s.d,*CFG[:3]);a=(v-r)/30
   elif method=='oracle_grid':
    # Privileged historical exogenous future, never a deployable policy. Same segment and split only.
    fc=A['forecast'][s.idx].copy(); ids=s.idx[:,None]+np.arange(H);ids=np.minimum(ids,len(A['t'])-1);valid=(A['seg'][ids]==A['seg'][s.idx,None])&(A['split'][ids]==A['split'][s.idx,None]);actual=np.where(valid[:,:,None],A['x'][ids],fc);old=A['forecast'][s.idx].copy();A['forecast'][s.idx]=actual
    grid=np.stack([zero,*[np.full(s.n,i) for i in [-1,-.5,.5,1]]]);costs=s.rollout_cost(grid);a=grid[costs.argmin(0),np.arange(s.n)];A['forecast'][s.idx]=old
   else:
    if method=='csfr_voi':af=agents['csfr'].act(s.obs('csfr')).ravel()
    if method in ['hybrid_actionability','hybrid_smooth']:af=agents['hybrid'].act(s.obs('hybrid')).ravel()
    costs=np.stack([s.rollout_cost(np.stack([zero,ar,af]),m) for m in SCALES]);g0=costs[:,0]-costs[:,2];gr=costs[:,1]-costs[:,2];v=g0.mean(0);voi=gr.mean(0)
    if method=='adaptive_authority':
     q=np.clip(.7*np.maximum(20-(s.semantic(False)[:,1]*3+22),0),0,1);a=af*(.25+.75*q)*expit(5*v)
    elif method=='uncertainty_gate':a=af*((np.quantile(g0,.1,axis=0)>0)&(np.ptp(g0,axis=0)<=.4))
    elif method in ['voi_gate','csfr_voi']:a=np.where(voi>0,af,ar)
    elif method in ['actionability_gate','hybrid_actionability']:a=af*(v>0)
    elif method in ['smooth_gate','hybrid_smooth']:a=af*expit(5*v)
    elif method=='model_grid':
     grid=np.stack([zero,*[np.full(s.n,i) for i in [-1,-.5,.5,1]]]);c=np.stack([s.rollout_cost(grid,m) for m in SCALES]).mean(0);a=grid[c.argmin(0),np.arange(s.n)]
    elif method=='learned_smooth':
     with torch.no_grad():p=head(torch.from_numpy(np.column_stack([s.obs('forecast'),ar,af]).astype('float32'))).numpy()
     a=ar+expit(p[:,0])*p[:,2]*np.clip(np.tanh(p[:,1])-ar,-.35,.35)
    else:raise ValueError(method)
    prospective.append(voi)
   active.append(np.abs(a)>1e-6);s.step(a)
  z=pd.DataFrame(dict(date=ep.date.to_numpy(),start=ep.start.to_numpy(),noise=noise,**s.metrics()));z['active_rate']=np.mean(active,axis=0);z['local_VoI_mean']=np.mean(prospective,axis=0) if prospective else np.nan;rows.append(z)
 return pd.concat(rows,ignore_index=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=SEEDS);p.add_argument('--updates',type=int,default=1800);p.add_argument('--fresh-core',action='store_true');args=p.parse_args();seed=args.seed;agents={}
 if args.fresh_core:tr.train_semantic('PID',seed)
 else:load_sem(seed)
 for m in ['reactive','forecast','gains','semantic','oracle']:
  agents[m]=tr.train('PID',m,seed,args.updates) if args.fresh_core else load_agent('PID',m,seed)
 head=tr.train_head('PID',seed,agents['reactive'],agents['forecast']) if args.fresh_core else load_head(seed)
 representation(seed,agents['reactive'],agents['forecast'])
 for m in ['direct_reactive','direct_forecast','ae','csfr','hybrid']:
  agents[m]=tr.train('PID',m,seed,args.updates)
 rows=[]
 for part,ep in [('calibration',CAL),('evaluation',EV)]:
  for m in ['normal','matched','reactive','forecast','gains','semantic','oracle','direct_reactive','direct_forecast','ae','csfr','hybrid','adaptive_authority','oracle_grid','uncertainty_gate','voi_gate','csfr_voi','actionability_gate','hybrid_actionability','model_grid','smooth_gate','hybrid_smooth','learned_smooth','hold_actor','hold_no_actor']:
   z=run_policy(ep,CFG,seed,m,agents.get(m)) if m in ['normal','matched',*agents] else gate_run(ep,seed,m,agents,head);z['method']=m;z['seed']=seed;z['partition']=part;rows.append(z)
   print('EVAL',seed,part,m,flush=True)
 pd.concat(rows,ignore_index=True).to_csv(OUT/f'episodes_s{seed}.csv',index=False);print('DONE',seed,flush=True)
if __name__=='__main__':main()
