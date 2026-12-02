"""Fresh residual SAC and PPO around the PID. Exploratory equal 1,800 gradient updates; unequal environment sample counts logged."""
from train import *
from td3 import mlp
from torch.nn import functional as F
from scipy.special import expit
import copy
CFG=CONFIG['PID']
class SAC:
 def __init__(self):
  self.actor=mlp(37,2); self.q1=mlp(38,1);self.q2=mlp(38,1);self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2);self.oa=torch.optim.Adam(self.actor.parameters(),lr=3e-4);self.oq=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=3e-4);self.logalpha=torch.tensor(-2.,requires_grad=True);self.ot=torch.optim.Adam([self.logalpha],lr=3e-4)
 def sample(self,x):
  m,l=self.actor(x).chunk(2,1);l=l.clamp(-5,1);d=torch.distributions.Normal(m,l.exp());z=d.rsample();a=z.tanh();lp=d.log_prob(z)-2*(np.log(2)-z-F.softplus(-2*z));return a,lp.sum(1,keepdim=True)
 def act(self,x):
  with torch.no_grad():return self.actor(torch.tensor(x,dtype=torch.float32))[:,:1].tanh().numpy()
 def update(self,rb):
  x,a,r,n,d=rb.sample();alpha=self.logalpha.exp().detach()
  with torch.no_grad():na,nlp=self.sample(n);z=torch.cat([n,na],1);y=r+.99*(1-d)*(torch.minimum(self.t1(z),self.t2(z))-alpha*nlp)
  z=torch.cat([x,a],1);loss=F.mse_loss(self.q1(z),y)+F.mse_loss(self.q2(z),y);self.oq.zero_grad();loss.backward();self.oq.step();a,lp=self.sample(x);z=torch.cat([x,a],1);al=(alpha*lp-torch.minimum(self.q1(z),self.q2(z))).mean();self.oa.zero_grad();al.backward();self.oa.step();tl=-(self.logalpha*(lp.detach()-1)).mean();self.ot.zero_grad();tl.backward();self.ot.step()
  with torch.no_grad():
   for target,model in [(self.t1,self.q1),(self.t2,self.q2)]:
    for p,q in zip(target.parameters(),model.parameters()):p.mul_(.995).add_(q,alpha=.005)
  return float(loss.detach())
 def state(self):return {k:getattr(self,k).state_dict() for k in ['actor','q1','q2','t1','t2','oa','oq','ot']}|{'logalpha':self.logalpha.detach()}
 def restore(self,s):
  for k in ['actor','q1','q2','t1','t2','oa','oq','ot']:getattr(self,k).load_state_dict(s[k]);
  self.logalpha.data.copy_(s['logalpha'])
class PPO:
 def __init__(self):
  self.actor=mlp(37,1);self.v=mlp(37,1);self.logstd=nn.Parameter(torch.tensor([-.5]));self.opt=torch.optim.Adam(list(self.actor.parameters())+list(self.v.parameters())+[self.logstd],lr=3e-4)
 def act(self,x):
  with torch.no_grad():return self.actor(torch.tensor(x,dtype=torch.float32)).tanh().numpy()
 def dist(self,x):return torch.distributions.Normal(self.actor(x),self.logstd.exp().clamp(.05,2))
 def state(self):return {'actor':self.actor.state_dict(),'v':self.v.state_dict(),'logstd':self.logstd.detach(),'opt':self.opt.state_dict()}
 def restore(self,s):self.actor.load_state_dict(s['actor']);self.v.load_state_dict(s['v']);self.logstd.data.copy_(s['logstd']);self.opt.load_state_dict(s['opt'])
 def roll(self,s,kind):
  xs=[];zs=[];ls=[];vs=[];rs=[]
  for k in range(24):
   x=torch.tensor(s.obs(kind));
   with torch.no_grad():d=self.dist(x);z=d.sample();l=d.log_prob(z);v=self.v(x)
   r=s.step(z.tanh().numpy());xs.append(x);zs.append(z);ls.append(l);vs.append(v);rs.append(torch.tensor(r)[:,None])
  v=torch.stack(vs);r=torch.stack(rs);adv=torch.zeros_like(r);g=torch.zeros_like(r[0]);n=torch.zeros_like(g)
  for k in reversed(range(24)):g=r[k]+.99*n-v[k]+.99*.95*g;adv[k]=g;n=v[k]
  ret=adv+v;adv=(adv-adv.mean())/(adv.std()+1e-8);return [torch.cat(xs),torch.cat(zs),torch.cat(ls),adv.flatten(0,1),ret.flatten(0,1)]
 def update(self,roll,ix):
  x,z,old,a,ret=[y[ix] for y in roll];d=self.dist(x);ratio=(d.log_prob(z)-old).exp();loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()+.5*F.mse_loss(self.v(x),ret)-.01*d.entropy().mean();self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(self.actor.parameters())+list(self.v.parameters())+[self.logstd],.5);self.opt.step();return float(loss.detach())
def fit(alg,kind,seed,updates):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=SAC() if alg=='SAC' else PPO();rb=Replay(37,1,seed);ref=evaluate(A,CAL,[CFG],0).iloc[0];count=0;steps=0;logs=[];best=None;keybest=None
 while count<updates:
  s=Env(rng.choice(TRAIN.start.to_numpy(),64),CFG,int(rng.integers(1,2**31-1)))
  if alg=='PPO':
   roll=m.roll(s,kind);steps+=1536
   for e in range(4):
    for ix in torch.randperm(1536).split(256):
     if count>=updates:break
     loss=m.update(roll,ix);count+=1
  else:
   for k in range(24):
    x=s.obs(kind)
    with torch.no_grad():a=m.sample(torch.tensor(x))[0].numpy()
    r=s.step(a);nx=np.zeros_like(x) if k==23 else s.obs(kind);rb.add(x,a,r,nx,k==23);steps+=64
    if rb.n>=256 and count<updates:loss=m.update(rb);count+=1
  if count>=updates or not logs or count//240>logs[-1]['updates']//240:
   z=aggregate(run_policy(CAL,CFG,seed,kind,m,noise_seeds=[1701]),ref);logs.append(dict(updates=count,env_transitions=steps,loss=loss,**z));key=(z['D_min'],z['J']);
   if keybest is None or key<keybest:keybest=key;best=copy.deepcopy(m.state());selected=count
 m.restore(best);torch.save(dict(algo=alg,kind=kind,seed=seed,selected_updates=selected,config=CFG,state=best),CK/f'PID_{alg}_{kind}_s{seed}.pt');pd.DataFrame(logs).to_csv(OUT/f'train_PID_{alg}_{kind}_{seed}.csv',index=False);print('TRAINED',alg,kind,seed,count,selected,keybest,flush=True);return m

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=1800);a=p.parse_args();rows=[]
 for alg in ['SAC','PPO']:
  for kind in ['reactive','forecast']:
   m=fit(alg,kind,a.seed,a.updates)
   for part,ep in [('calibration',CAL),('evaluation',EV)]:
    z=run_policy(ep,CFG,a.seed,kind,m);z['method']=f'{alg.lower()}_{kind}';z['seed']=a.seed;z['partition']=part;rows.append(z)
 pd.concat(rows,ignore_index=True).to_csv(OUT/f'extra_episodes_s{a.seed}.csv',index=False)
if __name__=='__main__':main()
