import numpy as np, torch, copy
from torch import nn
from torch.nn import functional as F
def mlp(din,dout,width=96):
    return nn.Sequential(nn.Linear(din,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,dout))

class TD3:
    def __init__(self,dim,actdim=1,lr=3e-4):
        self.alg='TD3';self.dim=dim;self.actdim=actdim;self.updates=0
        self.actor=nn.Sequential(*list(mlp(dim,actdim).children()),nn.Tanh())
        nn.init.zeros_(self.actor[-2].weight);nn.init.zeros_(self.actor[-2].bias)
        self.at=copy.deepcopy(self.actor)
        self.q1=mlp(dim+actdim,1);self.q2=mlp(dim+actdim,1)
        self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=lr)
        self.opt_q=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=lr)
    def act(self,x,stochastic=False):
        with torch.no_grad():v=self.actor(torch.from_numpy(np.asarray(x,dtype=np.float32))).numpy()
        if stochastic:v+=np.random.normal(0,.20,size=v.shape)
        return np.clip(v,-1,1).astype(np.float32)
    def update(self,replay):
        s,a,r,ns,d=replay.sample();self.updates+=1
        with torch.no_grad():
            na=(self.at(ns)+(torch.randn_like(a)*.2).clamp(-.5,.5)).clamp(-1,1)
            y=r+.99*(1-d)*torch.minimum(self.t1(torch.cat([ns,na],1)),self.t2(torch.cat([ns,na],1)))
        q1=self.q1(torch.cat([s,a],1));q2=self.q2(torch.cat([s,a],1));loss=F.mse_loss(q1,y)+F.mse_loss(q2,y)
        self.opt_q.zero_grad();loss.backward();self.opt_q.step()
        if self.updates%2==0:
            aloss=-self.q1(torch.cat([s,self.actor(s)],1)).mean()
            self.opt_a.zero_grad();aloss.backward();self.opt_a.step()
            with torch.no_grad():
                for tar,net in [(self.at,self.actor),(self.t1,self.q1),(self.t2,self.q2)]:
                    for p,q in zip(tar.parameters(),net.parameters()):p.mul_(.995).add_(q,alpha=.005)
        return float(loss.detach())
    def checkpoint(self):
        return dict(algo=self.alg,dim=self.dim,actdim=self.actdim,updates=self.updates,**{k:getattr(self,k).state_dict() for k in ['actor','at','q1','q2','t1','t2','opt_a','opt_q']})
    def restore(self,ck):
        for k in ['actor','at','q1','q2','t1','t2','opt_a','opt_q']:getattr(self,k).load_state_dict(ck[k]);
        self.updates=ck['updates']
