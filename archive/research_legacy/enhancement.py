"""Fresh-actor NB11bis-style physically guided predictive hold. Fixed historic parameters, no evaluation tuning."""
from train import *
from scipy.special import expit

def pid_target(t,I,d,cfg,target):
    kp,ki,kd,tau=cfg;e=target-t;q=np.clip(I+e/12,-10,10);raw=kp*e+ki*q+kd*d;q=np.where(((raw>100)&(e>0))|((raw<0)&(e<0)),I,q);return np.clip(kp*e+ki*q+kd*d,0,100),q

def hold(s,actor,ew=.7,mw=5.,margin=.6,guard=.8,soft=.03,prep_target=22.5,pen=500.):
    kp,ki,kd,tau=s.cfg;rho=tau/(tau+5);r0,_=req(s.t,s.I,s.d,kp,ki,kd);x0=A['x'][s.idx];fc=A['forecast'][s.idx].copy();fc[:,0]=x0
    if s.k<0:
        t=s.t.copy();u=s.u.copy();I=s.I.copy();d=s.d.copy();mi=t.copy();ma=t.copy()
        for h in range(H):
            x=fc[:,h];r,I=req(t,I,d,kp,ki,kd);u=actuator(u,r,x);tn=thermal(t,x,u,A['coeff'][0]);d=rho*d+(1-rho)*(t-tn)/DT;t=tn;mi=np.minimum(mi,t);ma=np.maximum(ma,t)
        risk=expit((21.5-mi)/.2)*expit((23.5-ma)/.2);v,_=pid_target(s.t,s.I,s.d,s.cfg,22+risk);return v
    ar=actor.act(s.obs('forecast')).reshape(-1) if actor is not None else np.zeros(s.n);lo=np.maximum(0,s.u-15);hi=np.minimum(100,s.u+15);r=np.vstack([lo+(hi-lo)*q for q in np.linspace(0,1,9)]+[np.clip(r0+30*ar,lo,hi),np.clip(r0,lo,hi),s.u]);n=s.n
    # original NB11bis: held commands for 6 steps; matched PID continuation reference; uncertainty in heat transfer.
    vals=[];vls=[];mins=[]
    for scale in [.75,1.,1.25]:
        co=A['coeff'][0].copy();co[2]*=scale;t=np.broadcast_to(s.t,(len(r),n)).copy();u=np.broadcast_to(s.u,t.shape).copy();bt=s.t.copy();bu=s.u.copy();bi=s.I.copy();bd=s.d.copy();mi=bt.copy();c=np.zeros_like(t);viol=np.zeros_like(t)
        for h in range(H):
            x=fc[:,h];bp,bi=req(bt,bi,bd,kp,ki,kd);bu=actuator(bu,bp,x);btn=thermal(bt,x,bu,co);bd=rho*bd+(1-rho)*(bt-btn)/DT;bt=btn;mi=np.minimum(mi,bt);un=actuator(u,r,x);tn=thermal(t,x,un,co);elapsed=np.clip((s.k+h)/12,0,1);c+=np.abs(tn-22)+ew*(un/100)**2+mw*elapsed*np.abs(un-u)/15;viol+=np.maximum(np.minimum(bt,20+margin)-tn,0)+np.maximum(tn-np.maximum(bt,24-margin),0);t,u=tn,un
        vals.append(c);vls.append(viol);mins.append(mi)
    C=np.mean(vals,axis=0)+.2*np.std(vals,axis=0)+pen*np.max(vls,axis=0);p=np.exp(-(C-C.min(0))/soft);p/=p.sum(0);v=(p*r).sum(0);applied=actuator(s.u,r0,x0);g=expit((np.min(mins,axis=0)-20-guard)/.1);return np.where(v<applied,applied+g*(v-applied),v)

def load_agent(branch,mode,seed):
    ck=torch.load(CK/f'{branch}_{mode}_s{seed}.pt',weights_only=False);model=TD3(ck['dim'],ck['actdim']);model.restore(ck);return model

