from pathlib import Path
import numpy as np, pandas as pd
from itertools import product
DT=5/60; PRE=POST=12; NOISE=(1701,1702,1703)
ROOT=Path(__file__).resolve().parent.parent

def load():
    paths=[ROOT,ROOT/'data',ROOT.parent,ROOT/'engine/data',ROOT.parent/'engine/data']
    p=next(p for p in paths if (p/'mono_D.npz').exists())
    a=dict(np.load(p/'mono_D.npz',allow_pickle=False));e=pd.read_csv(p/'episodes_D.csv')
    days=sorted(e[e.split=='validation'].date.unique());half=len(days)//2
    e['partition']=np.where(e.split=='train','train',np.where(e.split=='validation',np.where(e.date.isin(days[:half]),'calibration','evaluation'),'TEST_CLOSED'))
    return a,e

def thermal(t,x,u,c):
    return t+c[0]*(x[...,0]-t)+c[1]*(x[...,5]-t)*(.3+.7*x[...,7]/100)+c[2]*np.maximum(x[...,6]-t,0)*u/100+c[3]*x[...,1]+c[4]*x[...,2]/1000+c[5]*x[...,3]/1000+c[6]*x[...,4]/1000+c[7]*x[...,8]*(x[...,0]-t)+c[8]*x[...,9]+c[9]

def evaluate(a,ep,params,lead):
    starts=np.tile(ep.start.to_numpy(int),len(NOISE)); days=np.tile(ep.date.to_numpy(),len(NOISE))
    noise=np.concatenate([np.vstack([np.random.default_rng((int(seed)*100003+int(i))%(2**32)).normal(size=24)*a['sigma'][0] for i in ep.start]).T for seed in NOISE],axis=1)
    counts=pd.Series(days).value_counts();weights=np.array([1/(len(counts)*counts[d]) for d in days]);
    p=np.array(params,dtype=float);kp,ki,kd,tau=p.T[:,:,None];rho=tau/(tau+5)
    t=np.broadcast_to(a['t'][starts-12],(len(p),len(starts))).copy();u=np.broadcast_to(a['u'][starts-12],t.shape).copy();integ=np.zeros_like(t);d=np.zeros_like(t);prev=t.copy()
    iae=np.zeros_like(t);energy=np.zeros_like(t);mob=np.zeros_like(t);safe=np.zeros_like(t);out=np.zeros_like(t);full=np.zeros_like(t);hi=np.zeros_like(t);lo=np.zeros_like(t)
    for k in range(-12,12):
        idx=starts+k;x=a['x'][idx];e=22-t;d=rho*d+(1-rho)*(prev-t)/DT;prev=t.copy()
        nxt=np.clip(integ+e/12,-10,10);raw=kp*e+ki*nxt+kd*d
        nxt=np.where(((raw>100)&(e>0))|((raw<0)&(e<0)),integ,nxt)
        req=np.clip(kp*e+ki*nxt+kd*d,0,100)
        if k>=-lead//5:integ=nxt
        else:req=np.broadcast_to(a['u'][idx],t.shape)
        old=u;u=np.where(x[...,8]>.5,0,np.clip(np.clip(req,u-15,u+15),0,100));t=thermal(t,x,u,a['coeff'][0])+noise[k+12];full+=(u/100)**2*DT
        if k>=0:
            iae+=abs(t-22)*DT;energy+=(u/100)**2*DT;mob+=k*DT*abs(u-old);safe+=np.maximum(18-t,0)+np.maximum(t-32,0);out+=5*((t<20)|(t>24));hi+=5*(t>24);lo+=5*(t<20)
    metrics=np.stack([x@weights for x in [iae,energy,mob,safe,out,full,hi,lo]],axis=1)
    df=pd.DataFrame(p,columns=['Kp','Ki','Kd','tau_min']);df['lead_min']=lead
    for i,c in enumerate(['IAE','Energy_proxy','IAVU_timeweighted','Safety_violation_sum','D_min','Energy_proxy_full','above24_min','below20_min']):df[c]=metrics[:,i]
    return df

def cost(d,ref):
    d=d.copy();d['J']=d.IAE/ref.IAE+.25*d.Energy_proxy/ref.Energy_proxy+.25*d.IAVU_timeweighted/ref.IAVU_timeweighted+2*(1+d.Safety_violation_sum)/(1+ref.Safety_violation_sum);d['TCI_pct']=100*(1-d.D_min/ref.D_min);return d

