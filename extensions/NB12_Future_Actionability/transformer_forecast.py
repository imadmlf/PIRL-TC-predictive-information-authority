"""Causal sequence-to-tail Transformer; no target or fitting from TEST."""
import numpy as np, torch, pandas as pd
from torch import nn
from hold_core import A, OUT, DEVICE, CAL, TRAIN
MU=A['mean']; SD=A['std']
class TailTransformer(nn.Module):
 def __init__(self):
  super().__init__(); self.proj=nn.Linear(10,32); self.pos=nn.Parameter(torch.zeros(1,12,32)); self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,dropout=.05,batch_first=True),1); self.head=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,30))
 def forward(self,z):
  t=self.enc(self.proj(z)+self.pos);return z[:,-1:,:]+self.head(torch.cat([t[:,-1],t.mean(1)],1)).reshape(-1,3,10)
def inputs(ids):
 ids=np.asarray(ids);j=np.maximum(ids[:,None]+np.arange(-5,1),0);valid=(A['seg'][j]==A['seg'][ids,None])&(A['split'][j]==A['split'][ids,None]);h=np.where(valid[:,:,None],A['x'][j],A['x'][ids,None]); f=A['forecast'][ids].copy(); f[:,0]=A['x'][ids];return ((np.concatenate([h,f],1)-MU)/SD).astype('float32')
def valid_ids(ids):
 ids=np.asarray(ids);j=np.minimum(ids[:,None]+np.arange(6,9),len(A['t'])-1);ok=((j==ids[:,None]+np.arange(6,9))&(A['seg'][j]==A['seg'][ids,None])&(A['split'][j]==A['split'][ids,None])).all(1);return ids[ok]
def target(ids):return ((A['x'][ids[:,None]+np.arange(6,9)]-MU)/SD).astype('float32')
def fit(epochs=14,seed=2026):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=TailTransformer().to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);ids=valid_ids(np.flatnonzero(A['split']=='train'));cv=valid_ids(np.unique((CAL.start.to_numpy()[:,None]+np.arange(0,12)).ravel()));x=torch.from_numpy(inputs(ids));y=torch.from_numpy(target(ids));vx=torch.from_numpy(inputs(cv)).to(DEVICE);vy=torch.from_numpy(target(cv)).to(DEVICE);best=np.inf;hist=[]
 for epoch in range(1,epochs+1):
  m.train();ls=[]
  for ix in np.array_split(rng.permutation(len(ids)),int(np.ceil(len(ids)/256))):
   pred=m(x[ix].to(DEVICE));loss=nn.functional.smooth_l1_loss(pred,y[ix].to(DEVICE));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();ls.append(float(loss.detach()))
  m.eval()
  with torch.no_grad():vl=float(nn.functional.smooth_l1_loss(m(vx),vy))
  if vl<best:best=vl;torch.save({'state':m.state_dict(),'epoch':epoch,'n_train':len(ids),'n_cal':len(cv)},OUT/'transformer.pt')
  hist.append(dict(epoch=epoch,train_loss=np.mean(ls),cal_loss=vl));pd.DataFrame(hist).to_csv(OUT/'transformer_training.csv',index=False);print('Transformer',epoch,len(ids),np.mean(ls),vl,flush=True)
 return load()
def load():
 m=TailTransformer().to(DEVICE);m.load_state_dict(torch.load(OUT/'transformer.pt',map_location=DEVICE,weights_only=True)['state']);return m.eval()
def cache(m):
 ids=np.flatnonzero(A['split']!='test');out=np.zeros((len(A['x']),9,10),np.float64);out[ids,:6]=A['forecast'][ids];out[ids,0]=A['x'][ids];bounds=np.stack([A['x'][A['split']=='train'].min(0),A['x'][A['split']=='train'].max(0)])
 with torch.no_grad():
  for ix in np.array_split(ids,int(np.ceil(len(ids)/512))):out[ix,6:]=np.clip(m(torch.from_numpy(inputs(ix)).to(DEVICE)).cpu().numpy()*SD+MU,*bounds)
 out[ids,6:,8]=(out[ids,6:,8]>.5).astype(float);return out
if __name__=='__main__':fit()
