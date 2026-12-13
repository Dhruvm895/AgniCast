"""Matched ConvLSTM / wind-conditioned spatial attention ablation. CPU, validation only."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

class ConvLSTMCell(nn.Module):
    def __init__(self,h):
        super().__init__(); self.gates=nn.Conv2d(2*h,4*h,3,padding=1)
    def forward(self,x,h,c):
        i,f,o,g=self.gates(torch.cat([x,h],1)).chunk(4,1)
        c=f.sigmoid()*c+i.sigmoid()*g.tanh(); return o.sigmoid()*c,c

class AgniCast(nn.Module):
    def __init__(self,channels=57,hidden=16,attention=False):
        super().__init__(); self.attention=attention; self.hidden=hidden
        self.encoder=nn.Sequential(nn.Conv2d(channels,hidden,1),nn.ReLU(),nn.Conv2d(hidden,hidden,3,padding=1),nn.ReLU())
        self.cell=ConvLSTMCell(hidden)
        if attention:
            self.wind_gate=nn.Sequential(nn.Conv2d(hidden+4,hidden,1),nn.ReLU(),nn.Conv2d(hidden,1,1))
        self.head=nn.Sequential(nn.Conv2d(hidden,hidden,3,padding=1),nn.ReLU(),nn.Conv2d(hidden,1,1))
        nn.init.constant_(self.head[-1].bias,-3.)
    def forward(self,x,wind_context):
        h=x.new_zeros((x.shape[0],self.hidden,*x.shape[-2:])); c=torch.zeros_like(h)
        for t in range(x.shape[1]): h,c=self.cell(self.encoder(x[:,t]),h,c)
        if self.attention:
            gate=self.wind_gate(torch.cat([h,wind_context],1)).sigmoid(); h=h*(0.5+gate)
        return self.head(h)

def wind_context(x,w,v):
    hist=(x[:,0]>0).any(0); d,idx=distance_transform_edt(~hist,return_indices=True)
    r,c=np.indices(hist.shape); dx=c-idx[1]; dy=idx[0]-r
    valid=v[-1].astype(bool).all(0); u,n=w[-1]; valid &= np.isfinite(u)&np.isfinite(n)
    u=np.where(valid,u,0); n=np.where(valid,n,0); speed=np.hypot(u,n)
    align=np.clip((dx*u+dy*n)/(np.maximum(d,1)*np.maximum(speed,1e-6)),-1,1)
    return np.stack([align,np.clip(speed/10,0,3),np.exp(-d/3),valid]).astype('float32')

def read(g,i):
    x=g['X'][i].astype('float32'); w=wind_context(x,g['wind_raw'][i],g['wind_valid'][i]); x[:,37]/=64
    y=g['y'][i].astype('float32'); m=g['mask'][i].astype('float32'); y=np.where(m>0,y,0)
    return x,w,y,m

def batch(g,indices): return [torch.from_numpy(np.stack(z)) for z in zip(*(read(g,int(i)) for i in indices))]

def loss_fn(logits,y,m):
    b=F.binary_cross_entropy_with_logits(logits,y,reduction='none'); p=logits.sigmoid(); pos=y*m; neg=(1-y)*m
    # Separately normalize positive and negative focal terms, avoiding dilution by background.
    focal=(b*(1-p)**2*pos).sum()/pos.sum().clamp_min(1)+(b*p**2*neg).sum()/neg.sum().clamp_min(1)
    dice=1-(2*(p*pos).sum()+1)/((p*m).sum()+pos.sum()+1)
    return focal+0.5*dice

@torch.no_grad()
def validate(model,g,bs):
    model.eval(); ys=[]; ss=[]
    for i in range(0,len(g['X']),bs):
        x,w,y,m=batch(g,range(i,min(i+bs,len(g['X'])))); s=model(x,w).sigmoid(); valid=m.bool(); ys.append(y[valid].numpy()); ss.append(s[valid].numpy())
    y=np.concatenate(ys); s=np.concatenate(ss); p,r,t=precision_recall_curve(y,s); f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12); k=int(f.argmax()); pred=s>=t[k]; tp=int((pred&(y==1)).sum()); fp=int((pred&(y==0)).sum()); fn=int((~pred&(y==1)).sum())
    return dict(threshold=float(t[k]),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=float(f[k]),iou=tp/max(tp+fp+fn,1),average_precision=float(average_precision_score(y,s)),roc_auc=float(roc_auc_score(y,s)),tp=tp,fp=fp,fn=fn)

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,default=Path.home()/'Desktop'/'AgniCast'); p.add_argument('--count',type=int,default=1000); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch',type=int,default=2); p.add_argument('--threads',type=int,default=4); p.add_argument('--hidden',type=int,default=16); a=p.parse_args(); torch.set_num_threads(a.threads)
    folder=a.base/'Model_Dataset'/'Common_1km_V5'/str(a.count); out=folder/'Proposed_Models'; out.mkdir(exist_ok=True); results={}
    with h5py.File(folder/'AgniCast_Model_Ready.h5','r') as h:
        meta=json.loads(h.attrs['metadata']); assert len(meta['feature_names'])==57 and meta['feature_names'][37]=='history_distance_projected_km'
        tr,va=h['train'],h['validation']; n=len(tr['X']); positives=np.array([bool(np.any((tr['y'][i]==1)&(tr['mask'][i]>0))) for i in range(n)]); posidx=np.flatnonzero(positives); assert len(posidx)>0
        config=dict(hidden=a.hidden,batch=a.batch,n=n,metadata_hash=hashlib.sha256(h.attrs['metadata'].encode()).hexdigest(),seed=42)
        for name,attention in [('ConvLSTM',False),('ConvLSTM_WCSAN',True)]:
            torch.manual_seed(42); model=AgniCast(hidden=a.hidden,attention=attention); opt=torch.optim.AdamW(model.parameters(),lr=.001); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2); history=[]; best=-1.; wait=0; start=0; last=out/(name+'_last.pt'); bestpath=out/(name+'.pt')
            if last.exists():
                ck=torch.load(last,map_location='cpu',weights_only=False); assert ck['config']==config,'Resume configuration mismatch'; model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); history=ck['history']; best=ck['best']; wait=ck['wait']; start=ck['epoch']; print('Resuming',name,start,flush=True)
            for epoch in range(start,a.epochs):
                if wait>=5: break
                rng=np.random.default_rng(42+epoch); order=rng.permutation(np.r_[np.arange(n),rng.choice(posidx,size=len(posidx),replace=True)]); model.train(); losses=[]
                for j in range(0,len(order),a.batch):
                    x,w,y,m=batch(tr,order[j:j+a.batch]); opt.zero_grad(set_to_none=True); loss=loss_fn(model(x,w),y,m); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(loss.item())
                    if (j//a.batch+1)%100==0: print(name,'epoch',epoch+1,'samples',min(j+a.batch,len(order)),'/',len(order),flush=True)
                metrics=validate(model,va,a.batch); ap=metrics['average_precision']; scheduler.step(ap); history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),**metrics)); print(name,history[-1],flush=True)
                if ap>best:
                    best=ap; wait=0; atomic_save(dict(state_dict=model.state_dict(),hidden=a.hidden,channels=57,attention=attention,epoch=epoch+1,metrics=metrics),bestpath)
                else: wait+=1
                atomic_save(dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,best=best,wait=wait,epoch=epoch+1,config=config),last); pd.DataFrame(history).to_csv(out/(name+'_History.csv'),index=False)
            results[name]=torch.load(bestpath,map_location='cpu',weights_only=False)['metrics']; (out/'Validation_Metrics.json').write_text(json.dumps(results,indent=2)); pd.DataFrame(results).T.to_csv(out/'Validation_Metrics.csv')
    print('Saved',out,'; test split not evaluated.',flush=True)
if __name__=='__main__': main()
