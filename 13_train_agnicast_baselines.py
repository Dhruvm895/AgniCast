"""CPU-friendly baselines. Test split is deliberately untouched until Step 15."""
import argparse, json, os, random
from pathlib import Path
import numpy as np, pandas as pd, h5py, joblib
from scipy.ndimage import distance_transform_edt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import torch
from torch import nn
import torch.nn.functional as F

def features(x):
    # All three days, with distance scaled to patch size.
    x=x.copy(); x[:,37]/=64
    return x.reshape(-1,64,64)

def heuristic(x,w,wv):
    hist=(x[:,0]>0).any(0)
    d,idx=distance_transform_edt(~hist,return_indices=True)
    r,c=np.indices(hist.shape); dx=c-idx[1]; dy=idx[0]-r
    u,v=w[-1]; valid=wv[-1].all(0).astype(bool)
    speed=np.hypot(u,v); align=(dx*u+dy*v)/(np.maximum(d,1)*np.maximum(speed,1e-6))
    align=np.where(valid & (speed>0.1),np.clip(align,-1,1),0)
    return np.exp(-d/3),np.exp(-d/3+align)

class CNN(nn.Module):
    def __init__(self,c):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(c,16,1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(16,1,1))
    def forward(self,x):return self.net(x)

def evaluate(y,s):
    p,r,t=precision_recall_curve(y,s); f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12); i=int(np.argmax(f)); threshold=float(t[i]); pred=s>=threshold
    tp=int((pred & (y==1)).sum()); fp=int((pred & (y==0)).sum()); fn=int((~pred & (y==1)).sum())
    return dict(threshold=threshold,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=float(f[i]),iou=tp/max(tp+fp+fn,1),average_precision=float(average_precision_score(y,s)),roc_auc=float(roc_auc_score(y,s)),tp=tp,fp=fp,fn=fn)

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path.home()/'Desktop'/'AgniCast');p.add_argument('--count',type=int,default=1000);p.add_argument('--epochs',type=int,default=20);p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=2);p.add_argument('--neg-per-event',type=int,default=64);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(42);random.seed(42);rng=np.random.default_rng(42)
    folder=a.base/'Model_Dataset'/'Common_1km_V5'/str(a.count);out=folder/'Baselines';out.mkdir(exist_ok=True)
    results={}
    with h5py.File(folder/'AgniCast_Model_Ready.h5','r') as h:
        meta=json.loads(h.attrs['metadata']);assert len(meta['feature_names'])==57 and meta['feature_names'][37]=='history_distance_projected_km'
        tr,va=h['train'],h['validation']; n=len(tr['X']); c=171
        def read(g,i):
            return features(g['X'][i]),g['y'][i,0],g['mask'][i,0].astype(bool)
        def save(name,metrics):
            results[name]=metrics; (out/'Validation_Metrics.json').write_text(json.dumps(results,indent=2));pd.DataFrame(results).T.to_csv(out/'Validation_Metrics.csv');print(name,metrics,flush=True)
        def score(fn):
            ys=[];ss=[]
            for i in range(len(va['X'])):
                x,y,m=read(va,i);s=fn(x,i);ys.append(y[m]);ss.append(s[m])
            return evaluate(np.concatenate(ys),np.concatenate(ss))
        for j,name in enumerate(['Distance','WindAware']):
            save(name,score(lambda x,i:heuristic(va['X'][i],va['wind_raw'][i],va['wind_valid'][i])[j]))
        print('Sampling training pixels',flush=True)
        xs=[];ys=[]
        for i in range(n):
            x,y,m=read(tr,i); pos=np.flatnonzero(m & (y==1));neg=np.flatnonzero(m & (y==0)); neg=rng.choice(neg,min(len(neg),a.neg_per_event),replace=False);ix=np.r_[pos,neg];xs.append(x.reshape(c,-1)[:,ix].T.copy());ys.append(y.ravel()[ix])
        X=np.concatenate(xs);Y=np.concatenate(ys);del xs,ys
        for name,model in [('LogisticRegression',LogisticRegression(class_weight='balanced',max_iter=500,random_state=42)),('RandomForest',RandomForestClassifier(n_estimators=100,max_depth=14,min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=2,random_state=42))]:
            path=out/(name+'.joblib');print('Training',name,flush=True)
            model.fit(X,Y);joblib.dump(model,path);save(name,score(lambda x,i:model.predict_proba(x.reshape(c,-1).T)[:,1].reshape(64,64)))
        del X,Y
        model=CNN(c);opt=torch.optim.AdamW(model.parameters(),lr=.001);best=-1;wait=0;history=[]
        def predict(x,i):
            with torch.no_grad():return torch.sigmoid(model(torch.from_numpy(x[None])))[0,0].numpy()
        for epoch in range(a.epochs):
            model.train();losses=[]
            for start in range(0,n,a.batch):
                if start==0: order=rng.permutation(n)
                rows=[read(tr,int(i)) for i in order[start:start+a.batch]];x,y,m=[torch.from_numpy(np.stack(z)).float() for z in zip(*rows)];y=y[:,None];m=m[:,None];logits=model(x);prob=logits.sigmoid();bce=F.binary_cross_entropy_with_logits(logits,y,reduction='none');pt=torch.where(y>0,prob,1-prob);weight=torch.where(y>0,torch.tensor(.95),torch.tensor(.05)); focal=(weight*(1-pt)**2*bce*m).sum()/m.sum().clamp_min(1);dice=1-(2*(prob*y*m).sum()+1)/((prob*m).sum()+(y*m).sum()+1);loss=focal+dice;opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
            model.eval();metrics=score(predict);history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),**metrics));pd.DataFrame(history).to_csv(out/'CNN_History.csv',index=False);print('CNN epoch',epoch+1,history[-1],flush=True)
            if metrics['average_precision']>best:
                best=metrics['average_precision'];wait=0;torch.save(dict(state_dict=model.state_dict(),channels=c,epoch=epoch+1,metrics=metrics),out/'CNN.pt');save('CNN',metrics)
            else:
                wait+=1
                if wait>=5:break
    print('Saved',out,'; test split not evaluated.')
if __name__=='__main__':main()
