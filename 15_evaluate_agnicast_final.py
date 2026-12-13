"""Frozen test evaluation. Keep Steps 13 and 14 scripts beside this file."""
import argparse, importlib, json, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, joblib, torch
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=importlib.import_module('13_train_agnicast_baselines')
P=importlib.import_module('14_train_agnicast_proposed_model')

def metrics(y,s,t):
    p=s>=t; tp=int((p&(y==1)).sum()); fp=int((p&(y==0)).sum()); fn=int((~p&(y==1)).sum()); tn=int((~p&(y==0)).sum())
    return dict(threshold=t,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),iou=tp/max(tp+fp+fn,1),average_precision=average_precision_score(y,s) if y.sum() else np.nan,roc_auc=roc_auc_score(y,s) if np.unique(y).size==2 else np.nan,tp=tp,fp=fp,fn=fn,tn=tn)

def savefig(path):
    plt.tight_layout(); plt.savefig(path,dpi=200,bbox_inches='tight'); plt.close()

def direction(mask,hist):
    if not mask.any() or not hist.any(): return None
    d=np.argwhere(mask).mean(0)-np.argwhere(hist).mean(0)
    return np.array([d[1],-d[0]]) if np.linalg.norm(d)>1e-8 else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,default=Path.home()/'Desktop'/'AgniCast'); p.add_argument('--count',type=int,default=1000); p.add_argument('--threads',type=int,default=4); p.add_argument('--bootstrap',type=int,default=500); a=p.parse_args(); torch.set_num_threads(a.threads)
    folder=a.base/'Model_Dataset'/'Common_1km_V5'/str(a.count); out=folder/'Final_Evaluation'; out.mkdir(exist_ok=True); figs=out/'Figures'; figs.mkdir(exist_ok=True); maps=out/'Maps'; maps.mkdir(exist_ok=True)
    b=folder/'Baselines'; q=folder/'Proposed_Models'; val={**json.loads((b/'Validation_Metrics.json').read_text()),**json.loads((q/'Validation_Metrics.json').read_text())}; names=['Distance','WindAware','LogisticRegression','RandomForest','CNN','ConvLSTM','ConvLSTM_WCSAN']; assert all(n in val for n in names)
    models={n:joblib.load(b/(n+'.joblib')) for n in names[2:4]}; ck=torch.load(b/'CNN.pt',map_location='cpu',weights_only=True); cnn=B.CNN(ck['channels']); cnn.load_state_dict(ck['state_dict']); models['CNN']=cnn.eval()
    for n in names[5:]:
        ck=torch.load(q/(n+'.pt'),map_location='cpu',weights_only=True); m=P.AgniCast(ck['channels'],ck['hidden'],ck['attention']); m.load_state_dict(ck['state_dict']); models[n]=m.eval()
    ys=[]; scores={n:[] for n in names}; rows=[]; times={n:0. for n in names}; years=[]; ids=[]
    with h5py.File(folder/'AgniCast_Model_Ready.h5','r') as h, h5py.File(out/'Test_Predictions.h5','w') as dest:
        g=h['test']; N=len(g['X']); assert N==179 if a.count==1000 else N>0
        # Select maps by observed label count, not model performance.
        counts=np.array([np.sum((g['y'][i]==1)&(g['mask'][i]>0)) for i in range(N)]); selected=set(np.argsort(-counts,kind='stable')[:6]); selected.update(np.flatnonzero(counts==0)[:2]);
        for i in range(N):
            eid=g['event_id'][i].decode(); date=g['target_date'][i].decode(); ids.append(eid); years.append(int(date[:4])); x=g['X'][i]; w=g['wind_raw'][i]; wv=g['wind_valid'][i]; y=g['y'][i,0]; mask=g['mask'][i,0].astype(bool); assert np.isin(y[mask],[0,1]).all(); ys.append(y[mask].astype('uint8')); hist=(x[:,0]>0).any(0); obs=(y==1)&mask; f=B.features(x); xx,ww,_,_=P.read(g,i); predictions={}; gate=None
            for n in names:
                start=time.perf_counter()
                with torch.inference_mode():
                    if n in names[:2]: s=B.heuristic(x,w,wv)[names.index(n)]
                    elif n in names[2:4]: s=models[n].predict_proba(f.reshape(171,-1).T)[:,1].reshape(64,64)
                    elif n=='CNN': s=models[n](torch.from_numpy(f[None])).sigmoid()[0,0].numpy()
                    else:
                        m=models[n]; captured=[]
                        hook=m.wind_gate.register_forward_hook(lambda mod,inp,o:captured.append(o.sigmoid().detach().numpy()[0,0])) if n.endswith('WCSAN') and i in selected else None
                        s=m(torch.from_numpy(xx[None]),torch.from_numpy(ww[None])).sigmoid()[0,0].numpy()
                        if hook: hook.remove(); gate=captured[0]
                times[n]+=time.perf_counter()-start; assert np.isfinite(s).all(),(eid,n); scores[n].append(s[mask].astype('float32')); predictions[n]=s; pred=(s>=val[n]['threshold'])&mask; tp=int((pred&obs).sum()); fp=int((pred&~obs).sum()); fn=int((~pred&obs).sum()); da,db=direction(obs,hist),direction(pred,hist); angle=np.nan if da is None or db is None else np.degrees(np.arccos(np.clip(np.dot(da,db)/np.linalg.norm(da)/np.linalg.norm(db),-1,1)))
                row=dict(event_id=eid,year=years[-1],model=n,tp=tp,fp=fp,fn=fn,angular_error_deg=angle,observed_pixels=int(obs.sum()),predicted_pixels=int(pred.sum()))
                dist=distance_transform_edt(~pred) if pred.any() else np.full(mask.shape,np.inf)
                for r in (1,2,3): row[f'hits_within_{r}km']=int((obs&(dist<=r)).sum())
                rows.append(row)
            d=dest.create_group(eid); d.attrs['target_date']=date; d.create_dataset('target',data=obs.astype('uint8')); d.create_dataset('mask',data=mask.astype('uint8')); d.create_dataset('history',data=hist.astype('uint8'))
            for n,s in predictions.items(): d.create_dataset(n,data=s.astype('float32'),compression='gzip')
            if i in selected:
                fig,ax=plt.subplots(3,4,figsize=(14,10)); panels=[('Historical fire',hist),('Observed next day',np.where(mask,obs,np.nan)),('Valid labels',mask),('Wind speed (m/s)',np.where(wv[-1].all(0),np.hypot(*w[-1]),np.nan))]+[(n,np.where(mask,predictions[n]>=val[n]['threshold'],np.nan)) for n in names]+[('WCSAN gate',gate)]
                for axis,(title,z) in zip(ax.flat,panels): axis.imshow(z,origin='upper',cmap='viridis'); axis.set_title(title); axis.set_xlabel('East / projected km'); axis.set_ylabel('South / projected km')
                fig.suptitle(f'{eid} | {date} | fixed validation thresholds'); savefig(maps/(eid+'.png'))
            if (i+1)%20==0 or i+1==N: print('Test events',i+1,'/',N,flush=True)
    y=np.concatenate(ys); assert len(set(ids))==len(ids); assert int(y.sum())==189 if a.count==1000 else y.sum()>0
    table=pd.DataFrame({n:metrics(y,np.concatenate(scores[n]),val[n]['threshold']) for n in names}).T; table['inference_ms_per_event']=[times[n]*1000/N for n in names]; table['neural_parameters']=[sum(p.numel() for p in models[n].parameters()) if n in names[4:] else np.nan for n in names]; table.to_csv(out/'Test_Metrics.csv'); table.to_json(out/'Test_Metrics.json',orient='index',indent=2); print(table.to_string())
    events=pd.DataFrame(rows); events.to_csv(out/'Event_Metrics.csv',index=False); yearly=[]; tolerance=[]; ci=[]; rng=np.random.default_rng(42); draws=rng.integers(0,N,size=(a.bootstrap,N))
    for n in names:
        e=events[events.model==n]; arr=e[['tp','fp','fn']].to_numpy(); totals=arr[draws].sum(1); tp,fp,fn=totals.T; boot=2*tp/np.maximum(2*tp+fp+fn,1); ci.append(dict(model=n,f1_low=np.quantile(boot,.025),f1_high=np.quantile(boot,.975)))
        for year in sorted(set(years)):
            ix=[i for i,z in enumerate(years) if z==year]; yearly.append(dict(model=n,year=year,**metrics(np.concatenate([ys[i] for i in ix]),np.concatenate([scores[n][i] for i in ix]),val[n]['threshold'])))
        tolerance.append(dict(model=n,angular_error_mean=e.angular_error_deg.mean(),direction_events=e.angular_error_deg.count(),**{f'recall_within_{r}km':e[f'hits_within_{r}km'].sum()/max(e.observed_pixels.sum(),1) for r in (1,2,3)}))
    pd.DataFrame(yearly).to_csv(out/'Yearly_Metrics.csv',index=False); pd.DataFrame(tolerance).to_csv(out/'Spatial_Directional_Metrics.csv',index=False); pd.DataFrame(ci).to_csv(out/'Event_Bootstrap_F1.csv',index=False)
    table[['precision','recall','f1','iou','average_precision']].plot.bar(figsize=(12,6)); savefig(figs/'Test_Comparison.png')
    for kind in ('PR','ROC'):
        plt.figure(figsize=(8,6))
        for n in names:
            s=np.concatenate(scores[n]); p,r,_=precision_recall_curve(y,s) if kind=='PR' else roc_curve(y,s); plt.plot(r,p,label=n) if kind=='PR' else plt.plot(p,r,label=n)
        plt.xlabel('Recall' if kind=='PR' else 'False positive rate'); plt.ylabel('Precision' if kind=='PR' else 'True positive rate'); plt.legend(fontsize=8); savefig(figs/(kind+'_Curves.png'))
    for n in names[4:]:
        hist=pd.read_csv((b if n=='CNN' else q)/(n+'_History.csv')); hist.plot(x='epoch',y=['average_precision','f1','iou'],figsize=(8,5)); savefig(figs/(n+'_History.png'))
    table.loc[names[5:],['precision','recall','f1','iou','average_precision']].T.plot.bar(figsize=(9,5)); savefig(figs/'Attention_Ablation.png')
    fig,axes=plt.subplots(2,4,figsize=(13,7))
    for ax,n in zip(axes.flat,names):
        z=table.loc[n]; mat=np.array([[z.tn,z.fp],[z.fn,z.tp]],int); ax.imshow(np.log1p(mat)); ax.set_title(n); ax.set_xticks([0,1],['Neg','Pos']); ax.set_yticks([0,1],['Neg','Pos']);
        for r,c in np.ndindex(2,2): ax.text(c,r,str(mat[r,c]),ha='center',va='center',color='white' if mat[r,c]<1000 else 'black')
    axes.flat[-1].axis('off'); savefig(figs/'Confusion_Matrices.png')
    pd.DataFrame(tolerance).set_index('model').filter(like='recall_within').plot.bar(figsize=(10,5)); savefig(figs/'Spatial_Tolerance.png')
    pd.DataFrame(yearly).pivot(index='model',columns='year',values='average_precision').plot.bar(figsize=(10,5)); savefig(figs/'Yearly_AP.png')
    pd.DataFrame(tolerance).set_index('model')['angular_error_mean'].plot.bar(figsize=(10,5)); plt.ylabel('Degrees (defined events only)'); savefig(figs/'Directional_Error.png')
    table['inference_ms_per_event'].plot.bar(figsize=(10,5)); plt.ylabel('ms/event (excludes shared preprocessing)'); savefig(figs/'Inference_Time.png')
    c=pd.DataFrame(ci).set_index('model').loc[names]; f=table.f1; plt.figure(figsize=(10,5)); plt.errorbar(range(len(names)),f,yerr=np.maximum(0,np.array([f-c.f1_low,c.f1_high-f])),fmt='o',capsize=4); plt.xticks(range(len(names)),names,rotation=35,ha='right'); plt.ylabel('F1, event bootstrap 95% interval'); savefig(figs/'F1_Intervals.png')
    print('Saved',out,flush=True)
if __name__=='__main__': main()
