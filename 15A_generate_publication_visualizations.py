"""Read-only post-test visualization; no training or threshold tuning."""
import argparse, importlib, json
from pathlib import Path
import h5py, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import precision_recall_curve

NAMES=['Distance','WindAware','LogisticRegression','RandomForest','CNN','ConvLSTM','ConvLSTM_WCSAN']
DEEP=NAMES[-3:]
LABELS=['Distance','Wind-aware','Logistic regression','Random forest','CNN','ConvLSTM','AgniCast']
COLORS=['#999999','#8c6d31','#756bb1','#3182bd','#00796b','#e69f00','#b2182b']
PALETTE=['#d0d5da','#f7f7f5','#e69f00','#d73027','#2474b5','#009e73']
CM=ListedColormap(PALETTE); NORM=BoundaryNorm(np.arange(-.5,6.5),6)

def save(fig,path):
    fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)

def categorical(ax,z,title,lim=None):
    ax.imshow(z,cmap=CM,norm=NORM,interpolation='nearest',extent=(0,64,0,64),origin='upper'); ax.set_title(title,fontsize=11); ax.set_aspect('equal'); ax.set_xlabel('East (projected km)'); ax.set_ylabel('North (projected km)')
    if lim: ax.set_xlim(lim[:2]); ax.set_ylim(lim[2:])
    ax.annotate('N',xy=(.94,.96),xytext=(.94,.81),xycoords='axes fraction',ha='center',arrowprops=dict(arrowstyle='->',color='black'),fontsize=9)

def legend(fig):
    fig.legend(handles=[Patch(facecolor=c,edgecolor='#888',label=l) for c,l in zip(PALETTE,['Excluded','No recorded progression','Historical fire','Observed / missed','Prediction only','Correct prediction'])],loc='lower center',ncol=3,fontsize=9)

def base(mask,hist):
    z=np.where(mask,1,0); z[hist]=2; return z

def zoom(hist,y):
    r,c=np.where(hist|y)
    if not len(r): return (0,64,0,64)
    return (max(0,c.min()-5),min(64,c.max()+6),max(0,64-r.max()-6),min(64,64-r.min()+5))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,default=Path.home()/'Desktop'/'AgniCast'); p.add_argument('--count',type=int,default=1000); p.add_argument('--maps',type=int,default=8); a=p.parse_args()
    folder=a.base/'Model_Dataset'/'Common_1km_V5'/str(a.count); src=folder/'Final_Evaluation'; out=folder/'Publication_Visualizations'; out.mkdir(exist_ok=True); maps=out/'Maps'; maps.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    table=pd.read_csv(src/'Test_Metrics.csv',index_col=0).loc[NAMES]; ev=pd.read_csv(src/'Event_Metrics.csv'); thresholds=table.threshold.to_dict()
    fig,ax=plt.subplots(figsize=(10,5)); table[['average_precision','f1','iou']].rename(columns={'average_precision':'Average precision','f1':'F1','iou':'IoU'}).set_axis(LABELS).plot.bar(ax=ax,color=['#00796b','#2474b5','#e69f00']); ax.set_ylabel('Score (0–1)'); ax.set_title('Independent test: exact-pixel performance'); ax.tick_params(axis='x',rotation=25); fig.tight_layout(); save(fig,out/'Model_Comparison.png')
    paired=ev.pivot(index='event_id',columns='model',values='angular_error_deg'); pair=paired[DEEP].dropna(); pair.to_csv(out/'Common_Event_Directions.csv'); pd.DataFrame({'mean_error_deg':pair.mean(),'median_error_deg':pair.median(),'events':len(pair)}).to_csv(out/'Common_Event_Direction_Summary.csv')
    if len(pair):
        fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([pair[n] for n in DEEP],tick_labels=LABELS[-3:]); ax.set_ylim(0,180); ax.set_ylabel('Angular error (degrees)'); ax.set_title(f'Directional error on {len(pair)} common events'); save(fig,out/'Common_Event_Directions.png')
    ready=folder/'AgniCast_Model_Ready.h5'; raw=folder/'AgniCast_Final_VIIRS.h5'; model=None; P=None
    if ready.exists() and (folder/'Proposed_Models'/'ConvLSTM_WCSAN.pt').exists():
        import torch
        torch.set_num_threads(4); P=importlib.import_module('14_train_agnicast_proposed_model'); ck=torch.load(folder/'Proposed_Models'/'ConvLSTM_WCSAN.pt',map_location='cpu',weights_only=True); model=P.AgniCast(ck['channels'],ck['hidden'],ck['attention']); model.load_state_dict(ck['state_dict']); model.eval()
    from contextlib import ExitStack
    with ExitStack() as stack:
        h=stack.enter_context(h5py.File(src/'Test_Predictions.h5','r')); g=stack.enter_context(h5py.File(ready,'r'))['test'] if ready.exists() else None; ix={v.decode():i for i,v in enumerate(g['event_id'][:])} if g is not None else {}; original=stack.enter_context(h5py.File(raw,'r')) if raw.exists() else None
        ids=list(h); counts={k:int(h[k]['target'][:].sum()) for k in ids}; selected=sorted([k for k in ids if counts[k]],key=lambda k:(-counts[k],k))[:max(0,a.maps-2)]+sorted([k for k in ids if not counts[k]])[:min(2,a.maps)]
        yall=np.concatenate([h[k]['target'][:][h[k]['mask'][:].astype(bool)] for k in ids]); fig,ax=plt.subplots(figsize=(8,5))
        for n,l,c in zip(NAMES,LABELS,COLORS):
            s=np.concatenate([h[k][n][:][h[k]['mask'][:].astype(bool)] for k in ids]); pr,re,_=precision_recall_curve(yall,s); ax.plot(re,pr,label=f'{l} (AP {table.loc[n,"average_precision"]:.3f})',color=c)
        ax.axhline(yall.mean(),ls='--',color='black',label='Positive prevalence'); ax.set(xlabel='Recall',ylabel='Precision',ylim=(0,1),xlim=(0,1),title='Precision–recall on held-out test events'); ax.legend(fontsize=8); save(fig,out/'PR_Curves.png')
        for k in selected:
            d=h[k]; mask=d['mask'][:].astype(bool); hist=d['history'][:].astype(bool); y=d['target'][:].astype(bool)&mask; date=str(d.attrs['target_date']); z=base(mask,hist); lim=zoom(hist,y); dest=maps/k; dest.mkdir(exist_ok=True)
            for tag,bounds in [('Full',None),('Zoom',lim)]:
                fig,axes=plt.subplots(2,2,figsize=(11,10)); obs=z.copy(); obs[y]=3; categorical(axes.flat[0],obs,'Observed next-day progression',bounds)
                for ax,n,l in zip(axes.flat[1:],DEEP,LABELS[-3:]):
                    pred=(d[n][:]>=thresholds[n])&mask; zz=z.copy(); zz[y&~pred]=3; zz[pred&~y]=4; zz[pred&y]=5; categorical(ax,zz,f'{l}: TP {(pred&y).sum()} | FP {(pred&~y).sum()} | FN {(y&~pred).sum()}',bounds)
                fig.suptitle(f'{k} | {date} | {tag} view'); legend(fig); fig.tight_layout(rect=(0,.09,1,.95)); save(fig,dest/f'Errors_{tag}.png')
            fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
            for ax,n,l in zip(axes,DEEP,LABELS[-3:]):
                s=d[n][:]; im=ax.imshow(np.where(mask,s,np.nan),cmap='magma',origin='upper',extent=(0,64,0,64),interpolation='nearest',vmin=0,vmax=max(float(s[mask].max()),thresholds[n],1e-12)); rr,cc=np.where(y); ax.scatter(cc+.5,63.5-rr,facecolors='none',edgecolors='cyan',s=24,label='Observed'); ax.set_title(f'{l}\nThreshold {thresholds[n]:.3g}'); ax.set(xlim=lim[:2],ylim=lim[2:],xlabel='East (projected km)',ylabel='North (projected km)'); fig.colorbar(im,ax=ax,label='Model score',shrink=.7)
            fig.suptitle(f'{k}: scores (individual scales; cyan = observed)'); save(fig,dest/'Scores.png')
            if k in ix:
                i=ix[k]; x=g['X'][i]; w=g['wind_raw'][i]; valid=g['wind_valid'][i,-1].all(0).astype(bool); fig,axes=plt.subplots(1,4,figsize=(16,5));
                for t,ax in enumerate(axes[:3]):
                    zz=np.ones((64,64),int); zz[x[t,0]>0]=2; categorical(ax,zz,f'Input day {t+1}',lim)
                categorical(axes[3],obs,'Next-day new detections',lim); legend(fig); fig.tight_layout(rect=(0,.13,1,1)); save(fig,dest/'Temporal.png')
                fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained'); ax=axes[0]; speed=np.where(valid,np.hypot(*w[-1]),np.nan); im=ax.imshow(speed,extent=(0,64,0,64),cmap='cividis'); rr,cc=np.mgrid[2:64:4,2:64:4]; u=np.where(valid[rr,cc],w[-1,0,rr,cc],np.nan); v=np.where(valid[rr,cc],w[-1,1,rr,cc],np.nan); ax.quiver(cc+.5,63.5-rr,u,v,color='black'); fig.colorbar(im,ax=ax,label='Wind speed (m/s)'); ax.set_title('Last input day wind'); rr,cc=np.where(hist); ax.scatter(cc+.5,63.5-rr,c='#e69f00',s=10); rr,cc=np.where(y); ax.scatter(cc+.5,63.5-rr,c='red',s=12)
                if model is not None:
                    xx,ww,_,_=P.read(g,i); captured=[]; hook=model.wind_gate.register_forward_hook(lambda m,inp,o:captured.append(o.sigmoid().detach().numpy()[0,0]));
                    with torch.inference_mode(): model(torch.from_numpy(xx[None]),torch.from_numpy(ww[None]))
                    hook.remove(); im=axes[1].imshow(captured[0],extent=(0,64,0,64),cmap='viridis',vmin=0,vmax=1); fig.colorbar(im,ax=axes[1],label='Learned gate (0–1)'); axes[1].set_title('WCSAN gate (not causal explanation)')
                else: axes[1].text(.5,.5,'Checkpoint unavailable',ha='center',transform=axes[1].transAxes)
                for ax in axes: ax.set(xlim=lim[:2],ylim=lim[2:],xlabel='East (projected km)',ylabel='North (projected km)')
                save(fig,dest/'Wind_Attention.png')
            if original is not None and k in original['events']:
                (dest/'Grid.json').write_text(original['events'][k].attrs['grid'])
            print('Saved maps:',k,flush=True)
    print('Saved',out)
if __name__=='__main__': main()
