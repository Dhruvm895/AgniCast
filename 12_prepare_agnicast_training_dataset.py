"""Local preprocessing; no GEE. Output N,T,C,H,W float32 and masked labels."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from scipy.ndimage import distance_transform_edt

def require(ok,msg):
    if not ok: raise ValueError(msg)

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path.home()/'Desktop'/'AgniCast');p.add_argument('--count',type=int,default=1000);a=p.parse_args()
    folder=a.base/'Model_Dataset'/'Common_1km_V5'/str(a.count)
    src=folder/'AgniCast_Final_VIIRS.h5'; dst=folder/'AgniCast_Model_Ready.h5'; tmp=folder/'AgniCast_Model_Ready.partial.h5'
    if dst.exists(): raise FileExistsError(f'{dst} already exists; rename before rebuilding')
    report=pd.read_csv(folder/'Final_Extraction_Report.csv').set_index('event_id',verify_integrity=True)
    report=report[report.status.isin(['Positive','Zero_Progression_Candidate'])]
    with h5py.File(src,'r') as f:
        m=json.loads(f.attrs['metadata']); root=f['events']; ids=sorted(root.keys()); require(set(ids)==set(report.index),'HDF5/report event mismatch')
        require(m['patch_size']==64 and m['input_days']==3 and m['crs_code']=='EPSG:3857','Unexpected grid')
        dn=m['dynamic_features']; sn=m['static_features']; require(len(dn)==15 and len(sn)==5 and dn[0]=='active_fire_mask' and sn[-1]=='landcover' and m['target_features'][:2]==['newly_detected_active_fire','target_valid'],'Unexpected channels')
        nodata=m['nodata']; splits={k:[] for k in ['train','validation','test']}; excluded=[]
        def clean(x):
            x=np.asarray(x,dtype=np.float32);return np.where(np.isfinite(x)&(x!=nodata),x,np.nan)
        def load(eid):
            g=root[eid]; d=clean(g['dynamic'][:]);s=clean(g['static'][:]);t=g['target'][:];r=report.loc[eid]
            require(d.shape==(3,15,64,64) and s.shape==(5,64,64) and t.shape==(4,64,64),eid+' shape')
            dates=pd.to_datetime([v.decode() for v in g['input_dates'][:]]); day=pd.Timestamp(r.target_date)
            require(list(dates)==list(pd.date_range(day-pd.Timedelta(days=3),periods=3)),eid+' dates')
            require(np.isin(d[:,0],[0,1]).all() and np.isin(t[1],[0,1]).all(),eid+' mask')
            valid=t[1]==1; y=t[0]; hist=(d[:,0]==1).any(0)
            require(np.isin(y[valid],[0,1]).all() and np.all(y[~valid]==nodata) and not np.any(valid&hist),eid+' labels')
            require(np.array_equal(hist,t[3]==1) and not np.any((y==1)&(t[2]!=1)),eid+' history/future')
            require(int((y==1).sum())==r.positive_pixels and int((y==0).sum())==r.negative_pixels,eid+' counts')
            return d,s,y,valid,dates,day
        # Fit on training only; exclude windows crossing split boundaries.
        def split(y):return 'train' if y<=2022 else 'validation' if y==2023 else 'test'
        sums=np.zeros(19); squares=np.zeros(19); counts=np.zeros(19,dtype=np.int64); missing=np.zeros(19,dtype=np.int64)
        audit=[]
        for eid in ids:
            d,s,y,v,dates,day=load(eid); k=split(day.year)
            if split(dates[0].year)!=k: excluded.append(eid);continue
            splits[k].append(eid)
            x=np.concatenate([d.transpose(1,0,2,3).reshape(15,-1),np.repeat(s[:4,None],3,axis=1).reshape(4,-1)])
            audit.append(dict(event_id=eid,split=k,positive_pixels=int((y==1).sum()),negative_pixels=int((y==0).sum()),dynamic_missing_fraction=float(np.isnan(d).mean()),static_missing_fraction=float(np.isnan(s).mean()),target_date=str(day.date()),reused_pilot=bool(report.loc[eid,'reused_pilot'])))
            if k=='train':
                z=x.astype(np.float64);counts+=np.isfinite(z).sum(1);missing+=np.isnan(z).sum(1);sums+=np.nansum(z,axis=1);squares+=np.nansum(z*z,axis=1)
        require(np.all(counts>0),'At least one training feature is entirely missing')
        mean=sums/counts;std=np.sqrt(np.maximum(squares/counts-mean**2,0));std[std<1e-6]=1
        # Preserve binary fire and raw aspect sin/cos; mean imputation otherwise.
        mean[[0,17,18]]=0;std[[0,17,18]]=1
        # IGBP 1..17, plus unknown. Missing flags preserve information about imputation.
        names=dn+sn[:4]+[f'landcover_{i}' for i in range(1,18)]+['landcover_unknown','history_distance_projected_km']+[n+'_missing' for n in dn+sn[:4]]
        frame=pd.DataFrame(audit); summary={};
        for k,rows in frame.groupby('split'):
            summary[k]=dict(events=len(rows),positive_events=int((rows.positive_pixels>0).sum()),positive_pixels=int(rows.positive_pixels.sum()),negative_pixels=int(rows.negative_pixels.sum()))
        require(set(summary)==set(splits) and all(v['positive_pixels']>0 for v in summary.values()),'Empty positive split')
        meta=dict(source_metadata=m,feature_names=names,layout='N,T,C,H,W',normalization_mean=mean.tolist(),normalization_std=std.tolist(),normalized_features=dn+sn[:4],training_observed_counts=counts.tolist(),training_missing_counts=missing.tolist(),splits=summary,excluded_cross_split_events=excluded,raw_positive_weight=summary['train']['negative_pixels']/summary['train']['positive_pixels'],negative_observation_coverage_verified=False,wind_raw_order=['wind_u','wind_v'],distance_units='projected km',imputation='training mean; missing indicators; aspect missing -> zero',landcover_encoding='IGBP 1-17 plus unknown')
        with h5py.File(tmp,'w') as out:
            out.attrs['metadata']=json.dumps(meta)
            for k,keys in splits.items():
                g=out.create_group(k);n=len(keys);c=len(names)
                def ds(name,shape,dtype='f4'):return g.create_dataset(name,shape=(n,*shape),dtype=dtype,chunks=(1,*shape),compression='gzip',compression_opts=2,shuffle=True)
                X=ds('X',(3,c,64,64));Y=ds('y',(1,64,64),'u1');M=ds('mask',(1,64,64),'u1');W=ds('wind_raw',(3,2,64,64));WM=ds('wind_valid',(3,2,64,64),'u1')
                g.create_dataset('event_id',data=np.asarray(keys,dtype='S32'));g.create_dataset('target_date',data=np.asarray([report.loc[e,'target_date'] for e in keys],dtype='S10'))
                for i,eid in enumerate(keys):
                    d,s,y,v,_,_=load(eid);x=np.concatenate([d,np.broadcast_to(s[:4],(3,4,64,64))],axis=1);miss=~np.isfinite(x);z=np.where(miss,0,(x-mean[None,:,None,None])/std[None,:,None,None]).astype('f4')
                    lc=s[4];one=np.stack([lc==j for j in range(1,18)]+[~np.isin(lc,np.arange(1,18))]);one=np.broadcast_to(one,(3,18,64,64))
                    # Causal per-day distance to detections observed up to that day.
                    hist=np.maximum.accumulate(d[:,0]==1,axis=0);dist=np.stack([distance_transform_edt(~h) if h.any() else np.full((64,64),90.) for h in hist])[:,None]
                    X[i]=np.concatenate([z,one,dist,miss],axis=1);Y[i,0]=y==1;M[i,0]=v;wind=d[:,[dn.index('wind_u'),dn.index('wind_v')]];W[i]=np.nan_to_num(wind,nan=0);WM[i]=np.isfinite(wind)
                    if (i+1)%50==0 or i+1==n:print(k,i+1,'/',n,flush=True)
        tmp.replace(dst);frame.to_csv(folder/'Training_Dataset_Audit.csv',index=False);(folder/'Training_Preprocessing_Metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(summary,indent=2));print('Saved',dst)
if __name__=='__main__':main()
