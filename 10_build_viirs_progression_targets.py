"""AgniCast: next-day newly detected VIIRS cells, not burned surface.
No Earth Engine calls. Original HDF5 and MODIS labels preserved.
"""
import argparse, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from pyproj import Transformer

BASE=Path.home()/'Desktop'/'AgniCast'
KEY=['datetime_utc','latitude','longitude']
TRANS=Transformer.from_crs(4326,3857,always_xy=True)

def load(path,event=False):
    d=pd.read_parquet(path,columns=KEY+(['event_id'] if event else []))
    d['datetime_utc']=pd.to_datetime(d.datetime_utc,utc=True)
    d=d.dropna(subset=KEY).copy()
    d['day']=d.datetime_utc.dt.floor('D')
    return d

def raster(d,a):
    x,y=TRANS.transform(d.longitude.to_numpy(),d.latitude.to_numpy())
    c=np.floor((x-a['translateX'])/a['scaleX']).astype(int)
    r=np.floor((y-a['translateY'])/a['scaleY']).astype(int)
    ok=(r>=0)&(r<64)&(c>=0)&(c<64)
    m=np.zeros((64,64),bool); m[r[ok],c[ok]]=True
    return m,int((~ok).sum())

def make_target(history,future,all_future,other_future,wild):
    # Predict new detections relative to the three-day observed footprint.
    # Zeros mean no recorded detection, not verified absence of combustion.
    positive=future & ~history
    negative=wild & ~history & ~all_future
    # Shared cells cannot be attributed uniquely to the selected event.
    positive &= ~other_future
    valid=positive|negative
    y=np.full(history.shape,-9999.,dtype=np.float32)
    y[valid]=positive[valid]
    return np.stack([y,valid.astype(np.float32),future.astype(np.float32),history.astype(np.float32)])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,default=BASE); p.add_argument('--count',type=int,default=100); args=p.parse_args()
    folder=args.base/'Model_Dataset'/'Common_1km_V5'/str(args.count)
    src=folder/'AgniCast_Pilot_NOT_FOR_TRAINING.h5'; dst=folder/'AgniCast_VIIRS_Progression.h5'; tmp=folder/'AgniCast_VIIRS_Progression.partial.h5'
    if dst.exists() or tmp.exists(): raise FileExistsError('Output exists; rename it before rerunning.')
    proc=args.base/'Processed_Data'
    all_points=load(proc/'VIIRS_India_Cleaned.parquet').sort_values('day').set_index('day')
    events=load(proc/'Wildfire_Event_Detections.parquet',True).groupby('event_id',sort=False)
    rows=[]
    with h5py.File(src,'r') as f,h5py.File(tmp,'w') as out:
        meta=json.loads(f.attrs['metadata']); assert meta['crs_code']=='EPSG:3857' and meta['patch_size']==64
        meta['original_target_features']=meta['target_features']; meta['target_features']=['newly_detected_active_fire','target_valid','next_day_event_fire','historical_fire_footprint']
        meta['label_status']='observed_detection_proxy'; meta['target_description']='New selected-event VIIRS detections outside three-day footprint; zero means no recorded detection, not confirmed absence; competing detections masked.'
        meta['target_resampling']='VIIRS point rasterization'; meta['negative_observation_coverage_verified']=False
        out.attrs['metadata']=json.dumps(meta); root=out.create_group('events')
        for eid,g in f['events'].items():
            report=json.loads(g.attrs['report']); grid=json.loads(g.attrs['grid']); a=grid['affineTransform']
            assert grid['crsCode']=='EPSG:3857' and a['scaleX']==1000 and a['scaleY']==-1000
            day=pd.Timestamp(report['target_date'],tz='UTC'); start=pd.Timestamp(report['input_start'],tz='UTC')
            assert day-start==pd.Timedelta(days=3)
            selected=events.get_group(eid); hist=selected[(selected.day>=start)&(selected.day<day)]
            history=(g['dynamic'][:,0]==1).any(axis=0)
            for i in range(3):
                m,_=raster(hist[hist.day==start+pd.Timedelta(days=i)],a)
                if not np.array_equal(m,g['dynamic'][i,0]==1): raise RuntimeError(f'{eid}: history raster mismatch day {i}')
            future_points=selected[selected.day==day]; future,outside=raster(future_points,a)
            nearby=all_points.loc[day:day].reset_index(); all_future,_=raster(nearby,a)
            if np.any(future & ~all_future): raise RuntimeError(f'{eid}: event detections absent from cleaned records')
            other=nearby.merge(future_points[KEY].drop_duplicates(),on=KEY,how='left',indicator=True)
            other_future,_=raster(other[other['_merge']=='left_only'],a)
            target=make_target(history,future,all_future,other_future,np.isin(g['static'][4],np.arange(1,11)))
            pos=int((target[0]==1).sum()); neg=int((target[0]==0).sum())
            row=dict(event_id=eid,year=day.year,target_date=str(day.date()),positive_pixels=pos,negative_pixels=neg,next_day_detected_pixels=int(future.sum()),outside_target_detections=outside,shared_new_cells=int((future&~history&other_future).sum()))
            rows.append(row); f.copy(g,root,name=eid); new=root[eid]; new.move('target','modis_candidate_target'); new.create_dataset('target',data=target,compression='gzip',shuffle=True); new.attrs['viirs_target_report']=json.dumps(row)
            print(f'{eid}: {pos} new detection cells; {neg} recorded non-detection cells',flush=True)
    df=pd.DataFrame(rows); df['split']=np.select([df.year<=2022,df.year==2023],['train','validation'],default='test')
    splits={s:{'events':len(d),'positive_events':int((d.positive_pixels>0).sum()),'positive_pixels':int(d.positive_pixels.sum())} for s,d in df.groupby('split')}
    summary=dict(events=len(df),positive_events=int((df.positive_pixels>0).sum()),positive_pixels=int(df.positive_pixels.sum()),negative_pixels=int(df.negative_pixels.sum()),outside_target_detections=int(df.outside_target_detections.sum()),splits=splits,negative_observation_coverage_verified=False)
    df.to_csv(folder/'VIIRS_Progression_Report.csv',index=False); (folder/'VIIRS_Progression_Summary.json').write_text(json.dumps(summary,indent=2)); tmp.rename(dst); print(json.dumps(summary,indent=2)); print('Saved:',dst)

if __name__=='__main__': main()
