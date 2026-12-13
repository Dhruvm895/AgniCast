"""Geographic presentation of frozen AgniCast predictions; no training or tuning."""
import argparse, json, math
from pathlib import Path
import numpy as np, pandas as pd, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator
from pyproj import Transformer, Geod
import rasterio
from rasterio.transform import Affine
from rasterio.features import shapes
from rasterio.warp import transform_geom

MODELS=['CNN','ConvLSTM','ConvLSTM_WCSAN']; LABELS=['CNN','ConvLSTM','AgniCast']
C={'history':'#ffb000','observed':'#ff3434','correct':'#00e5a0','only':'#35aaff'}
T=Transformer.from_crs(3857,4326,always_xy=True); G=Geod(ellps='WGS84')

def save(fig,path):
    fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)

def grid_info(grid):
    a=grid['affineTransform']; x=a['translateX']; y=a['translateY']; s=a['scaleX']; n=grid['dimensions']['width']
    assert grid['crsCode']=='EPSG:3857' and s==1000 and a['scaleY']==-s and n==64
    return x,y,s,(x,x+n*s,y-n*s,y)

def background(ee,grid,date,dest):
    x,y,s,e=grid_info(grid); path=dest/'Satellite_Context.tif'; meta=dest/'Satellite_Context.json'
    if path.exists() and meta.exists():
        with rasterio.open(path) as f: return f.read().transpose(1,2,0)/255.,json.loads(meta.read_text())['description']
    region=ee.Geometry.Rectangle([e[0],e[2],e[1],e[3]],'EPSG:3857',False)
    end=ee.Date(date); start=end.advance(-60,'day')
    col=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(start,end).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',80))
    def clear(im):
        scl=im.select('SCL'); good=scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return im.select(['B4','B3','B2']).updateMask(good)
    count=col.size().getInfo()
    if not count: raise RuntimeError('No Sentinel-2 scenes in context window')
    rgb=col.map(clear).median().visualize(bands=['B4','B3','B2'],min=0,max=3000,gamma=1.15).unmask(0,False)
    # 100 m context only; prediction grid remains 1 km.
    gg={'dimensions':{'width':640,'height':640},'affineTransform':{'scaleX':100,'shearX':0,'translateX':x,'shearY':0,'scaleY':-100,'translateY':y},'crsCode':'EPSG:3857'}
    arr=ee.data.computePixels({'expression':rgb,'fileFormat':'NUMPY_NDARRAY','grid':gg,'bandIds':['vis-red','vis-green','vis-blue']})
    rgb=np.stack([arr[n] for n in ['vis-red','vis-green','vis-blue']],axis=0).astype('uint8')
    with rasterio.open(path,'w',driver='GTiff',width=640,height=640,count=3,dtype='uint8',crs='EPSG:3857',transform=Affine(100,0,x,0,-100,y),compress='deflate') as f:f.write(rgb)
    desc=f'Sentinel-2 L2A | 60-day pre-target median | {count} intersecting scenes | 100 m display grid'
    meta.write_text(json.dumps({'description':desc,'target_date':date},indent=2)); return rgb.transpose(1,2,0)/255.,desc

def overlay(ax,m,color,e,alpha=.85):
    z=np.zeros((*m.shape,4)); from matplotlib.colors import to_rgb
    z[m,:3]=to_rgb(color); z[m,3]=alpha; ax.imshow(z,extent=e,origin='upper',interpolation='nearest',zorder=3)

def setup(ax,bg,e,lim,title):
    if bg is not None: ax.imshow(bg,extent=e,origin='upper',interpolation='nearest')
    else: ax.set_facecolor('#dce3d7')
    ax.set(xlim=lim[:2],ylim=lim[2:],aspect='equal',title=title)
    ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{T.transform(v,0)[0]:.2f}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{T.transform(0,v)[1]:.2f}°N'))
    ax.tick_params(labelsize=8); ax.annotate('N',(.95,.96),(.95,.82),xycoords='axes fraction',ha='center',color='white',bbox=dict(facecolor='#222',alpha=.8,pad=2),arrowprops=dict(arrowstyle='->',color='white'))
    # Geodesic ground distance at the scale bar latitude.
    x0=lim[0]+.06*(lim[1]-lim[0]); yy=lim[2]+.07*(lim[3]-lim[2]); dx=.22*(lim[1]-lim[0]); lon,lat=T.transform(x0,yy); lon2,lat2=T.transform(x0+dx,yy); km=G.inv(lon,lat,lon2,lat2)[2]/1000
    ax.plot([x0,x0+dx],[yy,yy],color='white',lw=4,zorder=8); ax.plot([x0,x0+dx],[yy,yy],color='black',lw=2,zorder=9); ax.text(x0+dx/2,yy,f'{km:.1f} km',ha='center',va='bottom',fontsize=8,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'),zorder=10)

def legend(fig,items):
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in items],loc='lower center',bbox_to_anchor=(.5,.045),ncol=min(4,len(items)),frameon=False,fontsize=10)

def finish(fig,path,title,desc):
    fig.suptitle(title,fontsize=17,fontweight='bold'); fig.text(.5,.012,desc,ha='center',fontsize=8,wrap=True); fig.tight_layout(rect=(0,.12,1,.92)); save(fig,path)

def export(dest,grid,hist,y,mask,preds):
    x,yy,s,e=grid_info(grid); tr=Affine(s,0,x,0,-s,yy); layers={'historical':hist,'observed':y,'evaluation_mask':mask,**preds}
    with rasterio.open(dest/'Fire_Layers.tif','w',driver='GTiff',width=64,height=64,count=len(layers),dtype='uint8',crs='EPSG:3857',transform=tr,compress='deflate') as f:
        for i,(name,m) in enumerate(layers.items(),1):f.write(m.astype('uint8'),i);f.set_band_description(i,name)
    feats=[]
    for name,m in layers.items():
        if name=='evaluation_mask':continue
        for geom,val in shapes(m.astype('uint8'),mask=m,transform=tr):
            feats.append({'type':'Feature','geometry':transform_geom('EPSG:3857','EPSG:4326',geom),'properties':{'layer':name}})
    (dest/'Fire_Layers.geojson').write_text(json.dumps({'type':'FeatureCollection','features':feats}))

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path.home()/'Desktop'/'AgniCast');p.add_argument('--count',type=int,default=1000);p.add_argument('--maps',type=int,default=8);p.add_argument('--event',action='append');p.add_argument('--project',default='gen-lang-client-0817614706');p.add_argument('--offline',action='store_true');a=p.parse_args()
    folder=a.base/'Model_Dataset'/'Common_1km_V5'/str(a.count); src=folder/'Final_Evaluation'; out=folder/'Geospatial_Visualizations';out.mkdir(exist_ok=True)
    ee=None
    if not a.offline:
        import ee
        try:ee.Initialize(project=a.project)
        except Exception:ee.Authenticate();ee.Initialize(project=a.project)
    thresholds=pd.read_csv(src/'Test_Metrics.csv',index_col=0).threshold.to_dict(); rows=[]
    with h5py.File(src/'Test_Predictions.h5','r') as h,h5py.File(folder/'AgniCast_Final_VIIRS.h5','r') as raw:
        ids=sorted(h,key=lambda k:(-int(h[k]['target'][:].sum()),k)); pos=[k for k in ids if h[k]['target'][:].sum()]; zero=[k for k in ids if not h[k]['target'][:].sum()]; selected=a.event or (pos[:max(0,a.maps-1)]+zero[:1])
        for k in selected:
            d=h[k]; r=raw['events'][k]; grid=json.loads(r.attrs['grid']); x,yy,s,e=grid_info(grid); date=str(d.attrs['target_date']); dest=out/k;dest.mkdir(exist_ok=True)
            hist=d['history'][:].astype(bool); mask=d['mask'][:].astype(bool); y=d['target'][:].astype(bool)&mask; preds={n:(d[n][:]>=thresholds[n])&mask for n in MODELS}; dyn=r['dynamic'][:]; static=r['static'][:]
            lon,lat=T.transform(x+32000,yy-32000); place=f'{lat:.3f}°N, {lon:.3f}°E'; bg=None; desc='No satellite background available; geographic grid only'
            if ee is not None:
                try:bg,desc=background(ee,grid,date,dest)
                except Exception as exc: print(f'{k}: background failed: {exc}',flush=True)
                try:
                    point=ee.Geometry.Point([lon,lat]); f=ee.FeatureCollection('FAO/GAUL/2015/level2').filterBounds(point).first().getInfo(); prop=f['properties'];place=f"{prop['ADM2_NAME']}, {prop['ADM1_NAME']} | {place}"
                except Exception as exc:print(f'{k}: district lookup unavailable: {exc}',flush=True)
            rr,cc=np.where(hist|y); pad=5000
            lim=(max(e[0],x+cc.min()*s-pad),min(e[1],x+(cc.max()+1)*s+pad),max(e[2],yy-(rr.max()+1)*s-pad),min(e[3],yy-rr.min()*s+pad)) if len(rr) else e
            foot=desc+' | Fire cells: 1 km projected grid; not burned-area perimeters. Unmarked cells do not establish fire absence.'
            for tag,bounds in [('Full',e),('Detail',lim)]:
                fig,axs=plt.subplots(2,2,figsize=(12,10));setup(axs.flat[0],bg,e,bounds,f'Satellite observations: {y.sum()} new cells');overlay(axs.flat[0],hist,C['history'],e);overlay(axs.flat[0],y,C['observed'],e)
                for ax,n,label in zip(axs.flat[1:],MODELS,LABELS):
                    m=preds[n];tp=int((m&y).sum());fp=int((m&~y).sum());fn=int((y&~m).sum());setup(ax,bg,e,bounds,f'{label}: {tp} of {y.sum()} detected\n{fp} unmatched predictions | {fn} missed');overlay(ax,hist,C['history'],e);overlay(ax,y&~m,C['observed'],e);overlay(ax,m&~y,C['only'],e);overlay(ax,m&y,C['correct'],e)
                    if tag=='Full':rows.append(dict(event=k,date=date,location=place,model=label,observed=int(y.sum()),correct=tp,unmatched=fp,missed=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))
                legend(fig,[(C['history'],'Previous fire detections'),(C['observed'],'Observed / missed new detections'),(C['only'],'Prediction only'),(C['correct'],'Correct prediction')]);finish(fig,dest/f'Comparison_{tag}.png',f'Where did new fire detections appear?\n{place} | {date}',foot+' | Evaluation restricted to eligible cells.')
            fig,axs=plt.subplots(1,4,figsize=(16,5)); dates=pd.date_range(end=pd.Timestamp(date),periods=4)
            for i,ax in enumerate(axs):
                setup(ax,bg,e,lim,dates[i].strftime('%d %b %Y')+ (' | Target' if i==3 else ' | Input'))
                if i<3:overlay(ax,dyn[i,0]>0,C['history'],e)
                else:overlay(ax,hist,C['history'],e,.55);overlay(ax,y,C['observed'],e)
            legend(fig,[(C['history'],'Historical detections'),(C['observed'],'New target-day detections')]);finish(fig,dest/'Fire_Timeline.png',f'From three days of observations to next-day progression\n{place}',foot)
            fig,axs=plt.subplots(1,2,figsize=(12,6));u,v=dyn[-1,4:6]; valid=np.isfinite(u)&np.isfinite(v)&(u!=-9999)&(v!=-9999); speed=np.where(valid,np.hypot(u,v),np.nan)
            for ax,m,title in zip(axs,[y,preds[MODELS[-1]]],['Observed new detections','AgniCast predicted detections']):
                setup(ax,bg,e,lim,title);overlay(ax,hist,C['history'],e);overlay(ax,m,C['observed'] if ax is axs[0] else C['only'],e); ri,ci=np.mgrid[2:64:5,2:64:5]; ok=valid[ri,ci]&(speed[ri,ci]>.05); ri=ri[ok];ci=ci[ok];q=ax.quiver(x+(ci+.5)*s,yy-(ri+.5)*s,u[ri,ci],v[ri,ci],color='white',edgecolor='black',linewidth=.6,scale=12,scale_units='inches',width=.007,zorder=6);ax.quiverkey(q,.1,.94,1,'1 m/s',coordinates='axes',labelcolor='white')
                if hist.any() and m.any():
                    hr,hc=np.argwhere(hist).mean(0);mr,mc=np.argwhere(m).mean(0);ax.annotate('',(x+(mc+.5)*s,yy-(mr+.5)*s),(x+(hc+.5)*s,yy-(hr+.5)*s),arrowprops=dict(arrowstyle='->',lw=3,color='#00ffff'),zorder=9)
            legend(fig,[(C['history'],'Historical detections'),(C['observed'],'Observed'),(C['only'],'Predicted'),('#00ffff','Centroid displacement')]);finish(fig,dest/'Wind_and_Progression.png',f'Wind direction and detected progression\n{place} | {date}',foot+' | Arrows: last input day mean wind; cyan: centroid displacement, not a fire trajectory.')
            fig,axs=plt.subplots(2,3,figsize=(13,9)); fields=[(static[0],'Elevation (m)','terrain'),(static[1],'Slope (degrees)','YlOrBr'),(dyn[-1,12],'NDVI','RdYlGn'),(dyn[-1,13],'NDMI','BrBG'),(dyn[-1,2],'Temperature (°C)','inferno'),(speed,'Mean-vector wind speed (m/s)','viridis')]
            for ax,(z,title,cmap) in zip(axs.flat,fields):
                setup(ax,None,e,lim,title);im=ax.imshow(np.where(np.isfinite(z)&(z!=-9999),z,np.nan),extent=e,origin='upper',cmap=cmap,interpolation='nearest');overlay(ax,hist,C['history'],e,.65);fig.colorbar(im,ax=ax,shrink=.7)
            finish(fig,dest/'Environmental_Context.png',f'Environmental inputs used by the model\n{place}', 'Existing extracted features; weather and vegetation retain their original effective resolution. Orange: historical fire cells.')
            export(dest,grid,hist,y,mask,preds);(dest/'Grid.json').write_text(json.dumps(grid));print('Saved',k,flush=True)
    pd.DataFrame(rows).to_csv(out/'Event_Results.csv',index=False);print('Saved',out)
if __name__=='__main__':main()
