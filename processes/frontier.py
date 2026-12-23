"""Two stock circulation. Every capacity is in mean-service equivalents."""
from pathlib import Path
import numpy as np
from numba import njit
import pandas as pd
import hashlib,json
BASE=Path(__file__).resolve().parent
IN=BASE/'inputs'
OUT=BASE/'results'
H=1000*3*2.01588/(2*17.03052)
E=H*.052
A=1.6/3.6
C=H*.000587
Q=1.5
density=.00201588*101325/(8.31446261815324*288.15)
sites=pd.read_csv(IN/'eho_ammonia_site_clusters_v1_20260930.csv').set_index('site_id')
def resource(site,share=.5,rated=12,over=1.5,sec=52):
    cache=IN/'current_article_weather_cache'
    key=next(m for m in json.loads((cache/'weather_cache_manifest.json').read_text())['records'] if m['site_id']==site)
    file=cache/key['file']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==key['sha256']
    df=pd.read_csv(file)
    dt=pd.DatetimeIndex(pd.to_datetime(df.utc_interval_start,utc=True))
    assert len(dt)==166536 and (dt==pd.date_range('2005-01-01',periods=len(df),freq='h',tz='UTC')).all()
    years=dt.tz_convert(sites.loc[site,'timezone']).year.to_numpy()
    v=df.wind_speed_100m_ms.to_numpy()
    wind=np.where(v>=25,0,np.clip((v**3-27)/(rated**3-27),0,1))
    pv=df.pv_factor.to_numpy()
    train=(years>=2006)&(years<2015)
    test=(years>=2015)&(years<=2023)
    kw=over*(E+A)*share/wind[train].mean()
    ks=over*(E+A)*(1-share)/pv[train].mean()
    r=(kw*wind+ks*pv)[test]
    assert len(r)==78888 and np.isfinite(r).all() and np.min(r)>=0
    return np.minimum(r,3*E)/(H*sec/1000),years[test],dt[test],r,ks,kw

@njit(cache=True)
def const_cut(p,S,I,W,L,a):
    # g=0,1 at the end of the preceding hour. Fix product membership a.
    best=-1e30
    for init in range(2):
        x=0. if init==0 else -1e30
        y=0. if init==1 else -1e30
        for t in range(len(p)):
            z=p[t]
            b0=max(0.,L-z-W) if a==0 else max(1.-Q,1.-z-W)
            b1=max(-I,L-z) if a==0 else max(1.-Q-I,1.-z)
            x,y=max(x,y)+b0,max(x-S,y)+b1
        best=max(best,x if init==0 else y)
    return best

@njit(cache=True)
def cycle(p,S,I,W,L,B,trace=False):
    # Four closed paths. Backtracking is optional. State index g+2a.
    n=len(p)
    back=np.empty((4,n if trace else 1,4),np.int8)
    best=-1e30
    count=0
    root=0
    for init in range(4):
        x=np.full(4,-1e30)
        x[init]=0.
        k=np.zeros(4,np.int64)
        y=np.empty_like(x)
        l=np.empty_like(k)
        for t in range(n):
            z=p[t]
            for j in range(4):
                cost=S if j%2 else 0.
                r=0 if x[0]-cost>=x[1] else 1
                u=2 if x[2]-cost>=x[3] else 3
                v=x[r]-(cost if r==0 else 0.)-(B if j>=2 else 0.)
                w=x[u]-(cost if u==2 else 0.)
                prev=r if v>=w else u
                if trace: back[init,t,j]=prev
                if j==0: d=max(0.,L-z-W)
                elif j==1: d=max(-I,L-z)
                elif j==2: d=max(1.-Q,1.-z-W)
                else: d=max(1.-Q-I,1.-z)
                y[j]=max(v,w)+d
                l[j]=k[prev]+int(prev<2 and j>=2)
            x,y=y,x
            k,l=l,k
        if x[init]>best:
            best=x[init]
            count=k[init]
            root=init
    path=np.empty(n if trace else 0,np.int8)
    if trace:
        cur=root
        for t in range(n-1,-1,-1):
            path[t]=cur
            cur=back[root,t,cur]
        assert cur==root
    return best,count,path

@njit(cache=True)
def threshold(p,S,I,W,L):
    f=const_cut(p,S,I,W,L,0)
    d=const_cut(p,S,I,W,L,1)
    if max(f,d)>1e-7: return np.inf,f,d,0,0,0.
    B=0.
    last=0
    for step in range(100):
        v,k,_=cycle(p,S,I,W,L,B)
        if v<1e-7: return B,f,d,step,last,v
        assert k>0
        B+=v/k
        last=k
    raise ValueError('cut iterations')

def explain(p,S,I,W,L,B):
    val,k,state=cycle(p,S,I,W,L,max(0,B-1e-6),True)
    g=state%2
    a=state//2
    m=(np.where(a==0,L,0.)-p-W*(1-g)>=-I*g-Q*a).astype(int)
    eg=(g*(1-np.roll(g,1))).sum()
    ei=(g*(1-m)).sum()
    ew=(m*(1-g)).sum()
    rhs=a.sum()+L*(m*(1-a)).sum()-Q*(a*(1-m)).sum()-p@m-S*eg-I*ei-W*ew
    assert abs(rhs-B*k)<1e-4 and k>0
    return g,a,m,int(k),int(eg),int(ei),int(ew)

