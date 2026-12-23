from run import *
# One product interval, gas membership unrestricted. Exactly two cyclic flips.
@njit(cache=True)
def single(p,S,I,W,L):
    best=-1e30
    for start in range(4):
        x=np.full(6,-1e30)
        x[start%2]=0.
        y=np.empty_like(x)
        for z in p:
            for j in range(3):
                a=(start//2+j)%2
                b0=max(0.,L-z-W) if a==0 else max(1.-Q,1.-z-W)
                b1=max(-I,L-z) if a==0 else max(1.-Q-I,1.-z)
                u,v=x[2*j],x[2*j+1]
                if j:
                    u,v=max(u,x[2*j-2]),max(v,x[2*j-1])
                y[2*j]=max(u,v)+b0
                y[2*j+1]=max(u-S,v)+b1
            x,y=y,x
        best=max(best,x[4+start%2])
    return max(0.,best)

@njit(cache=True)
def causal(p,S,I,W,L,B,mode):
    # Warm start both full. A success is a closed repeat with no violations.
    s,a=S,B
    for turn in range(15):
        s0,a0=s,a
        for t in range(len(p)):
            z=p[t]
            low=max(L,1-a)
            high=min(Q,1+B-a,z+min(W,s))
            if high<low-1e-8: return 'fail',turn,t
            q=min(high,max(low,z if mode==0 else max(1.,z-min(I,S-s))))
            ds=min(z-q,I,S-s)
            s,a=s+ds,a+q-1
            assert -1e-7<=s<=S+1e-7 and -1e-7<=a<=B+1e-7 and -W-1e-7<=ds<=I+1e-7 and -1e-7<=ds+q<=z+1e-7
        if abs(s-s0)+abs(a-a0)<1e-7: return 'closed',turn,-1
    return 'open',turn,-1

def crit(p,S,W,L,B):
    ok=lambda i:cycle(p,S,i,W,L,B)[0]<1e-7 if B<1e6 else max(const_cut(p,S,i,W,L,0),const_cut(p,S,i,W,L,1))<1e-7
    if not ok(3.):return np.inf
    lo,hi=0.,3.
    for _ in range(25):
        mid=(lo+hi)/2
        if ok(mid):hi=mid
        else:lo=mid
    return hi

def main():
    grid=pd.read_csv(OUT/'grid.csv').query('year==0')
    witness=[]; policies=[]; ext=[]; rates=[];cross=[];trace=[]
    for site,s in sites.iterrows():
        p,y,dt,r,ks,kw=resource(site)
        for z in grid[grid.site==site].itertuples():
            S,I,W,L,B=float(z.S),z.I,z.W,z.L,z.B
            if not np.isfinite(B):continue
            if B>1e-7:
                g,a,m,k,h,i,w=explain(p,S,I,W,L,B)
                one=single(p,S,I,W,L)
                assert one<=B+1e-5
                witness.append([site,S,I,W,L,B,one,k,h,i,w,int((m*(1-a)).sum()),int(a.sum()),int(g.sum())])
            for b in [24,48,168,336]:
                if B>b+1e-7:continue
                for mode in [0,1]:
                    policies.append([site,S,I,W,L,b,mode,*causal(p,S,I,W,L,b,mode)])
        for label,args in [('stock',{}),('wind25',dict(share=.25)),('wind75',dict(share=.75)),('sec57',dict(sec=57)),('over135',dict(over=1.35)),('rated10',dict(rated=10)),('rated14',dict(rated=14)),('calm',{}),('base',{})]:
            u=resource(site,**args)[0] if args else p.copy()
            if label=='calm':
                j=np.argmin(np.convolve(u,np.ones(120),'valid'))
                u[j:j+120]=0.
            for S,I,W,L in product([240,480],[.5,1.],[.75,1.],[.6,.9]):
                if label=='stock':
                    if (I,W)!=(.5,.75):continue
                    I=W=3.
                ext.append(row(site,0,u,S,I,W,L,label))
        if site=='spain_huelva':
            D=s.nh3_equivalent_service_tph
            S=15.6e6*density/H/D
            w1,w0=np.array([1.4,21.8/16])*1e6*density/24/H/D
            for year in [*range(2015,2024),0]:
                u=p[y==year] if year else p
                for i,w,l in product([w0/2,w1/2],[w0,w1],[.6,.9]):
                    cross.append(row(site,year,u,S,i,w,l))
                for b,l in product([0.,2.,24.,48.,168.,1e6],[.6,.9]):
                    rates.append([year,S,w1,l,b,crit(u,S,w1,l,b)])
                if year==2019:
                    B=threshold(u,S,w1/2,w1,.9)[0]
                    g,a,m,*_=explain(u,S,w1/2,w1,.9,B)
                    trace=pd.DataFrame(dict(utc=dt[y==year],p=u,g=g,a=a,m=m))
        print(site,flush=True)
    for name,x,fields in [('certificates',witness,'site S I W L B single k gas_entries injection withdrawal floor product_hours gas_hours'),
                           ('rules',policies,'site S I W L capacity mode status warmup failure_hour'),
                           ('sensitivity',ext,' '.join(cols)),('ratings',rates,'year S W L capacity min_I'),
                           ('cross',cross,' '.join(cols))]:
        pd.DataFrame(x,columns=fields.split()).to_csv(OUT/(name+'.csv'),index=False)
    trace.to_csv(OUT/'huelva2019.csv',index=False)
if __name__=='__main__':main()
