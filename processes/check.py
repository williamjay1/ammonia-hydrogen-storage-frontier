from diagnose import *
import platform,scipy,numba
def equal(a,b):
    return abs(a-b)<1e-6 or (np.isinf(a) and np.isinf(b))
def verify_tiny():
    rng=np.random.default_rng(2831)
    count=0
    for n in range(2,7):
        # Exhaustive subsets excluding the root. Both cut orientations enumerated.
        m,g,a=np.array(list(product([0,1],repeat=3*n)),dtype=np.int8).reshape(-1,3,n).transpose(1,0,2)
        entries=lambda v:(v*(1-np.roll(v,1,axis=1))).sum(1)
        k=entries(a);h=entries(g)
        for rep in range(20):
            p=rng.choice([0.,.1,.4,.7,1.,1.4,2.,3.],n)
            S,I,W,L=rng.choice([0.,.2,1.,2.]),rng.choice([0.,.5,1.]),rng.choice([.6,.8,1.]),rng.choice([.6,.9,1.])
            u=(a+L*m*(1-a)-Q*a*(1-m)-p*m-I*g*(1-m)-W*m*(1-g)).sum(1)-S*h
            rev=(L*(1-m)*a-Q*(1-a)*m-a-I*(1-g)*m-W*g*(1-m)).sum(1)-S*h
            assert np.max(rev)<=1e-9
            floor=np.max(u[a.sum(1)==0]);total=np.max(u[a.sum(1)==n])
            buf=np.inf if max(floor,total)>1e-7 else max(0,(u[k>0]/k[k>0]).max())
            b,f,d,*_=threshold(p,S,I,W,L)
            assert equal(b,buf) and equal(f,floor) and equal(d,total)
            assert equal(single(p,S,I,W,L),max(0,u[k==1].max()))
            count+=1
    return count
def main():
    report={'python':platform.python_version(),'scipy':scipy.__version__,'pandas':pd.__version__,'numpy':np.__version__,'numba':numba.__version__}
    report['exhaustive']=verify_tiny()
    g=pd.read_csv(OUT/'grid.csv')
    keys=['site','S','I','W','L']
    assert len(g)==18000 and not g.duplicated(keys+['year']).any()
    for col in keys[1:]:
        sl=g.sort_values(col,ascending=(col!='L'))
        diff=sl.groupby([v for v in keys+['year'] if v!=col]).B.diff()
        assert (diff.dropna()<=1e-5).all()
    report['max_passes']=int(g.iterations.max())
    report['max_violation']=float(g.violation.abs().max())
    module=pd.read_csv(OUT/'modules.csv')
    o=pd.read_csv(IN/'archive405.csv').rename(columns={'site_id':'site','weather_year':'year'})
    o['L']=o.process_case.map({'rigid':1.,'flex_ml0p6_b24':.9,'flex_ml0p4_b24':.6})
    module['n']=module.block.str[1:].astype(int)
    res=module[(module.year>0)&(module.B<=np.where(module.L==1,0.,24.)+1e-7)].groupby(['site','year','L']).n.min().reset_index()
    v=o.merge(res,validate='1:1')
    v.to_csv(OUT/'replication.csv',index=False)
    assert len(v)==405 and (v.n==v.minimum_feasible_modules).all()
    report['matched_legacy']=len(v)
    u=g.query('year==0')
    j=g[g.year>0].groupby(keys).B.max().reset_index().merge(u,on=keys,suffixes=['_annual','_multi'])
    j.to_csv(OUT/'closure.csv',index=False)
    cert=pd.read_csv(OUT/'certificates.csv')
    assert len(cert)==len(u[u.state.eq('finite')])
    report['multi_run']=int((cert.B-cert.single>1e-5).sum())
    report['zero_lower']=int((cert.single<1e-7).sum())
    report['false24']=int(((cert.single<=24+1e-7)&(cert.B>24+1e-7)).sum())
    # independent rigid test. The required deficit is the maximum circular subarray.
    for site,s in sites.iterrows():
        p,*_=resource(site)
        for i,w in product([.25,.5,1.,1.5],[.6,.75,.9,1.,1.2]):
            d=np.maximum(-i,1-p)
            z=np.r_[0,np.cumsum(d)]
            t=max(np.max(z-np.minimum.accumulate(z)),z[-1]+np.max(np.maximum.accumulate(z)-z))
            for S in (120,240,480):
                valid=(z[-1]<=1e-7 and d.max()<=w+1e-7 and t<=S+1e-7)
                check=u.query('site==@site and S==@S and I==@i and W==@w')
                assert len(check)==2 and ((check.B<=1e-7)==valid).all()
    report['rigid']=len(u)
    d=pd.read_csv(OUT/'sensitivity.csv')
    kk=['site','S','L']
    xx=d[d.block=='base'].merge(d[d.block=='stock'][kk+['B']],on=kk,suffixes=['','_stock'])
    assert (xx.B+1e-6>=xx.B_stock).all()
    report['stock24']=int((xx.B_stock<=24+1e-7).sum())
    report['true24']=int((xx.B<=24+1e-7).sum())
    # Climate paths, not presumed independent samples
    counts=[]
    for l in [.6,.9]:
        for b in [0,6,12,24,48,96,168,336,1e6]:
            for loc,d in u[u.L==l].groupby('site'):
                counts.append([l,b,loc,(d.B<=b+1e-7).sum()])
    pd.DataFrame(counts,columns=['L','B','site','count']).to_csv(OUT/'counts.csv',index=False)
    # Isolate possible binding mechanisms under the floor test.
    diag=[]
    for site in sites.index:
        p,*_=resource(site)
        for z in u[u.site==site].itertuples():
            d=np.maximum(-z.I,z.L-p)
            v=np.r_[0,np.cumsum(d)]
            r=max(np.max(v-np.minimum.accumulate(v)),v[-1]+np.max(np.maximum.accumulate(v)-v))
            mode='withdrawal' if d.max()>z.W+1e-7 else 'recharge' if v[-1]>1e-7 else 'gas' if r>z.S+1e-7 else 'pass'
            assert (mode=='pass')==(z.floor_deficit<=1e-7)
            diag.append([site,z.S,z.I,z.W,z.L,mode,d.max(),v[-1],r])
    pd.DataFrame(diag,columns=keys+['first_failure','peak','net','swing']).to_csv(OUT/'floor.csv',index=False)
    print(report)
    (OUT/'checks.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
