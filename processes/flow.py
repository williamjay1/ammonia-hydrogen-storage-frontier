"""Independent fixed-tank network validation. Integral flows at precision 1e-10.
Round supplies down on feasible side, up on infeasible side. Save primal witness."""
from ortools.graph.python import max_flow
from frontier import *
from time import perf_counter
def test(site,S,I,W,L,B,side,write=False):
    p,year,utc,R,*_=resource(site)
    n=len(p);t=np.arange(n,dtype=np.int32)
    m=t;g=n+t;a=2*n+t
    source=3*n;sink=source+1
    scale=10**10
    start=perf_counter()
    mf=max_flow.SimpleMaxFlow()
    def link(u,v,w):
        return mf.add_arcs_with_capacity(np.broadcast_to(u,t.shape).copy(),np.broadcast_to(v,t.shape).copy(),np.broadcast_to(w,t.shape).astype(np.int64))
    # Source feeds the manifold. Mandatory synthesis L is sent to sink
    # directly and removes L from the product demand at the same hour.
    x=link(source,m,np.floor(p*scale) if side>0 else np.ceil(p*scale))
    c=link(m,g,round(I*scale));d=link(g,m,round(W*scale))
    q=link(m,a,round((Q-L)*scale))
    link(m,sink,round(L*scale));link(a,sink,round((1-L)*scale))
    s=link(g,np.roll(g,-1),round(S*scale))
    b=link(a,np.roll(a,-1),round(B*scale))
    assert mf.solve(source,sink)==mf.OPTIMAL
    gap=n*scale-mf.optimal_flow()
    print(site,side,round(B,6),gap,round(perf_counter()-start,2),flush=True)
    err=np.nan
    if gap==0:
        X,C1,D,Y,U,V=[mf.flows(i)/scale for i in [x,c,d,q,s,b]]
        Y+=L
        err=max(np.max(abs(X+D-C1-Y)),np.max(abs(U-np.roll(U,1)+Y-X)),np.max(abs(V-np.roll(V,1)+1-Y)),np.max(X-p),np.max(U)-S,np.max(V)-B)
        assert err<1e-8
        if write:
            gg,aa,mm,*_=explain(p,S,I,W,L,threshold(p,float(S),I,W,L)[0])
            pd.DataFrame(dict(utc=utc,p=p,x=X,q=Y,hydrogen=U,product=V,g=gg,a=aa,m=mm)).to_csv(OUT/'flow_schedule.csv.gz',index=False)
    return (site,S,I,W,L,B,side,gap/scale,err)
if __name__=='__main__':
    out=[]
    for site,S,I,W,L in [('poland_kedzierzyn',480.,.25,1.,.6),('poland_wloclawek',480.,.25,1.,.6),('spain_huelva',240.,.5,1.,.6)]:
        opt=threshold(resource(site)[0],S,I,W,L)[0]
        for side in [1,-1]:
            z=test(site,S,I,W,L,round(opt+side*1e-4,9),side,site=='poland_kedzierzyn')
            assert (z[-2]==0)==(side>0)
            out.append(z)
    pd.DataFrame(out,columns='site S I W L B side gap residual'.split()).to_csv(OUT/'network.csv',index=False)
