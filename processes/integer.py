"""Directed-rounding interval verification for the baseline saturation endpoints."""
from frontier import *
K=10**10
@njit(cache=True)
def score(p,S,I,W,L,B,mode):
    # Costs and paths are int64. modes 0,1 fix product membership. -1 is unrestricted.
    best=-10**18
    first=2 if mode==1 else 0
    last=2 if mode==0 else 4
    for start in range(first,last):
        v=np.full(4,-10**18,np.int64);v[start]=0
        u=np.empty_like(v)
        for z in p:
            a,b,c,d=v
            u[0]=max(a,b,c,d)+max(0,L-z-W)
            u[1]=max(a-S,b,c-S,d)+max(-I,L-z)
            u[2]=max(a-B,b-B,c,d)+max(-K//2,K-z-W)
            u[3]=max(a-S-B,b-B,c-S,d)+max(-K//2-I,K-z)
            if mode==0:u[2]=u[3]=-10**18
            if mode==1:u[0]=u[1]=-10**18
            u,v=v,u
        best=max(best,v[start])
    return best
def main():
    sol=pd.read_csv(OUT/'plateau.csv')
    rows=[]
    for site,s in sites.iterrows():
        p=resource(site)[0]
        # outward expansion by one extra unit covers conversion to binary float
        down=np.floor(p*K).astype('int64')-1;down=np.maximum(0,down)
        up=np.ceil(p*K).astype('int64')+1
        for L in [.6,.9]:
            d=sol[(sol.block=='base')&(sol.S==240)&(sol.W==1)&(sol.site==site)&(sol.L==L)].iloc[0]
            args=lambda z,i,b,m:score(z,240*K,i,K,round(L*K),b,m)
            def root(z,m):
                low,high=-1,3*K
                if args(z,high,0,m)>0:return 9*K
                while high-low>1:
                    mid=(low+high)//2
                    if args(z,mid,0,m)>0:low=mid
                    else:high=mid
                return high
            f0,t0=root(up,0),root(up,1)
            f1,t1=root(down,0),root(down,1)
            if max(f0,t0)>3*K:
                assert not np.isfinite(d.B_sat)
                rows.append([site,L,'excluded',np.inf,np.inf,np.inf,np.inf])
                continue
            ilo=max(f0,t0)-1;ihi=max(f1,t1)
            assert ihi<=3*K
            family='floor' if f0-1>t1 else 'total' if t0-1>f1 else 'tie'
            # Hold upper rounded I and favorable p. Bisection with no tolerance.
            a,b=-1,len(p)*K
            while b-a>1:
                mid=(a+b)//2
                if args(up,ihi,mid,-1)>0:a=mid
                else:b=mid
            # For each nonconstant cut k>=1 the largest adverse perturbation is
            # T*(ihi-ilo) + sum(up-down) units. No need for feasibility at ilo.
            lower=max(0,a)/K;upper=(b+len(p)*(ihi-ilo)+int((up-down).sum()))/K
            assert abs(d.I_limit-ihi/K)<1e-8 and lower-1e-4<=d.B_sat<=upper+1e-4
            rows.append([site,L,family,ilo/K,ihi/K,lower,upper])
        print(site,flush=True)
    tab=pd.DataFrame(rows,columns='site L binding I_low I_high B_low B_high'.split())
    tab.to_csv(OUT/'intervals.csv',index=False)
    print(tab.groupby(['binding','L']).size(),(tab.B_high-tab.B_low).max(),(tab.I_high-tab.I_low).max())
if __name__=='__main__':main()
