from frontier import *
from lp_check import matrix,audit
from scipy.optimize import linprog
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
def solve(args):
    site,S,I,W,L,ramp=args
    p,year,utc,R,*_=resource(site)
    n=len(p)
    eye=np.ones(n)
    rhs=[I*eye,W*eye,(Q-1)*eye,(1-L)*eye,p-1,eye*0]
    if W>L:rhs.append(eye)
    if ramp:rhs.extend([ramp*eye,ramp*eye])
    M=matrix(n,bool(ramp),W>L)
    bounds=np.zeros((2*n+1,2))
    bounds[:n,1]=S
    bounds[n:,1]=np.inf
    obj=np.zeros(2*n+1);obj[-1]=1.
    start=perf_counter()
    sol=linprog(obj,A_ub=M,b_ub=np.concatenate(rhs),bounds=bounds,method='highs-ipm',options={'threads':1,'time_limit':480})
    result=dict(site=site,S=S,I=I,W=W,L=L,ramp=ramp,B=sol.fun,status=sol.status,seconds=perf_counter()-start)
    print(result,flush=True)
    if sol.success:
        result.update(audit(sol.x,R,L,S,I,W,ramp,H))
        if site=='poland_kedzierzyn' and ramp==0 and I==.25:
            g,a,m,*_=explain(p,S,I,W,L,threshold(p,float(S),I,W,L)[0])
            s,b=sol.x[:n],sol.x[n:2*n]
            q=1+b-np.roll(b,1)
            pd.DataFrame(dict(utc=utc,p=p,x=q+s-np.roll(s,1),q=q,hydrogen=s,product=b,g=g,a=a,m=m)).to_csv(OUT/'schedule.csv.gz',index=False)
    return result
if __name__=='__main__':
    cases=[('poland_kedzierzyn',480,.25,1.,.6,r) for r in [0.,.045]]+[('poland_wloclawek',480,.25,1.,.6,0.),('spain_huelva',240,.5,1.,.6,0.)]
    with ProcessPoolExecutor(4) as executor:
        pd.DataFrame(executor.map(solve,cases)).to_csv(OUT/'longcheck.csv',index=False)
