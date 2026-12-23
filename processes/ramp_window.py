"""A lower bound with ramping. Solve on the preidentified Polish gas interval.
Relax boundary obligations on q and stocks (full opening inventories permitted)."""
from frontier import *
from scipy.optimize import linprog
from scipy import sparse
from time import perf_counter
def case(p,S,I,W,L,r):
    n=len(p);t=np.ones(n);z=sparse.csr_matrix((n,1))
    e=sparse.eye(n,format='csr')
    D=e-sparse.diags(t[:-1],-1,shape=(n,n))
    # Variables are opening and closing stocks for each hour, and common tank limit
    R=sparse.diags([-t,t],[0,1],shape=(n,n+1),format='csr')
    u=sparse.eye(n+1,format='csr')
    rows=[[R,None,z],[-R,None,z],[None,R,z],[None,-R,z],[R,R,z],[-R,-R,z],[None,u,-np.ones((n+1,1))]]
    rhs=[I*t,W*t,(Q-1)*t,(1-L)*t,p-1,t,np.zeros(n+1)]
    if r:
        m=(D@R)[1:,:];rows.extend([[None,m,z[1:]],[None,-m,z[1:]]]);rhs.extend([r*t[1:],r*t[1:]])
    M=sparse.bmat(rows,format='csc');b=np.concatenate(rhs)
    c=np.zeros(2*n+3);c[-1]=1.
    bounds=np.zeros((len(c),2));bounds[:n+1,1]=S;bounds[n+1:,1]=np.inf
    sol=linprog(c,A_ub=M,b_ub=b,bounds=bounds,method='highs-ds',options={'threads':1,'time_limit':300})
    ans=[r,sol.status,sol.fun,np.max(M@sol.x-b) if sol.success else None]
    print(ans,flush=True)
    return ans
if __name__=='__main__':
    d=pd.read_csv(OUT/'flow_schedule.csv.gz')
    assert (d.g.diff().fillna(0)>0).sum()==1
    w=d.p[d.g>0].to_numpy()
    print(len(w))
    pd.DataFrame([case(w,480,.25,1.,.6,r) for r in [0.,.3,.15,.045]],columns=['ramp','status','minimum','excess']).to_csv(OUT/'window.csv',index=False)
