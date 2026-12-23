from diagnose import *
def necessary(p,S,L,alpha=.5):
    u=S;rating=0.;peak=0;worst=0;stock=S
    for t,z in enumerate(p):
        req=(L-z)/(1-alpha+alpha*u/S)
        if req>rating:rating,peak,stock=req,t,u
        worst=max(worst,L-z-u)
        u=max(0.,min(S,u+z-L))
    return rating if worst<1e-8 else np.inf,peak,stock
def main():
    bounds=[];scales=[];stress=[]
    for site,s in sites.iterrows():
        p,y,t,*_=resource(site)
        for l in [.6,.9]:
            for a in [.1,.25,.5]:
                w,j,stock=necessary(p,240.,l,a)
                bounds.append([site,l,a,w,str(t[j]),p[j],stock])
        # Optimistic high floor has fully available ratings. Conservative
        # low floor uses only half of each rating all the time.
        for b in [24.,48.,168.,336.,1e6]:
            for W in [1.2,1.8,2.]:
                lower=crit(p,240.,W,.9,b)
                upper=2*crit(p,240.,W/2,.6,b)
                scales.append([site,b,W,lower,upper,upper<lower-1e-5 and np.isfinite(upper)])
        if site=='spain_huelva':
            D=s.nh3_equivalent_service_tph
            S=15.6e6*density/H/D
            W=1.4e6*density/24/H/D
            for period in [2019,0]:
                z=p[y==period] if period else p
                for l in [.9,.6]:
                    for loss in [0.,.01,.03]:
                        # Common feed loss downstream of manifold. Production
                        # and stocks scaled into units of delivered feed.
                        e=1-loss
                        b=threshold(z*e,S*e,W*e/2,W*e,l)[0]
                        w,j,stock=necessary(z*e,S*e,l)
                        stress.append([period,l,loss,b,W*e,w,j,stock])
        print(site,flush=True)
    for name,x,keys in [('derate_bound',bounds,'site L alpha W_lower UTC p stock'),('guarantee',scales,'site B W optimistic60 conservative40 strict'),('loss',stress,'year L loss B effective_W lower_W hour stock')]:
        pd.DataFrame(x,columns=keys.split()).to_csv(OUT/(name+'.csv'),index=False)
if __name__=='__main__':main()
