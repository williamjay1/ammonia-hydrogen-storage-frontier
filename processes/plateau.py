from diagnose import *
# Only constant-product masks can veto unlimited storage. Their minimum
# injection rating follows by bisection. Return the feasible endpoint.
def end(p,S,W,L):
    def ok(i):
        return max(const_cut(p,S,i,W,L,0),const_cut(p,S,i,W,L,1))<1e-8
    if not ok(3.):return np.inf,np.inf,'none',np.inf,np.inf
    x,y=0.,3.
    for _ in range(38):
        mid=(x+y)/2
        if ok(mid):y=mid
        else:x=mid
    code='floor' if const_cut(p,S,max(0.,x-1e-6),W,L,0)>1e-7 else 'total'
    if code=='floor' and const_cut(p,S,max(0.,x-1e-6),W,L,1)>1e-7:code='both'
    return y,threshold(p,S,y,W,L)[0],code,threshold(p,S,min(3.,1.05*y),W,L)[0],threshold(p,S,min(3.,1.20*y),W,L)[0]
if __name__=='__main__':
    rows=[]
    for site,s in sites.iterrows():
        for label,args in [('base',{}),('wind25',dict(share=.25)),('wind75',dict(share=.75)),('sec57',dict(sec=57)),('over135',dict(over=1.35)),('rated10',dict(rated=10)),('rated14',dict(rated=14)),('calm',{})]:
            p=resource(site,**args)[0]
            if label=='calm':
                j=np.argmin(np.convolve(p,np.ones(120),'valid'))
                p[j:j+120]=0.
            for S,W in ([(120.,1.),(240.,1.),(480.,1.),(240.,.9),(240.,1.2)] if label=='base' else [(240.,1.)]):
                for L in [.6,.9]:
                    rows.append((label,site,S,W,L,*end(p,S,W,L)))
        print(site,flush=True)
    pd.DataFrame(rows,columns='block site S W L I_limit B_sat limiting B_105 B_120'.split()).to_csv(OUT/'plateau.csv',index=False)
