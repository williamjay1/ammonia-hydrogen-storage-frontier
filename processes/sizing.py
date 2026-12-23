from diagnose import *
def floor_size(p,L,I=3.):
    d=np.maximum(-I,L-p)
    v=np.r_[0,np.cumsum(d)]
    return np.inf if v[-1]>1e-7 else max(np.max(v-np.minimum.accumulate(v)),v[-1]+np.max(np.maximum.accumulate(v)-v))
if __name__=='__main__':
    data=[]; refs=[];example=[]
    for site,s in sites.iterrows():
        p,y,t,*_=resource(site)
        for L in [.6,.9]:
            for I in [.25,.5,1.,1.5,3.]:
                refs.append((site,L,I,floor_size(p,L,I)))
            for b in [0.,6.,12.,24.,48.,96.,168.,336.,1e6]:
                data.append((site,L,b,crit(p,240.,1.,L,b)))
        if site=='spain_huelva':
            D=s.nh3_equivalent_service_tph
            S=15.6e6*density/H/D
            for rate in [1.36,1.3625,1.4]:
                W=rate*1e6*density/24/H/D
                for year in [0,2015,2019,2023]:
                    z=p if not year else p[y==year]
                    for L in [.9,.6]:
                        b=threshold(z,S,W/2,W,L)[0]
                        example.append((rate,year,L,S,W/2,W,b,crit(z,S,W,L,24.),crit(z,S,W,L,48.)))
        print(site,flush=True)
    for name,x,fields in [('min_I',data,'site L tank I'),('min_S',refs,'site L I floor_stock'),('reference',example,'rate year L S I W B I24 I48')]:
        pd.DataFrame(x,columns=fields.split()).to_csv(OUT/(name+'.csv'),index=False)
