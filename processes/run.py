from frontier import *
from itertools import product
from time import perf_counter

def row(site,period,p,S,I,W,L,block='base'):
    b,f,d,it,k,res=threshold(p,float(S),float(I),float(W),float(L))
    flag='both' if f>1e-7 and d>1e-7 else 'floor' if f>1e-7 else 'total' if d>1e-7 else 'finite' if b>1e-7 else 'rigid'
    return (block,site,period,S,I,W,L,b,flag,f,d,it,k,res)
cols='block site year S I W L B state floor_deficit service_deficit iterations last_entries violation'.split()
def main():
    start=perf_counter()
    grid=list(product([120,240,480],[.25,.5,1.,1.5],[.6,.75,.9,1.,1.2],[.6,.9]))
    rows=[];modes=[];track=[];meta=[]
    for site,s in sites.iterrows():
        p,y,dt,r,ks,kw=resource(site)
        meta.append([site,s.city_cluster,s.country,s.nh3_equivalent_service_tph,ks,kw,p.min(),p.mean(),len(p)])
        for year in [*range(2015,2024),0]:
            z=p[y==year] if year else p
            rows.extend(row(site,year,z,*d) for d in grid)
            D=s.nh3_equivalent_service_tph
            for n in range(1,11):
                gas=n*15.6e6*density/H/D
                w=n*1.4e6*density/24/H/D
                for l in [.6,.9,1.]:
                    modes.append(row(site,year,z,gas,w/2,w,l,'n'+str(n)))
            if site=='spain_huelva':
                for rate in [1.4,21.8/16]:
                    w=rate*1e6*density/24/H/D
                    for floor in np.arange(24,41)/40:
                        track.append(row(site,year,z,gas/10,w/2,w,round(floor,4),str(rate)))
        print(site,round(perf_counter()-start,1),flush=True)
    for name,x in [('grid',rows),('modules',modes),('huelva',track)]:
        pd.DataFrame(x,columns=cols).to_csv(OUT/(name+'.csv'),index=False)
    pd.DataFrame(meta,columns='site city country D pv_mw wind_mw min_p mean_p n'.split()).to_csv(OUT/'sites.csv',index=False)
if __name__=='__main__':main()
