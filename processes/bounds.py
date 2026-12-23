"""Independent, conservative bounds on the rating comparison at W=2."""
from integer import *
def main():
    out=[]
    for site in sites.index:
        p=resource(site)[0]
        down=np.maximum(0,np.floor(p*K).astype('int64')-1)
        up=np.ceil(p*K).astype('int64')+1
        for B in (48,168,336):
            def root(z,l,w):
                def fail(i):
                    return score(z,240*K,i,w*K,round(l*K),B*K,-1)>0
                lo,hi=-1,3*K
                if fail(hi):return np.inf
                while hi-lo>1:
                    mid=(lo+hi)//2
                    if fail(mid):lo=mid
                    else:hi=mid
                return hi
            # Verify that both optimistic constant-rating designs exist.
            high=root(up,.9,2)
            highhard=root(down,.9,2)
            low=root(down,.6,1)
            assert np.isfinite(high)==np.isfinite(highhard)
            pair=np.isfinite(highhard) and np.isfinite(low)
            gain=100*(1-2*low/(high-1)) if pair else np.nan
            out.append((site,B,(high-1)/K,highhard/K,2*low/K,pair,gain))
    df=pd.DataFrame(out,columns='site B best60_lower best60_upper worst40_upper paired margin_pct'.split())
    df.to_csv(OUT/'bounded_pairs.csv',index=False)
    for b,g in df[df.paired].groupby('B'):
        print(b,len(g),(g.margin_pct>0).sum(),g.margin_pct.median())
if __name__=='__main__':main()
