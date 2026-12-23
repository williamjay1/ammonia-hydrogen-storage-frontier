from flow import *
from concurrent.futures import ProcessPoolExecutor
def check(z):
    site,I,L,B,epsilon=z
    a=test(site,240.,I+epsilon,1.,L,B+.001,1)
    b=test(site,240.,I,1.,L,B-.001,-1)
    c=test(site,240.,I-1e-6,1.,L,80000.,-1)
    return (site,I,L,B,a[-2],b[-2],c[-2],a[-1])
if __name__=='__main__':
    d=pd.read_csv(OUT/'plateau.csv',float_precision='round_trip')
    d=d[(d.S==240)&(d.W==1)&(d.block=='base')&np.isfinite(d.I_limit)]
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--fine',action='store_true',help='retain small nonzero gaps for the 1e-9 diagnostic')
    fine=parser.parse_args().fine
    cases=[(*z,1e-9 if fine else 1e-7) for z in d[['site','I_limit','L','B_sat']].itertuples(index=False,name=None)]
    with ProcessPoolExecutor(4) as executor:
        df=pd.DataFrame(executor.map(check,cases),columns='site I L B gap_above gap_below gap_I residual'.split())
    df.to_csv(OUT/('precision_1e9.csv' if fine else 'confirm.csv'),index=False)
    print(len(df),df.gap_above.max(),df.gap_below.min(),df.gap_I.min(),df.residual.max())
    assert (fine or (df.gap_above==0).all()) and (df.gap_below>0).all() and (df.gap_I>0).all()
