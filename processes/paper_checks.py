"""Reconstruct the manuscript comparisons from the CSVs. No fitted parameters."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
R=Path(__file__).resolve().parent/'results'
def read(name):return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
def finite(df):return df.replace([np.inf,-np.inf],np.nan).dropna()
def pairs(df,name):return finite(df.pivot(index='site',columns='L',values=name))
def gain(m):return 100*(1-m[.6]/m[.9])
def eq(x,y):
    np.testing.assert_array_equal(x,y)
def rnd(x,y,n=1):
    np.testing.assert_array_equal(np.round(x,n),y)
def counts(x):return [int((x<=b+1e-7).sum()) for b in [0,24,48,168,1e6]]
def main():
    report=json.loads((R/'checks.json').read_text())
    eq([report[s] for s in ('matched_legacy','multi_run','zero_lower','false24','exhaustive','rigid','stock24','true24')],[405,137,68,12,100,1800,176,89])
    ag=read('grid')
    g=ag.query('year==0')
    eq([len(ag),len(g),g.site.nunique()],[18000,1800,15])
    eq(counts(g[g.L==.9].B),[64,129,135,144,144])
    eq(counts(g[g.L==.6].B),[64,260,332,545,705])
    for l,a,fail,both in [(.9,[129,144],[360,189,207],75),(.6,[183,327],[0,60,130],70)]:
        z=g[(g.L==l)&(g.W>=.9)]
        eq([counts(z.B)[i] for i in [1,3]],a)
        f=read('floor').query('L==@l').first_failure.value_counts()
        eq([f.get(k,0) for k in ['withdrawal','recharge','gas']],fail)
        eq(((g.L==l)&(g.state=='both')).sum(),both)
    z=g[g.state=='total']
    assert len(z)==5 and (z.site=='spain_sabinanigo').all() and (z.service_deficit>2377).all()
    def intervention(S=240,I=.5,W=1,L=.9,B=24):
        d=g.query('S==@S and I==@I and L==@L and W==@W')
        return (d.B<=B+1e-7).sum()
    eq([intervention(),intervention(S=480),intervention(W=1.2),intervention(B=1e6),intervention(I=1),intervention(L=.6),intervention(S=480,L=.6)],[0,0,0,0,7,2,12])
    p=read('plateau')
    t=p.query('S==240 and W==1')
    b=t[t.block=='base']
    z=pairs(b,'I_limit')
    assert len(z)==11 and (gain(z)>0).all()
    rnd(z.median().values,[.236,.781],3)
    rnd(gain(z).median(),68.8)
    eq([sum(b[b.L==l].B_sat<=48) for l in [.9,.6]],[8,0])
    for v,y in [('B_sat',[328.2,26.]),('B_105',[291.8,19.9]),('B_120',[251.4,11.2])]:
        rnd(pairs(b,v).median().values,y)
    ratio=z[(z>=.2).all(axis=1)&(z<=1).all(axis=1)]
    eq(len(ratio),8)
    rnd(gain(ratio).median(),67.3)
    m=read('min_I')
    def tank(j):return pairs(m[m.tank==j],'I')
    base=tank(0)
    eq(len(base),8)
    for j,n,y,s in [(24,8,21.1,21.1),(48,9,33.7,33.9),(168,11,58.3,55.1)]:
        eq(len(tank(j)),n)
        rnd(gain(tank(j)).median(),y)
        rnd(gain(tank(j).loc[base.index]).median(),s)
    rnd((100*(1-tank(24)/base)).median().values,[51.7,33.])
    rnd((100*(1-tank(48)/tank(24))).median()[.9],.06,2)
    rnd((100*(1-tank(48)/tank(24))).median()[.6],15.4)
    share=100*(z[.9]-tank(168)[.6])/(z[.9]-z[.6])
    rnd(share.median(),84.)
    print('Median paired %',gain(z).median(),'at 24 h',gain(tank(24)).median(),'capture at 168 h',share.median())
    d=read('intervals').merge(b,on=['site','L'],validate='1:1')
    eq(d.binding.value_counts().reindex(['floor','total','excluded']).values,[25,1,4])
    d=d[np.isfinite(d.I_limit)]
    assert ((d.I_limit>=d.I_low)&(d.I_limit<=d.I_high)&(d.B_sat>=d.B_low)&(d.B_sat<=d.B_high)).all()
    assert (d.I_high-d.I_low).max()<1e-8 and (d.B_high-d.B_low).max()<.00078
    c=read('certificates')
    x=c.B-c.single
    eq([len(x),sum(x>1e-5),c[x>1e-5].site.nunique(),sum((c.single<=24+1e-7)&(c.B>24+1e-7))],[721,137,14,12])
    rnd([x[x>1e-5].median(),x.max()],[3.03,53.77],2)
    w=pd.read_csv(R/'flow_schedule.csv.gz')
    assert len(w)==78888
    eq([w.a.sum(),w.g.sum(),(w.m*(1-w.a)).sum(),((1-w.m)*w.a).sum(),((1-w.m)*w.g).sum()],[9416,11897,765,2632,4348])
    rnd(w.p@w.m,4144.935,3)
    eq((w.a*(1-np.roll(w.a,1))).sum(),4)
    ds=w.hydrogen-np.roll(w.hydrogen,1)
    db=w['product']-np.roll(w['product'],1)
    assert max(abs(w.x-w.q-ds).max(),abs(w.q-1-db).max(),(w.x-w.p).max(),ds.max()-.25,-1-ds.min())<1e-7
    rnd(read('window').minimum.to_numpy()[1:],[59.36,214.24,1500.65],2)
    h=read('reference').query('rate==1.4')
    for year,row in zip([2015,2019,2023,0],[[.6233,.6233,.3272,.2873],[.3820,.3820,.1739,.1644],[.65,.65,.365,.3223],[.6872,.6872,.397,.367]]):
        rnd(h[h.year==year].sort_values('L',ascending=False)[['I24','I48']].values.ravel(),row,4)
    r=read('sensitivity')
    for block,row in zip(['base','wind25','wind75','rated10','rated14','sec57','over135','calm'],
        [[11,26,328.2,89,96],[6,85.1,1021.3,19,21],[11,51.1,312.7,82,92],[11,22.5,208.4,106,116],[10,30.1,364.2,85,90],[8,38.2,633.9,68,77],[8,41.3,700.7,60,73],[10,25.1,314.6,53,94]]):
        a=pairs(t[t.block==block],'B_sat')
        rr=r[r.block==block]
        assert len(rr)==240 and (a[.6]>a[.9]).all()
        rnd([len(a),a[.9].median(),a[.6].median(),*counts(rr.B)[1:3]],row)
    v=read('closure')
    for cap,row in [(24,[18,17]),(168,[30,43])]:
        y=v.B_annual<=cap+1e-7
        u=v.B_multi<=cap+1e-7
        eq([sum(y&~u),sum(~y&u)],row)
    r=read('rules')
    for cap,row in [(24,[389,233,205]),(168,[689,476,299])]:
        a=r[r.capacity==cap]
        eq([len(a)//2,*a[a.status=='closed'].groupby('mode').size()],row)
    v=read('derate_bound')
    eq([sum(k.W_lower>1) for _,k in v[v.L==.9].groupby('alpha')],[4,14,15])
    assert (v[v.L==.6].W_lower<=1).all()
    d=read('bounded_pairs')
    for cap,n,nwin in [(48,9,0),(168,11,9),(336,11,11)]:
        c=d[(d.B==cap)&d.paired]
        eq([len(c),sum(c.margin_pct>0)],[n,nwin])
    rnd(c.margin_pct.median(),33.4)
    lp=read('lp')
    d=lp[lp.ramp==0]
    eq([len(lp),len(d),d.B.count(),d.legacy_grid_status_match.sum()],[126,90,65,90])
    assert d.legacy_grid_abs_error_h.max()<5.15e-12 and d.grid_abs_error_h.max()<.00166
    for j in [0,6,12,24,48,96,168,336]:
        eq(d.B<=j+1e-7,d.grid_B<=j+1e-7)
    h=read('pressure')
    eq(len(h),72)
    eq([(k.B<=24+1e-7).sum() for k in (lp.query('S==240 and W==1 and ramp==0'),lp[lp.ramp>0],h[h.ramp==0],h[h.ramp>0])],[25,21,10,4])
    assert h[h.L==.9].status.eq('infeasible').all()
    j=read('ramp_I')
    assert len(j)==216 and j.status.eq('optimal').all() and j.dual_gap.abs().max()<4.73e-12
    assert max(j.max_residual.max(),d.max_residual.max(),lp.legacy_max_residual.max(),h.max_residual.max())<1e-7
    for l,vals in [(.6,[19.75,19.83,13.79]),(.9,[0,0,4.23])]:
        for ramp,val in zip([0,.30,.045],vals):
            f=j.query('L==@l and ramp==@ramp').pivot(index=['site_id','year'],columns='B',values='I')
            eq([len(f),sum(f[48]-f[168]>1e-5)],[9,9 if val else 0])
            rnd((100*(1-f[168]/f[48])).median(),val,2)
    d=read('confirm')
    assert len(d)==26 and d.gap_above.max()==0 and min(d.gap_below.min(),d.gap_I.min())>0
    d=read('network')
    assert len(d)==6 and ((d.gap==0)==(d.side>0)).all()
    print('Passed design, energy, mass, numerical and manuscript comparisons.')
if __name__=='__main__':main()

