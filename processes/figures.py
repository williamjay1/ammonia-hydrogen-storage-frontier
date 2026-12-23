from pathlib import Path
import numpy as np,pandas as pd,os,sys,matplotlib
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch,Rectangle
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
from matplotlib import font_manager
import scienceplots
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if os.getenv('SCIFIG_HOME'):
    sys.path.insert(0,os.getenv('SCIFIG_HOME'))
    from figstyle import apply_house_style,audit
    plt=apply_house_style(fontsize=8.6)
else:
    plt.style.use(['science','nature'])
    audit=None
plt.rcParams.update({'font.size':8.6,'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'axes.titlesize':9,'axes.labelsize':8.6,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.right':False,'axes.spines.top':False,'xtick.top':False,'ytick.right':False,'xtick.direction':'out','ytick.direction':'out','xtick.minor.visible':False,'ytick.minor.visible':False,'xtick.major.size':2.8,'ytick.major.size':2.8,'axes.linewidth':.6,'axes.edgecolor':'#47545F','axes.labelcolor':'#151B24','axes.labelpad':4,'xtick.major.pad':3,'ytick.major.pad':3,'axes.grid':False,'text.usetex':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.bbox':None,'legend.frameon':False,'svg.hashsalt':'tank'})
P=Path(__file__).resolve().parent
R=P/'results';D=P/'figures';D.mkdir(exist_ok=True)
def get(f):return pd.read_csv(R/(f+'.csv'))
def fig(h):return plt.figure(figsize=(5.86,h),dpi=140)
def save(f,name):
    f.canvas.draw()
    if audit:
        rep=audit(f,verbose=False)
        print(name,rep['tight_mm'],rep['min_font_pt'],rep['ok'])
        assert rep['ok']
    for ext in ('svg','pdf','png'):
        f.savefig(D/(name+'.'+ext),dpi=1000,facecolor='white')
    plt.close(f)
navy='#163C61';teal='#00786E';rust='#B34720';gold='#F4C682';gray='#697782';grid='#DDE4E7';ink='#15212F';sky='#6A9FBD'
def ttl(f,x,y,l,t):
    f.text(x,y,l,fontsize=11.4,weight='bold',color='black',va='baseline')
    f.text(x+.038,y,t,fontsize=9.1,weight='bold',color='black',va='baseline')
def legend(f,labels,cols,y,x=.52,sym=None):
    if sym is None:sym=['s']*len(labels)
    h=[Line2D([],[],color=c,marker=m,linestyle='none',markeredgewidth=0,markersize=6.2) for c,m in zip(cols,sym)]
    f.legend(h,labels,ncol=len(h),bbox_to_anchor=(x,y),loc='center',columnspacing=1.45,handletextpad=.45,handlelength=1,frameon=False,borderpad=0)
def plant():
    f=fig(2.56);ax=f.add_axes([.005,.005,.99,.99]);ax.axis('off');ax.set(xlim=(0,100),ylim=(0,44))
    def box(x,y,w,h,t,u,color=navy,bg='#F0F5F9'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07,rounding_size=1.05',fc=bg,ec=color,lw=.82))
        ax.text(x+w/2,y+h*.645,t,ha='center',va='center',weight='bold',fontsize=8.15,color=ink)
        ax.text(x+w/2,y+h*.30,u,ha='center',va='center',fontsize=7.85,color=color)
    def ar(x,y,r,z,c=navy):
        ax.add_patch(FancyArrowPatch((x,y),(r,z),arrowstyle='-|>',mutation_scale=9,lw=1.1,color=c,shrinkA=.35,shrinkB=.6))
    def tx(x,y,t,col=ink):
        ax.text(x,y,t,ha='center',va='center',color=col,fontsize=7.7)
    box(1,32,22,10,'Wind and PV','Hourly supply')
    box(1,14,22,10,'Electrolysis','Up to 3 × feed')
    box(34,14,23,10,'Synthesis','Floor to 1.5 ×',teal,'#EDF8F5')
    box(34,32,23,10,'Auxiliaries','Grid backup',gray,'#F6F7F9')
    box(67,14,17,10,'Ammonia','B hours',teal,'#EDF8F5')
    box(18,1,25,8,'Hydrogen store','S hours',rust,'#FFF5EB')
    ar(12,32,12,24)
    ar(23,19,34,19);tx(28.4,21.8,r'$\mathrm{H}_{2}$')
    ar(57,19,67,19,teal);tx(62,21.8,r'$\mathrm{NH}_{3}$',teal)
    ar(84,19,99,19,teal);tx(92,22.2,'Delivery',teal);tx(92,15.9,'1 t/h',teal)
    ar(26.5,19,26.5,9,rust);ar(30.5,9,30.5,19,rust)
    ax.scatter([26.5,30.5],[19,19],s=7,color=navy,zorder=4)
    tx(24.6,12.7,'I',rust);tx(32.9,12.7,'W',rust)
    ar(45.5,32,45.5,24,gray)
    ar(23,37,34,37,gray)
    tx(28.4,39.5,'Power',gray)
    tx(77,37.7,'Auxiliary demand covers',ink)
    tx(77,34.4,'nitrogen, loop and compression',ink)
    ax.plot([60,60],[33,40],lw=1.2,c=gray)
    ax.text(51,7.3,'I    Maximum injection',color=rust,weight='bold',fontsize=8,va='center')
    ax.text(51,3.2,'W  Maximum withdrawal',color=rust,weight='bold',fontsize=8,va='center')
    save(f,'plant')
def paired():
    f=fig(4.05);d=get('plateau');d=d[(d.S==240)&(d.W==1)&(d.block=='base')]
    m=get('sites').set_index('site')
    labels=['Grand-Quevilly','Grandpuits','Le Havre','Ottmarsheim','Ferrara','Geleen','Sluiskil','Kędzierzyn','Police','Puławy','Tarnów','Włocławek','Huelva','Puertollano','Sabiñánigo']
    labs=[co+'   '+l for co,l in zip(['FR']*4+['IT']+['NL']*2+['PL']*5+['ES']*3,labels)]
    y=np.arange(15)
    for k,(x,name,t,xlim,xticks) in enumerate([(.229,'I_limit','Injection rating',(0,1.53),[0,.5,1,1.5]),(.645,'B_sat','Ammonia tank (h)',(0,1370),[0,400,800,1200])]):
        ax=f.add_axes([x,.129,.332,.751]);ttl(f,x-.014,.939,'ab'[k],t)
        a=d.pivot(index='site',columns='L',values=name).loc[m.index].replace(np.inf,np.nan)
        for j in [3.5,4.5,6.5,11.5]:ax.axhline(j,lw=.45,color=grid,zorder=0)
        ax.hlines(y,a[.6],a[.9],colors='#95A6B0',lw=1.2)
        for l,col,marker in [(.6,teal,'o'),(.9,rust,'s')]:
            ax.scatter(a[l],y,c=col,s=22,marker=marker,edgecolor='white',lw=.4,zorder=4)
        ax.set(yticks=y,yticklabels=labs if not k else [],ylim=(14.67,-.67),xticks=xticks,xlim=xlim)
        ax.tick_params(axis='y',length=0,pad=7);ax.spines['left'].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid,linewidth=.46)
    legend(f,['60% floor','40% floor'],[rust,teal],.03,.59,['s','o'])
    save(f,'paired')
def frontier():
    f=fig(2.84);a=f.add_axes([.096,.222,.36,.606]);b=f.add_axes([.602,.222,.375,.606])
    ttl(f,.02,.931,'a','Minimum injection rating');ttl(f,.535,.931,'b','Coverage at each tank size')
    x=[0,6,12,24,48,96,168,336];idx=np.arange(len(x))
    for l,col,s,shift in [(.9,rust,'s',-.2),(.6,teal,'o',.2)]:
        d=get('min_I');d=d[d.L==l].pivot(index='site',columns='tank',values='I')
        v=d[d[0]<3][x].quantile([.25,.5,.75],axis=0).values
        a.fill_between(idx,v[0],v[2],color=col,alpha=.12,lw=0)
        a.plot(idx,v[1],marker=s,color=col,mec='white',mew=.35,ms=4.4,lw=1.4)
        n=np.sum(np.isfinite(d[x]),axis=0)
        h=get('plateau');h=h[(h.block=='base')&(h.L==l)&(h.W==1)&(h.S==240)]
        ns=[(h.B_sat<=i).sum() for i in x]
        b.bar(idx+shift,n,width=.345,color=col,alpha=.21,edgecolor='none')
        b.bar(idx+shift,ns,width=.345,color=col,edgecolor='none')
    a.set(ylim=(0,1.8),yticks=[0,.4,.8,1.2,1.6]);b.set(ylim=(0,15.5),yticks=range(0,16,3),ylabel='Locations')
    for ax in [a,b]:
        ax.set(xticks=idx,xticklabels=x,xlim=(-.55,7.55),xlabel='Usable tank (h)')
        ax.tick_params(axis='x',length=0,pad=4,labelsize=7.4)
        ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.52)
    legend(f,['60% floor','40% floor'],[rust,teal],.036,.24,['s','o'])
    f.text(.765,.037,'Dark bars reach the limit',fontsize=8,ha='center',va='center')
    save(f,'frontier')
def windows():
    f=fig(3.21);d=pd.read_csv(R/'flow_schedule.csv.gz')
    d.index=pd.to_datetime(d.utc,utc=True)
    daily=d[['hydrogen','product']].resample('D').last()
    dt=d.index
    start=np.where(d.a.diff()==1)[0];end=np.where(d.a.diff()==-1)[0]
    for k,(y,series,c,mx,yt) in enumerate([(.572,'hydrogen',navy,480,[0,120,240,360,480]),(.132,'product',teal,54,[0,18,36,54])]):
        ax=f.add_axes([.097,y,.885,.29])
        ttl(f,.027,y+.341,'ab'[k],('Hydrogen inventory (h)','Ammonia inventory (h)')[k])
        for r,s in zip(start,end):ax.axvspan(dt[r],dt[s],facecolor='#FFE5BD',lw=0)
        ax.plot(daily.index+pd.Timedelta(hours=23),daily[series],lw=.86,c=c)
        for z in [start-1,end-1]:ax.scatter(dt[z],d[series].iloc[z],color=c,s=14,edgecolor='white',lw=.45,zorder=4)
        ax.set(xlim=(pd.Timestamp('2015-09-10'),pd.Timestamp('2017-03-19')),ylim=(-.064*mx,1.06*mx),yticks=yt)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.tick_params(axis='x',labelbottom=bool(k))
    save(f,'windows')
def operation():
    f=fig(2.75)
    a=f.add_axes([.088,.26,.357,.579]);b=f.add_axes([.728,.26,.235,.579])
    ttl(f,.012,.933,'a','Closed schedules');ttl(f,.52,.933,'b','Annual passes at 24 h')
    d=get('rules');t=np.arange(4);bs=[24,48,168,336]
    a.set(xticks=t,xticklabels=bs,ylim=(0,900),yticks=[0,200,400,600,800],xlabel='Usable tank (h)')
    for j,c in enumerate([navy,teal,rust]):
        v=d[d['mode']==max(0,j-1)]
        if j:v=v[v.status=='closed']
        a.bar(t+(j-1)*.243,v.groupby('capacity').size().loc[bs],width=.213,color=c,ec='none')
    a.set_axisbelow(True);a.grid(axis='y',color=grid,lw=.43)
    p=get('pressure')
    v=[(p[p.ramp==r][k]<=24+1e-7).sum() for k in ['B_constant','B'] for r in [0,.045]]
    b.barh(np.arange(4),v,color=[navy,sky,teal,rust],height=.56,ec='none')
    b.set(xlim=(0,36),xticks=[0,12,24,36],ylim=(3.55,-.55),yticks=range(4),yticklabels=['Base','Ramp','Derating','Both'],xlabel='Designs')
    b.tick_params(axis='y',length=0,pad=4)
    for i,val in enumerate(v):b.text(val+1.5,i,str(val),ha='left',va='center',fontsize=8)
    legend(f,['Full information','Follow feed','Favor injection'],[navy,teal,rust],.047,.465)
    save(f,'operation')
if __name__=='__main__':
    for fn in [plant,paired,frontier,windows,operation]:fn()
