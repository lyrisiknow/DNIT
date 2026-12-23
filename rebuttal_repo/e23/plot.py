from stats23 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[r for r in read(base/'tables/E2_metrics.csv') if r['batch']=='A' and r['domain']=='union']
methods=['ComInf','TWIND','SIDN','TENDS','K-Lifts','PIND_proj','DNIT_sample','Fig5']
names={'roc':'ROC-AUC','ap':'Average precision','f1':'F1'}
colors=['#00406c','#ec5d16','#00846d','#ad4289','#978025','#527fc8','#694299','#cb2655']
def draw(fig_id,panels):
    cols=len(panels)
    fig,ax=plt.subplots(3,cols,figsize=(max(9,cols*3.5),9.2),squeeze=False)
    handles={}
    for col,(title,case,n) in enumerate(panels):
        for j,k in enumerate(names):
            a=ax[j,col]
            for t,method in enumerate(methods):
                if fig_id==5 and method not in ['ComInf','Fig5']:continue
                if fig_id!=5 and method=='Fig5':continue
                pts=[]
                for r in rows:
                    size,m=int(r['n']),int(r['m'])
                    if r['method']!=method or r['case']!=case or r[k]=='未取得':continue
                    if fig_id==4:
                        if n!=size:continue
                        x=m
                    else:
                        if (size<1000)!=(n<1000) or m!=(100 if n<1000 else 1000):continue
                        x=size
                    pts.append((x,float(r[k]),float(r[k+'_sd'])))
                if not pts:continue
                x,y,sd=np.array(sorted(pts)).T
                handles[method]=a.errorbar(x,y,yerr=sd,color=colors[t],lw=1.3,marker='os^DvxP*'[t],ms=4,capsize=2,label=method)
                a.set_xticks(x)
            if j==0:a.set_title(title,fontweight='bold')
            if j==2:a.set_xlabel('Cascades' if fig_id==4 else 'Nodes')
            if col==0:a.set_ylabel(names[k])
            a.spines[['top','right']].set_visible(False)
            a.grid(axis='y',alpha=.25)
            a.tick_params(labelsize=8)
    fig.legend(handles.values(),handles.keys(),loc='upper center',ncol=len(handles),fontsize=9,frameon=False)
    fig.text(.5,.012,'Mean ± sample SD across 5 cascade batches (10 for N=1000 and 1000, 1500 or 2000 cascades). Fixed topology per setting.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.savefig(base/'figures'/f'E2_fig{fig_id}.png',dpi=180)
    plt.close(fig)
sizes=[('LFR · 100 cascades','code',100),('LFR · 1,000 cascades','code',1000)]
draw(3,sizes)
draw(4,[('LFR · 100','code',100),('LFR · 1,000','code',1000),('Workplace','workplace',92),('Email','email',1005),('Mastodon','mastodon',1340)])
draw(5,sizes)
