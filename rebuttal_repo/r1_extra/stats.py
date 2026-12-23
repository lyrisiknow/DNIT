from score import *
from collections import defaultdict
from itertools import product
from statistics import mean,stdev
from html import escape
def main():
    rows=[]; meta=[]
    extra=[(q.name.split('_')[0],*map(int,q.name.split('_')[1:])) for q in Path('runs').iterdir() if q.name.split('_')[0] in ('workplace','email','mastodon')]
    for t in list(jobs())+sorted(extra):
        d=folder(t)
        if not (d/'meta.json').exists():continue
        meta.append(json.loads((d/'meta.json').read_text()))
        for path in sorted(d.glob('*.json')):
            if path.stem!='meta':rows.extend(json.loads(path.read_text()))
    save('inputs',meta);save('runs',rows)
    groups=defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in ('case','n','m','method','rule'))
        groups[key][r['rep']]=r
    summary=[]
    for k,g in sorted(groups.items()):
        r=dict(zip(['case','n','m','method','rule'],k))
        r['reps']=len(g)
        for stat in ('roc','ap','upper_ap','f1','precision','recall'):
            x=[a[stat] for a in g.values() if a[stat]!=None]
            r[stat]=mean(x) if x else None
            r[stat+'_sd']=stdev(x) if len(x)>1 else None
        summary.append(r)
    save('summary',summary)
    def lookup(point,method,metric):
        rule='dual' if method in ('ComInf','ComInfLong','Detected','CommonPlant','CommonDetect') else 'global' if method in ('None','Fig5','DNIT_sample') else 'positive' if method=='PIND_proj' else 'binary'
        if method.endswith('_global'):method=method[:-7];rule='global'
        return {i:r[metric] for i,r in groups.get((*point,method,rule),{}).items() if r[metric]!=None}
    def minus(a,b):return {i:a[i]-b[i] for i in sorted(a.keys()&b.keys())}
    pairs=[];details=[]
    def add(pt,kind,metric,left,right,diff):
        if len(diff)<5:return
        case,n,m=pt
        v=np.array(list(diff.values()))
        bs=np.random.default_rng(827).choice(v,(20000,len(v))).mean(1)
        low,high=np.quantile(bs,[.025,.975])
        p=np.mean(np.abs(np.asarray(list(product([-1,1],repeat=len(v))))@v)>=abs(v.sum())-1e-13)
        h=dict(case=case,n=n,m=m,family=kind,metric=metric,left=left,right=right)
        pairs.append(dict(**h,reps=len(v),delta=v.mean(),sd=v.std(ddof=1),low=low,high=high,p=p,holm=0))
        details.extend(dict(**h,rep=i,delta=x) for i,x in diff.items())
    for pt in sorted(set(k[:3] for k in groups)):
        case,n,m=pt
        def compare(kind,metric,a,b):
            add(pt,kind,metric,a,b,minus(lookup(pt,a,metric),lookup(pt,b,metric)))
        if case in ('email','workplace','mastodon'):
            for b in ['TWIND','SIDN','TENDS','K-Lifts','PIND_proj','DNIT_sample']:
                compare('empirical_'+b,'f1','ComInf',b)
        if case=='code':
            for b in ['TWIND','SIDN','TENDS','K-Lifts','PIND_proj','DNIT_sample','Fig5']:
                compare('base_'+b,'f1','ComInf',b)
            compare('figure5','ap','ComInf','Fig5')
            compare('long','f1','ComInfLong','TWIND')
        if m==1000 and n>=1000:
            for a,b in [('ComInf','None'),('Detected','None'),('Detected','ComInf'),('CommonPlant','None'),('CommonDetect','None'),('CommonDetect','CommonPlant')]:
                compare('labels','ap',a,b)
                if case=='two':
                    q=('equal',n,m)
                    effect=minus(minus(lookup(pt,a,'ap'),lookup(pt,b,'ap')),minus(lookup(q,a,'ap'),lookup(q,b,'ap')))
                    add(('two-equal',n,m),'interaction','ap',a,b,effect)
            for a in ['ComInf','Detected','CommonPlant','CommonDetect']:compare('threshold','f1',a,a+'_global')
    for family in set(r['family'] for r in pairs):
        items=sorted([r for r in pairs if r['family']==family],key=lambda a:a['p'])
        adj=0
        for j,r in enumerate(items):
            adj=max(adj,min(1,r['p']*(len(items)-j)))
            r['holm']=adj
    save('pairs',pairs);save('differences',details)
    def val(r,k):return '—' if r[k]==None or r[k+'_sd']==None else f"{r[k]:.5f} ± {r[k+'_sd']:.5f}"
    lines=['# R1 第 2、3 项配对补实验','','代码规则为 code，论文 2∶1 为 two，等均值 1∶1 为 equal。每项按独立级联轮次报告均值 ± 样本标准差。原稿图件的均值及方差均未改写。','','[完整汇总](tables/summary.csv) · [逐次结果](tables/runs.csv) · [配对区间](tables/pairs.csv) · [逐轮差值](tables/differences.csv) · [输入](tables/inputs.csv) · [误差条](errors.svg)','']
    def tab(title,names,body):
        lines.extend(['## '+title,'','|'+names.replace(' ','|')+'|','|'+'---|'*len(names.split()),*['|'+'|'.join(map(str,v))+'|' for v in body],''])
    core=[r for r in summary if r['case']=='code' and r['n']==1000 and r['method'] not in ('CommonPlant','CommonDetect','Detected','None') and not(r['method'] in ('ComInf','ComInfLong') and r['rule']=='global')]
    tab('图 4 · LFR Medium','级联 方法 次数 AP F1 精确率 召回率',[[r['m'],r['method'],r['reps'],*[val(r,k) for k in ['ap','f1','precision','recall']]] for r in core])
    def ci(r):
        return [r['reps'],f"{r['delta']:+.6f}",f"[{r['low']:+.6f}, {r['high']:+.6f}]",f"{r['p']:.5f}",f"{r['holm']:.5f}"]
    tab('ComInf 减 TWIND · 配对 F1','级联 次数 差值 95%区间 p Holm',[[r['m'],*ci(r)] for r in pairs if r['n']==1000 and r['family']=='base_TWIND'])
    tab('历史预算复核 · ComInfLong 减 TWIND','级联 次数 差值 95%区间 p Holm',[[r['m'],*ci(r)] for r in pairs if r['family']=='long'])
    tab('标签对照 · N=1000，级联数=1000','设定 方法 阈值 次数 ROC-AUC AP F1',[[r['case'],r['method'],r['rule'],r['reps'],*[val(r,k) for k in ['roc','ap','f1']]] for r in summary if r['n']==r['m']==1000 and r['method'] in ['ComInf','None','Detected','CommonPlant','CommonDetect','Fig5']])
    tab('标签及交互差 · N=1000','设定 左 右 指标 次数 差值 95%区间 p Holm',[[r['case'],r['left'],r['right'],r['metric'],*ci(r)] for r in pairs if r['n']==1000 and r['family'] in ['labels','interaction','threshold']])
    tab('图 3、5 · 固定 LFR 拓扑','节点 级联 方法 次数 AP F1',[[r['n'],r['m'],r['method'],r['reps'],val(r,'ap'),val(r,'f1')] for r in summary if r['case']=='code' and r['m']==(100 if r['n']<1000 else 1000) and (r['method'],r['rule']) in [('ComInf','dual'),('Fig5','global')]])
    labelmeta=[r for r in meta if r['n']==r['m']==1000]
    tab('控制条件 · 1000 节点和 1000 级联','设定 次数 内部概率 外部概率 全边均值 平均激活 过滤比例 平均检测社区数',[[case,len(g),*[f'{mean(r[k] for r in g):.5f}' for k in ['in_p','out_p','mean_p','size','rejected','detected']]] for case in ['code','two','equal'] if (g:=[r for r in labelmeta if r['case']==case])])
    tab('图 4 · 经验拓扑上的模拟传播','拓扑 级联 方法 次数 AP F1',[[r['case'],r['m'],r['method'],r['reps'],val(r,'ap'),val(r,'f1')] for r in summary if r['case'] in ('email','workplace','mastodon') and not(r['method']=='ComInf' and r['rule']=='global')])
    Path('results.md').write_text('\n'.join(lines))
    plot=[r for r in summary if r['case']=='code' and r['reps']>=5 and (r['method'] not in ('CommonPlant','CommonDetect','Detected','None')) and not(r['method'] in ('ComInf','ComInfLong') and r['rule']=='global')]
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{90+24*len(plot)}" font-family="sans-serif" font-size="14"><rect width="100%" height="100%" fill="white"/><text x="20" y="24" font-weight="bold">LFR  |  fixed graph, independent cascades  |  F1 mean ± sample SD</text>']
    for j in range(11):
        x=268+j*54
        svg.append(f'<path stroke="#dde5ef" d="M{x} 60v{len(plot)*24}"/><text x="{x-9}" y="52">{j/10:.1f}</text>')
    for j,r in enumerate(plot):
        y=74+j*24
        x=268+r['f1']*540
        w=540*r['f1_sd']
        color='#b45309' if r['method']=='ComInf' else '#156a85'
        svg.append(f'<text x="16" y="{y+5}">{r["n"]} × {r["m"]}   {escape(r["method"])}</text><path d="M{x-w} {y}h{2*w} M{x-w} {y-4}v8 M{x+w} {y-4}v8" stroke="{color}" stroke-width="2"/><circle cx="{x}" cy="{y}" r="4" fill="{color}"/><text x="830" y="{y+5}">{r["f1"]:.3f} ± {r["f1_sd"]:.3f}</text>')
    Path('errors.svg').write_text('\n'.join(svg+['</svg>']))
    print(len(meta),len(rows),len(pairs))
if __name__=='__main__':main()
