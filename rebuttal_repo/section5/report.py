from pathlib import Path
import csv,json,statistics as st,itertools
def read(name):
    with open('tables/'+name+'.csv') as f:return list(csv.DictReader(f))
def save(name,rows):
    with open('tables/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def mean(group,key):return st.mean(float(r[key]) for r in group)
def table(title,header,rows):
    lines.extend(['## '+title,'','|'+header.replace(' ','|')+'|','|'+'---|'*len(header.split()),*['|'+'|'.join(map(str,r))+'|' for r in rows],''])
lines=['# 第五节实验结果','','[方法与复现](README.md) · [解读与英文素材](findings.md)','','敏感性实验中每个设置按十张图等权平均，± 为图间样本标准差。F1 差值按种子配对，双侧符号翻转检验对 11 个比较统一做 Holm 校正。μ 改变拓扑，配对单位为生成种子。','']
data=read('sensitivity')
default=dict(gamma=.1,lam=.001,beta=1.,mu=.1)
def select(d):
    g=sorted([r for r in data if all(float(r[k])==v for k,v in d.items())],key=lambda r:int(r['rep']))
    assert [int(r['rep']) for r in g]==list(range(10))
    return g
baseline=select(default)
out=[]
for key in default:
    for value in sorted(set(float(r[key]) for r in data)):
        if value==default[key]:continue
        g=select({**default,key:value})
        diff=[float(r['f1'])-float(b['f1']) for r,b in zip(g,baseline)]
        p=sum(abs(sum(s*x for s,x in zip(sign,diff)))>=abs(sum(diff))-1e-12 for sign in itertools.product((-1,1),repeat=10))/1024
        out.append(dict(factor=key,value=value,delta=st.mean(diff),sd=st.stdev(diff),p=p,**{k:mean(g,k) for k in ['f1','ap','roc','precision','recall','cross','p_in','p_out']}))
adj=0
for j,r in enumerate(sorted(out,key=lambda a:a['p'])):
    adj=max(adj,min(1,(len(out)-j)*r['p']))
    r['holm']=adj
save('paired',out)
def summary(g):
    return [f"{mean(g,'f1'):.5f} ± {st.stdev(float(x['f1']) for x in g):.5f}",*[f'{mean(g,k):.5f}' for k in ['precision','recall','ap']]]
rows=[['默认','—',*summary(baseline),'—','—']]
for r in out:
    g=select({**default,r['factor']:r['value']})
    rows.append([r['factor'],r['value'],*summary(g),f"{r['delta']:+.5f}",f"{r['holm']:.4f}"])
table('单因素敏感性 · 100 节点、100 级联','参数 取值 F1 Precision Recall AP ΔF1 校正p',rows)
table('拓扑混合与传播概率','μ 跨社区边占比 社区内平均概率 社区间平均概率 激活比例',[[v,*[f'{mean(select(dict(default,mu=v)),k):.5f}' for k in ['cross','p_in','p_out','activation']]] for v in [.05,.1,.2,.3]])
medium=read('medium')
table('Medium 阈值复核 · 1000 节点、1500 级联，描述性比较','阈值参数 F1 Precision Recall AP',[[v,*summary([r for r in medium if float(r['beta'])==v])] for v in [.5,1.,2.]])
scales=[json.loads(p.read_text()) for p in sorted(Path('runs').glob('scale_*.json'))]
if len(scales)!=3:raise RuntimeError('Expected three completed scale profiles. Check logs/exit.log.')
save('scale',scales)
table('单进程 CPU 成本 · 秒，内存为 MiB','节点 级联 剪枝 StageI StageII 训练合计 推断 总计 峰值RSS',[[r['n'],r['cascades'],*[f'{r[k]:.2f}' for k in ['prune','stage1','stage2','train','inference','total','peak_MiB']]] for r in scales])
errors=read('errors')
agg=[]
for m in ['full','hide10','hide20','hide30','instance']:
    for k in ['all','reverse','twohop','both','reverse_only','twohop_only','neither']:
        g=[r for r in errors if r['mode']==m and r['kind']==k]
        assert len(g)==3
        r=dict(mode=m,kind=k,**{f:sum(int(x[f]) for x in g) for f in ['eligible','survive','fp','total_fp']})
        agg.append(dict(**r,survival=r['survive']/r['eligible'],share=r['fp']/r['total_fp'],fpr=r['fp']/r['eligible']))
save('error_summary',agg)
table('Mastodon 完整观测 · 三次模拟合计','类别 可误报点对 剪枝保留率 误报数 占全部误报 组内误报率',[[r['kind'],r['eligible'],f"{r['survival']:.2%}",r['fp'],f"{r['share']:.2%}",f"{r['fpr']:.2%}"] for r in agg if r['mode']=='full'])
lines+=['reverse 和 twohop 有交集 both。互斥项是 reverse_only、twohop_only、both、neither。各模拟均使用同一拓扑，分母按三次机会累计。','']
Path('results.md').write_text('\n'.join(lines))
