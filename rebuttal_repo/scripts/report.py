from pathlib import Path
import csv, json, os, tempfile, statistics
D=Path(__file__).resolve().parents[1]
def read(rel):
    with (D/rel).open() as f:return list(csv.DictReader(f))
runs=read('results/runs.csv')
summary=read('results/summary.csv')
thresholds=read('tables/thresholds.csv')
costs=read('tables/costs.csv')
n=len(costs)
assert n==json.loads((D/'configs/p0.json').read_text())['replicates']
assert len({r['graph_seed'] for r in runs})==n
assert all(x['graph']==y['graph'] and x['cascade_seed']==y['cascade_seed'] for x,y in zip(runs[::2],runs[1::2]))
def find(k,m):
    return next(x for x in summary if x['metric']==k and x['method']==m)
def fmt(x):return f"{float(x):.4f}"
def mean(k,rs):return statistics.mean(float(x[k]) for x in rs)
def cell(k,m):
    if m=='TWIND' and k in ('roc_auc','ap'):return 'NA'
    r=find(k,m)
    return fmt(r['mean'])+' ± '+fmt(r['sd'])
def delta(r):
    return '{} [{}, {}]'.format(*(fmt(r[x]) for x in ['mean','lo95','hi95']))
a,b='ComInf','TWIND'
diff=find('f1',a+'-'+b)
wins=sum(float(x['f1'])>float(y['f1']) for x,y in zip(runs[::2],runs[1::2]))
out=['# 图 4 对应设置的新配对实验','',f'{n} 个独立 LFR 图，每图 1,000 个节点、1,500 条级联、499,500 个无序非自环点对。模型按 ComInf.py 训练，阶段上限 50/100。表内为均值 ± 样本标准差，差值方向为 ComInf 减 TWIND，括号内为按图配对 bootstrap 的 95% 区间。','',
'|指标|ComInf|TWIND|配对差 [95% CI]|','|---|---|---|---|']
for k in ['f1','precision','recall','mcc','roc_auc','ap']:
    d=delta(find(k,a+'-'+b)) if k not in ('roc_auc','ap') else 'NA'
    out.append(f'|{k}|{cell(k,a)}|{cell(k,b)}|{d}|')
out+=['',f"主检验为 F1 配对差的双侧精确符号翻转检验，p = {float(diff['p_two_sided']):.6f}。ComInf 的 F1 在 {wins}/{n} 图上更高。仅此一个预设推断检验，其余为描述性指标。TWIND 仅输出边集，排序指标留空。",'',
'## 固定分数的诊断','',f"全局阈值平均 F1 为 {mean('f1',thresholds[::2]):.4f}，社区双阈值为 {mean('f1',thresholds[1::2]):.4f}，配对差为 {delta(find('f1','community-global (fixed A)'))}。两者共用同一连续矩阵，ROC-AUC 和 AP 不随阈值改变。该分析未单独改变训练正则。",'',
'## 历史对照','', '仅为诊断，将新输出按历史脚本的严格上三角提取。TWIND 的二值输入只用于解释旧图读数。新旧协议、输入和模型版本不同，差值不代表算法改进。','',
'|输入|字段|旧图|新实验均值|新减旧|','|---|---|---|---|---|']
for row in read('tables/history_diagnostic.csv'):
    out.append('|'+row['diagnostic']+'|'+row['metric']+'|'+'|'.join(fmt(row[k]) for k in ['old','new','delta'])+'|')
out+=['','## 成本与限制','',
f"实际平均度 {mean('mean_degree',costs):.2f}（生成器目标 10），平均每条级联激活 {mean('mean_size',runs):.1f} 人。每图平均 {mean('singletons',costs):.1f} 条级联只有一个激活节点。平均保留 {mean('candidates',costs):.0f} 个候选点对。ComInf 平均 {mean('seconds',runs[::2]):.1f} 秒，TWIND 平均 {mean('seconds',runs[1::2]):.1f} 秒。各进程峰值 RSS 最大 {max(float(r['peak_pair_mib']) for r in runs):.1f} MiB。并发负载下的墙钟时间只供预算参考。",'',
'本次训练预算低于补充存档的 500/10000 步上限。未验证充分收敛。只覆盖一种传播设定，不能从此次比较判断社区先验或种子估计的独立贡献。详见 [审计](p0_audit.md)、[协议](README.md) 和 [逐次结果](results/runs.csv)。']
(D/'RESULTS.md').write_text('\n'.join(out)+'\n')
with tempfile.TemporaryDirectory() as tmp:
    os.environ['MPLCONFIGDIR']=tmp
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(9,4.5),layout='constrained')
    for panel,rows,key,labels in [(ax[0],runs,'method',[a,b]),(ax[1],thresholds,'rule',['global','community'])]:
        for i in range(n):
            u,v=rows[2*i:2*i+2]
            panel.plot([0,1],[float(u['f1']),float(v['f1'])],color='#668396',alpha=.58,lw=1,marker='o',ms=3)
        for j,m in enumerate(labels):
            r=find('f1',m) if key=='method' else None
            import numpy as np
            vals=[float(x['f1']) for x in rows if x[key]==m]
            lo,hi=np.quantile(np.random.default_rng(771).choice(vals,(20000,n)).mean(1),[.025,.975])
            avg=np.mean(vals)
            panel.errorbar(j,avg,[[avg-lo],[hi-avg]],fmt='D',color='#a53918',capsize=6,zorder=5)
        panel.set_xticks([0,1],labels)
        panel.set_xlim(-.25,1.25)
        panel.set_ylabel('F1')
        panel.grid(axis='y',alpha=.2)
        panel.spines[['right','top']].set_visible(False)
    ax[0].set_title('Network recovery')
    ax[1].set_title('Fixed ComInf scores')
    fig.suptitle(f'LFR Medium   /   1,500 cascades   /   {n} paired graphs',fontsize=14)
    fig.supxlabel('Lines connect results on the same graph. Diamonds show means with 95% bootstrap intervals.',fontsize=9)
    fig.savefig(D/'figures/paired.png',dpi=180)
