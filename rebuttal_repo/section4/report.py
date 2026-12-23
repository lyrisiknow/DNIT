import csv,statistics as st
from pathlib import Path
from itertools import groupby
def read(name):
    with open('tables/'+name+'.csv') as f:return list(csv.DictReader(f))
def group(data,keys,metrics):
    k=lambda r:tuple(r[t] for t in keys.split())
    for fields,rows in groupby(sorted(data,key=k),key=k):
        rows=list(rows)
        values=[]
        for t in metrics.split():
            key=t.split('.')[0]
            x=[float(r[key]) for r in rows]
            if t.endswith('.sd'):v=f'{st.mean(x):.4f} ± {st.stdev(x):.4f}'
            elif t.endswith('.sum'):v=str(int(sum(x)))
            elif t.endswith('.count'):v=f'{st.mean(x):.1f}'
            else:v=f'{st.mean(x):.5f}'
            values.append(v)
        yield [*fields,*values]
lines=['# 第四节实验表','', '每次运行单独计算后等权平均。± 为样本标准差。in、out 分别为社区内和社区间。完整精度与每次运行的分母见 [tables](tables/)。','']
def table(title,names,rows):
    lines.extend(['## '+title,'','|'+names.replace(' ','|')+'|','|'+'---|'*len(names.split()),*['|'+'|'.join(map(str,r))+'|' for r in rows],''])
lfr=read('lfr')
table('E5 · Table 1 补表（seed 42 重建）','节点数 社区数 最小 中位数 最大 去环边数 实测平均度',[[r[k] for k in 'n community_count min_size median max_size edges_clean'.split()]+[round(float(r['degree']),3)] for r in lfr])
x=read('lfr_runs')
table('E5 · LFR 2∶1 无向评估','规模 标签 平均社区数 AP F1 Recall',group(x,'scale mode','groups.count ap.sd f1.sd recall.sd'))
scores=read('lfr_scores')
if Path('tables/mast_scores.csv').exists():
    scores+=read('mast_scores')
full=[r for r in scores if r['mode']=='full']
table('E6 · 完整观测下全部非自环有向点对','规模 方法 范围 平均点对数 平均正例数 正例率 AP F1 Recall',group(full,'scale method scope','pairs.count positives.count rate ap f1 recall'))
prob=read('probability')+[r for r in full if r['scale']=='mast' and r['method']=='ComInf']
table('E6 · 传播概率误差','规模 方法 范围 真边MAE 真边RMSE 全点对MAE 全点对RMSE',group(prob,'scale method scope','mae_edges rmse_edges mae_pairs rmse_pairs'))
ins=read('instances')
a=['users','inside','outside','inside_possible','outside_possible']
total=[sum(int(r[k]) for r in ins) for k in a]
table('E7 · 按起点实例统计有序互动对','实例 用户数 内部对数 外部对数 内部可配对 外部可配对 内部密度 外部密度',[[r['instance'],*[r[k] for k in a],*[round(float(r[k]),5) for k in ['density_in','density_out']]] for r in ins]+[['合计',*total,round(total[1]/total[3],5),round(total[2]/total[4],5)]])
if Path('tables/mast_scores.csv').exists():
    m=read('mast_runs')
    table('E8 · 三次模拟合计，原始共 1,500 条级联','条件 激活记录 隐藏记录 空级联 隐藏种子',group(m,'mode','records.sum hidden.sum empty.sum seed_hidden.sum'))
    for r in scores:r['predicted']=int(r['tp'])+int(r['fp'])
    table('E8 · Mastodon 模拟传播，有向评估','方法 条件 平均预测边数 AP F1 Recall',group([r for r in scores if r['scope']=='all' and r['scale']=='mast'],'method mode','predicted.count ap.sd f1.sd recall.sd'))
Path('results.md').write_text('\n'.join(lines)+'\n')
tex=[r'\begin{table}[t]',r'\caption{Reconstructed LFR graphs. $k$ is the observed mean degree after removing self-loops. Sizes are the minimum, median and maximum community sizes.}',r'\label{tab:lfr_datasets}',r'\centering\small',r'\begin{tabular}{rrrr}',r'\hline',r'$|V|$ & $|C|$ & Sizes & $k$ \\',r'\hline']
for r in lfr:
    sizes='/'.join(f'{float(r[k]):g}' for k in ['min_size','median','max_size'])
    tex.append(f"{r['n']} & {r['community_count']} & {sizes} & {float(r['degree']):.2f} "+r'\\')
tex.extend([r'\hline',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{0.96\linewidth}\footnotesize',r'All reconstructions use $\mu=0.1$ and seed 42. The configured community size bounds are 30--60 and 20--50 for the first and last five graphs, respectively. Only the 100- and 1,000-node reconstructions could be matched to archived supplementary graphs.',r'\end{minipage}',r'\end{table}'])
Path('table1.tex').write_text('\n'.join(tex)+'\n')
