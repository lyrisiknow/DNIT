from pathlib import Path
import csv,statistics,json,tempfile,os
base=Path(__file__).resolve().parent
def read(name):
    with (base/'tables'/f'{name}.csv').open() as f:return list(csv.DictReader(f))
summary=read('summary')
pairs=read('pairs')
spread=read('spread')
seeds=read('seed')
diagnostics=read('diagnostics')
scales=['medium','small']
ratios=['2','1.5','1','0.5']
labels=['2:1','1.5:1','1:1','1:2']
def get(scale,ratio,method,metric='f1'):
    return next(x for x in summary if (x['scale'],x['ratio'],x['method'],x['metric'])==(scale,ratio,method,metric))
def diff(scale,ratio,method,metric='f1',left='ComInf'):
    return next(x for x in pairs if (x['scale'],x['ratio'],x['lhs'],x['rhs'],x['metric'])==(scale,ratio,left,method,metric))
def value(*args):return float(get(*args)['mean'])
def fmt(x):return f'{float(x):.4f}'
def avg(rows,key):return statistics.mean(float(x[key]) for x in rows)
def conclusion(d):
    if float(d['holm'])>=.05:return '未检出明确差异'
    return '更高' if float(d['mean'])>0 else '更低'
def contrast(d):
    return f"{float(d['mean']):+.4f} [{fmt(d['low'])}, {fmt(d['high'])}]"
lines=['# 第三节实验结果','',
'所有差值均按完整 ComInf 减对照计算，正值表示 ComInf 较高。每个比例有 10 张独立图，比例之间复用拓扑。表中区间为按图配对的 95% bootstrap 区间。显著性按每个规模内 16 个预设 F1 检验做 Holm 校正，探索性指标另作校正。','',
'![F1 与种子诊断](comparison.png)','']
for scale in scales:
    lines.extend(['## '+('Medium · 1,000 节点，1,500 条级联' if scale=='medium' else 'Small · 100 节点，100 条级联'),'',
        '### E1 传播强度和激活规模','',
        '|目标内外比|边内均值|边外均值|总体均值|实际比|平均激活数|每图中位数的均值|单节点级联占比|',
        '|---|---|---|---|---|---|---|---|'])
    for r,label in zip(ratios,labels):
        sub=[x for x in spread if x['scale']==scale and x['ratio']==r]
        cells=[fmt(avg(sub,k)) for k in ['within','between','overall','observed_ratio','mean_size','median']]
        lines.append('|'+label+'|'+'|'.join(cells)+f"|{avg(sub,'singleton')/avg(sub,'cascades'):.1%}|")
    lines.extend(['','### E2 核心配对比较','',
      '最强基线按每个设置下 TWIND、SIDN、MI 与 MICommunity 的十图平均 F1 识别。表中同时列出两个原文基线。排名只用于描述。','',
      '|内外比|ComInf F1|对照|对照 F1|平均差 [95% CI]|校正 p|ComInf F1|','|---|---|---|---|---|---|---|'])
    for r,label in zip(ratios,labels):
        best=max(['TWIND','SIDN','MI','MICommunity'],key=lambda k:value(scale,r,k))
        for method in ['NoCommunity','MICommunity','TWIND','SIDN']:
            d=diff(scale,r,method)
            name='**'+method+'**' if best==method else method
            lines.append(f"|{label}|{value(scale,r,'ComInf'):.4f}|{name}|{value(scale,r,method):.4f}|{contrast(d)}|{fmt(d['holm'])}|{conclusion(d)}|")
    lines.extend(['','### E3 正则与阈值交叉对照','',
      '每格依次为 ROC-AUC / AP / F1。每对阈值共用一次训练的连续分数。','',
      '|内外比|正则开·双阈值|正则开·统一|正则关·双阈值|正则关·统一|MI|MICommunity|','|---|---|---|---|---|---|---|'])
    for r,label in zip(ratios,labels):
        cells=[' / '.join(fmt(value(scale,r,k,metric)) for metric in ['roc','ap','f1']) for k in ['ComInf','RegGlobal','NoRegDual','NoCommunity','MI','MICommunity']]
        lines.append('|'+label+'|'+'|'.join(cells)+'|')
    lines.extend(['','### E4 单种子与重建','',
      '每格依次为 Accuracy / Hits@5 / AP / F1。最后一列仅统计激活人数大于 1 的级联，按图平均。Oracle 为诊断。','',
      '|内外比|随机激活点|Stage I|Oracle|多激活时随机 / Stage I 准确率|','|---|---|---|---|---|'])
    for r,label in zip(ratios,labels):
        cells=[' / '.join(fmt(value(scale,r,k,metric)) for metric in ['accuracy','hits5','ap','f1']) for k in ['Random','ComInf','Oracle']]
        multi=[fmt(avg([x for x in seeds if x['scale']==scale and x['ratio']==r and x['method']==k],'accuracy_multi')) for k in ['Random','ComInf']]
        lines.append('|'+label+'|'+'|'.join(cells)+'|'+' / '.join(multi)+'|')
    lines.extend(['','|内外比|Stage I 减随机 F1 [95% CI]|校正 p|Stage I 减 Oracle F1 [95% CI]|校正 p|','|---|---|---|---|---|'])
    for r,label in zip(ratios,labels):
        a=diff(scale,r,'Random')
        b=diff(scale,r,'Oracle')
        lines.append(f"|{label}|{contrast(a)}|{fmt(a['holm'])}|{contrast(b)}|{fmt(b['holm'])}|")
    lines.append('')
lines.extend(['区间为逐项区间，校正 p 值控制整个检验族。完整 Precision、Recall、MCC、样本标准差和配对检验见 [汇总](tables/summary.csv) 与 [配对表](tables/pairs.csv)。方法、实验限制及复现方式见 [说明](README.md)。'])
(base/'results.md').write_text('\n'.join(lines)+'\n')
with tempfile.TemporaryDirectory() as tmp:
    os.environ['MPLCONFIGDIR']=tmp
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors=['#0f6676','#cd5738','#545292','#296742','#806035','#637782']
    for i,scale in enumerate(scales):
        for j,names in enumerate([['ComInf','NoCommunity','MICommunity','TWIND','SIDN','MI'],['ComInf','Random','Oracle']]):
            ax=axes[i,j]
            for k,name in enumerate(names):
                data=[get(scale,r,name,'f1' if j==0 else 'accuracy') for r in ratios]
                y=np.array([float(d['mean']) for d in data])
                err=np.abs(np.array([[float(d[l]) for d in data] for l in ['low','high']])-y)
                ax.errorbar(np.arange(4)+(k-len(names)/2)*.024,y,yerr=err,marker='o',ms=4,color=colors[k],label=name,capsize=2,lw=1.5)
            ax.set_xticks(range(4),labels)
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
            ax.set_title(scale.title()+('   /   Reconstruction F1' if j==0 else '   /   Seed accuracy'))
            ax.set_ylim(bottom=0)
            if i==0:ax.legend(fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.37),frameon=False)
    fig.supxlabel('Within / between transmission ratio     •     Means and 95% bootstrap intervals over 10 graphs',fontsize=10)
    fig.savefig(base/'comparison.png',dpi=155)
