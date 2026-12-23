from pathlib import Path
import csv,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]

def read(name):
    return list(csv.DictReader((root/'tables'/f'E1_{name}.csv').open()))

def summary(group,rs,metric):
    s,l=[np.array([float(r[metric+'_'+k]) for r in rs]) for k in ('short','long')]
    assert len(s)==10 and np.isfinite([s,l]).all()
    d=l-s
    lo,hi=np.quantile(np.random.default_rng(719).choice(d,(20000,10)).mean(1),[.025,.975])
    return dict(group=group,metric=metric,n=len(d),short=s.mean(),sd_short=s.std(ddof=1),
                long=l.mean(),sd_long=l.std(ddof=1),delta=d.mean(),sd_delta=d.std(ddof=1),
                low=lo,high=hi,positive=int((d>0).sum()))

def curves(rows):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for r in rows:
        with np.load(root/r['folder']/'ComInfLong.npz') as f:
            h=f['loss']
        j=int(r['long_best'])
        k=np.arange(1,len(h)+1)
        axes[0].plot(k,h,lw=1,alpha=.8)
        line,=axes[1].plot(k[-100:],h[-100:],lw=1,label=r['rep'])
        if j>len(h)-100:axes[1].scatter(j,h[j-1],color=line.get_color(),s=14)
    axes[0].set(xscale='log',yscale='log',title='Full history',ylabel='Training loss')
    axes[0].axvline(100,color='black',ls='--',lw=.8)
    axes[1].set_title('Final 100 observations')
    axes[1].legend(title='Batch',bbox_to_anchor=(1.01,1),fontsize=8)
    for ax in axes:
        ax.set_xlabel('Step')
        ax.grid(alpha=.2)
    fig.savefig(root/'figures/E1_loss.png',dpi=180)

def run():
    a=read('budget')
    curves(a)
    small=read('small')
    medium=read('medium')
    groups={'A code':a,'B Small 2:1 ComInf':small}
    flips=[]
    for ratio in ['2','1']:
        label='B Medium '+ratio+':1 '
        for method in ['ComInf','NoReg']:
            group=[r for r in medium if r['ratio']==ratio and r['method']==method]
            assert [int(r['graph']) for r in group]==list(range(10))
            groups[label+method]=group
        gaps=[]
        for x,y in zip(groups[label+'ComInf'],groups[label+'NoReg']):
            assert x['sha256']==y['sha256']
            gaps.append({k:float(x[k])-float(y[k]) for k in x if k.startswith(('roc_','ap_','f1_'))})
        groups[label+'ComInf − NoReg']=gaps
    rows=[]
    steps=[]
    for g,rs in groups.items():
        for m in (['roc','ap'] if g=='A code' else ['roc','ap','f1']):
            r=summary(g,rs,m)
            rows.append(r)
            if '−' in g and r['short']*r['long']<0:flips.append(g+' '+m)
        if '−' in g:continue
        for tag in ('short','long'):
            for stage,cap in ([('steps',100 if tag=='short' else 10000)] if g=='A code' else
                              [('stage1',50 if tag=='short' else 500),('stage2',100 if tag=='short' else 10000)]):
                values=[int(r[tag+'_steps' if g=='A code' else stage+'_'+tag]) for r in rs]
                assert max(values)<=cap
                steps.append(f'|{g}|{tag}|{stage}|{min(values)}–{max(values)}|{cap}|{values.count(cap)}/10|')
    with (root/'tables/E1_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines=['# E1 训练预算配对结果','',
           '[实验设置与逐轮文件](README.md) · [跨方法预算对比](../e23/README.md) · [汇总 CSV](../tables/E1_summary.csv)','',
           'A 组固定图的两项 AUC 在 10 批中均上升。B 组 Medium 两种比例的完整模型均在阶段二提前停止，两项 AUC 和 F1 均上升。Small 的两项 AUC 在 10 张图中均下降，F1 仅 5 张上升。不同规模和协议的预算效应不能互相替代。','',
           '每组 10 对。差值为长程减短程，均值后列样本标准差。按批次或图成对重采样 20,000 次，随机种子 719，报告百分位 95% 区间。AP 为 PR-AUC。','',
           '|条件|指标|短程|长程|差值|差值 95% 区间|上升对数|','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        fmt='|{group}|{metric}|{short:.5f} ± {sd_short:.5f}|{long:.5f} ± {sd_long:.5f}|{delta:+.5f} ± {sd_delta:.5f}|[{low:+.5f}, {high:+.5f}]|{positive}/10|'
        if '−' in r['group']:fmt=fmt.replace('.5f','.8f')
        lines.append(fmt.format(**r))
    lines+=['','Medium 在两种比例下的三项均值排序都发生反转。短程下 ComInf 略低于 NoReg，长程略高，差距均小于 0.001。排序按点估计判断。差值行先逐图计算 ComInf 减 NoReg，再比较预算。' if len(flips)==6 else '发生反转的条件为 '+'、'.join(flips),'',
            '## 实际训练步数','','|条件|预算|阶段|步数范围|上限|触顶|','|---|---|---|---:|---:|---:|',*steps,'',
            '## 固定图损失','','![固定图训练损失](../figures/E1_loss.png)','',
            '虚线标出第 100 步。右图圆点标出落在最后 100 个观测内的选定步。损失按原训练代码在更新前记录，参数在更新后保存。触顶不能证明收敛。','',
            '|批次|短程选定步|长程选定步|最后 100 个观测的末值减首值|','|---:|---:|---:|---:|']
    lines.extend(f"|{r['rep']}|{r['short_best']}|{r['long_best']}|{float(r['long_last100_change']):+.8f}|" for r in a)
    (root/'e1/results.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
