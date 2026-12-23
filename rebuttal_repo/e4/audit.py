"""Audit processed topology only. No post or boost is inferred from an edge."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

here = Path(__file__).resolve().parent
repo = here.parents[1] / 'DNIT'
source = repo / 'dataset/mastodon'
tables = here.parent / 'tables'

def pairs(name):
    rows = []
    for line in (source / name).read_text().splitlines():
        if line.strip():
            a,b = map(int,line.split())
            rows.append((a,b))
    return rows

mapping = pairs('instance.txt')
labels = dict(mapping)
assert all(labels[a]==b for a,b in mapping)
raw = pairs('edges.txt')
users = {a for pair in raw for a in pair}
edges = {(u,v) for u,v in raw if u!=v}
mapped = {(u,v) for u,v in edges if u in labels and v in labels}
cross = {(u,v) for u,v in mapped if labels[u]!=labels[v]}
def save(name,header,rows):
    with (tables / ('E4_'+name+'.csv')).open('w',newline='') as out:
        w = csv.writer(out)
        w.writerow(header)
        w.writerows(rows)

rows = [
    ('映射行数',len(mapping)),('映射账户',len(labels)),('实例',len(set(labels.values()))),
    ('互动端点账户',len(users)),('可映射端点账户',len(users & labels.keys())),
    ('原始互动行数',len(raw)),('重复行',len(raw)-len(set(raw))),
    ('自环行数',sum(u==v for u,v in raw)),('去重去环有向互动对',len(edges)),
    ('可映射有向互动对',len(mapped)),('实例内互动对',len(mapped)-len(cross)),
    ('跨实例互动对',len(cross)),('跨实例互动涉及账户',len({a for pair in cross for a in pair}))]
coverage = [('聚合互动',k,v,'仅描述处理后的拓扑') for k,v in rows]
for k in ['原帖数','可映射原帖数','作者数','转发者数','可映射参与账户数','原始转发事件数',
          '去重转发对数','可映射转发对数','跨实例转发对数','留出不可映射比例','训练未见转发对数','无有效正例作者数']:
    coverage.append(('逐帖转发',k,'未取得','缺少原帖标识、作者与转发账户的对应记录'))
save('coverage',['范围','指标','数值','说明'],coverage)
save('recall',['方法','K','评价范围','有效作者数','Recall@K','95%区间','原因'],
     [(method,k,scope,'未取得','未取得','未取得','缺少真实逐帖记录，未划分、训练或评价')
      for method in ['ComInf','共同激活','用户活跃度','无社区版（可选）']
      for k in (10,50) for scope in ('总体','跨实例','训练未见用户对')])
files = []
for p in sorted((repo/'result').rglob('*.npz')):
    if 'mastodon' not in str(p).lower():continue
    with ZipFile(p) as z:
        keys = sorted(Path(key).stem for key in z.namelist())
    files.append((str(p.relative_to(repo)),','.join(keys)))
save('archives',['相对DNIT路径','存档字段'],files)
print(dict(rows))
print('Cross fraction',len(cross)/len(mapped))
print('Archives inspected',len(files))
for name in ('edges.txt','instance.txt'):
    print(name,hashlib.sha256((source/name).read_bytes()).hexdigest())
