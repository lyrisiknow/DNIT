from stats23 import *
rows=load()
a={(r['case'],r['n'],r['m'],r['rep'],r['method']):r for r in rows if r['batch']=='A' and r['domain']=='union'}
b={(r['case'],r['ratio'],r['rep'],r['method']):r for r in rows if r['batch']=='B'}
for line in read(here/'inventory_before.csv'):
    case,n,m,key=line['case'],int(line['nodes']),int(line['cascades']),line['method']
    for i in range(int(line['npz'])):
        assert (case,n,m,i,key) in a,(case,n,m,i,key)
assert len(a)==1635,len(a)
assert len(b)==440,len(b)
assert (here/'logs/pairs').read_text().count('verified')==20
for r in rows:
    assert r['tp']+r['fp']+r['fn']+r['tn']==r['n']*(r['n']-1)//(1 if r['domain']=='directed' else 2)
    for k in ['roc','ap','f1']:assert 0<=r[k]<=1
for key,v in b.items():
    scale,ratio,i,method=key
    if method in ('ComInf','NoRegDual'):
        other=b[scale,ratio,i,'RegGlobal' if method=='ComInf' else 'NoCommunity']
        assert all(v[k]==other[k] for k in ('roc','ap'))
pairs=read(base/'tables/E2_pairs.csv')
checked=0
for r in read(base/'r1_extra/tables/pairs.csv'):
    if r['left']!='ComInf' or r['metric']!='f1':continue
    for x in pairs:
        if x['domain']=='union' and all(r[k]==x[k] for k in ('case','n','m','left','right','metric')) and r['reps']==x['count']:
            np.testing.assert_allclose([float(r[k]) for k in ['delta','p']],[float(x[k]) for k in ['delta','p']],atol=1e-10)
            checked+=1
print('A legacy matched F1 tests',checked)
for r in read(base/'section3/tables/pairs.csv'):
    if r['ratio']!='1' or r['lhs']!='ComInf' or r['metric']!='f1':continue
    for x in pairs:
        if x['case']==r['scale'] and x['right']==r['rhs'] and x['metric']=='f1':
            print('B threshold refresh',r['scale'],r['rhs'],r['mean'],x['delta'])
print('verified',len(a),len(b),len(rows))
