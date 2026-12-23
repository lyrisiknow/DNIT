from pathlib import Path
import csv,math
def read(name):
    with open('tables/'+name+'.csv') as f:return list(csv.DictReader(f))
assert sorted(Path('logs/exit.log').read_text().splitlines())==['1000 0','3000 0','4000 0']
assert {int(x['n']) for x in read('scale')}=={1000,3000,4000}
for r in read('scale'):
    assert int(r['steps1'])==50 and int(r['steps2'])==100 and int(r['cascades'])==500
    assert math.isclose(sum(float(r[k]) for k in ['prune','stage1','stage2','inference']),float(r['total']))
    assert float(r['peak_MiB'])>0
print('PASS 3 CPU profiles, 500 cascades, 50/100 steps')
