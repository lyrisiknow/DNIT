from pathlib import Path
import csv,os
os.chdir(Path(__file__).resolve().parent)
def required():
    for case in ('code','two','equal'):
        for n in ([100,150,200,250,300,1000,1500,2000,2500,3000] if case=='code' else [1000]):
            counts=[100 if n<1000 else 1000]
            if case=='code' and n in (100,1000):counts=[(50 if n==100 else 500)*j for j in range(1,6)]
            for m in counts:
                for i in range(10 if n==1000 and m in [1000,1500,2000] else 5):
                    yield case,n,m,i
    for case,n,b in [('email',1005,500),('workplace',92,50),('mastodon',1340,500)]:
        for j in range(1,6):
            for i in range(5):yield case,n,j*b,i
def expected():
    for case,n,m,i in required():
        methods=['ComInf']
        if case in ('code','two','equal') and m==(100 if n<1000 else 1000):
            methods+=['Fig5']
            if n>=1000:methods+=['Detected','None','CommonPlant','CommonDetect']
        if case in ('code','email','mastodon','workplace'):methods+=['K-Lifts','TWIND','SIDN','TENDS']
        if case not in ('two','equal'):methods+=['DNIT_sample','PIND_proj']
        if case=='code' and n==1000 and m==1500 and i<5:methods+=['ComInfLong']
        d=Path(f'runs/{case}_{n}_{m}_{i}')
        for k in methods:yield [case,n,m,i,k,int((d/'input.npz').exists()),int((d/(k+'.npz')).exists()),int((d/(k+'.json')).exists())]
if __name__=='__main__':
    rows=list(expected())
    with open('tables/coverage.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['case','n','m','rep','method','input','fit','scored'])
        w.writerows(rows)
    for k in sorted(set(r[4] for r in rows)):
        sub=[r for r in rows if r[4]==k]
        print(k,'expected',len(sub),'trained',sum(r[6] for r in sub),'scored',sum(r[7] for r in sub))
