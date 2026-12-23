from data import *
import subprocess,time
def check(t):
    d=folder(t)
    return all((d/(key+'.npz')).exists() for key in ['ComInf','Detected','None','CommonPlant','CommonDetect','Fig5'])
def summarize():
    subprocess.run([sys.executable,'-B','score.py','3'],check=True)
    subprocess.run([sys.executable,'-B','stats.py'],check=True)
def waitfor(items):
    while not all(check(t) for t in items):time.sleep(30)
    summarize()
    print('Updated',len(items),flush=True)
if __name__=='__main__':
    items=[t for t in jobs() if t[1]==t[2]==1000]
    waitfor([t for t in items if t[0]=='code'])
    waitfor(items)
