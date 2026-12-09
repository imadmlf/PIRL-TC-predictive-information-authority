"""Run the frozen experimental implementations in an isolated working directory."""
from pathlib import Path
import sys, os, subprocess, argparse, json
import numpy as np, pandas as pd
from nb12_compare import report
P=Path(__file__).resolve().parent
FOLDERS=['reward_results','full_future_results']
METRICS=['D_min','IAE','Energy_proxy','Energy_proxy_full','IAVU_timeweighted','Safety_violation_sum','J_PID']
def run(script,*args):
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    log=P/'consolidated_results'/'execution.log';log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        f.write('\n'+str([script,*args])+'\n');f.flush()
        subprocess.run([sys.executable,str(P/script),*map(str,args)],cwd=P,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Terminé :',script,*args,flush=True)
def main(mode):
    if mode=='REPORT':report();return
    old={folder:pd.read_csv(P/folder/'benchmark.csv').set_index(['partition','method']).sort_index() for folder in FOLDERS}
    if mode=='TRAIN':
        for script,variant,epochs,updates in [('reward_td3.py','aligned',4,40),('reward_td3.py','severity_priority',4,40),('full_future_td3.py','severity_priority',8,60)]:
            for seed in (11,23):run(script,'--mode',variant,'--seed',seed,'--epochs',epochs,'--updates',updates)
    for script in ('reward_td3.py','full_future_td3.py'):run(script,'--benchmark')
    for script in ('analyse_reward.py','analyse_full.py'):run(script)
    report()
    checks=[]
    for folder in FOLDERS:
        now=pd.read_csv(P/folder/'benchmark.csv').set_index(['partition','method']).sort_index();ref=old[folder]
        assert now.index.equals(ref.index),folder
        for metric in METRICS+['n','worse','max_gap','changed_decisions']:
            checks.append(dict(source=folder,metric=metric,max_abs_delta=float((now[metric]-ref[metric]).abs().max()),passed=bool(np.allclose(now[metric],ref[metric],rtol=1e-6,atol=1e-6,equal_nan=True))))
    c=pd.DataFrame(checks);c.to_csv(P/'consolidated_results'/('replay_verification.csv' if mode=='REPLAY' else 'training_vs_archived.csv'),index=False)
    print(c.to_string(index=False))
    if mode=='REPLAY' and not c[c.metric.isin(METRICS+['n','worse','max_gap'])].passed.all():
        raise RuntimeError('Différence de reproduction : vérifier replay_verification.csv. Le benchmark recalculé est conservé.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['REPORT','REPLAY','TRAIN'],default='REPORT');main(p.parse_args().mode)
