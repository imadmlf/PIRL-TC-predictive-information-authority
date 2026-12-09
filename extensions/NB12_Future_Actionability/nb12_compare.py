"""Consolidation NB12: no remote writes; run inside a disposable copy."""
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
OUT=P/'consolidated_results'
METRICS=['D_min','IAE','Energy_proxy','Energy_proxy_full','IAVU_timeweighted','J_PID']
LABELS={'NB12_original':'TPAH–TD3 (NB12 original)','severity_priority_direct':'Actionability-Aware TD3','severity_priority_direct_masked':'Actionability-Aware TD3 (futur masqué)','severity_priority_critic':'Actionability-Aware TD3 (critiques)','severity_priority_critic_masked':'Actionability-Aware TD3 (critiques, futur masqué)','aligned_direct':'TD3 reward alignée','aligned_critic':'TD3 reward alignée (critiques)','aligned_direct_masked':'TD3 reward alignée (futur masqué)','aligned_critic_masked':'TD3 reward alignée (critiques, futur masqué)'}
def label(m,dim):
    return LABELS[m].replace('Actionability-Aware TD3','Full Future TD3') if dim==137 else LABELS[m]
def report():
    rows=[];cis=[];seeds=[]
    for dim,folder in [(47,'reward_results'),(137,'full_future_results')]:
        b=pd.read_csv(P/folder/'benchmark.csv').query("partition=='evaluation'").copy();b['observation']=dim;b['label']=[label(m,dim) for m in b.method];rows.append(b)
        ci=pd.read_csv(P/folder/'paired_bootstrap.csv');ci['observation']=dim;ci['label']=[label(m,dim) for m in ci.method];ci['reference_label']=[label(m,dim) for m in ci.reference];cis.append(ci)
        s=pd.read_csv(P/folder/'by_seed.csv');s['observation']=dim;s['label']=[label(m,dim) for m in s.method];seeds.append(s)
    z=pd.concat(rows,ignore_index=True);z=z[~((z.observation==137)&(z.method=='NB12_original'))].copy();z.loc[z.method=='NB12_original','observation']=44
    ci=pd.concat(cis,ignore_index=True);seeds=pd.concat(seeds,ignore_index=True);seeds=seeds[~((seeds.observation==137)&(seeds.method=='NB12_original'))]
    b=pd.read_csv(P/'reference/results/ALL_METHODS_PID.csv').query("partition=='evaluation' and method=='hold_actor'").copy();assert len(b)==1
    b['label']='Refined Hold + TD3 (NB11bis)';b['observation']=37
    selected=['TPAH–TD3 (NB12 original)','Actionability-Aware TD3','Full Future TD3']
    main=pd.concat([b,z.set_index('label').loc[selected].reset_index()],ignore_index=True).set_index('label')
    g=100*(1-main[METRICS].astype(float).div(main.loc[selected[0],METRICS].astype(float)))
    gr=100*(1-main[METRICS].astype(float).div(main.iloc[0][METRICS].astype(float)))
    OUT.mkdir(exist_ok=True)
    for frame,file in [(main,'main_comparison.csv'),(g,'gains_vs_nb12_pct.csv'),(gr,'gains_vs_refined_pct.csv'),(z,'all_RL_comparisons.csv'),(ci,'paired_bootstrap_RL.csv'),(seeds,'by_seed_RL.csv')]:frame.to_csv(OUT/file,index=file in ['main_comparison.csv','gains_vs_nb12_pct.csv','gains_vs_refined_pct.csv'])
    return main,g,gr,z,ci,seeds
if __name__=='__main__':print(report()[0][METRICS].round(8).to_string())
