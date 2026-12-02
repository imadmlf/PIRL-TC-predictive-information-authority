"""Create isolated historical comparison, complete summary notebook and execute chapter analyses."""
from pathlib import Path
import pandas as pd,numpy as np,nbformat as nb,hashlib,json,concurrent.futures,sys
from nbclient import NotebookClient
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent; O=R/'results'; C=R/'comparison'; F=R/'figures'; N=R/'notebooks'
new=pd.read_csv(C/'PID_common_denominator.csv').set_index('method');old=pd.read_csv(C/'paper1_original_summary.csv').set_index('method');ext=pd.read_csv(C/'paper1_NB11bis.csv').set_index('label');mapping={'normal':'PI_NORMAL','direct_reactive':'Direct_TD3_reactive','direct_forecast':'Direct_TD3_predictive','reactive':'TD3_reactive','forecast':'TD3_forecast','sac_reactive':'SAC_reactive','sac_forecast':'SAC_forecast','ppo_reactive':'PPO_reactive','ppo_forecast':'PPO_forecast','adaptive_authority':'TD3_Authority','semantic':'LearnedSemantic','uncertainty_gate':'TD3_Uncertainty','voi_gate':'TD3_VoI','actionability_gate':'TD3_Actionability','model_grid':'FAI_5_ACTION_GRID','smooth_gate':'TD3_SmoothActionability','learned_smooth':'TD3_SmoothFutureComplete'}
rows=[]
for m,b in mapping.items():
 a=new.loc[m];p=old.loc[b];rows.append(dict(PID_method=a.display,Paper1_method=b,PID_D_min=a.D_min,PI_D_min=p.Time_outside_comfort_min,PID_J_common=a.J_common,PI_J_common=p.J,PID_IAE=a.IAE,PI_IAE=p.IAE,PID_energy_proxy=a.Energy_proxy,PI_energy_proxy=p.Energy_proxy,scope='Historical architecture comparison; not isolated derivative effect'))
print(ext.index.tolist())
for b in ext.index:
 if b=='Refined Hybrid (comfort bound)':
  if 'cost' in b.lower():continue
  a=new.loc['hold_actor'];p=ext.loc[b];rows.append(dict(PID_method=a.display,Paper1_method=b,PID_D_min=a.D_min,PI_D_min=p.Time_outside_comfort_min,PID_J_common=a.J_common,PI_J_common=p.J,PID_IAE=a.IAE,PI_IAE=p.IAE,PID_energy_proxy=a.Energy_proxy,PI_energy_proxy=p.Energy_proxy,scope='Historical architecture comparison; not isolated derivative effect'));break
pd.DataFrame(rows).to_csv(C/'Paper1_PI_vs_new_PID.csv',index=False)
s=pd.read_csv(O/'ALL_METHODS_PID.csv');q=s[(s.partition=='evaluation') & ~s.method.str.startswith('direct') & ~s.method.str.startswith('oracle')].copy();fig,ax=plt.subplots(figsize=(10,7));ax.scatter(q.D_min,q.J_PID,s=45);ax.set_xlabel('Time outside comfort (min)');ax.set_ylabel('Relative cost J (PID reference)');ax.set_title('Comfort–cost trade-off: PID-based control');
for m in ['normal','csfr','hold_no_actor','sac_reactive','forecast','hybrid','ae','model_grid']:
 a=q[q.method==m].iloc[0];ax.annotate(a.display,(a.D_min,a.J_PID),xytext=(5,5),textcoords='offset points',fontsize=8)
fig.tight_layout();fig.savefig(F/'global_tradeoff.png',dpi=160);fig.savefig(F/'global_tradeoff.svg');plt.close(fig)
setup="from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'run_pid.py').is_file())"
code="s=pd.read_csv(ROOT/'results/ALL_METHODS_PID.csv'); ev=s[s.partition=='evaluation']; display(ev[['display','D_min','IAE','Energy_proxy','Energy_proxy_full','J_PID','comfort_gain_pct']].sort_values(['D_min','J_PID']).round(5));display(Image(filename=str(ROOT/'figures/global_tradeoff.png')))"
meta={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
nb.write(nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell('# Full Paper 1 with PID — synthesis\n28 main methods including diagnostic direct and privileged oracle variants. Metrics from actual historical replay. No TEST evaluation. All candidate controllers use a PID with nonzero derivative. Cost J is relative to PID normal; comfort is reported separately. See README and audit/preparation_control.csv for the preparation-time confound. The classical PID reference uses recorded preparation commands, while agents control the preparation period.'),nb.v4.new_code_cell(setup),nb.v4.new_code_cell(code)],metadata=meta),N/'00b_PID_Research_synthesis.ipynb')
nb.write(nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell('# Historical PI / PID comparison\nThis notebook is deliberately separate from the PID branch. J is normalized to the historical PI normal for both sides. Methods are related but not always identical; do not interpret differences as the causal effect of D. AE/CSFR are new and are not paired with a real Room D baseline from Paper 1.'),nb.v4.new_code_cell(setup),nb.v4.new_code_cell("display(pd.read_csv(ROOT/'comparison/Paper1_PI_vs_new_PID.csv').round(5))\ndisplay(pd.read_csv(ROOT/'comparison/PI_PID_comparison.csv').round(5))")],metadata=meta),C/'PI_PID_comparison.ipynb')
# fingerprint prepared data, not original raw measurements
manifest={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [(R/'mono_D.npz' if (R/'mono_D.npz').exists() else R/'data'/'mono_D.npz'),(R/'episodes_D.csv' if (R/'episodes_D.csv').exists() else R/'data'/'episodes_D.csv'),*sorted((R/'checkpoints').glob('*.pt'))]};(R/'SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
paths=sorted(N.glob('*.ipynb'))+[C/'PI_PID_comparison.ipynb']
def execute(p):
 n=nb.read(p,as_version=4);NotebookClient(n,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(R)}}).execute();nb.write(n,p);return p.name
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 for name in pool.map(execute,paths):print('EXECUTED',name,flush=True)
print('Total executed:',len(paths))
