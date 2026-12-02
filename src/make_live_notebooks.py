"""Generate editable notebooks (no static image readers, no CSV input for PID metrics)."""
from pathlib import Path
import nbformat as nb
import ast
R=Path(__file__).resolve().parent.parent
# Read chapter definitions as literals, without triggering old build.py or loading Torch.
src=ast.parse((R/'src/notebook_engine.py').read_text())
chapters=next(ast.literal_eval(n.value) for n in src.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CHAPTERS' for t in n.targets))
i,t,m,d=chapters[2];chapters[2]=(i,t,m+['sac_reactive','sac_forecast','ppo_reactive','ppo_forecast'],d+' SAC et PPO : classes `SAC`, `PPO`, apprentissage via `fit`, deux graines et budget paramétrable.')
md=nb.v4.new_markdown_cell;code=nb.v4.new_code_cell
meta={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
setup='''from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "notebook_engine.py").is_file())
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from notebook_engine import ChapterExperiment, METHODS, paired_bootstrap
from train import Env, req, actuator, run_policy, train, train_semantic, train_head, CONFIG, TRAIN, CAL, EV
from td3 import TD3
from extra_rl import SAC, PPO, fit
from run_pid import AE, CSFR, Hybrid, gate_run, representation
from enhancement import hold, load_agent
from physics_reference import thermal
'''
config='''# Switch: LOAD_CHECKPOINT = existing selected PID weights; TRAIN = new training.
MODE = "LOAD_CHECKPOINT"  # change to "TRAIN" to train the required models from scratch
UPDATES = 1800             # number of gradient updates per RL model, in TRAIN mode
SEEDS = (11, 23)
NOISE_SEEDS = (1701, 1702, 1703)
PARTITIONS = ("evaluation",) # add "calibration" for the complete historical comparison
VERIFY_REFERENCE = True      # only applies to unmodified reference checkpoints
METHOD_LIST = METHODS[CHAPTER].copy()  # edit to select controllers; normal PID always included
'''
run='''experiment = ChapterExperiment(chapter=CHAPTER, mode=MODE, updates=UPDATES,
                               seeds=SEEDS, noise_seeds=NOISE_SEEDS, methods=METHOD_LIST)
summary = experiment.run(partitions=PARTITIONS)  # loads/trains actual classes, then simulates Room D
raw = experiment.raw                           # per-episode outputs from Env.metrics()
daily = experiment.daily                       # day-level aggregation
print("Output folder:", experiment.run_dir)
print("PID gains:", CONFIG["PID"])
print("TRAIN / CALIBRATION / EVALUATION:", len(TRAIN), len(CAL), len(EV))
if experiment.inventory:
    display(pd.DataFrame(experiment.inventory))
else:
    print("No trainable component in the selected classical/diagnostic methods.")
'''
table='''q = summary[summary.partition == "evaluation"].set_index("method").loc[experiment.methods]
columns = ["display", "D_min", "IAE", "Energy_proxy", "Energy_proxy_full",
           "IAVU_timeweighted", "J_PID", "comfort_gain_pct"]
display(q[columns].round(5))
assert np.isclose(q.loc["normal", "J_PID"], 3.5)
'''
plot='''# Edit these settings freely; all values originate from the live simulation above.
FIGSIZE = (10, max(3.5, 0.55 * len(q) + 1.5))
BAR_COLOR = "#2475A5"
BASELINE_COLOR = "#777777"
SHOW_VALUES = True
colors = [BASELINE_COLOR if method == "normal" else BAR_COLOR for method in q.index]
fig, ax = plt.subplots(figsize=FIGSIZE)
bars = ax.barh(q["display"], q["D_min"], color=colors)
ax.invert_yaxis()
ax.set_xlabel("Time outside comfort (min)")
ax.set_title(TITLE)
if SHOW_VALUES: ax.bar_label(bars, fmt="%.3f", padding=4)
ax.margins(x=0.16)
fig.tight_layout()
plt.show()
'''
plotj='''fig, ax = plt.subplots(figsize=FIGSIZE)
bars = ax.barh(q["display"], q["J_PID"], color=colors)
ax.invert_yaxis()
ax.axvline(3.5, linestyle="--", color="gray", linewidth=1, label="PID reference")
ax.set_xlabel("Relative cost J (PID reference)")
ax.set_title(TITLE)
if SHOW_VALUES: ax.bar_label(bars, fmt="%.4f", padding=4)
ax.margins(x=0.15)
ax.legend(loc="lower right")
fig.tight_layout()
plt.show()
'''
checks='''# Confidence intervals from the live daily results (not archived intervals).
assert daily[daily.partition == "evaluation"].groupby("method").date.nunique().eq(27).all()
intervals = paired_bootstrap(daily, reference="normal", n=5000)
display(intervals.round(5))
if MODE == "LOAD_CHECKPOINT" and VERIFY_REFERENCE and SEEDS == (11, 23):
    # Only this optional verification reads the archived reference CSV.
    display(experiment.verify(atol=1e-6, rtol=1e-8))
else:
    print("New experiment: comparison with the frozen historical archive is not asserted.")
'''
logs='''# Inspect the selected training logs; optional metadata, never the source of evaluation results.
log_root = ROOT / "results" / "training_logs" if MODE == "LOAD_CHECKPOINT" else experiment.out
training_logs = {}
for entry in experiment.inventory:
    m, seed = entry["component"], entry["seed"]
    stem = m.upper().split("_",1)[0]+"_"+m.split("_",1)[1] if m.startswith(("sac_","ppo_")) else m
    path = log_root / f"train_PID_{stem}_{seed}.csv"
    if path.is_file(): training_logs[(m, seed)] = pd.read_csv(path)
if training_logs:
    fig, ax = plt.subplots(figsize=(10, 4))
    for (method, seed), log in training_logs.items():
        ax.plot(log["updates"], log["D_min"], marker=".", label=f"{method} / {seed}")
    ax.set(xlabel="Gradient updates", ylabel="Calibration time outside comfort (min)", title="Training diagnostics")
    ax.legend(fontsize=8, ncol=2); fig.tight_layout(); plt.show()
'''
intro='''## Modes d'exécution
**LOAD_CHECKPOINT** : charge les poids sélectionnés déjà sauvegardés, puis appelle réellement les contrôleurs et le simulateur. Aucun entraînement. **TRAIN** : repart de zéro pour les dépendances nécessaires au chapitre, sélectionne sur CALIBRATION et sauvegarde dans `runs/`, sans toucher aux poids ni aux résultats de référence. Le PID classique et les règles physiques n'ont pas de poids à entraîner. Les modules dérivés (VoI, actionnabilité, Hold) réentraînent leurs acteurs dépendants ; leurs règles déterministes restent inchangées. Le TEST est exclu. Le mode TRAIN peut produire de nouveaux résultats, notamment pour les anciens agents repris de la campagne précédente. Les fonctions d'origine sont importées, pas recopiées. Les cellules graphiques créent les figures depuis `q`, éditable, issu des sorties de simulation.'''
for i,title,methods,desc in chapters:
    path=next((R/'notebooks').glob(f'{i}_PID_*.ipynb'))
    old=nb.read(path,4);common=old.cells[1].source.replace('Aucun nouveau rejeu ni réentraînement dans cette révision éditoriale.','Le mode LOAD_CHECKPOINT rejoue les méthodes ; le mode TRAIN produit une nouvelle expérience isolée.')
    cells=[md(f'# {title}\n\n## Question et approche\n{desc}'),md(common),md(intro),code(setup),code(f'CHAPTER = {i!r}\nTITLE = {title!r}\n'+config),md('## Construire / entraîner les modèles et exécuter le simulateur'),code(run),md('## Résultats calculés à partir des trajectoires'),code(table),md('## Graphiques modifiables — Matplotlib'),code(plot),code(plotj),md('## Vérification et incertitude'),code(checks),md('## Journaux d’apprentissage (facultatif)'),code(logs)]
    if i=='00':cells += [md('## Partitions des données préparées'),code('from train import E\ndisplay(E.groupby("partition").agg(episodes=("start","size"), dates=("date","nunique")))')]
    nb.write(nb.v4.new_notebook(cells=cells,metadata=meta),path)
# Synthesis: replay all 28 methods, plots built live.
all_path=R/'notebooks/00b_PID_Research_synthesis.ipynb'
scat='''fig, ax = plt.subplots(figsize=(11, 7))
ax.scatter(q.D_min, q.J_PID, s=45)
for method in ["normal", "csfr", "hold_no_actor", "sac_reactive", "forecast", "hybrid", "ae", "model_grid"]:
    if method in q.index:
        row=q.loc[method]; ax.annotate(row.display, (row.D_min,row.J_PID), xytext=(5,5), textcoords="offset points", fontsize=8)
ax.set(xlabel="Time outside comfort (min)", ylabel="Relative cost J (PID reference)", title=TITLE)
fig.tight_layout(); plt.show()
'''
nb.write(nb.v4.new_notebook(cells=[md('# Synthèse scientifique PID — résultats recalculés\nLes 28 méthodes sont rejouées à partir des checkpoints. Le témoin matched reste dans l’audit, le TEST est fermé.'),md(intro),code(setup),code('CHAPTER = "00b"\nTITLE = "Comfort–cost trade-off: PID-based control"\n'+config),code(run),code(table),code(scat),code(checks)],metadata=meta),all_path)
comp=R/'comparison/PI_PID/PI_PID_comparison.ipynb'
nb.write(nb.v4.new_notebook(cells=[md('# Historical PI/PID comparison\nLe PID est recalculé en direct. La branche PI est une référence historique figée, non réentraînée ici. Coût commun normalisé par le PI historique ; comparaison descriptive, pas ablation causale de D.'),md(intro),code(setup+'\nfrom notebook_engine import historical_comparison, previous_comparison'),code('CHAPTER = "00b"\nTITLE = "PI vs PID"\n'+config),code(run),code('paper1 = historical_comparison(summary)\nprevious = previous_comparison(summary)\ndisplay(paper1.round(5))\ndisplay(previous.round(5))'),code('''x=np.arange(len(paper1));width=.38
for metric,label in [("D_min","Time outside comfort (min)"),("J_common","Common relative cost")]:
    fig,ax=plt.subplots(figsize=(12, max(4, .4*len(paper1))))
    ax.barh(x-width/2,paper1[f"PI_{metric}"],width,label="Historical PI")
    ax.barh(x+width/2,paper1[f"PID_{metric}"],width,label="Live PID")
    ax.set_yticks(x, paper1.PID_method); ax.invert_yaxis(); ax.set_xlabel(label); ax.legend();fig.tight_layout();plt.show()'''),code('if MODE=="LOAD_CHECKPOINT" and VERIFY_REFERENCE and SEEDS==(11,23):\n    display(experiment.verify())')],metadata=meta),comp)
print('Generated',len(list((R/'notebooks').glob('*.ipynb')))+1,'notebooks')
