"""Live chapter API. Original simulator, algorithms and checkpoints are untouched.
TRAIN saves new weights and logs outside reference folders. Sequential use only (legacy modules have globals).
"""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import train as tr
import run_pid as rp
import enhancement as eh
import extra_rl as ex
from td3 import TD3
ROOT=Path(__file__).resolve().parent.parent
REFERENCE=ROOT/'checkpoints'
M=['IAE','Energy_proxy','Energy_proxy_full','IAVU_timeweighted','Safety_violation_sum','D_min','above24_min','below20_min','active_rate','local_VoI_mean']
LABELS={'normal':'PID normal','matched':'PID matched','direct_reactive':'Direct TD3 reactive (diagnostic)','direct_forecast':'Direct TD3 predictive (diagnostic)','reactive':'Residual PID–TD3 reactive','forecast':'Residual PID–TD3 predictive','gains':'Adaptive PID–TD3 gains','adaptive_authority':'Adaptive predictive authority','oracle':'Oracle semantic TD3 (privileged)','oracle_grid':'Oracle grid (privileged)','semantic':'Learned semantic TD3','uncertainty_gate':'Uncertainty-aware authority','voi_gate':'VoI-guided residual TD3','ae':'AE latent residual TD3','csfr':'CSFR latent residual TD3','csfr_voi':'CSFR–VoI','hybrid':'Hybrid semantic–CSFR TD3','actionability_gate':'Future actionability','hybrid_actionability':'Hybrid actionability','model_grid':'Model-based action grid','smooth_gate':'Smooth future actionability','hybrid_smooth':'Hybrid smooth actionability','learned_smooth':'Learned smooth actionability','hold_actor':'Refined predictive hold + TD3','hold_no_actor':'Refined predictive hold without actor'}
CHAPTERS=[
('00','Protocol and PID reference',['normal'],r'''Le régulateur classique PID, $K_p=800$, $K_i=5$, $K_d=0.5$ (filtre 30 min), est la seule référence principale. Le score est normalisé à ce PID, donc $J_{PID}(PID)=3.5$. L'audit séparé documente l'effet du protocole de préparation propre à Room D.'''),
('01','Negative baseline — direct TD3',['normal','direct_reactive','direct_forecast'],r'''Diagnostic négatif de l'architecture directe : $v_k=u_{k-1}+15 a_k$, sans correction PID. Ces deux acteurs sont des témoins diagnostiques, jamais des méthodes PID candidates. Le reste de la branche repose sur PID. Les deux acteurs sont entraînés sur TRAIN pour chaque graine, avec le futur masqué ou disponible.'''),
('02','Residual PID–TD3',['normal','reactive','forecast','gains'],r'''$v_k=u_{PID,k}+30a_k$, $a_k\in[-1,1]$. L'agent réactif reçoit des zéros pour les 20 composantes futures ; le prédictif reçoit moyenne et tendance des 10 exogènes. Variante adaptative : gains bornés par transformation exponentielle des trois actions. Les deux agents résiduels et l'agent gains proviennent de la campagne PID entraînée précédemment, pas des poids de la branche de référence historique.'''),
('03','Adaptive predictive authority',['normal','forecast','adaptive_authority','gains'],r'''Le bénéfice local moyen $A=\frac15\sum_m[L_m(0)-L_m(a_f)]$ module le résidu par $\alpha=(0.25+0.75q)\sigma(5A)$, avec $q=\mathrm{clip}[0.7(20-\min\widehat T)_+,0,1]$. Cinq facteurs d'efficacité de la vanne : 0.5, 0.75, 1, 1.25, 1.5. Ici le minimum prédit remplace la température finale de l'implémentation source ; le coût prospectif inclut de faibles pénalités d'effort et mobilité.'''),
('04','Information value — oracle semantic benchmark',['normal','forecast','oracle','oracle_grid'],r'''L'oracle sémantique emploie des futurs exogènes enregistrés du même segment et split ; sa trajectoire thermique reste simulée. Le diagnostic grille minimise $L(a)$ parmi $\{-1,-0.5,0,0.5,1\}$. Notre adaptation retient le coût thermique commun augmenté, pas les trois variantes exactes de coût de l'original. Aucune performance oracle ne peut être interprétée comme déployable.'''),
('05','Learnable semantic forecaster',['normal','forecast','oracle','semantic'],r'''Le prédicteur causal reçoit l'état et les prévisions puis estime six descripteurs de trajectoire : moyenne, minimum, maximum, distance maximale à la bande, fraction hors bande et variation finale. Deux MLP (37→64→64→6) apprennent par MSE à partir des exemples TRAIN, avec acteurs résiduels TD3 entraînés autour du PID. L'oracle sert uniquement de diagnostic.'''),
('06','Uncertainty-aware semantic forecasting',['normal','forecast','semantic','uncertainty_gate'],r'''$\Delta_m=L_m(0)-L_m(a_f)$ ; $\alpha=\mathbf1_{Q_{0.1}(\Delta)>0,\ \max\Delta-\min\Delta\le0.4}$. Les cinq scénarios sont des stress tests paramétriques, pas des intervalles probabilistes calibrés. Le filtre s'applique à la proposition prédictive brute ; le forecaster sémantique est comparé séparément.'''),
('07','Closed-loop information value diagnostics',['normal','reactive','forecast','voi_gate'],r'''La valeur locale $L(a_r)-L(a_f)$ ne garantit pas un meilleur coût réalisé. On compare les différences journalières appariées $D_{r,d}-D_{f,d}$, et rééchantillonne les 27 jours (5000 tirages), conditionnellement aux deux graines entraînées. Les épisodes et pas ne sont pas des répétitions indépendantes.'''),
('08','VoI-guided residual reinforcement learning',['normal','reactive','forecast','voi_gate'],r'''$a=a_r+\mathbf1_{V>0}(a_f-a_r)$ avec $V=\frac15\sum_m[L_m(a_r)-L_m(a_f)]$. Le coût local évalue une correction au premier pas puis une continuation PID sur six pas. Le filtre exploite seulement les prévisions disponibles à l'instant $k$.'''),
('09','Control-sufficient future representation',['normal','reactive','forecast','semantic','ae','csfr','csfr_voi'],r'''Nouveau diagnostic Room D : autoencodeur de dimension latente 4, et CSFR supervisé sur gain VoI et classification $V>0$. AE : $\|F-\widehat F\|^2+10^{-4}\|z\|^2$. CSFR : $0.55\,\mathrm{Huber}(\widehat V,V_{std})+0.40\,\mathrm{BCE}(\widehat p,\mathbf1_{V>0})+0.05\|z\|^2$. La cible est issue des propositions des acteurs PID réactif et prédictif. Les latents sont gelés avant le nouvel entraînement TD3. Adaptation réelle simulée de la logique source, pas copie des performances synthétiques.'''),
('10','Hybrid representation and actionability',['normal','forecast','hybrid','actionability_gate','hybrid_actionability','model_grid'],r'''Le latent hybride concatène 4 coordonnées CSFR et 6 descripteurs sémantiques. L'acteur TD3 hybride est nouvellement entraîné. Le filtre $a=a_f\mathbf1_{L(0)-L(a_f)>0}$ teste le bénéfice contre la correction nulle, et non seulement contre le réactif. La grille physique est un témoin non neuronal.'''),
('11','Smooth future actionability',['normal','forecast','actionability_gate','smooth_gate','hybrid_smooth','learned_smooth'],r'''Le lissage $a=a_f\sigma(5A)$ remplace un seuil binaire. La variante apprise réutilise la tête PID de la campagne neuve : $a=a_r+p\,g\,\mathrm{clip}(\tanh(a_c)-a_r,-0.35,0.35)$. Elle n'est pas une reproduction exacte de la tête discrète/continue 65/35 du notebook historique ; le lissage hybride utilise le nouvel acteur hybride.'''),
('11bis','Refined hybrid predictive hold',['normal','smooth_gate','learned_smooth','hold_actor','hold_no_actor'],r'''Extension PID : 12 demandes candidates, dont 9 sur l'intervalle admissible, demande PID plus résidu, demande PID et maintien. Sur six pas, coût $|T-22|+0.7(u/100)^2+5\,w_k|\Delta u|/15$ ; agrégation moyenne + 0.2 écart-type et pénalité 500 de violation relative au corridor PID. Softmax température .03 ; protection basse .8 °C ; marge .6 °C. Préparation ciblée $22+q$ avec risque thermique. Ablation en retirant l'acteur ; pas de garantie de sécurité.''')]

LABELS.update({'sac_reactive':'Residual PID–SAC reactive','sac_forecast':'Residual PID–SAC predictive','ppo_reactive':'Residual PID–PPO reactive','ppo_forecast':'Residual PID–PPO predictive'})
_i,_t,_m,_d=CHAPTERS[2]
CHAPTERS[2]=(_i,_t,_m+['sac_reactive','sac_forecast','ppo_reactive','ppo_forecast'],_d)
METHODS={i:m for i,t,m,d in CHAPTERS}
METHODS['00b']=list(dict.fromkeys(m for i,t,ms,d in CHAPTERS for m in ms))
TD3_MODES={'reactive','forecast','gains','semantic','oracle','direct_reactive','direct_forecast','ae','csfr','hybrid'}
GATES=set(LABELS)-TD3_MODES-{'normal','matched','sac_reactive','sac_forecast','ppo_reactive','ppo_forecast'}

def relative_cost(z,ref):
    return z.IAE/ref.IAE+.25*z.Energy_proxy/ref.Energy_proxy+.25*z.IAVU_timeweighted/ref.IAVU_timeweighted+2*(1+z.Safety_violation_sum)/(1+ref.Safety_violation_sum)

@contextmanager
def model_paths(ck,out):
    old=[(m,m.CK,m.OUT) for m in (tr,rp,eh,ex)]
    old_sem,old_rep=tr.SEM,tr.REP.copy()
    try:
        for m,_,_ in old: m.CK=ck; m.OUT=out
        tr.SEM=None;tr.REP.clear()
        yield
    finally:
        for m,c,o in old:m.CK=c;m.OUT=o
        tr.SEM=old_sem;tr.REP.clear();tr.REP.update(old_rep)

class ChapterExperiment:
    def __init__(self,chapter,mode='LOAD_CHECKPOINT',updates=1800,seeds=(11,23),noise_seeds=(1701,1702,1703),methods=None,run_dir=None):
        if mode not in ('LOAD_CHECKPOINT','TRAIN'): raise ValueError('Choose LOAD_CHECKPOINT or TRAIN')
        if updates<1:raise ValueError('updates must be positive')
        self.chapter=chapter;self.mode=mode;self.updates=updates;self.seeds=tuple(seeds);self.noise_seeds=tuple(noise_seeds)
        self.methods=list(dict.fromkeys(['normal',*(METHODS[chapter] if methods is None else methods)]))
        if not set(self.methods)<=set(LABELS)-{'matched'}:raise ValueError('Unknown method or audit-only reference')
        self.run_dir=Path(run_dir) if run_dir else ROOT/'runs'/f"{chapter}_{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%f}"
        self.run_dir=self.run_dir.resolve()
        # Protect frozen files: run output must be inside runs/ and must not exist yet.
        if not self.run_dir.is_relative_to((ROOT/'runs').resolve()):raise ValueError('run_dir must be under project runs/')
        self.run_dir.mkdir(parents=True,exist_ok=False)
        self.ck=REFERENCE if mode=='LOAD_CHECKPOINT' else self.run_dir/'checkpoints';self.ck.mkdir(exist_ok=True)
        self.out=self.run_dir/'results';self.out.mkdir();self.inventory=[];self.raw=None
    def prepare_seed(self,seed):
        """Load selected weights or train fresh dependencies in dependency order."""
        agents={};head=None;fresh=self.mode=='TRAIN';needed=set(self.methods)&TD3_MODES
        if set(self.methods)&GATES:needed.update(['reactive','forecast'])
        if 'csfr_voi' in self.methods:needed.add('csfr')
        if set(self.methods)&{'hybrid_actionability','hybrid_smooth'}:needed.add('hybrid')
        if fresh and needed&{'ae','csfr','hybrid'}:needed.update(['reactive','forecast'])
        def record(name,path,steps=None):self.inventory.append(dict(seed=seed,component=name,mode=self.mode,path=str(path.relative_to(ROOT)),selected_updates=steps))
        def td(mode):
            if fresh: model=tr.train('PID',mode,seed,self.updates)
            else:model=eh.load_agent('PID',mode,seed)
            record(mode,self.ck/f'PID_{mode}_s{seed}.pt',model.updates);return model
        if needed&{'semantic','hybrid'}:
            if fresh:tr.train_semantic('PID',seed)
            else:rp.load_sem(seed)
            for j in range(2):record('semantic_predictor',self.ck/f'PID_semantic_predictor_s{seed}_{j}.pt')
        for m in ['reactive','forecast','gains','semantic','oracle','direct_reactive','direct_forecast']:
            if m in needed:agents[m]=td(m)
        if needed&{'ae','csfr','hybrid'}:
            if fresh:
                rp.representation(seed,agents['reactive'],agents['forecast'])
            else:
                ae=rp.AE();cs=rp.CSFR()
                for name,net in [('AE',ae),('CSFR',cs)]:net.load_state_dict(torch.load(self.ck/f'PID_{name}_encoder_s{seed}.pt',weights_only=True)['state']);net.eval()
                tr.REP.update(ae=ae,csfr=cs,hybrid=rp.Hybrid(cs).eval())
            for name in ['AE','CSFR']:record(name+'_encoder',self.ck/f'PID_{name}_encoder_s{seed}.pt')
            for m in ['ae','csfr','hybrid']:
                if m in needed:agents[m]=td(m)
        if 'learned_smooth' in self.methods:
            head=tr.train_head('PID',seed,agents['reactive'],agents['forecast']) if fresh else rp.load_head(seed)
            record('smooth_head',self.ck/f'PID_smooth_head_s{seed}.pt')
        for m in self.methods:
            if m.startswith(('sac_','ppo_')):
                alg,kind=m.split('_',1);alg=alg.upper();p=self.ck/f'PID_{alg}_{kind}_s{seed}.pt'
                if fresh:model=ex.fit(alg,kind,seed,self.updates)
                else:
                    model=ex.SAC() if alg=='SAC' else ex.PPO();model.restore(torch.load(p,weights_only=False)['state'])
                agents[m]=model;record(m,p,torch.load(p,weights_only=False)['selected_updates'])
        return agents,head
    def run(self,partitions=('calibration','evaluation')):
        """Actual simulation from model outputs. No results CSV used to produce metrics."""
        if not set(partitions)<={'calibration','evaluation'}:raise ValueError('TEST remains closed')
        if self.noise_seeds!=tuple(tr.NOISE):raise ValueError('For exact replay use the three reference noise seeds; gate_run uses them internally.')
        rows=[]
        with model_paths(self.ck,self.out):
            for seed in self.seeds:
                agents,head=self.prepare_seed(seed)
                for part in partitions:
                    ep={'calibration':tr.CAL,'evaluation':tr.EV}[part]
                    for m in self.methods:
                        if m in GATES:z=rp.gate_run(ep,seed,m,agents,head)
                        else:
                            kind=m.split('_',1)[1] if m.startswith(('sac_','ppo_')) else m
                            z=tr.run_policy(ep,rp.CFG,seed,kind,agents.get(m),noise_seeds=self.noise_seeds)
                        z=z.assign(method=m,seed=seed,partition=part);rows.append(z)
        self.raw=pd.concat(rows,ignore_index=True);self.raw.to_csv(self.out/'episodes.csv',index=False)
        self.summary,self.daily=summarize(self.raw)
        self.summary.to_csv(self.out/'summary.csv',index=False);self.daily.to_csv(self.out/'daily.csv',index=False)
        pd.DataFrame(self.inventory).to_csv(self.out/'checkpoint_inventory.csv',index=False)
        return self.summary
    def verify(self,atol=1e-6,rtol=1e-8):
        """Only reference validation reads archived CSV; no fallback or substitution."""
        if self.mode!='LOAD_CHECKPOINT' or self.seeds!=tuple(tr.SEEDS):raise ValueError('Verification requires original checkpoints and both seeds')
        ref=pd.read_csv(ROOT/'results/tables/ALL_METHODS_PID.csv').set_index(['partition','method']);a=self.summary.set_index(['partition','method']);b=ref.loc[a.index]
        cols=M+['J_PID','comfort_gain_pct'];d=(a[cols]-b[cols]).abs();ok=np.isclose(a[cols],b[cols],rtol=rtol,atol=atol,equal_nan=True)
        report=pd.DataFrame({'metric':cols,'max_abs_delta':d.max().values,'passed':ok.all(axis=0)});report.to_csv(self.out/'reference_check.csv',index=False)
        if not ok.all():raise AssertionError(report.to_string(index=False))
        return report

def summarize(raw):
    for c in M:
        if c not in raw:raw[c]=np.nan
    daily=raw.groupby(['partition','method','date'])[M].mean().reset_index();rows=[]
    for part,d in daily.groupby('partition'):
        ref=d[d.method=='normal'][M].mean()
        for m,g in d.groupby('method'):
            z=g[M].mean();rows.append(dict(partition=part,method=m,display=LABELS[m],**z.to_dict(),J_PID=relative_cost(z,ref),comfort_gain_pct=100*(1-z.D_min/ref.D_min)))
    return pd.DataFrame(rows),daily

def paired_bootstrap(daily,reference='normal',n=5000,seed=20261128):
    wide=daily[daily.partition=='evaluation'].pivot(index='date',columns='method',values='D_min');rng=np.random.default_rng(seed);ix=rng.integers(len(wide),size=(n,len(wide)));rows=[]
    for m in wide:
        x=(wide[reference]-wide[m]).to_numpy();v=x[ix].mean(1);rows.append(dict(method=m,reference=reference,mean_gain_min=x.mean(),lo95=np.quantile(v,.025),hi95=np.quantile(v,.975)))
    return pd.DataFrame(rows)

def historical_comparison(summary):
    """PID live outputs vs immutable historical PI tables, common PI denominator."""
    old=pd.read_csv(ROOT/'comparison/PI_PID/previous_paired_summary.csv');ref=old[(old.partition=='evaluation')&(old.branch=='PI')].set_index('method').loc['normal'];new=summary[summary.partition=='evaluation'].set_index('method').copy();new['J_common']=relative_cost(new,ref)
    old=pd.read_csv(ROOT/'comparison/PI_PID/paper1_original_summary.csv').set_index('method');ext=pd.read_csv(ROOT/'comparison/PI_PID/paper1_NB11bis.csv').set_index('label')
    mapping={'normal':'PI_NORMAL','direct_reactive':'Direct_TD3_reactive','direct_forecast':'Direct_TD3_predictive','reactive':'TD3_reactive','forecast':'TD3_forecast','sac_reactive':'SAC_reactive','sac_forecast':'SAC_forecast','ppo_reactive':'PPO_reactive','ppo_forecast':'PPO_forecast','adaptive_authority':'TD3_Authority','semantic':'LearnedSemantic','uncertainty_gate':'TD3_Uncertainty','voi_gate':'TD3_VoI','actionability_gate':'TD3_Actionability','model_grid':'FAI_5_ACTION_GRID','smooth_gate':'TD3_SmoothActionability','learned_smooth':'TD3_SmoothFutureComplete','hold_actor':'Refined Hybrid (comfort bound)'}
    rows=[]
    for m,b in mapping.items():
        if m not in new.index:continue
        a=new.loc[m];p=(ext if m=='hold_actor' else old).loc[b];rows.append(dict(PID_method=a.display,Paper1_method=b,PID_D_min=a.D_min,PI_D_min=p.Time_outside_comfort_min,PID_J_common=a.J_common,PI_J_common=p.J,PID_IAE=a.IAE,PI_IAE=p.IAE,PID_energy_proxy=a.Energy_proxy,PI_energy_proxy=p.Energy_proxy,scope='Historical architecture comparison; not isolated derivative effect'))
    return pd.DataFrame(rows)

def previous_comparison(summary):
    old=pd.read_csv(ROOT/'comparison/PI_PID/previous_paired_summary.csv');orig=old[(old.partition=='evaluation')&(old.branch=='PI')].set_index('method');ref=orig.loc['normal'];ev=summary[summary.partition=='evaluation'].set_index('method');comp=ev.copy();comp['J_common']=relative_cost(comp,ref)
    mapping={'normal':'normal','reactive':'reactive','forecast':'forecast','gains':'gains','oracle':'oracle','semantic':'semantic','uncertainty_gate':'uncertainty','voi_gate':'voi','actionability_gate':'actionability','smooth_gate':'smooth','learned_smooth':'learned_smooth','hold_actor':'refined_hold_new_actor','hold_no_actor':'refined_hold_no_actor'}
    rows=[]
    for m,p in mapping.items():
        if m not in ev.index or p not in orig.index:continue
        a=ev.loc[m];b=orig.loc[p];rows.append(dict(PID_method=LABELS[m],PI_previous_method=p,PID_D_min=a.D_min,PI_D_min=b.D_min,PID_J_common=comp.loc[m,'J_common'],PI_J_common=b.J,PID_IAE=a.IAE,PI_IAE=b.IAE,PID_energy_session=a.Energy_proxy,PI_energy_session=b.Energy_proxy,PID_energy_full=a.Energy_proxy_full,PI_energy_full=b.Energy_proxy_full,comparison_type='same prior fresh adaptation' if m in ['normal','reactive','forecast','gains','oracle','semantic','learned_smooth','hold_actor','hold_no_actor'] else 'different gate formula; descriptive only'))
    return pd.DataFrame(rows)
