"""Post-observation checks: finer categories, reversal residualized on taxonomy, matched CV increments."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from scipy.stats import spearmanr,rankdata
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));a=p.parse_args();o=a.results/'task_functions'
A='collaboration_bucket_automation_pct';U='ai_autonomy_mean'
z=pd.read_csv(a.results/'fixed_task_means.csv.gz',dtype={'soc':str})
l=pd.read_csv(o/'task_taxonomy_links.csv.gz',dtype={'soc':str});q=l[['Task ID','Element ID']].drop_duplicates()
w=pd.crosstab(q['Task ID'],q['Element ID']);w=w.div(w.sum(axis=1),axis=0)
pure=w[w.gt(0).sum(axis=1)==1].idxmax(axis=1)
# Post-hoc contrasts to distinguish creativity from explicit decision/solution work.
rows=[]
rng=np.random.default_rng(20261229)
for label,p1,p0 in [('creative_vs_processing','4.A.2.b.2','4.A.2.a.2'),('decisions_vs_processing','4.A.2.b.1','4.A.2.a.2'),('creative_vs_decisions','4.A.2.b.2','4.A.2.b.1'),('creative_vs_documentation','4.A.2.b.2','4.A.3.b.6')]:
 h=z.join(pure.rename('class'),on='Task ID',how='inner');h=h[h['class'].isin([p1,p0])]
 if h['class'].nunique()!=2:continue
 for y in [A,U]:
  p=h.groupby(['soc','source','class'])[y].mean().unstack().dropna()
  p=(p[p1]-p[p0]).unstack('source').dropna();n=len(p)
  if n<2:continue
  bs=p.to_numpy()[rng.integers(n,size=(3000,n))].mean(axis=1);lo,hi=np.quantile(bs,[.025,.975],axis=0)
  for j,s in enumerate(p):rows.append([label,y,s,n,p[s].mean(),lo[j],hi[j]])
pd.DataFrame(rows,columns=['posthoc_contrast','outcome','source','n_paired_soc','mean_difference','lo95','hi95']).to_csv(o/'fine_posthoc_contrasts.csv',index=False)
# Remove rank components predictable by official GWA fractional profile, and optionally
# within broad 2-digit SOC groups / detailed SOC. Descriptive, not causal control.
res=[]
for src,h in z.groupby('source'):
 h=h.set_index('Task ID').join(w).sort_index();Y=rankdata(h[[A,U]].to_numpy(),axis=0)
 X=np.column_stack([np.ones(len(h)),h[w.columns].to_numpy()])
 for label,x in [('unadjusted',np.ones((len(h),1))),('GWA_profile',X),('GWA_and_major_SOC',np.column_stack([X,pd.get_dummies(h.soc.str[:2],drop_first=True).to_numpy(dtype=float)])),('GWA_and_detailed_SOC',np.column_stack([X,pd.get_dummies(h.soc,drop_first=True).to_numpy(dtype=float)]))]:
  residual=Y-x@np.linalg.lstsq(x,Y,rcond=None)[0]
  res.append([src,label,len(h),np.linalg.matrix_rank(x),np.corrcoef(residual,rowvar=False)[0,1]])
pd.DataFrame(res,columns=['source','rank_controls','n_tasks','design_rank','residual_rank_correlation']).to_csv(o/'reversal_taxonomy_sensitivity.csv',index=False)
# Same fixed pure-group pairs by month, avoiding shifts in task identities.
g=l[['Task ID','group']].drop_duplicates();p=g[g.groupby('Task ID').group.transform('size').eq(1)].set_index('Task ID').group
panel=pd.read_csv(a.results/'all_task_panel.csv.gz',dtype={'soc':str})
h=panel[panel['Task ID'].isin(z['Task ID'])].join(p.rename('class'),on='Task ID',how='inner')
h=h[h['class'].isin(['4.A.2.a','4.A.2.b'])]
rows=[]
for (src,month),g in h.groupby(['source','date_start']):
 for y in [A,U]:
  p=g.groupby(['soc','class'])[y].mean().unstack().dropna()
  delta=p['4.A.2.b']-p['4.A.2.a']
  assert len(delta)==38
  rows.append([src,month,y,len(delta),delta.mean(),delta.median(),(delta>0).mean()])
pd.DataFrame(rows,columns=['source','month','outcome','n_paired_soc','mean_difference','median_difference','fraction_positive']).to_csv(o/'reasoning_processing_monthly.csv',index=False)
