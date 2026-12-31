"""Post-observation focus: effect magnitudes, paired correlation contrasts and rank sensitivity.
Selected after inspection; exploratory only."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));a=p.parse_args();o=a.results/'occupation_context'
d=pd.read_csv(o/'matched_occupation_context.csv',dtype={'soc':str,'major':str})
S=['claude_ai','claude_code','1p_api'];F=['repetition','decision_freedom']
rng=np.random.default_rng(20261229);g=list(d.groupby('major').indices.values())
inds=[np.concatenate([g[j] for j in rng.integers(len(g),size=len(g))]) for _ in range(2000)]
out=[];quart=[];partial=[]
for f in F:
 qlo,qhi=d[f].quantile([.25,.75]);l=d[d[f]<=qlo];h=d[d[f]>=qhi]
 for s in S:
  ys=['automation_'+s,'autonomy_'+s];values=d[[f]+ys].to_numpy()
  def pair(i):
   r=np.corrcoef(rankdata(values[i],axis=0),rowvar=False);return r[0,1]-r[0,2]
  est=pair(np.arange(len(d)));lo,hi=np.quantile([pair(i) for i in inds],[.025,.975])
  out.append([f,s,len(d),len(g),est,lo,hi])
  for y in ys:
   quart.append([f,s,y,len(l),len(h),l[y].mean(),h[y].mean(),h[y].mean()-l[y].mean()])
   # residualize global ranks on the technical baseline and major SOC indicators.
   xx=d[[f,y,'computer_work','existing_automation']].rank().to_numpy()
   controls=np.column_stack([np.ones(len(d)),xx[:,2:],pd.get_dummies(d.major,drop_first=True).to_numpy(dtype=float)])
   res=xx[:,:2]-controls@np.linalg.lstsq(controls,xx[:,:2],rcond=None)[0]
   partial.append([f,s,y,len(d),np.corrcoef(res,rowvar=False)[0,1]])
pd.DataFrame(out,columns=['feature','source','n','major_groups','rho_automation_minus_autonomy','lo95','hi95']).to_csv(o/'paired_context_contrasts.csv',index=False)
pd.DataFrame(quart,columns=['feature','source','outcome','n_low','n_high','low_mean','high_mean','high_minus_low']).to_csv(o/'context_quartiles.csv',index=False)
pd.DataFrame(partial,columns=['feature','source','outcome','n','partial_rank_corr']).to_csv(o/'partial_rank_sensitivity.csv',index=False)
