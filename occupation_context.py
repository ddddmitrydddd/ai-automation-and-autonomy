"""Exploratory independent O*NET occupation-level context tests. No causal interpretation."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--onet',type=Path,default=Path('onet'));a=p.parse_args()
out=a.results/'occupation_context';out.mkdir(exist_ok=True)
A='collaboration_bucket_automation_pct';U='ai_autonomy_mean'; sources=['claude_ai','claude_code','1p_api']
# Chosen by substantive meaning before looking at association results.
ctx={'4.C.3.a.4':'decision_freedom','4.C.3.b.8':'self_directed_goals','4.C.3.a.1':'error_consequence','4.C.3.a.2.a':'decision_impact','4.C.1.b.1.e':'teamwork','4.C.3.b.7':'repetition','4.C.3.b.2':'existing_automation'}
act={'4.A.3.b.1':'computer_work','4.A.2.b.1':'decision_problem_solving'}
# All on 1-5 scales but concept-specific anchors; scales not directly interchangeable.
parts=[];sources_meta={}
for fname,scale,key in [('Work Context.txt','CX',ctx),('Work Activities.txt','IM',act)]:
 f=a.onet/fname;d=pd.read_csv(f,sep='\t',dtype={'O*NET-SOC Code':str})
 t=d[d['Scale ID'].eq(scale)&d['Element ID'].isin(key)].copy()
 assert set(t['Element ID'])==set(key)
 assert not t.duplicated(['O*NET-SOC Code','Element ID']).any()
 t['feature']=t['Element ID'].map(key)
 t['valid']=~t['Recommend Suppress'].eq('Y')&~t['Not Relevant'].eq('Y')&t['Data Value'].between(1,5)
 t.loc[~t.valid,'Data Value']=np.nan
 parts.append(t)
 sources_meta[fname]={'url':'https://www.onetcenter.org/dl_files/database/db_30_2_text/'+fname.replace(' ','%20'),'sha256_locally_observed':hashlib.sha256(f.read_bytes()).hexdigest(),'scale':scale,'source_rows':len(d)}
long=pd.concat(parts,ignore_index=True)
long.to_csv(out/'onet_feature_provenance.csv.gz',index=False,compression={'method':'gzip','mtime':0})
long[['feature','Element ID','Element Name','Scale ID']].drop_duplicates().to_csv(out/'feature_dictionary.csv',index=False)
x=long.pivot(index='O*NET-SOC Code',columns='feature',values='Data Value').rename_axis('soc').reset_index()
z=pd.read_csv(a.results/'fixed_task_means.csv.gz',dtype={'soc':str})
assert not z.duplicated(['source','Task ID']).any()
assert z.groupby('Task ID').source.nunique().eq(3).all()
# One outcome per occupation and platform; each observed task in occupation equal weight.
q=z.groupby(['soc','source'],as_index=False).agg(automation=(A,'mean'),autonomy=(U,'mean'),n_tasks=('Task ID','nunique'))
wide=q.pivot(index='soc',columns='source',values=['automation','autonomy','n_tasks'])
assert wide.n_tasks.nunique(axis=1).eq(1).all()
occ=pd.DataFrame({'n_tasks':wide.n_tasks.claude_ai.astype(int)})
for y in ['automation','autonomy']:
 for s in sources:occ[y+'_'+s]=wide[y][s]
 for s in sources[1:]:occ[y+'_'+s+'_minus_chat']=wide[y][s]-wide[y]['claude_ai']
occ=occ.reset_index().merge(x,on='soc',how='left',validate='1:1');occ['major']=occ.soc.str[:2]
features=list(ctx.values())+list(act.values())
outs=[c for c in occ if c.startswith('automation_') or c.startswith('autonomy_')]
complete=occ.dropna(subset=features).copy()
complete.to_csv(out/'matched_occupation_context.csv',index=False)
# Coverage and sources; the outcome includes only common published tasks, not full occupations.
cover={'fixed_tasks':z['Task ID'].nunique(),'fixed_occupations':len(occ),'complete_occupations':len(complete),'complete_tasks':int(complete.n_tasks.sum()),'complete_major_groups':complete.major.nunique(),'occupations_missing_any':occ.loc[occ[features].isna().any(axis=1),'soc'].tolist(),'feature_missing_counts':occ[features].isna().sum().to_dict(),'sources':sources_meta}
# Restrict to incumbent source in sensitivity check, not necessary for primary cross-source independence.
inc=set(long.loc[long['Domain Source'].eq('Incumbent')].groupby('O*NET-SOC Code').feature.nunique().loc[lambda n:n.eq(len(features))].index)
cover['incumbent_only_complete_occupations']=int(complete.soc.isin(inc).sum());(out/'coverage.json').write_text(json.dumps(cover,indent=2,default=int)+'\n')
# Rank associations, with broad occupational family demeaning as sensitivity, not causal correction.
rows=[]
for label,d in [('all_complete',complete),('incumbent_only',complete[complete.soc.isin(inc)]),('min2_tasks',complete[complete.n_tasks>=2])]:
 for f in features:
  for y in outs:
   r=d[[f,y]].rank();demean=r-r.groupby(d.major).transform('mean')
   rows.append([label,f,y,len(d),d.major.nunique(),spearmanr(d[f],d[y]).statistic,demean[f].corr(demean[y])])
corr=pd.DataFrame(rows,columns=['sample','feature','outcome','n_occupations','n_major_groups','rho','within_major_rank_rho']);corr.to_csv(out/'correlations.csv',index=False)
# Estimate variance share within occupation, a descriptive ceiling for constant-on-occupation models.
var=[]
for s,g in z.groupby('source'):
 for y in [A,U]:
  total=((g[y]-g[y].mean())**2).sum()
  within=((g[y]-g.groupby('soc')[y].transform('mean'))**2).sum()
  var.append([s,y,len(g),g.soc.nunique(),within/total])
pd.DataFrame(var,columns=['source','outcome','n_tasks','n_soc','within_occupation_variance_fraction']).to_csv(out/'variance_partition.csv',index=False)
# Descriptive percentile bootstrap of major groups for the nine features; fixed paired resamples.
# 21 possible groups; not used as evidence of population-inference or corrected significance.
rng=np.random.default_rng(20261229);nboot=1500
groups=[np.asarray(ix) for ix in complete.groupby('major').indices.values()]
indices=[np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]) for _ in range(nboot)]
# Focused pairings defined by concept: freedom and goals, repetition, consequence and impact, teamwork; all levels & gaps for transparency.
foc=['decision_freedom','self_directed_goals','repetition','error_consequence','decision_impact','teamwork']
from scipy.stats import rankdata
def ranks_corr(vals):
 r=rankdata(vals,axis=0);return np.corrcoef(r,rowvar=False)
columns=foc+outs
vals=complete[columns].to_numpy();nF=len(foc)
observed=ranks_corr(vals)[:nF,nF:]
samples=np.asarray([ranks_corr(vals[i])[:nF,nF:] for i in indices])
lo,hi=np.quantile(samples,[.025,.975],axis=0)
pd.DataFrame([{'feature':f,'outcome':y,'rho':observed[i,j],'lo95':lo[i,j],'hi95':hi[i,j],'n_occupations':len(complete),'n_major_groups':len(groups)} for i,f in enumerate(foc) for j,y in enumerate(outs)]).to_csv(out/'cluster_bootstrap.csv',index=False)
# Held-out broad SOC groups with occupation equal weighting, same folds over models.
models={'mean':[],'technical_baseline':['computer_work','existing_automation'],
        'context_only':foc+['decision_problem_solving'],
        'technical_plus_context':features}
cv=[]
for rep in range(10):
 folds=list(GroupKFold(n_splits=5,shuffle=True,random_state=100+rep).split(complete,groups=complete.major))
 for label,fs in models.items():
  ys=complete[outs].to_numpy();pred=np.full_like(ys,np.nan)
  for tr,te in folds:
   assert not set(complete.major.iloc[tr])&set(complete.major.iloc[te])
   if fs:
    model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(complete.iloc[tr][fs],ys[tr])
    pred[te]=model.predict(complete.iloc[te][fs])
   else:pred[te]=ys[tr].mean(axis=0)
  for j,y in enumerate(outs):cv.append([rep,label,y,len(complete),r2_score(ys[:,j],pred[:,j]),mean_absolute_error(ys[:,j],pred[:,j])])
cv=pd.DataFrame(cv,columns=['repeat','model','outcome','n','r2','mae']);cv.to_csv(out/'group_cv.csv',index=False)
summ=cv.groupby(['model','outcome'],as_index=False)[['r2','mae']].mean();summ.to_csv(out/'group_cv_summary.csv',index=False)
# Graphic: all observed feature-outcome associations; consistent scale and explicit task level.
level=[y+'_'+s for y in ['automation','autonomy'] for s in sources]
d=corr[corr['sample'].eq('all_complete')].pivot(index='feature',columns='outcome',values='rho').loc[features,level]
fig,ax=plt.subplots(figsize=(9.4,5.4));h=ax.imshow(d,cmap='RdBu_r',vmin=-.6,vmax=.6,aspect='auto')
for i in range(len(features)):
 for j in range(len(level)):
  v=d.iloc[i,j];ax.text(j,i,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.36 else 'black',fontsize=9)
ax.set_xticks(range(6),['Chat\nautomation','Code\nautomation','API\nautomation','Chat\nautonomy','Code\nautonomy','API\nautonomy'])
ax.set_yticks(range(len(features)),[f.replace('_',' ').title() for f in features]);ax.axvline(2.5,color='white',lw=3)
ax.set_title(f'Independent O*NET work characteristics vs AI allocation\n{len(complete)} occupations • equal occupation weighting')
fig.colorbar(h,ax=ax,label='Spearman ρ');fig.tight_layout();fig.savefig(out/'context_heatmap.png',dpi=180);plt.close(fig)
# Predictive check plot of levels, exclude gaps from chart but retain tables.
fig,ax=plt.subplots(figsize=(9.3,4.5))
d=summ.pivot(index='outcome',columns='model',values='r2').loc[level]
i=np.arange(len(level));width=.24
for j,(label,col) in enumerate([('mean','#b9b9b9'),('technical_baseline','#2878b5'),('technical_plus_context','#d87b27')]):
 ax.bar(i+(j-1)*width,d[label],width,label=label.replace('_',' ').title(),color=col)
ax.axhline(0,color='.4',lw=.9);ax.set_xticks(i,['Chat\nautomation','Code\nautomation','API\nautomation','Chat\nautonomy','Code\nautonomy','API\nautonomy']);ax.set_ylabel('Held-out major-occupation R²');ax.legend(frameon=False);ax.set_title('Can independent work-design ratings predict unseen occupational groups?');ax.grid(axis='y',alpha=.18);fig.tight_layout();fig.savefig(out/'context_prediction.png',dpi=180);plt.close(fig)
print(json.dumps(cover,indent=2,default=int));print('COMPLETE')
