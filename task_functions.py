"""Exploratory task-function comparisons using official O*NET 30.2 taxonomy."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--onet',type=Path,default=Path('onet'));a=p.parse_args();o=a.results/'task_functions';o.mkdir(exist_ok=True)
A='collaboration_bucket_automation_pct';U='ai_autonomy_mean';sources=['claude_ai','claude_code','1p_api'];names=['Claude.ai','Claude Code','API']
z=pd.read_csv(a.results/'fixed_task_means.csv.gz',dtype={'soc':str});assert len(z)==2823 and z.groupby('Task ID').source.nunique().eq(3).all()
task=z[['Task ID','soc']].drop_duplicates()
m=pd.read_csv(a.onet/'Tasks to DWAs.txt',sep='\t',dtype={'O*NET-SOC Code':str}).rename(columns={'O*NET-SOC Code':'soc'})
d=pd.read_csv(a.onet/'DWA Reference.txt',sep='\t');r=pd.read_csv(a.onet/'Content Model Reference.txt',sep='\t')
stmt=pd.read_csv(a.onet/'Task Statements.txt',sep='\t',dtype={'O*NET-SOC Code':str}).rename(columns={'O*NET-SOC Code':'soc'})
assert not d['DWA ID'].duplicated().any();assert not m.duplicated(['Task ID','soc','DWA ID']).any()
assert not stmt.duplicated(['Task ID','soc']).any()
links=task.merge(m,on=['Task ID','soc'],how='left',validate='1:m').merge(d,on='DWA ID',how='left',validate='m:1')
assert links['Element ID'].notna().all()
links['group']=links['Element ID'].str.rsplit('.',n=1).str[0];links['domain']=links['group'].str.rsplit('.',n=1).str[0]
labels=r.set_index('Element ID')['Element Name'].to_dict();links['GWA_title']=links['Element ID'].map(labels);links['group_title']=links.group.map(labels);links['domain_title']=links.domain.map(labels)
assert links[['GWA_title','group_title','domain_title']].notna().all().all()
links.merge(stmt[['Task ID','soc','Task','Task Type']],on=['Task ID','soc'],validate='m:1').to_csv(o/'task_taxonomy_links.csv.gz',index=False,compression={'method':'gzip','mtime':0})
# Fractional membership: one total weight per task at each taxonomy resolution.
# Primary equal unique categories; alternative equally weighted distinct DWA links.
def weights(col,kind):
 q=links[['Task ID',col,'DWA ID']].drop_duplicates()
 if kind=='unique_categories':q=q.drop_duplicates(['Task ID',col])
 t=pd.crosstab(q['Task ID'],q[col]);return t.div(t.sum(axis=1),axis=0)
cw={lev:weights(lev,'unique_categories') for lev in ['domain','group','Element ID']}
for lev,v in cw.items():assert np.allclose(v.sum(axis=1),1)
wg=cw['group'];wb=cw['Element ID'];gcols=wg.columns.tolist()
meta={'fixed_tasks':len(task),'exact_links':len(links),'unique_GWA':int(links['Element ID'].nunique()),'unique_DWA':int(links['DWA ID'].nunique()),'unique_IWA':int(links['IWA ID'].nunique()),'unique_groups':int(links.group.nunique()),'multi_group_tasks':int((wg.gt(0).sum(axis=1)>1).sum()),'single_group_tasks':int((wg.gt(0).sum(axis=1)==1).sum()),'sources':{}}
for f in ['Tasks to DWAs.txt','DWA Reference.txt','Task Statements.txt','Content Model Reference.txt']:
 q=a.onet/f;meta['sources'][f]={'url':'https://www.onetcenter.org/dl_files/database/db_30_2_text/'+f.replace(' ','%20'),'sha256_locally_observed':hashlib.sha256(q.read_bytes()).hexdigest()}
(o/'coverage.json').write_text(json.dumps(meta,indent=2)+'\n')
# Weighted descriptive levels, subgroup count and occupation count. A task may appear in
# several rows, but contribution across all categories = 1. No comparisons for rare categories.
rows=[]
for lev,cat in cw.items():
 for kind in ['unique_categories','dwa_weighted','pure_only']:
  q=cat if kind!='dwa_weighted' else weights(lev,kind)
  if kind=='pure_only':q=q[q.gt(0).sum(axis=1)==1]
  for src,h in z.groupby('source'):
   h=h.set_index('Task ID').join(q,how='inner')
   for c in q:
    ii=h[c]>0;w=h.loc[ii,c]
    if not len(w):continue
    rows.append([lev,kind,src,c,labels[c],int(ii.sum()),h.loc[ii,'soc'].nunique(),w.sum(),np.average(h.loc[ii,A],weights=w),np.average(h.loc[ii,U],weights=w)])
desc=pd.DataFrame(rows,columns=['level','weighting','source','category','category_name','n_tasks','n_soc','fractional_weight','mean_automation','mean_autonomy']);desc.to_csv(o/'category_descriptives.csv',index=False)
# Planned conceptual contrast using official group names: reasoning/decision vs data processing.
# Secondary finer contrast: decisions/problem solving vs documenting/recording information.
# Pure assignments only, then equal-weight within-occupation mean contrast; no repeated task as independent.
contrasts=[('reasoning_minus_processing','group','4.A.2.b','4.A.2.a'),('decisions_minus_documentation','Element ID','4.A.2.b.1','4.A.3.b.6')]
rng=np.random.default_rng(20261229);pairrows=[];detail=[]
for lab,lev,p1,p0 in contrasts:
 q=cw[lev];pure=q[q.gt(0).sum(axis=1)==1]
 groups=pure.idxmax(axis=1);groups=groups[groups.isin([p1,p0])]
 h=z.join(groups.rename('class'),on='Task ID',how='inner')
 w=h.groupby(['soc','source','class'])[[A,U]].mean().unstack('class')
 common=w.dropna().reset_index()
 for outcome in [A,U]:
  w2=common.assign(delta=common[(outcome,p1)]-common[(outcome,p0)])
  # same occupations across each platform by construction; obtain profile matrix
  dd=w2.pivot(index='soc',columns='source',values='delta').sort_index()
  assert dd.notna().all().all()
  ix=rng.integers(len(dd),size=(3000,len(dd))) if len(dd)>0 else np.empty((3000,0),int)
  bs=dd.to_numpy()[ix].mean(axis=1);lo,hi=np.quantile(bs,[.025,.975],axis=0)
  for j,s in enumerate(dd.columns):pairrows.append([lab,outcome,s,len(dd),dd[s].mean(),dd[s].median(),(dd[s]>0).mean(),lo[j],hi[j]])
  for soc,rr in dd.iterrows():
   for src,v in rr.items():detail.append([lab,outcome,soc,src,v])
pd.DataFrame(pairrows,columns=['contrast','outcome','source','n_paired_occupations','mean_paired_difference','median_paired_difference','fraction_positive','lo95','hi95']).to_csv(o/'within_occupation_contrasts.csv',index=False)
pd.DataFrame(detail,columns=['contrast','outcome','soc','source','difference']).to_csv(o/'within_occupation_pairs.csv',index=False)
# Task-level prediction on same 881 tasks with independent occupational context.
# Avoid leakage: hold out entire major SOC groups, shared across platform outputs and model specs.
ctx=pd.read_csv(a.results/'occupation_context'/'matched_occupation_context.csv',dtype={'soc':str,'major':str})
features=['decision_freedom','self_directed_goals','error_consequence','decision_impact','teamwork','repetition','existing_automation','computer_work','decision_problem_solving']
piv=z.pivot(index=['Task ID','soc'],columns='source',values=[A,U])
piv.columns=[('automation' if y==A else 'autonomy')+'_'+s for y,s in piv.columns];piv=piv.reset_index().merge(ctx[['soc']+features],on='soc',validate='m:1')
piv['major']=piv.soc.str[:2]
piv=piv.join(wg.add_prefix('group_'),on='Task ID').join(wb.add_prefix('gwa_'),on='Task ID')
assert len(piv)==881 and piv.notna().all().all()
ys=[c for c in piv if c.startswith('automation_') or c.startswith('autonomy_')]
models={'mean':[],'occupation_context':features,'task_group':['group_'+x for x in wg.columns],'task_gwa':['gwa_'+x for x in wb.columns],'context_plus_group':features+['group_'+x for x in wg.columns],'context_plus_gwa':features+['gwa_'+x for x in wb.columns]}
res=[]
for repeat in range(10):
 folds=list(GroupKFold(5,shuffle=True,random_state=100+repeat).split(piv,groups=piv.major))
 yy=piv[ys].to_numpy()
 for label,fs in models.items():
  pred=np.full_like(yy,np.nan)
  for tr,te in folds:
   assert not set(piv.major.iloc[tr])&set(piv.major.iloc[te])
   if fs:
    mod=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(piv.iloc[tr][fs],yy[tr]);pred[te]=mod.predict(piv.iloc[te][fs])
   else:pred[te]=yy[tr].mean(axis=0)
  for j,y in enumerate(ys):res.append([repeat,label,y,len(piv),r2_score(yy[:,j],pred[:,j]),mean_absolute_error(yy[:,j],pred[:,j])])
cv=pd.DataFrame(res,columns=['repeat','model','outcome','n','r2','mae']);cv.to_csv(o/'task_group_cv.csv',index=False)
cv.groupby(['model','outcome'],as_index=False)[['r2','mae']].mean().to_csv(o/'task_group_cv_summary.csv',index=False)
# Work function scatter: only groups with >=20 unique tasks, same thresholds across platforms.
q=desc[(desc.level=='group')&(desc.weighting=='unique_categories')&(desc.n_tasks>=20)].copy()
short={'4.A.1.a':'Information seeking','4.A.1.b':'Inspect / identify','4.A.2.a':'Data processing','4.A.2.b':'Reasoning / decisions','4.A.3.b':'Technical work','4.A.4.a':'Communication','4.A.4.b':'Coordinate / advise','4.A.4.c':'Administration'}
fig,axes=plt.subplots(1,2,figsize=(11,5.3),sharey=True)
cat=sorted(q.category.unique());ysloc=np.arange(len(cat))
for j,src in enumerate(sources):
 t=q[q.source.eq(src)].set_index('category').loc[cat]
 axes[0].scatter(t.mean_automation,ysloc+(j-1)*.19,label=names[j],s=28)
 axes[1].scatter(t.mean_autonomy,ysloc+(j-1)*.19,label=names[j],s=28)
axes[0].set_yticks(ysloc,[short[c] for c in cat]);axes[0].invert_yaxis()
axes[0].set_xlabel('Mean automation share (%)');axes[1].set_xlabel('Mean autonomy (1–5)')
for ax in axes:ax.grid(axis='x',alpha=.22)
axes[1].legend(frameon=False,loc='lower right');fig.suptitle('Work activity and AI allocation: fractional O*NET task membership')
fig.tight_layout();fig.savefig(o/'function_profiles.png',dpi=180);plt.close(fig)
print(json.dumps(meta,indent=2));print('COMPLETE')
