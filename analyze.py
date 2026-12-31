"""Historical exploratory robustness: all O*NET tasks vs WORKBank; mode components and task scope."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.stats import spearmanr,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args();o=a.out
z=pd.read_csv(o/'all_task_panel.csv.gz',dtype={'soc':str});wb=pd.read_csv(o/'workbank_tasks.csv',dtype={'soc':str})
A='collaboration_bucket_automation_pct';U='ai_autonomy_mean';D='collaboration_directive_pct';F='collaboration_feedback_loop_pct';N='collaboration_none_pct'
S=['claude_ai','claude_code','1p_api'];names={'claude_ai':'Claude.ai','claude_code':'Claude Code','1p_api':'API'}
months=sorted(z.date_start.unique());assert len(months)==7
assert not z.duplicated(['source','date_start','Task ID']).any()
q=z.dropna(subset=[A,U]).copy()
fixed=set(q.groupby('Task ID').size().loc[lambda x:x.eq(21)].index)
b=q[q['Task ID'].isin(fixed)].copy()
assert b.groupby(['source','date_start']).size().eq(len(fixed)).all()
all_wb_ids=set(wb['Task ID']); wids=fixed&set(wb.loc[wb.n_expert.ge(2),'Task ID'])
print('Fixed all',len(fixed),'WB',len(wids),'occupations',b.soc.nunique(),flush=True)
assert len(wids)==229
def rho(x,y):
 return spearmanr(x,y).statistic
def stats(frame,x,y):
 h=frame[[x,y,'soc']].dropna()
 r=h[[x,y]].rank();r=r-r.groupby(h.soc).transform('mean')
 return len(h),h.soc.nunique(),rho(h[x],h[y]),r[x].corr(r[y])
# Main broad test: fully matched 21 observations per task. No imputation.
rows=[]
for label,data in [('all',b),('workbank',b[b['Task ID'].isin(wids)]),('non_workbank',b[~b['Task ID'].isin(all_wb_ids)])]:
 for (s,m),g in data.groupby(['source','date_start']):
  rows.append([label,s,m,*stats(g,A,U)])
 for s,g in data.groupby('source'):
  h=g.groupby(['Task ID','soc'],as_index=False)[[A,U]].mean()
  rows.append([label,s,'mean_7months',*stats(h,A,U)])
pd.DataFrame(rows,columns=['sample','source','month','n_tasks','n_soc','rho','within_soc_rank_rho']).to_csv(o/'platform_robustness.csv',index=False)
# Exact task-level reproduction of previous WB fixed sample, and broad-task paired contrasts.
means=b.groupby(['source','Task ID','soc'],as_index=False)[z.select_dtypes('number').columns.drop('Task ID').tolist()].mean()
means.to_csv(o/'fixed_task_means.csv.gz',index=False,compression={'method':'gzip','mtime':0})
w=means.pivot(index=['Task ID','soc'],columns='source',values=[A,U]).sort_index()
groups=[np.asarray(i) for i in pd.Series(range(len(w)),index=w.index).groupby(level='soc').indices.values()]
x=np.column_stack([w[A][s] for s in S]);y=np.column_stack([w[U][s] for s in S])
def calc(i):
 r=[rho(x[i,j],y[i,j]) for j in range(3)]
 return r+[r[0]-r[2],r[1]-r[2]]
rng=np.random.default_rng(20261229);B=1200
obs=calc(np.arange(len(w)))
bs=np.asarray([calc(np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])) for _ in range(B)])
lo,hi=np.quantile(bs,[.025,.975],axis=0)
pd.DataFrame({'contrast':S+['chat_minus_api','code_minus_api'],'rho':obs,'lo95':lo,'hi95':hi,'n':len(w),'n_soc':len(groups)}).to_csv(o/'broad_bootstrap.csv',index=False)
# Publication support: monthly common across three (varying tasks) and all-seven means compare.
cnt=q.groupby(['date_start','Task ID']).source.nunique();eligible=cnt[cnt.eq(3)].reset_index()[['date_start','Task ID']]
v=q.merge(eligible,on=['date_start','Task ID'],validate='m:1')
vstats=[]
for (s,m),g in v.groupby(['source','date_start']):
 vstats.append([s,m,*stats(g,A,U)])
pd.DataFrame(vstats,columns=['source','month','n_tasks','n_soc','rho','within_soc_rank_rho']).to_csv(o/'monthly_matched_all.csv',index=False)
# Scope diagnostics: range-restricted same tasks and per-task source differences.
rangeout=[]
for th in [0,60,70,80,90]:
 h=w[(w[A]['claude_ai']>=th)&(w[A]['1p_api']>=th)]
 for s in ['claude_ai','1p_api']:
  rangeout.append([th,s,len(h),rho(h[A][s],h[U][s])])
pd.DataFrame(rangeout,columns=['minimum_automation_both','source','n','rho']).to_csv(o/'range_sensitivity.csv',index=False)
# Mode decomposition: normalize directive and feedback by non-none. Missing is not zero.
m=b.dropna(subset=[D,F,N]).copy();m=m[m[N]<100].copy()
m['directive_among_classified']=100*m[D]/(100-m[N])
m['feedback_among_classified']=100*m[F]/(100-m[N])
m['reconstructed_automation']=m.directive_among_classified+m.feedback_among_classified
m['abs_reconstruction_error']=(m.reconstructed_automation-m[A]).abs()
err=m.groupby('source').abs_reconstruction_error.agg(['count','median','max',lambda x:x.quantile(.95)]).rename(columns={'<lambda_0>':'p95'})
err.to_csv(o/'mode_reconstruction.csv')
complete=set(m.groupby('Task ID').size().loc[lambda x:x.eq(21)].index)
c=m[m['Task ID'].isin(complete)]
mode=[]
for label,g in [('strict_complete_all',c),('available_cell_diagnostic',m)]:
 for s,h in g.groupby('source'):
  # average only available cells; strict sample has same months/tasks.
  t=h.groupby(['Task ID','soc'],as_index=False)[[A,U,'directive_among_classified','feedback_among_classified']].mean()
  for feat in [A,'directive_among_classified','feedback_among_classified']:
   mode.append([label,s,feat,*stats(t,feat,U)])
pd.DataFrame(mode,columns=['sample','source','component','n','n_soc','rho','within_soc_rank_rho']).to_csv(o/'mode_correlations.csv',index=False)
# Independent expert ratings on the 229 WORKBank tasks; descriptive correlations with
# cross-platform gap, not explanatory causes.
ww=wb[wb['Task ID'].isin(wids)].set_index('Task ID')
rows=[]
for s in ['claude_code','1p_api']:
 for yvar in [A,U]:
  delta=(w[yvar][s]-w[yvar]['claude_ai']).rename('gap').reset_index().set_index('Task ID').join(ww.drop(columns='soc'),how='inner')
  for feat in ['capacity','expert_uncertainty','expert_expertise','expert_interpersonal','expert_physical','expert_agency','desire','enjoyment']:
   rows.append([s,yvar,feat,*stats(delta,feat,'gap')])
pd.DataFrame(rows,columns=['source_minus_chat','outcome','predictor','n','n_soc','rho','within_soc_rank_rho']).to_csv(o/'independent_gap_correlations.csv',index=False)
# Stronger predictive check: whether within-task source differences in estimated
# task scope and mode share explain autonomy gap in held-out occupations.
# Both predictor proxies and target are same-source classified aggregates; no causal meaning.
scope=['human_only_time_mean','human_education_years_mean','human_only_ability_pct','multitasking_pct','use_case_work_pct']
cols=[A,U]+scope
piv=means.pivot(index=['Task ID','soc'],columns='source',values=cols).sort_index()
res=[];predrows=[]
for s in ['claude_code','1p_api']:
 d=pd.DataFrame({c:piv[c][s]-piv[c]['claude_ai'] for c in cols}).dropna().reset_index()
 for repeat in range(5):
  folds=list(GroupKFold(5,shuffle=True,random_state=99+repeat).split(d,groups=d.soc))
  for lab,fs in [('mean',[]),('automation_gap',[A]),('scope_gaps',scope),('mode_and_scope',[A]+scope)]:
   pred=np.full(len(d),np.nan)
   for tr,te in folds:
    if fs:
     mod=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(d.iloc[tr][fs],d.iloc[tr][U]);pred[te]=mod.predict(d.iloc[te][fs])
    else:pred[te]=d.iloc[tr][U].mean()
   res.append([s,lab,repeat,len(d),r2_score(d[U],pred),mean_absolute_error(d[U],pred)])
pd.DataFrame(res,columns=['source_minus_chat','model','repeat','n','r2','mae']).to_csv(o/'scope_gap_cv.csv',index=False)
# figure: broader sample held-out from WB, each platform's temporal pattern.
rt=pd.read_csv(o/'platform_robustness.csv')
fig,axes=plt.subplots(1,2,figsize=(10.5,4.0),sharey=True)
colors=['#2878b5','#4d9221','#cf652f']
for ax,label in zip(axes,['workbank','non_workbank']):
 h=rt[(rt['sample']==label)&(rt.month!='mean_7months')]
 for s,col in zip(S,colors):
  r=h[h.source==s];ax.plot(pd.to_datetime(r.month),r.rho,marker='o',color=col,label=names[s])
 ax.axhline(0,color='.65',lw=.8);ax.set_xticks(pd.to_datetime(months)[::2],['Apr','Jun','Aug','Oct']);ax.grid(axis='y',alpha=.2)
 ax.set_title(f'{"WORKBank" if label=="workbank" else "Other O*NET tasks"} (n={h.n_tasks.iloc[0]})')
axes[0].set_ylabel('Spearman ρ: automation vs autonomy');axes[1].legend(frameon=False)
fig.suptitle('Does the platform reversal generalize beyond WORKBank?');fig.tight_layout();fig.savefig(o/'generalization.png',dpi=180);plt.close(fig)
meta={'all_fixed_tasks':len(fixed),'all_fixed_soc':int(b.soc.nunique()),'workbank_fixed_tasks':len(wids),'non_wb_fixed_tasks':len(fixed-all_wb_ids),'wb_single_expert_fixed_tasks':len(fixed&all_wb_ids)-len(wids),'strict_mode_tasks':len(complete),'n_bootstrap':B,'all_panel_rows':len(z),'months':months}
(o/'analysis_audit.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta,flush=True)
