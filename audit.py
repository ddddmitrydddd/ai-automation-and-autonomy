from pathlib import Path
import pandas as pd
import numpy as np
r=Path('results')
a='collaboration_bucket_automation_pct';u='ai_autonomy_mean'
p=pd.read_csv(r/'all_task_panel.csv.gz')
assert not p.duplicated(['Task ID','source','date_start']).any()
q=p.dropna(subset=[a,u]); ids=q.groupby('Task ID').size().loc[lambda x:x==21].index
d=q[q['Task ID'].isin(ids)]
t=pd.read_csv(r/'task_functions/task_taxonomy_links.csv.gz').drop_duplicates('Task ID').set_index('Task ID')
assert set(t.index)==set(ids)
print('IDs, unique statements, occupations, cells:',len(ids),t.Task.nunique(),t.soc.nunique(),len(d))
print('Repeated wording, occupation codes:',t[t.Task.duplicated(False)].soc.to_list())
for name,h in d.groupby('source'):
 w=h.groupby('Task ID')[[a,u]].mean()
 corr=lambda x: x.rank().corr().iloc[0,1]
 assert np.isclose(corr(w),pd.read_csv(r/'broad_bootstrap.csv').set_index('contrast').loc[name,'rho'])
 print(name,'full / statement-averaged / median automation / mean autonomy',corr(w),corr(w.groupby(t.Task).mean()),w[a].median(),w[u].mean())
cv=pd.read_csv(r/'task_functions/task_group_cv.csv')
for metric in ['r2','mae']:
 v=cv.pivot(index=['repeat','outcome'],columns='model',values=metric)
 diff=v.context_plus_gwa-v.occupation_context
 print(metric,'improvements / total',sum(diff*(1 if metric=='r2' else -1)>0),len(diff))
