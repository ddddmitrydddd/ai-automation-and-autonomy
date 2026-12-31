"""Rebuild compact task-level panel from pinned AEI v1.0, O*NET and WORKBank files."""
from pathlib import Path
import argparse, hashlib, json
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,default=Path('raw'));p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
spec=json.loads(Path(__file__).with_name('sources.json').read_text())
def digest(f):
 with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for name in ['tasks.csv','worker.csv','expert.csv','onet_tasks.tsv']:
 assert digest(a.raw/'wb'/name)==spec[name]['sha256_observed_and_checked'],name
for name in ['manifest.json']:
 assert digest(a.raw/'aei'/name)==spec[name]['sha256_locally_observed'],name
manifest=json.loads((a.raw/'aei/manifest.json').read_text())
o=pd.read_csv(a.raw/'wb/onet_tasks.tsv',sep='\t',dtype={'O*NET-SOC Code':str});assert not o['Task ID'].duplicated().any()
o=o[['Task ID','O*NET-SOC Code','Task','Task Type']].rename(columns={'O*NET-SOC Code':'soc','Task':'statement','Task Type':'task_type'})
on=o.set_index('Task ID')
w=pd.read_csv(a.raw/'wb/worker.csv');e=pd.read_csv(a.raw/'wb/expert.csv');m=pd.read_csv(a.raw/'wb/tasks.csv',dtype={'O*NET-SOC Code':str})
ids=set(w['Task ID'])&set(e['Task ID'])
mm=m[m['Task ID'].isin(ids)].merge(o,left_on=['Task ID','O*NET-SOC Code'],right_on=['Task ID','soc'],validate='1:1')
mm=mm[mm.Task.str.strip().str.casefold()==mm.statement.str.strip().str.casefold()]
assert len(mm)==843
base={'Physical Action Requirement':'physical','Involved Uncertainty':'uncertainty','Domain Expertise Requirement':'expertise','Interpersonal Communication Requirement':'interpersonal','Human Agency Scale Rating':'agency'}
wc={'Automation Desire Rating':'desire','Enjoyment Rating':'enjoyment','Core Skill Rating':'core_skill','Job Security Rating':'job_security',**{'%s'%k:'worker_'+v for k,v in base.items()}}
ec={'Automation Capacity Rating':'capacity',**{k:'expert_'+v for k,v in base.items()}}
def ag(f,cols,label):
 g=f.groupby(['Task ID','User ID'])[list(cols)].mean().reset_index()
 return g.groupby('Task ID')[list(cols)].mean().rename(columns=cols).join(g.groupby('Task ID')['User ID'].nunique().rename('n_'+label))
wb=mm[['Task ID','soc','Frequency','Importance','Relevance','Skill ID (O*NET Generalized Work Activity ID)']].set_index('Task ID').join(ag(w,wc,'worker')).join(ag(e,ec,'expert'))
wb.to_csv(a.out/'workbank_tasks.csv')
metrics=['pct','ai_autonomy_mean','collaboration_bucket_automation_pct','collaboration_bucket_augmentation_pct','collaboration_directive_pct','collaboration_feedback_loop_pct','collaboration_learning_pct','collaboration_none_pct','collaboration_task_iteration_pct','collaboration_validation_pct','use_case_work_pct','human_only_time_mean','human_with_ai_time_mean','human_education_years_mean','ai_education_years_mean','human_only_ability_pct','multitasking_pct']
report={};frames=[]
for source in ['1p_api','claude_code','claude_ai']:
 f=a.raw/'aei'/(source+'.csv'); h=digest(f);assert h==manifest['files'][f.name]['sha256'],source
 n=0;parts=[]
 for q in pd.read_csv(f,chunksize=500000,dtype={'node_external_id':str}):
  n+=len(q)
  sel=q[(q.date_start.between('2026-04-01','2026-10-01'))&(q.geo_id=='GLOBAL')&(q.category_name=='onet')&(q.hierarchy_level==0)&q.metric_id.isin(metrics)]
  parts.append(sel[['date_start','node_external_id','node_name','metric_id','value']])
 assert n==manifest['files'][f.name]['rows']
 s=pd.concat(parts,ignore_index=True);s['Task ID']=pd.to_numeric(s.node_external_id,errors='coerce')
 assert not s.duplicated(['date_start','Task ID','metric_id']).any()
 expected=s['Task ID'].map(on.statement).str.strip().str.casefold()
 same=expected.eq(s.node_name.str.strip().str.casefold())
 bad=s[~same][['Task ID','node_name']].drop_duplicates()
 report[source]={'sha256':h,'rows':n,'task_metric_rows':len(s),'rejected_rows':int((~same).sum()),'rejected_ids':bad['Task ID'].nunique()}
 s=s[same];s['Task ID']=s['Task ID'].astype(int)
 z=s.pivot(index=['date_start','Task ID'],columns='metric_id',values='value').reset_index().merge(o.drop(columns='statement'),on='Task ID',validate='m:1');z['source']=source;frames.append(z)
 print(source,report[source],z.shape,flush=True)
z=pd.concat(frames,ignore_index=True);z.to_csv(a.out/'all_task_panel.csv.gz',index=False,compression={'method':'gzip','mtime':0})
(a.out/'extraction_audit.json').write_text(json.dumps(report,indent=2)+'\n')
