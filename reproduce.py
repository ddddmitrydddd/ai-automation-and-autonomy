"""Replay downstream analysis in a fresh directory and compare archival tables."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess, sys, urllib.request
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('--onet',type=Path,default=Path('onet'))
p.add_argument('--download-onet',action='store_true')
p.add_argument('--out',type=Path,default=Path('replay_results'))
a=p.parse_args()
root=Path(__file__).resolve().parent
old=root/'results'; out=a.out.resolve(); onet=a.onet.resolve()
sources={}
for f in ['occupation_context/coverage.json','task_functions/coverage.json']:
    sources.update(json.loads((old/f).read_text())['sources'])
import gzip,tempfile
temp=tempfile.TemporaryDirectory()
if not a.download_onet and all((onet/(name+'.gz')).exists() for name in sources):
    packed=onet
    onet=Path(temp.name)
    for name in sources:
        (onet/name).write_bytes(gzip.decompress((packed/(name+'.gz')).read_bytes()))
if a.download_onet:
    onet.mkdir(parents=True,exist_ok=True)
    for name,s in sources.items():
        if not (onet/name).exists(): urllib.request.urlretrieve(s['url'],onet/name)
for name,s in sources.items():
    assert hashlib.sha256((onet/name).read_bytes()).hexdigest()==s['sha256_locally_observed'],name
out.mkdir(parents=True,exist_ok=False)
for f in ['all_task_panel.csv.gz','workbank_tasks.csv','extraction_audit.json']: shutil.copy2(old/f,out/f)
for script,args in [('analyze.py',['--out',out]),('occupation_context.py',['--results',out,'--onet',onet]),('context_focus.py',['--results',out]),('task_functions.py',['--results',out,'--onet',onet]),('function_focus.py',['--results',out])]:
    subprocess.run([sys.executable,str(root/script),*map(str,args)],check=True)
n=0
for file in sorted(old.rglob('*')):
    if not file.is_file() or not file.name.endswith(('.csv','.csv.gz','.json')): continue
    q=out/file.relative_to(old)
    if file.name.endswith('.json'): assert json.loads(file.read_text())==json.loads(q.read_text()),file
    else: pd.testing.assert_frame_equal(pd.read_csv(file),pd.read_csv(q),check_exact=False,rtol=1e-9,atol=1e-10)
    n+=1
print(f'{n} archival CSV/JSON comparisons passed (includes three copied inputs).')
