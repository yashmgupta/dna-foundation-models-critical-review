import sys, pathlib, json, zipfile, io
sys.path.insert(0,'testdeps')
import requests, numpy as np
from sklearn.model_selection import train_test_split
root=pathlib.Path.cwd();zpath=root/'promoters.zip'
if not zpath.exists():
 r=requests.get('https://zenodo.org/records/16605299/files/human_nontata_promoters_v0.zip?download=1',timeout=180);r.raise_for_status();zpath.write_bytes(r.content)
z=zipfile.ZipFile(zpath)
state={}
for split,n in [('train',6000),('test',2000)]:
 names=sorted(x for x in z.namelist() if '/'+split+'/' in x and not x.endswith('/'))
 classes=sorted({pathlib.PurePosixPath(x).parent.name for x in names})
 seq=[z.read(x).decode().strip().upper() for x in names]; y=np.array([classes.index(pathlib.PurePosixPath(x).parent.name) for x in names])
 assert len(names)=={'train':27097,'test':9034}[split],len(names)
 selected,_=train_test_split(np.arange(len(y)),train_size=n,stratify=y,random_state=42);selected=np.sort(selected)
 state[split+'_seqs']=[seq[i] for i in selected];state[split+'_labels']=y[selected].tolist();state[split+'_indices']=selected.tolist()
 print(split,len(seq),'selected',len(selected),'classes',classes,flush=True)
(root/'comparison_split.json').write_text(json.dumps(state))
print('Exact matched split saved',flush=True)
