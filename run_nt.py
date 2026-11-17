import os,json,time,pathlib
os.environ['HF_HOME']=str(pathlib.Path('hf_cache').resolve());os.environ['HF_HUB_DISABLE_XET']='1'
import numpy as np,torch,pandas as pd
from transformers import AutoConfig,AutoTokenizer,AutoModelForMaskedLM
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,matthews_corrcoef,f1_score,accuracy_score
torch.set_num_threads(4);torch.manual_seed(42)
s=json.load(open('comparison_split.json'));seqs=s['train_seqs']+s['test_seqs'];mid='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species'
print('Loading NT-v2',flush=True);tok=AutoTokenizer.from_pretrained(mid,trust_remote_code=True);cfg=AutoConfig.from_pretrained(mid,trust_remote_code=True);cfg.rope_theta=10000.
m=AutoModelForMaskedLM.from_pretrained(mid,config=cfg,trust_remote_code=True).eval();print('Loaded',sum(p.numel() for p in m.parameters()),flush=True)
t0=time.perf_counter();parts=[]
with torch.inference_mode():
 for i in range(0,len(seqs),16):
  enc=tok(seqs[i:i+16],padding=True,truncation=True,max_length=262,return_tensors='pt');h=m(**enc,output_hidden_states=True).hidden_states[-1];mask=enc['attention_mask'].unsqueeze(-1);parts.append(((h*mask).sum(1)/mask.sum(1).clamp(min=1)).numpy())
  if i%256==0: print('NT',i+len(h),'/',len(seqs),'seconds',round(time.perf_counter()-t0,1),flush=True)
E=np.concatenate(parts);np.save('nt_embeddings.npy',E);seconds=time.perf_counter()-t0
head=LogisticRegression(max_iter=1000,random_state=42).fit(E[:6000],s['train_labels']);scores=head.predict_proba(E[6000:])[:,1];y=s['test_labels'];pred=scores>=.5
row=dict(model='NT-v2-50m+LR',params=sum(p.numel() for p in m.parameters()),seconds=round(seconds,1),auroc=roc_auc_score(y,scores),mcc=matthews_corrcoef(y,pred),f1=f1_score(y,pred),accuracy=accuracy_score(y,pred),n_train=6000,n_test=2000,note='frozen mean pooling incl. special tokens; extraction time excludes loading/head fitting')
json.dump(row,open('nt_result.json','w'),indent=2);print(row,flush=True)
