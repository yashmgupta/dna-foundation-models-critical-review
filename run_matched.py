import json,ast,time,numpy as np,pandas as pd
n=json.load(open('dna_foundation_models_review_fixed.ipynb'));env={}
for i in [14,15,17]:exec(''.join(n['cells'][i]['source']),env)
s=json.load(open('comparison_split.json'));env.update(train_seqs=s['train_seqs'],test_seqs=s['test_seqs'],train_labels=np.array(s['train_labels']),test_labels=np.array(s['test_labels']),train_idx=np.array([['ACGTN'.index(c) for c in x] for x in s['train_seqs']]),test_idx=np.array([['ACGTN'.index(c) for c in x] for x in s['test_seqs']]))
# Keep matched results separate from the full-split CSV.
code=''.join(n['cells'][17]['source']).replace('results_promoters.csv','results_promoters_matched.csv');exec(code,env)
for i in [19,21]:exec(''.join(n['cells'][i]['source']),env)
for row in env['RESULTS']:row['n_train']=6000;row['note']+='; identical stratified subset as foundation models'
json.dump(env['RESULTS'],open('matched_baselines.json','w'),indent=2)
