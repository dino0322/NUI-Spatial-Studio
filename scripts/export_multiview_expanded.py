"""Freeze v2 training expansion, preserving v1 val/test byte-for-byte."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/multiview'

def main():
    old=BASE/'pilot';out=BASE/'pilot-v2';rows=[json.loads(x) for x in (old/'train.jsonl').read_text().splitlines()]
    meta=json.loads((old/'manifest.json').read_text());splits=meta['split_assignment'].copy()
    folders={'hypersim':BASE/'hypersim/geometry','eth3d':BASE/'expansion/eth3d/geometry'};lookups={}
    for dataset,folder in folders.items():
        frames=json.loads((folder/'frames.json').read_text()) if dataset=='eth3d' else [json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()]
        lookups[dataset]={(f['scene'],f['name']):f for f in frames}
    for pair in map(json.loads,(BASE/'expansion/candidate-pairs.jsonl').read_text().splitlines()):
        dataset,scene=pair['dataset'],pair['scene'];key=dataset+'/'+scene
        if key in splits and splits[key]!='train':raise ValueError('Held-out scene cannot enter training')
        if pair['status']!='geometry_passed_not_visual_training_approval':raise ValueError('Unverified candidate')
        splits[key]='train';a,b=[lookups[dataset][scene,pair[k]] for k in ['source','target']]
        R=np.array(b['R'])@np.array(a['R']).T;t=np.array(b['t'])-R@np.array(a['t'])
        rows.append(dict(dataset=dataset,scene=scene,source={k:a[k] for k in ['image','depth_file','K','R','t']},target={k:b[k] for k in ['image','depth_file','K','R','t']},source_camera_to_target_camera_R=R.tolist(),source_camera_to_target_camera_t=t.tolist(),license='CC-BY-NC-SA-4.0' if dataset=='eth3d' else 'CC-BY-SA-3.0',geometry_passed=True,training_approved=False))
    files={'train.jsonl':(''.join(json.dumps(r)+'\n' for r in rows)).encode(),**{s+'.jsonl':(old/(s+'.jsonl')).read_bytes() for s in ['val','test']}}
    report=dict(split_assignment=splits,counts={'train':len(rows),'val':meta['counts']['val'],'test':meta['counts']['test']},scene_disjoint=True,training_approved=False,parent='pilot',note='Only training expanded. Original held-out files preserved byte-for-byte.')
    files['manifest.json']=json.dumps(report,indent=2).encode()
    for name,data in files.items():
        if (out/name).exists() and (out/name).read_bytes()!=data:raise ValueError('v2 manifest already exists with different content; make a new version')
    out.mkdir(exist_ok=True)
    for name,data in files.items():
        if not (out/name).exists():(out/name).write_bytes(data)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
