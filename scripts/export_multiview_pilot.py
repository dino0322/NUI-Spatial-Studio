"""Scene-disjoint geometry-passed pilot manifests; not a style-LoRA input."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/multiview';OUT=BASE/'pilot'
SPLITS={'eth3d/office':'train','eth3d/terrace':'train','eth3d/meadow':'test','hypersim/ai_001_001':'train','hypersim/ai_001_003':'val','hypersim/ai_001_004':'test'}
def main():
    OUT.mkdir(exist_ok=True);outputs={s:[] for s in ['train','val','test']}
    for dataset in ['eth3d','hypersim']:
        folder=BASE/dataset/'geometry'
        if dataset=='eth3d':frames=json.loads((folder/'frames.json').read_text())
        else:frames=[json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()]
        lookup={(f['scene'],f['name']):f for f in frames}
        for pair in map(json.loads,(folder/'pairs.jsonl').read_text().splitlines()):
            scene=pair['scene']
            if dataset+'/'+scene not in SPLITS:continue
            a,b=[lookup[scene,pair[k]] for k in ['source','target']]
            Ra,Rb=np.array(a['R']),np.array(b['R']);ta,tb=np.array(a['t']),np.array(b['t'])
            relative_R=Rb@Ra.T;relative_t=tb-relative_R@ta
            record=dict(dataset=dataset,scene=scene,source={k:a[k] for k in ['image','depth_file','K','R','t']},target={k:b[k] for k in ['image','depth_file','K','R','t']},source_camera_to_target_camera_R=relative_R.tolist(),source_camera_to_target_camera_t=relative_t.tolist(),license='CC-BY-NC-SA-4.0' if dataset=='eth3d' else 'CC-BY-SA-3.0',geometry_passed=True,training_approved=False)
            for f in [record['source'],record['target']]:
                for k in ['image','depth_file']:assert (ROOT/f[k]).is_file()
            outputs[SPLITS[dataset+'/'+scene]].append(record)
    for split,records in outputs.items():(OUT/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
    report=dict(split_assignment=SPLITS,counts={k:len(v) for k,v in outputs.items()},scene_disjoint=True,training_approved=False,notes=['Internal pilot split, not official benchmark split.','Only geometry acceptance; not a guarantee of unseen-region photometric correctness.','New view-conditioned trainer and occlusion/target masks required; do not use train.sh full.','Only six scenes; insufficient to establish generalization.'])
    (OUT/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
