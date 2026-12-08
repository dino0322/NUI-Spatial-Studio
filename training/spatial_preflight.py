"""Validate the spatial pilot without launching training or altering checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def check(root=ROOT,data_dir=None):
    base=Path(data_dir) if data_dir else root/'data/multiview/pilot'
    manifest=json.loads((base/'manifest.json').read_text())
    counts={};scene_sets={};paths=set();seen=set()
    for split in ['train','val','test']:
        rows=[json.loads(x) for x in (base/(split+'.jsonl')).read_text().splitlines() if x.strip()]
        if not rows:raise ValueError(f'{split}: empty manifest')
        counts[split]=len(rows);scene_sets[split]=set()
        for row in rows:
            scene=row['dataset']+'/'+row['scene'];scene_sets[split].add(scene)
            if manifest['split_assignment'].get(scene)!=split:raise ValueError(f'Wrong split: {scene}')
            if row.get('geometry_passed') is not True:raise ValueError('Unverified geometry pair')
            key=(scene,*sorted([row['source']['image'],row['target']['image']]))
            if key in seen or row['source']['image']==row['target']['image']:raise ValueError('Duplicate/self pair')
            seen.add(key)
            for side in ['source','target']:
                f=row[side]
                for name in ['image','depth_file']:
                    p=(root/f[name]).resolve()
                    if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError(f'Missing/unsafe file: {f[name]}')
                    paths.add(p)
                K,R,t=[np.asarray(f[k],float) for k in ['K','R','t']]
                if K.shape!=(3,3) or R.shape!=(3,3) or t.shape!=(3,) or not all(np.isfinite(v).all() for v in [K,R,t]):raise ValueError('Invalid camera')
                if not np.allclose(R@R.T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5):raise ValueError('Invalid rotation')
                if K[0,0]<=0 or K[1,1]<=0:raise ValueError('Invalid focal length')
            a,b=row['source'],row['target'];expected=np.array(b['R'])@np.array(a['R']).T
            if not np.allclose(row['source_camera_to_target_camera_R'],expected,atol=1e-6):raise ValueError('Relative R mismatch')
            if not np.allclose(row['source_camera_to_target_camera_t'],np.array(b['t'])-expected@np.array(a['t']),atol=1e-6):raise ValueError('Relative t mismatch')
        if counts[split]!=manifest['counts'][split]:raise ValueError('Count mismatch')
    if any(scene_sets[a]&scene_sets[b] for a,b in [('train','val'),('train','test'),('val','test')]):raise ValueError('Scene leakage')
    return dict(data_check='passed',pairs=counts,scenes={s:sorted(v) for s,v in scene_sets.items()},referenced_files=len(paths),trainer_ready=all((root/'training'/n).is_file() for n in ['spatial_data.py','spatial_model.py','train_spatial.py']),
        blockers=[], model_kind='experimental view-conditioned RGB-D residual model',
        checkpoint_output='checkpoints/spatial-completion-v2' if base.name=='pilot-v2' else 'checkpoints/spatial-completion',production_applied=False,training_started=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','plan']);p.add_argument('--data-dir');args=p.parse_args()
    try:r=check(data_dir=args.data_dir)
    except (ValueError,KeyError,OSError) as e:raise SystemExit(f'Spatial data check failed: {e}')
    if args.mode=='plan':r['training_design']=dict(input=['source RGB-D','target-relative camera pose','reprojected RGB','known/disoccluded/invalid masks'],target=['target RGB','target valid depth'],evaluation=['held-out scene image/depth error','cross-view consistency','architecture distortion review'],next_step='Run smoke, then pilot full and evaluate held-out scenes against the source-only baseline. Production diffusion integration is separate.')
    print(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
