"""Source-only RGB-D reprojection inputs; target data is supervision only."""
import hashlib,json
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parents[1]
VERSION='rgbd-pilot-v1'

def project(rgb,depth,K,R,t,Kt):
    h,w=depth.shape;y,x=np.nonzero(depth>0)
    q=np.stack([(x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],np.ones(len(x))],1)*depth[y,x,None]
    q=q@R.T+t;z=q[:,2];safe=np.maximum(z,1e-8)
    u=np.floor(q[:,0]/safe*Kt[0,0]+Kt[0,2]).clip(-1e6,1e6).astype(int)
    v=np.floor(q[:,1]/safe*Kt[1,1]+Kt[1,2]).clip(-1e6,1e6).astype(int)
    ok=(z>0)&(u>=0)&(u<w)&(v>=0)&(v<h);idx=np.flatnonzero(ok)
    # Unique target pixels sorted by ascending depth: nearest surface wins.
    idx=idx[np.argsort(z[idx],kind='stable')];_,first=np.unique(v[idx]*w+u[idx],return_index=True);idx=idx[first]
    warped=np.zeros_like(rgb);zd=np.zeros_like(depth)
    warped[v[idx],u[idx]]=rgb[y[idx],x[idx]];zd[v[idx],u[idx]]=z[idx]
    return warped,zd,zd>0

def frame(f,size):
    image=cv2.cvtColor(cv2.imread(str(ROOT/f['image'])),cv2.COLOR_BGR2RGB)
    with np.load(ROOT/f['depth_file']) as a:depth=a['depth'].copy()
    h,w=depth.shape;K=np.array(f['K'],float);K[0]*=size/w;K[1]*=size/h
    return cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA)/255.,cv2.resize(depth,(size,size),interpolation=cv2.INTER_NEAREST),K

class Pairs:
    def __init__(self,split,size,data_dir=None):
        self.rows=[json.loads(x) for x in ((Path(data_dir) if data_dir else ROOT/'data/multiview/pilot')/f'{split}.jsonl').read_text().splitlines()]
        self.size=size;self.cache=ROOT/f'.cache/spatial-pairs/{VERSION}/{size}';self.cache.mkdir(parents=True,exist_ok=True)
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        signature=json.dumps(row,sort_keys=True)+VERSION
        for side in ['source','target']:
            for kind in ['image','depth_file']:
                s=(ROOT/row[side][kind]).stat();signature+=str((s.st_size,s.st_mtime_ns))
        path=self.cache/(hashlib.sha256(signature.encode()).hexdigest()+'.npz')
        if not path.exists():
            src,sd,K=frame(row['source'],self.size);target,td,Kt=frame(row['target'],self.size)
            R=np.array(row['source_camera_to_target_camera_R']);t=np.array(row['source_camera_to_target_camera_t'])
            warped,wd,known=project(src,sd,K,R,t,Kt)
            scale=float(np.median(sd[sd>0])) if (sd>0).any() else 1.
            scale=max(scale,1e-4)
            # Fill only from source projections. Target depth/masks never feed the network.
            if known.any():
                near=distance_transform_edt(~known,return_distances=False,return_indices=True)
                base_rgb=warped[near[0],near[1]];base_depth=wd[near[0],near[1]]/scale
            else:base_rgb=src.copy();base_depth=np.ones_like(sd)
            pose=np.r_[R.reshape(-1),t/scale].astype('f4')
            inp=np.concatenate([warped,np.log1p(wd/scale)[...,None],known[...,None],src],axis=2).transpose(2,0,1)
            np.savez_compressed(path,x=inp.astype('f4'),pose=pose,base_rgb=base_rgb.transpose(2,0,1).astype('f4'),base_depth=base_depth[None].astype('f4'),known=known[None].astype('f4'),target_rgb=target.transpose(2,0,1).astype('f4'),target_depth=(td/scale)[None].astype('f4'),valid=(np.isfinite(td)&(td>0))[None].astype('f4'))
        with np.load(path) as data:return {k:torch.from_numpy(data[k].copy()) for k in data.files}
