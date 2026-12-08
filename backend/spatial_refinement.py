"""Opt-out experimental residual transfer. Source observations remain untouched."""
import hashlib,os,time
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from training.spatial_data import project
from training.spatial_model import SpatialCompletion
from .config import ROOT

class SpatialRefiner:
    def __init__(self,checkpoint=None,strength=None):
        self.checkpoint=Path(checkpoint or ROOT/'checkpoints/spatial-completion/best.pt')
        self.strength=float(os.environ.get('NUI_SPATIAL_STRENGTH','1.0')) if strength is None else strength
        if not 0<=self.strength<=1:raise ValueError('NUI_SPATIAL_STRENGTH must be 0..1')
        state=torch.load(self.checkpoint,map_location='cpu')
        if state['data_version']!='rgbd-pilot-v1':raise ValueError('Unsupported spatial checkpoint version')
        self.size=state['resolution'];self.model=SpatialCompletion().eval();self.model.load_state_dict(state['model'])
        self.info=dict(enabled=True,checkpoint=str(self.checkpoint.relative_to(ROOT)) if self.checkpoint.is_relative_to(ROOT) else str(self.checkpoint),step=state['step'],sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),strength=self.strength,method='experimental residual transfer onto diffusion output',device='cpu')
    def refine(self,source_rgb,source_depth,source_camera,target_camera,rgb,depth,missing):
        start=time.monotonic();n=self.size
        def K(c):return np.array([[c['f']*n/c['w'],0,n/2],[0,c['f']*n/c['h'],n/2],[0,0,1.]])
        src=cv2.resize(source_rgb,(n,n),interpolation=cv2.INTER_AREA).astype('f4')/255
        sd=cv2.resize(source_depth,(n,n),interpolation=cv2.INTER_NEAREST)
        R=target_camera['rotation'].T@source_camera['rotation'];t=(source_camera['center']-target_camera['center'])@target_camera['rotation']
        warp,wd,known=project(src,sd,K(source_camera),R,t,K(target_camera))
        if not known.any():return rgb.copy(),depth.copy(),dict(applied=False,reason='no source projection')
        scale=max(float(np.median(sd[sd>0])),1e-4)
        near=distance_transform_edt(~known,return_distances=False,return_indices=True)
        base_rgb=warp[near[0],near[1]];base_depth=wd[near[0],near[1]]/scale
        x=np.concatenate([warp,np.log1p(wd/scale)[...,None],known[...,None],src],2).transpose(2,0,1)
        arrays=dict(x=x,pose=np.r_[R.reshape(-1),t/scale],base_rgb=base_rgb.transpose(2,0,1),base_depth=base_depth[None],known=known[None])
        b={k:torch.from_numpy(np.asarray(v,dtype='f4'))[None] for k,v in arrays.items()}
        with torch.inference_mode():pred_rgb,pred_depth=self.model(b)
        delta=(pred_rgb[0]-b['base_rgb'][0]).numpy().transpose(1,2,0)
        log_ratio=np.log(np.maximum(pred_depth[0,0].numpy(),1e-6)/np.maximum(base_depth,1e-6))
        h,w=depth.shape;delta=cv2.resize(delta,(w,h),interpolation=cv2.INTER_LINEAR)
        log_ratio=cv2.resize(log_ratio,(w,h),interpolation=cv2.INTER_LINEAR)
        if not np.isfinite(delta).all() or not np.isfinite(log_ratio).all():raise ValueError('Nonfinite spatial prediction')
        # Apply only bounded residuals to generated pixels; retain diffusion detail.
        color=rgb.copy();out=depth.copy()
        corrected=np.clip(rgb.astype('f4')+self.strength*255*np.clip(delta,-.15,.15),0,255).astype('uint8')
        color[missing]=corrected[missing]
        factor=np.exp(self.strength*np.clip(log_ratio,-.2,.2));out[missing]=depth[missing]*factor[missing]
        if not np.isfinite(out).all() or np.any(out[missing]<=0):raise ValueError('Invalid refined depth')
        return color,out,dict(applied=True,strength=self.strength,modified_pixels=int(np.any(color!=rgb,axis=2).sum()),max_depth_change_fraction=float(np.max(abs(factor[missing]-1))) if missing.any() else 0,elapsed_seconds=time.monotonic()-start)

def load_refiner():
    if os.environ.get('NUI_SPATIAL_REFINEMENT','1')=='0':return None,dict(enabled=False,reason='disabled by environment')
    try:
        refiner=SpatialRefiner();return refiner,refiner.info
    except (OSError,ValueError,RuntimeError,KeyError) as e:
        return None,dict(enabled=False,reason=str(e))
