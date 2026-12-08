"""Bounded, deterministic interaction preview sampled from actual SHARP geometry."""
import json
import numpy as np
from plyfile import PlyData

def scene_particles(directory, limit=18000):
    camera=json.loads((directory/'camera.json').read_text())
    v=PlyData.read(directory/'scene.ply')['vertex'].data
    xyz=np.column_stack([v[k] for k in ('x','y','z')])
    z=xyz[:,2];f=float(camera['focal_px']);w=camera['width'];h=camera['height']
    uv=np.column_stack([xyz[:,0]*f/np.maximum(z,1e-6)/w+.5,xyz[:,1]*f/np.maximum(z,1e-6)/h+.5])
    valid=np.isfinite(xyz).all(1)&np.isfinite(uv).all(1)&(z>1e-4)&(uv>=0).all(1)&(uv<=1).all(1)
    if 'opacity' in v.dtype.names:valid &= v['opacity'] > -2.5
    indices=np.flatnonzero(valid)
    if not len(indices):raise ValueError('표시 가능한 3D 포인트가 없습니다.')
    indices=np.sort(np.random.default_rng(42).choice(indices,size=min(limit,len(indices)),replace=False))
    return {'positions':np.round(xyz[indices],5).reshape(-1).tolist(),'uv':np.round(uv[indices],5).reshape(-1).tolist(),'camera':camera,'count':len(indices),'geometry':'sampled SHARP Gaussian centers; interaction preview'}
