"""Independent calibration observations and synthetic geometry regressions."""
import json
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from prepare_multiview_geometry import BASE, OUT, compare

def synthetic():
    h,w=96,128;K=np.array([[120.,0,64],[0,120.,48],[0,0,1]])
    y,x=np.mgrid[:h,:w];z=np.full((h,w),4.,dtype='f4')
    world=np.stack([(x+.5-64)/120*4,(y+.5-48)/120*4,z],-1).reshape(-1,3)
    frame=dict(name='source',scene='synthetic',R=np.eye(3),t=np.zeros(3),K=K,depth=z,world=world,xy=np.stack([x+.5,y+.5],-1).reshape(-1,2))
    shifted=dict(frame,name='target',t=np.array([-.1,0.,0.]))
    assert compare(frame,shifted)['passed'],compare(frame,shifted)
    bad=dict(shifted,depth=np.full_like(z,5))
    assert not compare(frame,bad)['passed']
    occluded=dict(shifted,depth=np.full_like(z,2))
    assert not compare(frame,occluded)['passed']
    empty=dict(shifted,depth=np.zeros_like(z))
    assert not compare(frame,empty)['passed']
    return ['known translated plane passes','wrong depth rejected','fully occluded rejected','missing target depth rejected']

def calibration():
    result={}
    for scene in ['office','terrace','meadow']:
        root=BASE/'extracted'/scene/'dslr_calibration_jpg'
        cameras={}
        for line in (root/'cameras.txt').read_text().splitlines():
            if not line or line.startswith('#'):continue
            f=line.split();cameras[int(f[0])]=pycolmap.Camera(model=f[1],width=int(f[2]),height=int(f[3]),params=np.array(f[4:],float))
        points={}
        for line in (root/'points3D.txt').read_text().splitlines():
            if not line or line.startswith('#'):continue
            f=line.split();points[int(f[0])]=np.array(f[1:4],float)
        lines=[x for x in (root/'images.txt').read_text().splitlines() if not x.startswith('#')];errors=[]
        for i in range(0,len(lines),2):
            f=lines[i].split();q=np.array(f[1:5],float);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();t=np.array(f[5:8],float)
            obs=np.array(lines[i+1].split(),float).reshape(-1,3);obs=obs[obs[:,2]>=0]
            if not len(obs):continue
            xyz=np.array([points[int(id)] for id in obs[:,2]])@R.T+t
            pred=cameras[int(f[8])].img_from_cam(xyz)
            errors.extend(np.linalg.norm(pred-obs[:,:2],axis=1).tolist())
        assert np.isfinite(errors).all()
        result[scene]=dict(observations=len(errors),median_original_pixels=float(np.median(errors)),p90_original_pixels=float(np.quantile(errors,.9)),note='SfM observation consistency, not independent ground truth')
    return result
if __name__=='__main__':
    r=dict(regressions=synthetic(),calibration=calibration());(OUT/'independent-checks.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
