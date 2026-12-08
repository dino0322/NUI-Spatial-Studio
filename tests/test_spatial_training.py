import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from spatial_data import project
from spatial_model import SpatialCompletion

def test_identity_projection_preserves_pixels_and_invalid_depth():
    rgb=np.arange(48,dtype=float).reshape(4,4,3);depth=np.ones((4,4));depth[1,1]=0
    K=np.array([[3.,0,2],[0,3.,2],[0,0,1]])
    warped,z,known=project(rgb,depth,K,np.eye(3),np.zeros(3),K)
    assert np.array_equal(known,depth>0)
    assert np.array_equal(warped[known],rgb[known])
    assert np.allclose(z,depth)

def test_projection_zbuffer_chooses_nearest_surface():
    rgb=np.zeros((2,2,3));rgb[0,0]=[1,0,0];rgb[0,1]=[0,1,0]
    depth=np.array([[1.,2.],[0.,0.]])
    K=np.eye(3);Kt=np.diag([.1,.1,1])
    warped,z,known=project(rgb,depth,K,np.eye(3),np.zeros(3),Kt)
    assert known.sum()==1 and z[0,0]==1
    assert np.array_equal(warped[0,0],[1,0,0])

def test_model_never_modifies_known_observations():
    model=SpatialCompletion()
    torch.nn.init.normal_(model.out.weight)
    b=dict(x=torch.rand(1,8,32,32),pose=torch.rand(1,12),base_rgb=torch.rand(1,3,32,32),base_depth=torch.rand(1,1,32,32),known=torch.ones(1,1,32,32))
    rgb,depth=model(b)
    assert torch.equal(rgb,b['base_rgb']) and torch.equal(depth,b['base_depth'])
