import json
import numpy as np
from plyfile import PlyData,PlyElement
from backend.particles import scene_particles

def test_particle_preview_filters_invalid_points_and_preserves_geometry(tmp_path):
    rows=np.array([(0,0,2,0),(1,0,2,0),(0,0,-1,0),(float('nan'),0,1,0),(50,0,1,0),(0,0,2,-8)],dtype=[('x','f4'),('y','f4'),('z','f4'),('opacity','f4')])
    PlyData([PlyElement.describe(rows,'vertex')]).write(tmp_path/'scene.ply')
    (tmp_path/'camera.json').write_text(json.dumps({'width':100,'height':100,'focal_px':50,'median_depth':2,'fov_y':60}))
    out=scene_particles(tmp_path)
    assert out['count']==2
    assert out['positions']==[0,0,2,1,0,2]
    assert out['uv']==[.5,.5,.75,.5]
    assert scene_particles(tmp_path,limit=1)['count']==1
