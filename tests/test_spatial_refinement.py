import numpy as np
from backend.completion import view_camera
from backend.spatial_refinement import SpatialRefiner,load_refiner

def test_disabled_refinement(monkeypatch):
    monkeypatch.setenv('NUI_SPATIAL_REFINEMENT','0')
    model,info=load_refiner();assert model is None and not info['enabled']

def test_actual_best_preserves_known_pixels_and_bounds_depth():
    model=SpatialRefiner()
    assert model.strength==1.0
    meta=dict(width=64,height=64,focal_px=50,median_depth=2.)
    source=view_camera(meta,side=64);target=view_camera(meta,offset=.3,side=64,widen=1.4)
    source_rgb=np.full((64,64,3),110,np.uint8);source_depth=np.full((64,64),2.,np.float32)
    rgb=np.full((64,64,3),140,np.uint8);depth=np.full((64,64),2.4,np.float32)
    missing=np.zeros((64,64),bool);missing[:,:16]=True
    color,out,report=model.refine(source_rgb,source_depth,source,target,rgb,depth,missing)
    assert report['applied']
    assert np.array_equal(color[~missing],rgb[~missing])
    assert np.array_equal(out[~missing],depth[~missing])
    assert np.isfinite(out).all() and (out>0).all()
    assert abs(out[missing]/depth[missing]-1).max()<.222
