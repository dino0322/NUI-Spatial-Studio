import numpy as np
from backend.geometry_completion import regularize_planes,depth_edges,hole_metrics,next_adaptive_view

def test_local_plane_fills_gap_without_changing_known_depth():
 y,x=np.mgrid[:96,:96];truth=1/(.4+.0003*x+.0002*y)
 missing=np.zeros_like(truth,dtype=bool);missing[40:55,40:55]=True
 known=truth.copy();known[missing]=0;predicted=truth.copy();predicted[missing]*=1.1
 fixed,report=regularize_planes(predicted,known,missing)
 assert report['adjusted_pixels']>0
 assert np.mean(abs(fixed[missing]-truth[missing]))<np.mean(abs(predicted[missing]-truth[missing]))
 assert np.array_equal(fixed[~missing],predicted[~missing])

def test_depth_layers_not_smoothed_together():
 depth=np.ones((96,96));depth[:,48:]=4
 assert depth_edges(depth)[:,47:49].all()
 missing=np.zeros_like(depth,dtype=bool);missing[40:50,45:51]=True
 known=depth.copy();known[missing]=0
 fixed,_=regularize_planes(depth,known,missing)
 assert np.isfinite(fixed).all()
 assert np.array_equal(fixed,depth)

def test_no_support_does_not_hallucinate_plane():
 depth=np.ones((64,64))*3
 out,info=regularize_planes(depth,np.zeros_like(depth),np.ones_like(depth,bool))
 assert info['adjusted_pixels']==0 and np.array_equal(out,depth)

def test_adaptive_prioritizes_holes_and_bridges_failed_fit():
 candidates=[dict(name='left',spec=('left',-.6,1.5,2.,.4),failed=True,missing_fraction=.2,largest_hole_fraction=.1),dict(name='right',spec=('right',.2,1.,None),missing_fraction=.01,largest_hole_fraction=.005)]
 parent,spec,bridge=next_adaptive_view(candidates,{},1)
 assert parent=='left' and bridge and spec[1]==-.3 and spec[-1]==.2
 assert next_adaptive_view(candidates,{'left':2,'right':2},2) is None
 assert next_adaptive_view([dict(candidates[0],missing_fraction=0)],{},1) is None

def test_holes_measure_largest_component():
 d=np.ones((10,10));d[:2,:2]=0;d[9,9]=0
 r=hole_metrics(d);assert r['missing_fraction']==.05 and r['largest_hole_fraction']==.04

def test_second_bridge_moves_closer_instead_of_repeating_failed_view():
 c=dict(name='wide',spec=('wide',.8,2.,2.,.8),failed=True,missing_fraction=.8,largest_hole_fraction=.5)
 _,a,_=next_adaptive_view([c],{},1)
 _,b,_=next_adaptive_view([c],{'wide':1},2)
 assert abs(b[1])<abs(a[1]) and b[2]<a[2] and b[-1]<a[-1]
 assert b[3] is None
