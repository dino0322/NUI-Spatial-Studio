import numpy as np
from backend.completion import view_camera,project,render,align_depth,generated_vertices
DT=np.dtype([(k,'f4') for k in ['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']])
META=dict(width=64,height=64,focal_px=50,median_depth=2)

def test_projection_roundtrip_and_zbuffer():
 c=view_camera(META,.22,64);p=np.array([[0.,0.,2.]])
 uv,z=project(p,c);local=np.c_[(uv[:,0]-c['w']/2)*z/c['f'],(uv[:,1]-c['h']/2)*z/c['f'],z]
 np.testing.assert_allclose(local@c['rotation'].T+c['center'],p,atol=1e-8)
 v=np.zeros(2,DT);v['z']=[2,4];v['opacity']=2
 _,d=render(v,view_camera(META,side=64));assert d[32,32]==2

def test_inverse_depth_alignment():
 d=np.linspace(1,5,1024).reshape(32,32);inv=3/d+7
 result,fit=align_depth(inv,d)
 np.testing.assert_allclose(result,d,rtol=1e-5);assert fit['correlation']>.99

def test_source_visible_surface_is_not_overwritten():
 c=view_camera(META,side=64);rgb=np.zeros((64,64,3),np.uint8);mask=np.zeros((64,64),bool);mask[32,32]=True
 source=np.ones((64,64),np.float32)*2
 assert len(generated_vertices(rgb,source*.5,mask,c,c,source,DT))==0
 assert len(generated_vertices(rgb,source*1.5,mask,c,c,source,DT))==1


def test_wide_canvas_extends_horizontal_fov_without_changing_focal():
 c=view_camera(META,side=64);wide=view_camera(META,side=64,aspect=2)
 assert wide['w']==128 and wide['h']==c['h'] and wide['f']==c['f']
 uv,z=project(np.array([[0.,0.,2.]]),wide)
 assert uv[0,0]==64 and uv[0,1]==32

def test_backfilled_points_remain_finite_and_original_dtype():
 c=view_camera(META,side=64,aspect=2);source=view_camera(META,side=64)
 rgb=np.full((64,128,3),127,np.uint8);depth=np.full((64,128),3.,np.float32)
 mask=np.zeros((64,128),bool);mask[:,0:10]=True
 v=generated_vertices(rgb,depth,mask,c,source,np.full((64,64),2.,np.float32),DT)
 assert len(v)>0 and v.dtype==DT
 assert all(np.isfinite(v[k]).all() for k in v.dtype.names)


def test_zoom_out_camera_is_farther_and_points_project_closer_to_center():
 front=view_camera(META,side=64);back=view_camera(META,side=64,back=.4)
 p=np.array([[.5,0.,2.]])
 u,_=project(p,front);v,_=project(p,back)
 assert back['center'][2]<0 and abs(v[0,0]-32)<abs(u[0,0]-32)
