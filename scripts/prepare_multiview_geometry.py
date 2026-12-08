"""COLMAP-exact ETH3D undistortion and bidirectional RGB-D consistency audit.
Run with pycolmap available (temporary tools may be supplied via PYTHONPATH).
Depth is optical-axis Z; COLMAP pixel centers start at (0.5,0.5).
"""
import json,os
from pathlib import Path
import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from PIL import Image, ImageOps, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/os.environ.get('NUI_ETH3D_DIR','data/multiview/eth3d')
OUT=BASE/'geometry'
RULES=dict(min_comparisons=300,min_overlap=0.02,min_visible_inlier_fraction=0.90,max_median_relative_depth=0.01,max_p90_relative_depth=0.02,max_median_cycle_px=1.,max_p90_cycle_px=2.)

def transform(row):
    p=row['world_to_camera_qw_qx_qy_qz_tx_ty_tz']
    return Rotation.from_quat([p[1],p[2],p[3],p[0]]).as_matrix(),np.array(p[4:])

def mapping(c):
    w,h=c['width']//6,c['height']//6
    fx,fy,cx,cy=np.array(c['params'][:4])/6
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    yy,xx=np.mgrid[:h,:w]
    rays=np.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,np.ones_like(xx)],-1).reshape(-1,3)
    camera=pycolmap.Camera(model=c['model'],width=c['width'],height=c['height'],params=c['params'])
    uv=camera.img_from_cam(rays)
    restored=camera.cam_from_img(uv[::100])
    err=np.linalg.norm(restored-rays[::100,:2],axis=1)
    assert np.isfinite(err).all() and err.max()<1e-6,err.max()
    return (uv[:,0].reshape(h,w)-.5).astype('f4'),(uv[:,1].reshape(h,w)-.5).astype('f4'),K,float(err.max())

def prepare(rows):
    frames=[];cache={};thumbs=[]
    for row in rows:
        scene=row['scene'];name=Path(row['image']).stem
        key=json.dumps(row['camera'],sort_keys=True)
        if key not in cache:cache[key]=mapping(row['camera'])
        mx,my,K,err=cache[key]
        dest=OUT/scene;dest.mkdir(parents=True,exist_ok=True)
        image_path=dest/(name+'.jpg');depth_path=dest/(name+'.npz')
        if not depth_path.exists() or not image_path.exists():
            rgb=cv2.imread(str(ROOT/row['image']))
            rgb=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            c=row['camera'];raw=np.memmap(ROOT/row['depth'],dtype='<f4',mode='r',shape=(c['height'],c['width']))
            depth=cv2.remap(np.asarray(raw),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            depth[~np.isfinite(depth)]=0
            # Exclude depth discontinuities, without inventing values in sparse holes.
            maximum=cv2.dilate(depth,np.ones((3,3),np.uint8))
            minimum=cv2.erode(np.where(depth>0,depth,1e20),np.ones((3,3),np.uint8))
            valid=(depth>0)&((maximum-minimum)<=np.maximum(.02,.02*depth))
            depth[~valid]=0
            assert cv2.imwrite(str(image_path),rgb)
            np.savez_compressed(depth_path,depth=depth,valid=valid,K=K)
        R,t=transform(row)
        depth=np.load(depth_path)['depth']
        yy,xx=np.nonzero(depth>0)
        # deterministic bounded sampling for every ordered pair, same policy for all scenes
        selection=np.linspace(0,len(xx)-1,min(20000,len(xx))).astype(int)
        xx,yy=xx[selection],yy[selection]
        rays=np.stack([(xx+.5-K[0,2])/K[0,0],(yy+.5-K[1,2])/K[1,1],np.ones_like(xx)],1)
        xyz=rays*depth[yy,xx,None]
        world=(xyz-t)@R
        frames.append(dict(scene=scene,name=name,R=R,t=t,K=K,depth=depth,world=world,xy=np.stack([xx+.5,yy+.5],1),
            image=str(image_path.relative_to(ROOT)),depth_file=str(depth_path.relative_to(ROOT)),roundtrip_max=err))
        if sum(s==scene for s,_ in thumbs)<2:
            original=Image.open(ROOT/row['image']).convert('RGB');corrected=Image.open(image_path).convert('RGB')
            thumbs.append((scene,(ImageOps.contain(original,(300,210)),ImageOps.contain(corrected,(300,210)))))
    sheet=Image.new('RGB',(600,len(thumbs)*235),'#20252a');draw=ImageDraw.Draw(sheet)
    for i,(scene,(a,b)) in enumerate(thumbs):
        draw.text((5,i*235+3),scene+' original / undistorted',fill='white');sheet.paste(a,(0,i*235+22));sheet.paste(b,(300,i*235+22))
    sheet.save(OUT/'undistortion-contact.jpg')
    return frames

def compare(a,b):
    xyz=a['world']@b['R'].T+b['t'];z=xyz[:,2];K=b['K'];d=b['depth'];h,w=d.shape
    u=xyz[:,0]/np.maximum(z,1e-9)*K[0,0]+K[0,2]
    v=xyz[:,1]/np.maximum(z,1e-9)*K[1,1]+K[1,2]
    # Pixel center .5: floor maps the continuous coordinate to the nearest pixel.
    x=np.floor(np.clip(u,-1e6,1e6)).astype(int);y=np.floor(np.clip(v,-1e6,1e6)).astype(int)
    inside=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
    ix=np.flatnonzero(inside);target=d[y[ix],x[ix]];good=target>0;ix=ix[good];target=target[good]
    rec=dict(source=a['name'],target=b['name'],scene=a['scene'],comparisons=len(ix),overlap=len(ix)/max(1,len(z)))
    if len(ix)==0:return dict(rec,passed=False,reason='no_valid_overlap')
    tolerance=np.maximum(.02,.02*target)
    occluded=z[ix]>target+tolerance
    visible=~occluded;ix=ix[visible];target=target[visible]
    rec['occluded_fraction']=float(occluded.mean());rec['visible_comparisons']=len(ix)
    if len(ix)==0:return dict(rec,passed=False,reason='no_visible_overlap')
    relative=np.abs(z[ix]-target)/target
    inlier=np.abs(z[ix]-target)<=np.maximum(.02,.02*target)
    back=np.stack([(x[ix]+.5-K[0,2])/K[0,0],(y[ix]+.5-K[1,2])/K[1,1],np.ones(len(ix))],1)*target[:,None]
    world=(back-b['t'])@b['R'];source=world@a['R'].T+a['t'];Ka=a['K']
    uv=source[:,:2]/source[:,2,None]*np.array([Ka[0,0],Ka[1,1]])+Ka[:2,2]
    cycle=np.linalg.norm(uv-a['xy'][ix],axis=1)
    rec.update(visible_inlier_fraction=float(inlier.mean()),median_relative_depth=float(np.median(relative)),p90_relative_depth=float(np.quantile(relative,.9)),median_cycle_px=float(np.median(cycle)),p90_cycle_px=float(np.quantile(cycle,.9)))
    rec['passed']=bool(len(ix)>=RULES['min_comparisons'] and rec['overlap']>=RULES['min_overlap'] and rec['visible_inlier_fraction']>=RULES['min_visible_inlier_fraction'] and all(rec[k]<=RULES['max_'+k] for k in ['median_relative_depth','p90_relative_depth','median_cycle_px','p90_cycle_px']))
    return rec

def main():
    OUT.mkdir(exist_ok=True)
    rows=[json.loads(x) for x in (BASE/'frames.jsonl').read_text().splitlines()]
    frames=prepare(rows);records=[];approved=[]
    for scene in sorted({x['scene'] for x in frames}):
        fs=[x for x in frames if x['scene']==scene];pairs={}
        for a in fs:
            for b in fs:
                if a is b:continue
                rec=compare(a,b);pairs[a['name'],b['name']]=rec;records.append(rec)
        for (a,b),rec in pairs.items():
            if a<b and rec['passed'] and pairs[b,a]['passed']:
                approved.append(dict(scene=scene,source=a,target=b,status='geometry_passed_not_visual_training_approval'))
        print(scene,'ordered comparisons',len(pairs),'bidirectional pass',sum(x['scene']==scene for x in approved),flush=True)
    (OUT/'pair-audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (OUT/'pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in approved))
    serialized=[]
    for f in frames:
        serialized.append({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in f.items() if k not in ['depth','world','xy']})
    (OUT/'frames.json').write_text(json.dumps(serialized))
    report=dict(frames=len(frames),ordered_pairs=len(records),bidirectional_pairs=len(approved),rules=RULES,output_size=[1008,672],depth_type='optical_axis_z_meters',pixel_center=[.5,.5],roundtrip_max=max(f['roundtrip_max'] for f in frames),training_approved=False,scene_counts={s:sum(x['scene']==s for x in approved) for s in sorted({x['scene'] for x in frames})})
    (OUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
