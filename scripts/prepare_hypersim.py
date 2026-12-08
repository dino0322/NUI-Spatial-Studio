"""Validate public Hypersim ZIPs, retain paired RGB-D/poses and audit nearby views.
Preserves archive originals; pinhole adapter explicitly refuses nonstandard intrinsics.
"""
import csv,hashlib,json,zipfile
from pathlib import Path,PurePosixPath
import numpy as np
import h5py
from PIL import Image,ImageOps,ImageDraw
from prepare_multiview_geometry import compare,RULES,ROOT
BASE=ROOT/'data/multiview/hypersim';OUT=BASE/'geometry'

def readh5(p):
    with h5py.File(p,'r') as f:return f['dataset'][:]

def main():
    metadata={r['scene_name']:r for r in csv.DictReader((BASE/'metadata_camera_parameters.csv').open())}
    OUT.mkdir(exist_ok=True);downloads=[];reports=[];pairs=[];frame_manifest=[];thumbs=[]
    for archive in sorted(BASE.glob('*.zip')):
        scene=archive.stem;extracted=BASE/'extracted';marker=extracted/(scene+'.checked')
        if not marker.exists():
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    path=PurePosixPath(info.filename)
                    if path.is_absolute() or '..' in path.parts:raise ValueError(info.filename)
                assert z.testzip() is None
                selected=[i for i in z.infolist() if ('/_detail/' in i.filename and '/mesh/' not in i.filename) or i.filename.endswith(('.tonemap.jpg','.depth_meters.hdf5'))]
                for i in selected:z.extract(i,extracted)
            marker.write_text('All ZIP members CRC checked; selected RGB/depth/camera extracted.\n')
        digest=hashlib.sha256()
        with archive.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
        downloads.append(dict(scene=scene,url='https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/'+archive.name,bytes=archive.stat().st_size,sha256=digest.hexdigest(),license='CC-BY-SA-3.0',crc='all_members_passed'))
        directory=extracted/scene;meta=metadata[scene]
        M=np.array([[float(meta[f'M_cam_from_uv_{i}{j}']) for j in range(3)] for i in range(3)])
        assert np.allclose(M,np.diag(np.diag(M))) and np.isclose(M[2,2],-1),'Nonstandard tilt-shift requires general projection adapter'
        w,h=int(float(meta['settings_output_img_width'])),int(float(meta['settings_output_img_height']))
        K=np.array([[w/(2*M[0,0]),0,w/2],[0,h/(2*M[1,1]),h/2],[0,0,1]])
        scale=float(dict((r['parameter_name'],r['parameter_value']) for r in csv.DictReader((directory/'_detail/metadata_scene.csv').open()))['meters_per_asset_unit'])
        yy,xx=np.mgrid[:h,:w];rays=np.stack([(xx+.5-w/2)/K[0,0],(yy+.5-h/2)/K[1,1],np.ones_like(xx)],-1)
        norm=np.linalg.norm(rays,axis=2);frames=[];fractions=[]
        for cam_dir in sorted((directory/'_detail').glob('cam_*')):
            cam=cam_dir.name;orient=readh5(cam_dir/'camera_keyframe_orientations.hdf5');pos=readh5(cam_dir/'camera_keyframe_positions.hdf5')*scale
            ids=readh5(cam_dir/'camera_keyframe_frame_indices.hdf5').reshape(-1)
            assert np.isfinite(pos).all() and np.isfinite(orient).all()
            assert np.max(np.abs(orient@np.transpose(orient,(0,2,1))-np.eye(3)))<1e-5
            assert np.allclose(np.linalg.det(orient),1,atol=1e-5)
            for i,idx in enumerate(ids):
                stem=f'frame.{int(idx):04}';rgb=directory/f'images/scene_{cam}_final_preview/{stem}.tonemap.jpg';raw=directory/f'images/scene_{cam}_geometry_hdf5/{stem}.depth_meters.hdf5'
                # Public release deliberately excludes some frames. Require both modalities.
                if not rgb.exists() or not raw.exists():continue
                with Image.open(rgb) as im:
                    im.load();assert im.size==(w,h)
                    if sum(s==scene for s,_ in thumbs)<3:thumbs.append((scene,ImageOps.contain(im.convert('RGB'),(320,240))))
                distance=readh5(raw);assert distance.shape==(h,w)
                valid=np.isfinite(distance)&(distance>0);assert valid.mean()>.1
                depth=np.where(valid,distance/norm,0).astype('f4');fractions.append(float(valid.mean()))
                # Hypersim OpenGL camera axes -> computer vision axes, coordinates in meters.
                R=np.diag([1.,-1.,-1.])@orient[i].T;t=-R@pos[i]
                dest=OUT/scene/cam;dest.mkdir(parents=True,exist_ok=True);p=dest/(stem+'.npz')
                np.savez_compressed(p,depth=depth,valid=valid,K=K,R=R,t=t)
                y,x=np.nonzero(valid);sel=np.linspace(0,len(x)-1,min(5000,len(x))).astype(int);x,y=x[sel],y[sel]
                world=(rays[y,x]*depth[y,x,None]-t)@R
                name=cam+'_'+stem
                frames.append(dict(scene=scene,name=name,cam=cam,index=int(idx),R=R,t=t,K=K,depth=depth,world=world,xy=np.stack([x+.5,y+.5],1)))
                frame_manifest.append(dict(scene=scene,name=name,image=str(rgb.relative_to(ROOT)),depth_file=str(p.relative_to(ROOT)),K=K.tolist(),R=R.tolist(),t=t.tolist(),source_distance_units='meters',depth_type='optical_axis_z_meters',valid_fraction=fractions[-1],status='integrity_passed'))
        audits=[];lookup={}
        # Prespecified temporal spacings; avoid treating adjacent frames as separate scenes.
        for a in frames:
            for b in frames:
                if a['cam']!=b['cam'] or abs(a['index']-b['index']) not in [1,5,10,20]:continue
                rec=compare(a,b);audits.append(rec);lookup[a['name'],b['name']]=rec
        accepted=[]
        for (a,b),rec in lookup.items():
            if a<b and rec['passed'] and lookup[b,a]['passed']:
                accepted.append(dict(scene=scene,source=a,target=b,status='geometry_passed_not_visual_training_approval'))
        pairs.extend(accepted)
        (OUT/(scene+'-pair-audit.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in audits))
        report=dict(scene=scene,frames=len(frames),ordered_pairs_checked=len(audits),bidirectional_pairs=len(accepted),mean_valid_depth_fraction=float(np.mean(fractions)),camera_poses='orthonormal_checked',units='meters',depth_conversion='Euclidean range divided by ray norm')
        reports.append(report);print(json.dumps(report),flush=True)
    (BASE/'downloads.json').write_text(json.dumps(downloads,indent=2))
    (OUT/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in frame_manifest))
    (OUT/'pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in pairs))
    (OUT/'report.json').write_text(json.dumps(dict(scenes=reports,rules=RULES,total_frames=len(frame_manifest),bidirectional_pairs=len(pairs),training_approved=False),indent=2))
    sheet=Image.new('RGB',(960,270*len(reports)),'#20252a');draw=ImageDraw.Draw(sheet)
    for i,(scene,im) in enumerate(thumbs):
        x,y=i%3*320,i//3*270;draw.text((x+5,y+3),scene,fill='white');sheet.paste(im,(x,y+25))
    sheet.save(BASE/'contact-sheet.jpg')
if __name__=='__main__':main()
