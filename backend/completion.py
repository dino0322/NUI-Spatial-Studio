"""Conservative novel-view inpainting. Original Gaussians remain byte-for-byte intact.

Generated points are admitted only behind source-view geometry (or outside its FOV).
This is a local-view completion, not a recovered 360-degree scene.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import distance_transform_edt, binary_dilation
from .geometry_completion import regularize_planes,depth_edges,hole_metrics,next_adaptive_view

SH_C0 = 0.28209479177387814

def view_camera(meta, offset=0., side=512, widen=1., aspect=None, back=0.):
    ratio=side/max(meta['width'],meta['height'])
    w=max(8,round(meta['width']*ratio/8)*8);h=max(8,round(meta['height']*ratio/8)*8)
    f=meta['focal_px']*w/meta['width']/widen;d=meta['median_depth']
    if aspect is not None:w=max(8,round(h*aspect/8)*8)
    center=np.array([offset*d,0,-back*d],dtype=np.float64)
    forward=np.array([0.,0.,d])-center;forward/=np.linalg.norm(forward)
    right=np.cross([0.,1.,0.],forward);right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    return dict(w=w,h=h,f=f,center=center,rotation=np.stack([right,down,forward],axis=1))

def project(xyz, camera):
    local=(xyz-camera['center'])@camera['rotation'];z=local[:,2]
    uv=local[:,:2]*camera['f']/np.maximum(z[:,None],1e-8)+[camera['w']/2,camera['h']/2]
    return uv,z

def render(vertices,camera):
    xyz=np.column_stack([vertices[k] for k in ('x','y','z')]);uv,z=project(xyz,camera)
    valid=np.isfinite(uv).all(1)&np.isfinite(z)&(z>1e-4)&(vertices['opacity']>-1.5)
    valid&=(uv[:,0]>=0)&(uv[:,0]<camera['w'])&(uv[:,1]>=0)&(uv[:,1]<camera['h'])
    ids=np.flatnonzero(valid);pix=np.floor(uv[ids]).astype(int)
    flat=pix[:,1]*camera['w']+pix[:,0]
    order=np.lexsort((z[ids],flat));_,first=np.unique(flat[order],return_index=True);chosen=order[first]
    depth=np.zeros((camera['h'],camera['w']),np.float32);rgb=np.zeros((*depth.shape,3),np.uint8)
    x,y=pix[chosen].T;idx=ids[chosen];depth[y,x]=z[idx]
    colors=np.column_stack([vertices[f'f_dc_{k}'] for k in range(3)])*SH_C0+.5
    rgb[y,x]=np.clip(colors[idx]*255,0,255).astype(np.uint8)
    # Close only subpixel sampling gaps; larger holes remain in the generation mask.
    if np.any(depth):
        distances,nearest=distance_transform_edt(depth==0,return_indices=True)
        tiny=(depth==0)&(distances<=1.5);ny,nx=nearest[:,tiny];depth[tiny]=depth[ny,nx];rgb[tiny]=rgb[ny,nx]
    return rgb,depth

def align_depth(inverse,depth):
    valid=np.isfinite(inverse)&(depth>0)
    if valid.sum()<256:raise ValueError('Too little known geometry for depth alignment')
    x=inverse[valid].astype(np.float64);y=1/depth[valid]
    step=max(1,len(x)//20000);x=x[::step];y=y[::step]
    if np.std(x)<1e-6:raise ValueError('Constant predicted depth')
    keep=np.ones(len(x),bool)
    for _ in range(4):
        a,b=np.linalg.lstsq(np.c_[x[keep],np.ones(keep.sum())],y[keep],rcond=None)[0]
        residual=np.abs(a*x+b-y);keep=residual<=max(np.quantile(residual,.8),1e-6)
    correlation=float(np.corrcoef(x,y)[0,1])
    if a<=0 or not np.isfinite(correlation) or correlation<.15:raise ValueError('Depth prediction is inconsistent with known geometry')
    near,far=np.quantile(depth[valid],[.02,.98]);aligned=1/np.maximum(a*inverse+b,1/(far*1.5))
    return np.clip(aligned,near*.75,far*1.5),dict(correlation=correlation,scale=float(a),shift=float(b))

def generated_vertices(rgb,depth,mask,camera,source_camera,source_depth,dtype):
    yy,xx=np.nonzero(mask);z=depth[yy,xx]
    local=np.c_[(xx+.5-camera['w']/2)*z/camera['f'],(yy+.5-camera['h']/2)*z/camera['f'],z]
    xyz=local@camera['rotation'].T+camera['center']
    uv,source_z=project(xyz,source_camera);px=np.floor(uv).astype(int)
    in_frame=(px[:,0]>=0)&(px[:,0]<source_camera['w'])&(px[:,1]>=0)&(px[:,1]<source_camera['h'])
    admit=np.isfinite(xyz).all(1)&(source_z>0)
    k=np.flatnonzero(in_frame);known=source_depth[px[k,1],px[k,0]]
    # Reject points that would replace visible source surfaces.
    admit[k]&=(known>0)&(source_z[k]>known*1.03)
    xyz=xyz[admit];z=z[admit];yy=yy[admit];xx=xx[admit]
    result=np.zeros(len(xyz),dtype=dtype)
    for i,key in enumerate(('x','y','z')):result[key]=xyz[:,i]
    for i in range(3):result[f'f_dc_{i}']=(rgb[yy,xx,i]/255.-.5)/SH_C0
    result['opacity']=2.2
    # Smaller splats at depth discontinuities avoid bridging foreground/background.
    edge=depth_edges(depth)[yy,xx]
    footprint=np.where(edge,.3,.65)
    for i in range(3):result[f'scale_{i}']=np.log(np.maximum(z/camera['f']*footprint,1e-5))
    result['rot_0']=1
    return result

def complete_scene(directory,seed=42,progress=lambda _:None,steps=28,view_specs=None,resume=False,max_views=None):
    from .config import ROOT,device
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from .pipeline import release
    from evaluation.evaluate_style import independent_depth
    directory=Path(directory);out=directory/'completion';out.mkdir(exist_ok=True)
    original=PlyData.read(directory/'scene.ply')['vertex'].data.copy()
    meta=json.loads((directory/'camera.json').read_text());source_camera=view_camera(meta)
    source_rgb,source_depth=render(original,source_camera)
    from .spatial_refinement import load_refiner
    refiner,refinement_info=load_refiner()
    context=scene_context(directory/'image.png')
    from .source_guidance import SourceContentGate,accepted_region_mask
    content_gate=SourceContentGate(directory/'image.png')
    vertices=original;report={'version':6,'context':context,'method':'SD1.5 inpainting + regional content gate + aligned depth + source occlusion gate','generated_not_observed':True,'base_count':len(original),'views':[]}
    report['spatial_refinement']=refinement_info
    report['conditioning']={'pipeline':'StableDiffusionInpaintPipeline','checkpoint':'checkpoints/sd15','depth_controlnet':False,'strength':1.0,'guidance_scale':5.0,'source_model_unchanged':True}
    if resume and (directory/'scene-completed.ply').exists():
        previous=PlyData.read(directory/'scene-completed.ply')['vertex'].data.copy()
        if previous[:len(original)].tobytes()!=original.tobytes():raise ValueError('Completion source changed; cannot resume')
        vertices=previous
        report['views']=json.loads((out/'report.json').read_text()).get('views',[])
    views=view_specs or [('left',-.22,1.,None),('right',.22,1.,None),('wide-center',0.,1.25,None),('wide-left',-.45,1.3,None),('wide-right',.45,1.3,None),('panorama',0.,1.6,None),('far-left',-.65,1.5,None),('far-right',.65,1.5,None),('screen-center',0.,1.15,1.4),('screen-left',-.45,1.15,2.),('screen-right',.45,1.15,2.),('screen-front',0.,1.15,2.),('zoom-out',0.,1.15,2.,.4),('zoom-left',-.45,1.15,2.,.4),('zoom-right',.45,1.15,2.,.4)]
    budget=max_views if max_views is not None else (len(views) if view_specs is not None else 25)
    if budget<1 or budget>25:raise ValueError('max_views must be 1..25')
    attempts={};failed=set();stalled=set();report['max_views']=budget
    def assess():
        candidates=[]
        for spec in views:
            name,offset,widen,aspect,*extra=spec
            camera=view_camera(meta,offset,widen=widen,aspect=aspect,side=384 if aspect else 512,back=extra[0] if extra else 0.)
            _,d=render(vertices,camera)
            candidates.append(dict(name=name,spec=spec,failed=name in failed,**hole_metrics(d)))
        return candidates
    for index in range(budget):
        parent=None;bridge=False
        if index<len(views):spec=views[index]
        else:
            progress('completion_coverage')
            candidates=assess()
            if 'coverage_before_adaptive' not in report:report['coverage_before_adaptive']=candidates
            picked=next_adaptive_view([c for c in candidates if c['name'] not in stalled],attempts,index-len(views)+1)
            if picked is None:report['adaptive_stop']='coverage satisfied or retry budget exhausted';break
            parent,spec,bridge=picked;attempts[parent]=attempts.get(parent,0)+1
        name,offset,widen,aspect,*extra=spec
        back=extra[0] if extra else 0.
        progress(f'completing_{index+1}_{budget}');camera=view_camera(meta,offset,widen=widen,aspect=aspect,side=384 if aspect else 512,back=back);rgb,depth=render(vertices,camera)
        missing=depth==0;mask=binary_dilation(missing,iterations=2)
        folder=out/name;folder.mkdir(exist_ok=True)
        Image.fromarray(rgb).save(folder/'before.png');Image.fromarray(mask.astype('uint8')*255).save(folder/'mask.png')
        entry={'name':name,'back':back,'aspect':aspect,'widen':widen,'offset':offset,'missing_before':int(missing.sum()),'added':0};report['views'].append(entry)
        entry.update(adaptive=parent is not None,parent=parent,bridge=bridge)
        if missing.mean()<.005:entry['skipped']='no significant holes';continue
        if missing.mean()>.65:
            entry['skipped']='insufficient visible context';failed.add(parent or name);continue
        original_rgb,original_depth=render(original,camera)
        pipe=StableDiffusionInpaintPipeline.from_pretrained(ROOT/'checkpoints/sd15',local_files_only=True,torch_dtype=torch.float32).to(device())
        try:
            pipe.enable_attention_slicing();pipe.enable_vae_slicing()
            result=pipe(prompt=context['prompt'],negative_prompt=context['negative_prompt'],image=Image.fromarray(rgb),mask_image=Image.fromarray(mask.astype('uint8')*255),width=camera['w'],height=camera['h'],num_inference_steps=steps,strength=1.,guidance_scale=5.,generator=torch.Generator('cpu').manual_seed(seed+index))
            if result.nsfw_content_detected and any(result.nsfw_content_detected):raise ValueError('Generated view rejected by image safety check')
            generated=np.asarray(result.images[0]).copy()
        finally:
            del pipe;release()
        # Preserve every observed pixel exactly, even if diffusion changed the context.
        generated[~missing]=rgb[~missing]
        observed=original_depth>0;generated[observed]=original_rgb[observed]
        Image.fromarray(generated).save(folder/'inpainted.png')
        progress('completion_consistency')
        semantic=content_gate.check(generated,missing);entry['source_consistency']=semantic
        accepted_missing=accepted_region_mask(missing,semantic)
        entry['accepted_generated_pixels']=int(accepted_missing.sum())
        entry['rejected_generated_pixels']=int((missing & ~accepted_missing).sum())
        Image.fromarray(accepted_missing.astype('uint8')*255).save(folder/'accepted-mask.png')
        if not accepted_missing.any():
            entry['skipped']='Generated region differs from original image content';failed.add(parent or name)
            entry['missing_after']=entry['missing_before']
            (out/'report.json').write_text(json.dumps(report,indent=2));continue
        progress('completion_depth')
        try:
            aligned,fit=align_depth(independent_depth(Image.fromarray(generated)),original_depth);entry['depth_fit']=fit
            if refiner is not None:
                try:
                    refined_rgb,refined_depth,details=refiner.refine(source_rgb,source_depth,source_camera,camera,generated,aligned,accepted_missing)
                    generated,aligned=refined_rgb,refined_depth
                    entry['spatial_refinement']=details
                    Image.fromarray(generated).save(folder/'refined.png')
                except (ValueError,RuntimeError) as error:
                    entry['spatial_refinement']={'applied':False,'reason':str(error)}
            aligned,plane_info=regularize_planes(aligned,depth,accepted_missing)
            entry['plane_regularization']=plane_info
            additions=generated_vertices(generated,aligned,accepted_missing,camera,source_camera,source_depth,original.dtype)
            vertices=np.concatenate([vertices,additions]);entry['added']=len(additions)
            if len(additions):failed.discard(parent or name)
        except ValueError as error:
            entry['skipped']=str(error);failed.add(parent or name)
        after,after_depth=render(vertices,camera);Image.fromarray(after).save(folder/'after.png');entry['missing_after']=int((after_depth==0).sum())
        if parent and not bridge and (entry['missing_before']-entry['missing_after'])/depth.size<.001:stalled.add(parent)
        (out/'report.json').write_text(json.dumps(report,indent=2))
    report['coverage_final']=assess()
    report['added_count']=len(vertices)-len(original);report['final_count']=len(vertices)
    if report['added_count']:
        temp=directory/'scene-completed.tmp.ply';PlyData([PlyElement.describe(vertices,'vertex')],text=False).write(temp);temp.replace(directory/'scene-completed.ply')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return report

def scene_context(image_path):
    """Choose coarse conditioning from the source, never from generated views."""
    from .config import ROOT,device
    import torch
    from transformers import CLIPModel,CLIPProcessor
    from .pipeline import release
    groups={
      'place':['a city street with buildings and sidewalks','an indoor room with furniture','a natural landscape with mountains and trees','a beach and ocean','a rural road and houses'],
      'weather':['snow-covered ground and trees in winter','green vegetation in summer','autumn leaves','dry ground with no snow'],
      'light':['at night with artificial lights','in bright daylight','under an overcast sky','at sunset']}
    labels=[text for group in groups.values() for text in group]
    model=CLIPModel.from_pretrained(ROOT/'checkpoints/eval-clip',local_files_only=True).to(device()).eval()
    processor=CLIPProcessor.from_pretrained(ROOT/'checkpoints/eval-clip',local_files_only=True)
    try:
        with torch.no_grad():
            inputs=processor(text=['A photograph of '+x for x in labels],images=Image.open(image_path).convert('RGB'),return_tensors='pt',padding=True).to(device())
            scores=model(**inputs).logits_per_image[0].cpu().numpy()
    finally:
        del model;release()
    chosen={};start=0
    for name,group in groups.items():chosen[name]=group[int(np.argmax(scores[start:start+len(group)]))];start+=len(group)
    weather=chosen['weather'] if 'indoor' not in chosen['place'] else ''
    prompt='A continuous photograph of '+', '.join([chosen['place'],weather,chosen['light']])+', same scene, matching materials and perspective, seamless environment continuation'
    negative='text, watermark, duplicate objects, collage, distorted architecture'
    if 'snow' in weather:negative+=', green grass, summer, tropical plants'
    if 'at night' in chosen['light']:negative+=', sunny daylight'
    return {'selected':chosen,'prompt':prompt,'negative_prompt':negative}
