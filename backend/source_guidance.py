"""Original-only appearance anchors, depth control, and conservative content gate."""
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from .config import ROOT

MIN_SOURCE_SUPPORT=.10
MIN_CONTENT_COSINE=.55

def conditioning(source_rgb,source_depth,current_rgb,current_depth):
    valid=np.isfinite(source_depth)&(source_depth>0)
    if valid.mean()<MIN_SOURCE_SUPPORT:raise ValueError('Insufficient original-image support for controlled generation')
    _,nearest=distance_transform_edt(~valid,return_indices=True);ny,nx=nearest
    # Unknown regions begin with source-derived appearance instead of black/noise.
    image=current_rgb.copy();missing=current_depth<=0
    image[missing]=source_rgb[ny[missing],nx[missing]]
    image[valid]=source_rgb[valid]
    depth=current_depth.copy();depth[missing]=source_depth[ny[missing],nx[missing]];depth[valid]=source_depth[valid]
    inverse=1/np.maximum(depth,1e-6)
    lo,hi=np.percentile(1/source_depth[valid],[2,98])
    if hi-lo<1e-6:control=np.full(depth.shape,127,np.uint8)
    else:control=np.clip((inverse-lo)/(hi-lo)*255,0,255).astype('uint8')
    return image,Image.fromarray(control).convert('RGB'),dict(original_support_fraction=float(valid.mean()),input='source-filled projected RGB',control='inverse source-anchored depth',source_depth_extrapolation='nearest observed surface; not ground truth')

def candidate_crops(rgb,missing):
    h,w=missing.shape;result=[]
    for row in range(3):
        for col in range(3):
            y0,y1=row*h//3,(row+1)*h//3;x0,x1=col*w//3,(col+1)*w//3
            fraction=float(missing[y0:y1,x0:x1].mean())
            if fraction>0:result.append((fraction,(x0,y0,x1,y1),Image.fromarray(rgb[y0:y1,x0:x1])))
    return sorted(result,key=lambda r:r[0],reverse=True)

class SourceContentGate:
    def __init__(self,source_image):
        from transformers import AutoModel,AutoImageProcessor
        self.model=AutoModel.from_pretrained(ROOT/'checkpoints/eval-dino',local_files_only=True).eval()
        self.processor=AutoImageProcessor.from_pretrained(ROOT/'checkpoints/eval-dino',local_files_only=True)
        image=Image.open(source_image).convert('RGB');w,h=image.size
        refs=[image]+[image.crop((x*w//2,y*h//2,(x+1)*w//2,(y+1)*h//2)) for y in range(2) for x in range(2)]
        self.features=self.encode(refs)
    def encode(self,images):
        with torch.inference_mode():
            result=self.model(**self.processor(images=images,return_tensors='pt')).last_hidden_state[:,0]
            return torch.nn.functional.normalize(result,dim=-1)
    def check(self,rgb,missing):
        crops=candidate_crops(rgb,missing)
        if not crops:return dict(accepted=True,scope='no large generated region; semantic check not applicable',threshold=MIN_CONTENT_COSINE,crops=[])
        features=self.encode([c[2] for c in crops]);scores=(features@self.features.T).max(dim=1).values.cpu().numpy()
        details=[dict(box=list(c[1]),generated_fraction=c[0],source_similarity=float(score)) for c,score in zip(crops,scores)]
        return dict(accepted=bool(np.isfinite(scores).all() and np.min(scores)>=MIN_CONTENT_COSINE),threshold=MIN_CONTENT_COSINE,crops=details,scope='DINO source-patch similarity heuristic; not scene identity proof')


def accepted_region_mask(missing, report):
    """Keep only explicitly checked tiles; never let unchecked pixels through."""
    from scipy.ndimage import binary_erosion
    allowed=np.zeros_like(missing,dtype=bool)
    for crop in report['crops']:
        score=crop['source_similarity']
        if np.isfinite(score) and score>=report['threshold']:
            x0,y0,x1,y1=crop['box'];allowed[y0:y1,x0:x1]=True
    # Leave a narrow buffer at rejected-tile boundaries, not at known-pixel edges.
    allowed=binary_erosion(allowed,iterations=2,border_value=1)
    return missing & allowed
