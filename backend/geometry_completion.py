"""Local planar inverse-depth regularization and bounded adaptive view selection."""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

def depth_edges(depth,relative=.08):
    valid=np.isfinite(depth)&(depth>0);edges=np.zeros(depth.shape,bool)
    for axis in (0,1):
        a=[slice(None),slice(None)];b=a.copy();a[axis]=slice(1,None);b[axis]=slice(None,-1);a,b=tuple(a),tuple(b)
        jump=valid[a]&valid[b]&(np.abs(depth[a]-depth[b])>relative*np.minimum(depth[a],depth[b]))
        edges[a]|=jump;edges[b]|=jump
    return edges

def regularize_planes(predicted,known,missing,tile=48):
    # inverse depth of a 3D plane is affine in image coordinates.
    result=predicted.copy();h,w=known.shape;valid=np.isfinite(known)&(known>0)
    edge=binary_dilation(depth_edges(known),iterations=2)
    safe=valid&~edge;support=distance_transform_edt(~safe)
    sums=np.zeros_like(known,dtype=float);weights=np.zeros_like(known,dtype=float);accepted=0
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            y0,y1=max(0,y-tile//2),min(h,y+tile+tile//2);x0,x1=max(0,x-tile//2),min(w,x+tile+tile//2)
            v=safe[y0:y1,x0:x1];yy,xx=np.nonzero(v)
            if len(xx)<80:continue
            z=known[y0:y1,x0:x1][v];target=1/z
            # Do not fit through two competing depth layers.
            if np.quantile(z,.9)/np.quantile(z,.1)>1.35:continue
            A=np.c_[xx/tile,yy/tile,np.ones(len(xx))];keep=np.ones(len(xx),bool)
            for _ in range(3):
                coef=np.linalg.lstsq(A[keep],target[keep],rcond=None)[0]
                err=abs(A@coef-target)/target;keep=err<=max(.01,float(np.quantile(err,.8)))
            err=abs(A@coef-target)/target
            if np.median(err)>.01 or np.quantile(err,.9)>.025:continue
            gy,gx=np.mgrid[:y1-y0,:x1-x0];inv=coef[0]*gx/tile+coef[1]*gy/tile+coef[2]
            plane=1/np.maximum(inv,1e-8);p=predicted[y0:y1,x0:x1]
            # Short extrapolation only, no flattening arbitrary distant unseen objects.
            m=missing[y0:y1,x0:x1]&(support[y0:y1,x0:x1]<=tile/2)&~edge[y0:y1,x0:x1]
            m&=np.isfinite(p)&(p>0)&(inv>0)&(abs(plane-p)/p<.15)
            if not m.any():continue
            sums[y0:y1,x0:x1][m]+=plane[m];weights[y0:y1,x0:x1][m]+=1;accepted+=1
    apply=weights>0
    result[apply]=.25*predicted[apply]+.75*sums[apply]/weights[apply]
    result[~missing]=predicted[~missing]
    return result,dict(accepted_patches=accepted,adjusted_pixels=int(apply.sum()),preserved_known=True)

def hole_metrics(depth):
    holes=depth==0;components,n=label(holes);counts=np.bincount(components.ravel());largest=int(counts[1:].max()) if n else 0
    return dict(missing_fraction=float(holes.mean()),largest_hole_fraction=largest/depth.size)

def next_adaptive_view(candidates,attempts,index):
    eligible=[c for c in candidates if c['missing_fraction']>=.005 and attempts.get(c['name'],0)<2]
    if not eligible:return None
    choice=max(eligible,key=lambda c:c['missing_fraction']+c['largest_hole_fraction'])
    name,offset,widen,aspect,*extra=choice['spec'];back=extra[0] if extra else 0.
    # A rejected depth fit or weak visible support gets a nearer bridge viewpoint.
    bridge=choice.get('failed',False) or choice['missing_fraction']>.65
    if bridge:
        retry=attempts.get(choice['name'],0)+1
        offset*=.5**retry;widen=1+(widen-1)*(.65**retry);back*=.5**retry
        if aspect is not None and retry>1:aspect=None
    return choice['name'],(f'adaptive-{index:02d}-{name}',offset,widen,aspect,back),bridge
