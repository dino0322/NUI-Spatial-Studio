"""Relative-depth metrics. Evaluator identity must be reported by the caller."""
import numpy as np
from scipy.stats import spearmanr

def compare_depth(reference,prediction,mask=None):
    a=np.asarray(reference,dtype=float);b=np.asarray(prediction,dtype=float)
    if a.shape!=b.shape:raise ValueError('Depth maps must have matching geometry')
    valid=np.isfinite(a)&np.isfinite(b)
    if mask is not None:valid &= np.asarray(mask,dtype=bool)
    a=a[valid];b=b[valid]
    if len(a)<3 or np.std(a)<1e-8 or np.std(b)<1e-8:raise ValueError('Insufficient nonconstant valid depth')
    scale,shift=np.linalg.lstsq(np.column_stack([b,np.ones_like(b)]),a,rcond=None)[0]
    return {'spearman':float(spearmanr(a,b).statistic),'aligned_mae':float(np.abs(scale*b+shift-a).mean()),'scale':float(scale),'shift':float(shift),'valid_pixels':len(a)}
