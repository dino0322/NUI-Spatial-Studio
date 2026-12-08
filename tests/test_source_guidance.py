import numpy as np
import pytest
from backend.source_guidance import conditioning,candidate_crops

def test_original_anchors_override_generated_context_and_fill_unknown():
 src=np.zeros((32,32,3),np.uint8);src[:,:16]=[10,20,30]
 sd=np.zeros((32,32),np.float32);sd[:,:16]=2
 rgb=np.full_like(src,240);d=sd.copy()
 image,control,info=conditioning(src,sd,rgb,d)
 assert np.all(image==[10,20,30])
 assert control.size==(32,32) and info['original_support_fraction']==.5

def test_no_original_anchor_rejects_generation():
 with pytest.raises(ValueError,match='original-image support'):
  conditioning(np.zeros((32,32,3),np.uint8),np.zeros((32,32)),np.ones((32,32,3),np.uint8),np.ones((32,32)))

def test_content_evaluation_focuses_on_generated_region():
 rgb=np.zeros((90,90,3),np.uint8);mask=np.zeros((90,90),bool);mask[:30,:30]=True
 c=candidate_crops(rgb,mask);assert len(c)==1 and c[0][1]==(0,0,30,30)

def test_all_generated_tiles_are_checked_including_small_holes():
 mask=np.zeros((90,90),bool)
 for y in (5,35,65):
  for x in (5,35,65):mask[y,x]=True
 assert len(candidate_crops(np.zeros((90,90,3),np.uint8),mask))==9

def test_partial_acceptance_never_keeps_rejected_or_unchecked_pixels():
 from backend.source_guidance import accepted_region_mask
 missing=np.ones((30,90),bool);missing[10,10]=False
 report=dict(threshold=.55,crops=[dict(box=[0,0,30,30],source_similarity=.7),dict(box=[30,0,60,30],source_similarity=.54)])
 accepted=accepted_region_mask(missing,report)
 assert accepted[:,0:25].any() and not accepted[:,30:].any()
 assert not accepted[10,10]
 report['crops'][0]['source_similarity']=float('nan')
 assert not accepted_region_mask(missing,report).any()
