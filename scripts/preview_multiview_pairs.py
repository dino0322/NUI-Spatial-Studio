"""Visualize source RGB reprojected onto the target for worst passing ETH3D pairs."""
import json
import cv2
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from prepare_multiview_geometry import ROOT,OUT
frames={(r['scene'],r['name']):r for r in json.loads((OUT/'frames.json').read_text())}
audit=[json.loads(x) for x in (OUT/'pair-audit.jsonl').read_text().splitlines()]
pairs=[json.loads(x) for x in (OUT/'pairs.jsonl').read_text().splitlines()];allowed={(p['scene'],p['source'],p['target']) for p in pairs}
canvas=Image.new('RGB',(1200,310*3),'#20252a');draw=ImageDraw.Draw(canvas)
for row,scene in enumerate(['office','terrace','meadow']):
    rec=max((r for r in audit if (r['scene'],r['source'],r['target']) in allowed and r['scene']==scene),key=lambda r:r['p90_cycle_px'])
    a,b=[frames[scene,rec[k]] for k in ['source','target']]
    A=np.load(ROOT/a['depth_file']);B=np.load(ROOT/b['depth_file']);depth=A['depth'];K=A['K'];Kb=B['K']
    y,x=np.nonzero(depth>0);rays=np.stack([(x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],np.ones_like(x)],1)
    world=(rays*depth[y,x,None]-np.array(a['t']))@np.array(a['R']);q=world@np.array(b['R']).T+np.array(b['t']);z=q[:,2]
    u=np.floor(q[:,0]/np.maximum(z,1e-9)*Kb[0,0]+Kb[0,2]).astype(int);v=np.floor(q[:,1]/np.maximum(z,1e-9)*Kb[1,1]+Kb[1,2]).astype(int)
    h,w=depth.shape;mask=(z>0)&(u>=0)&(u<w)&(v>=0)&(v<h);ids=np.flatnonzero(mask)
    target_depth=B['depth'][v[ids],u[ids]];ok=(target_depth>0)&(abs(z[ids]-target_depth)<=np.maximum(.02,.02*target_depth));ids=ids[ok]
    src=np.array(Image.open(ROOT/a['image']).convert('RGB'));dst=np.array(Image.open(ROOT/b['image']).convert('RGB'));overlay=dst.copy()
    order=ids[np.argsort(z[ids])[::-1]]
    overlay[v[order],u[order]]=(.5*dst[v[order],u[order]]+.5*src[y[order],x[order]]).astype('uint8')
    text=f"{scene}: source | target | valid overlap blend; p90 cycle {rec['p90_cycle_px']:.2f}px"
    draw.text((6,row*310+5),text,fill='white')
    for j,im in enumerate([src,dst,overlay]):canvas.paste(ImageOps.contain(Image.fromarray(im),(400,280)),(j*400,row*310+25))
canvas.save(OUT/'reprojection-review.jpg',quality=92)
