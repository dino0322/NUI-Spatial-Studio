"""Fixed unseen-view diagnostics; point coverage is not visual quality."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from plyfile import PlyData
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.completion import view_camera,render

def check(directory,baseline):
 p=Path(directory);meta=json.loads((p/'camera.json').read_text())
 variants=[('Before',PlyData.read(Path(baseline)/'scene-completed.ply')['vertex'].data),('Expanded',PlyData.read(p/'scene-completed.ply')['vertex'].data)]
 rows=[];canvas=Image.new('RGB',(1024,4*312),'#16231e');draw=ImageDraw.Draw(canvas)
 for i,(offset,back) in enumerate([(-.435,0),(0,0),(.435,0),(0,.4)]):
  c=view_camera(meta,offset,side=288,aspect=1.8)
  if back:
   c['center'][2]=-back*meta['median_depth']
  entry={'offset':offset,'back':back,'aspect':1.8}
  for j,(label,v) in enumerate(variants):
   rgb,z=render(v,c);entry[label+'_coverage']=float((z>0).mean())
   im=Image.fromarray(rgb);im.thumbnail((512,288));canvas.paste(im,(j*512,i*312+24));draw.text((j*512+8,i*312+6),f'{label} / offset {offset} / back {back}',fill='white')
  rows.append(entry)
 canvas.save(p/'completion/coverage-comparison.jpg');(p/'completion/coverage.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':check(sys.argv[1],sys.argv[2])
