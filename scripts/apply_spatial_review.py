"""Replay spatial refinement on a saved diffusion view; never touches the original job."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from plyfile import PlyData,PlyElement
from backend.completion import view_camera,render,align_depth,generated_vertices
from backend.spatial_refinement import SpatialRefiner
from evaluation.evaluate_style import independent_depth
p=Path('runs/spatial-application-review');meta=json.loads((p/'camera.json').read_text())
original=PlyData.read(p/'scene.ply')['vertex'].data.copy();source=view_camera(meta);camera=view_camera(meta,offset=-.22)
srgb,sd=render(original,source);before,depth=render(original,camera);missing=depth==0
rgb=np.array(Image.open(p/'completion/left/inpainted.png').convert('RGB'))
aligned,fit=align_depth(independent_depth(Image.fromarray(rgb)),depth)
refiner=SpatialRefiner();color,z,details=refiner.refine(srgb,sd,source,camera,rgb,aligned,missing)
assert np.array_equal(color[~missing],rgb[~missing])
added=generated_vertices(color,z,missing,camera,source,sd,original.dtype)
vertices=np.concatenate([original,added]);assert vertices[:len(original)].tobytes()==original.tobytes()
assert all(np.isfinite(vertices[k]).all() for k in vertices.dtype.names)
PlyData([PlyElement.describe(vertices,'vertex')],text=False).write(p/'scene-completed.ply')
Image.fromarray(color).save(p/'completion/left/refined.png')
after,_=render(vertices,camera);Image.fromarray(after).save(p/'completion/left/after.png')
report=json.loads((p/'completion/report.json').read_text());report['spatial_refinement']=refiner.info
report['views'][0]['spatial_refinement']=details;report['views'][0]['added']=len(added)
report['added_count']=len(added);report['final_count']=len(vertices)
(p/'completion/report.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(model=refiner.info,view=details,added=len(added))))
