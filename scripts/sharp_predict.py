"""SHARP inference without importing CUDA-only CLI rendering dependencies.

Pre/postprocessing follows upstream sharp.cli.predict.predict_image at pinned revision.
"""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/ml-sharp/src'))
sys.path.insert(0,str(ROOT))
from backend import config
import numpy as np
import torch
import torch.nn.functional as F
from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils.gaussians import save_ply, unproject_gaussians
from plyfile import PlyData, PlyElement

def predict(source, output, device):
    if device == 'cpu':
        torch.set_num_threads(4)
    output.mkdir(parents=True,exist_ok=True)
    image,_,focal = io.load_rgb(source)
    h,w = image.shape[:2]
    model = create_predictor(PredictorParams())
    state = torch.load(ROOT/'checkpoints/sharp_2572gikvuh.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    del state
    model = model.eval().to(device)
    with torch.no_grad():
        rgb = torch.from_numpy(image.copy()).float().to(device).permute(2,0,1)/255
        rgb = F.interpolate(rgb[None],size=(1536,1536),mode='bilinear',align_corners=True)
        prediction = model(rgb,torch.tensor([focal/w],device=device,dtype=torch.float32))
        intrinsics = torch.tensor([[focal,0,w/2,0],[0,focal,h/2,0],[0,0,1,0],[0,0,0,1]],device=device,dtype=torch.float32)
        intrinsics[0] *= 1536/w
        intrinsics[1] *= 1536/h
        # MPS lacks some linalg operations. CPU postprocessing also frees accelerator memory.
        gaussians = unproject_gaussians(prediction.to('cpu'),torch.eye(4),intrinsics.cpu(),(1536,1536))
    del model, prediction, rgb
    # sigmoid can round to exactly 0/1 in float32; upstream inverse-sigmoid
    # then exports infinities. Bound probabilities, never geometry or NaNs.
    bounded = int(((gaussians.opacities <= 1e-6) | (gaussians.opacities >= 1-1e-6)).sum())
    gaussians = gaussians._replace(opacities=gaussians.opacities.clamp(1e-6,1-1e-6))
    save_ply(gaussians,focal,(h,w),output/'sharp.ply')
    raw = PlyData.read(output/'sharp.ply')
    vertices = raw['vertex'].data
    required = ['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    if not all(np.isfinite(vertices[k]).all() for k in required):
        raise ValueError('Non-finite Gaussian properties')
    # Vertex-only standard 3DGS PLY avoids renderer-specific SHARP metadata elements.
    PlyData([PlyElement.describe(vertices,'vertex')],text=False).write(output/'scene.ply')
    z = vertices['z']
    meta = {'width':w,'height':h,'focal_px':float(focal),'fov_y':float(np.degrees(2*np.arctan(h/(2*focal)))),
            'median_depth':float(np.median(z[z>0])),'gaussians':len(vertices),'coordinate_system':'OpenCV','color_space':'sRGB','bounded_opacities':bounded}
    (output/'camera.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default=config.device())
    args=parser.parse_args()
    predict(args.image,args.output,args.device)
