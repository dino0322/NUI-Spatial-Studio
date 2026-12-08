"""Run in cvmax26, either Codex or ordinary macOS Terminal, and save evidence."""
import json,platform,sys
from pathlib import Path
import importlib.metadata as metadata
import torch
ROOT=Path(__file__).resolve().parents[1]
report={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'machine':platform.machine(),
        'mps_built':torch.backends.mps.is_built(),'mps_available':torch.backends.mps.is_available(),'cuda_available':torch.cuda.is_available(),
        'packages':{k:metadata.version(k) for k in ['torch','torchvision','numpy','mediapipe','diffusers','transformers','peft','accelerate']}}
if report['mps_available']:
    try:
        x=torch.randn(64,64,device='mps',requires_grad=True);loss=x.square().mean();loss.backward();torch.mps.synchronize()
        report['mps_backward']={'finite':bool(torch.isfinite(x.grad).all().item()),'loss':loss.item()}
    except Exception as error:report['mps_error']=str(error)
(ROOT/'docs/environment.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
