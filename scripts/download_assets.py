"""Download immutable snapshots and preserve upstream license cards."""
import json
import argparse
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
ASSETS = [
    ('model', 'stable-diffusion-v1-5/stable-diffusion-v1-5', 'checkpoints/sd15', ['*.json','*.txt','*.safetensors','README.md','LICENSE*'], ['*.fp16.*','*.non_ema.*','v1-5-pruned*.safetensors']),
    ('model', 'lllyasviel/control_v11f1p_sd15_depth', 'checkpoints/controlnet-depth', ['config.json','diffusion_pytorch_model.safetensors','README.md'], []),
    ('model', 'depth-anything/Depth-Anything-V2-Small-hf', 'checkpoints/depth', ['*.json','*.safetensors','README.md','LICENSE*'], []),
    ('dataset', 'neonforestmist/GPT_Storybook_Anime_Style_Images', 'data/raw/public_style/storybook', None, None),
    ('model', 'stabilityai/stable-diffusion-xl-base-1.0', 'checkpoints/teacher-sdxl', ['model_index.json','*/config.json','*/scheduler_config.json','tokenizer/*','tokenizer_2/*','*/*.fp16.safetensors','README.md','LICENSE*'], None),
    ('model', 'diffusers/controlnet-depth-sdxl-1.0', 'checkpoints/teacher-controlnet', ['config.json','diffusion_pytorch_model.fp16.safetensors','README.md'], None),
    ('model', 'openai/clip-vit-base-patch32', 'checkpoints/eval-clip', ['*.json','merges.txt','pytorch_model.bin','README.md'], None),
    ('model', 'facebook/dinov2-small', 'checkpoints/eval-dino', ['*.json','model.safetensors','README.md'], None),
    ('model', 'Intel/dpt-hybrid-midas', 'checkpoints/eval-depth', ['*.json','pytorch_model.bin','README.md'], None),
]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--authenticated',action='store_true',help='Use locally refreshed HF credentials; never pass tokens on the command line')
    args=parser.parse_args()
    token=True if args.authenticated else False
    api = HfApi(token=token)
    report = {}
    path = ROOT / 'docs/assets.json'
    if path.exists():
        report = json.loads(path.read_text())
    for kind, repo, dest, allow, ignore in ASSETS[args.start:]:
        info = api.repo_info(repo, repo_type=kind)
        print(f'Downloading {repo} @ {info.sha}', flush=True)
        if path.exists():report=json.loads(path.read_text())
        report[repo] = {'revision': info.sha, 'path': dest, 'status': 'downloading', 'license': (info.card_data or {}).get('license')}
        path.write_text(json.dumps(report, indent=2))
        try:
            snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=ROOT/dest, token=token,
                              allow_patterns=allow, ignore_patterns=ignore, max_workers=2)
        except Exception as error:
            if path.exists():report=json.loads(path.read_text())
            status=getattr(getattr(error,'response',None),'status_code',None)
            report[repo].update(status='interrupted',http_status=status,error_type=type(error).__name__)
            path.write_text(json.dumps(report,indent=2))
            raise
        if path.exists():report=json.loads(path.read_text())
        report[repo]['status'] = 'complete'
        path.write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
