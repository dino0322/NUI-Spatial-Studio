"""Download runtime assets only; no datasets or teacher models."""
import argparse
import shutil
import urllib.request
from pathlib import Path
from download_assets import ASSETS
from huggingface_hub import snapshot_download
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = {'checkpoints/sd15', 'checkpoints/depth', 'checkpoints/controlnet-depth', 'checkpoints/eval-clip'}

def download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.partial')
    print(f'Downloading {path.name}', flush=True)
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authenticated', action='store_true', help='Use existing HF login')
    args = parser.parse_args()
    download('https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt', ROOT/'checkpoints/sharp_2572gikvuh.pt')
    download('https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task', ROOT/'frontend/public/mediapipe/gesture_recognizer.task')
    wasm = ROOT/'frontend/node_modules/@mediapipe/tasks-vision/wasm'
    if not wasm.is_dir():
        raise SystemExit('Run npm ci --prefix frontend first.')
    shutil.copytree(wasm, ROOT/'frontend/public/mediapipe/wasm', dirs_exist_ok=True)
    for kind, repo, dest, allow, ignore in ASSETS:
        if dest in RUNTIME:
            snapshot_download(repo, repo_type=kind, local_dir=ROOT/dest,
                              allow_patterns=allow, ignore_patterns=ignore,
                              token=True if args.authenticated else False, max_workers=2)
    print('Runtime assets ready. Run npm run build --prefix frontend.')

if __name__ == '__main__':
    main()
