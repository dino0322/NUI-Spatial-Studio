"""Regenerate extended geometry for an existing scene; original PLY is preserved."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.completion import complete_scene
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--seed',type=int,default=42);p.add_argument('--resume',action='store_true');args=p.parse_args()
 print(json.dumps(complete_scene(args.scene,seed=args.seed,resume=args.resume,progress=lambda stage:print(stage,flush=True)),indent=2))
