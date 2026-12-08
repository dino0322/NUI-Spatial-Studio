"""Run pinned upstream LoRA training inside the selected cvmax26 environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.config import device

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--steps',type=int)
    p.add_argument('--resolution',type=int,default=512)
    p.add_argument('--allow-cpu',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Validate inputs and print training command without starting training')
    p.add_argument('--allow-unreviewed',action='store_true',help='Diagnostic runs only; do not report as approved final training')
    p.add_argument('--resume-from-checkpoint',help='latest or an upstream checkpoint directory')
    args=p.parse_args()
    target=device()
    if target=='cpu' and not args.allow_cpu and not args.dry_run:
        raise SystemExit('GPU not available in this session. Activate cvmax26 in macOS Terminal, or explicitly use --allow-cpu.')
    approved=not args.smoke and not args.allow_unreviewed
    data=ROOT/('data/approved/train' if approved else 'data/processed/train')
    if not (data/'metadata.jsonl').exists():
        raise SystemExit('승인 데이터가 없습니다. 검수된 manifest를 training/export_approved.py로 내보내세요.' if approved else 'Run ./train.sh prepare first.')
    rows=[json.loads(line) for line in (ROOT/('data/approved/train.jsonl' if approved else 'data/manifests/train.jsonl')).read_text().splitlines()]
    if approved and any(r.get('accepted') is not True or r.get('visual_review')!='approved' for r in rows):
        raise SystemExit('Visual review is pending. Review manifest samples before final training.')
    if not rows:raise SystemExit('Training manifest is empty.')
    if args.resolution < 64 or args.resolution % 8:raise SystemExit('Resolution must be >=64 and divisible by 8.')
    if args.steps is not None and args.steps < 1:raise SystemExit('Steps must be positive.')
    output=ROOT/'checkpoints'/('mps-smoke' if args.smoke else 'unreviewed-lora' if args.allow_unreviewed else 'style-lora')
    steps=args.steps or (10 if args.smoke else 1500)
    env=os.environ.copy();env.update(PYTORCH_ENABLE_MPS_FALLBACK='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    cmd=[sys.executable,str(ROOT/'third_party/diffusers/examples/text_to_image/train_text_to_image_lora.py'),
         '--pretrained_model_name_or_path',str(ROOT/'checkpoints/sd15'),'--train_data_dir',str(data),
         '--resolution',str(args.resolution),'--train_batch_size','2' if target=='cuda' else '1',
         '--gradient_accumulation_steps','4' if target=='cuda' else '8','--gradient_checkpointing',
         '--mixed_precision','fp16' if target=='cuda' else 'no','--learning_rate','0.0001','--rank','8',
         '--max_train_steps',str(steps),'--checkpointing_steps',str(min(250,steps)),
         '--output_dir',str(output),'--seed','42','--dataloader_num_workers','0','--report_to','tensorboard',
         '--validation_prompt','nui_anime_style, a quiet room with a large window and wooden floor',
         '--num_validation_images','1','--validation_epochs','1']
    if args.resume_from_checkpoint:
        checkpoint=args.resume_from_checkpoint
        if checkpoint=='latest' and not any(output.glob('checkpoint-*')):
            raise SystemExit(f'No checkpoint to resume in {output}')
        if checkpoint!='latest' and not Path(checkpoint).is_dir():
            raise SystemExit(f'Checkpoint does not exist: {checkpoint}')
        cmd.extend(['--resume_from_checkpoint',checkpoint])
    manifest_root='data/approved' if approved else 'data/manifests'
    if args.dry_run:
        print(json.dumps({'dry_run':True,'device':target,'approved':approved,'train_count':len(rows),'command':cmd},indent=2))
        return
    output.mkdir(parents=True,exist_ok=True)
    (output/'run-config.json').write_text(json.dumps({'command':cmd,'device':target,'train_manifest':f'{manifest_root}/train.jsonl','validation_manifest':f'{manifest_root}/val.jsonl','note':'upstream prompt validation; separate held-out loss evaluation required'},indent=2))
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()
