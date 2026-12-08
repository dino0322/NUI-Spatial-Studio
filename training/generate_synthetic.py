"""Independent frozen SDXL teacher; output candidates require visual review."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.config import device
from backend.pipeline import depth_image,release
from PIL import Image

def main():
    import torch
    torch.set_num_threads(4)
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=300);p.add_argument('--allow-cpu',action='store_true');args=p.parse_args()
    if device()=='cpu' and not args.allow_cpu:raise SystemExit('Run in a GPU-enabled cvmax26 session; --allow-cpu explicitly permits slow CPU generation.')
    rows=[json.loads(l) for l in (ROOT/'data/manifests/source_photos.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['split'] not in ('evaluation','diagnostic')][:args.limit]
    root=ROOT/'data/synthetic/v1'
    for folder in ['rgb','depth','stylized','metadata']:(root/folder).mkdir(parents=True,exist_ok=True)
    # Estimate depths first, release DAv2, then load the independent teacher.
    for row in rows:
        key=row['id'];im=Image.open(ROOT/'data'/row['image']).convert('RGB');im.thumbnail((768,768))
        im=im.resize(tuple(max(8,round(x/8)*8) for x in im.size));im.save(root/'rgb'/f'{key}.png')
        if not (root/'depth'/f'{key}.png').exists():depth_image(im).save(root/'depth'/f'{key}.png')
    from diffusers import ControlNetModel,StableDiffusionXLControlNetImg2ImgPipeline
    dtype=torch.float16 if device() in ('mps','cuda') else torch.float32
    control=ControlNetModel.from_pretrained(ROOT/'checkpoints/teacher-controlnet',torch_dtype=dtype,variant='fp16',local_files_only=True)
    pipe=StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(ROOT/'checkpoints/teacher-sdxl',controlnet=control,torch_dtype=dtype,variant='fp16',local_files_only=True)
    pipe.to(device());pipe.enable_attention_slicing();pipe.enable_vae_slicing();pipe.enable_vae_tiling()
    assets=json.loads((ROOT/'docs/assets.json').read_text())
    manifest=ROOT/'data/manifests/synthetic-candidates.jsonl'
    results=[]
    for row in rows:
        key=row['id'];seed=42+len(results)
        prompt='storybook anime background, hand-painted cel animation, soft pastel colors, coherent architecture, '+row['title'].removeprefix('File:')
        output=pipe(prompt=prompt,image=Image.open(root/'rgb'/f'{key}.png'),control_image=Image.open(root/'depth'/f'{key}.png'),strength=.5,controlnet_conditioning_scale=.85,num_inference_steps=30,guidance_scale=7.0,generator=torch.Generator('cpu').manual_seed(seed)).images[0]
        output.save(root/'stylized'/f'{key}.png')
        result={**row,'image':f'synthetic/v1/stylized/{key}.png','source_rgb':f'synthetic/v1/rgb/{key}.png','depth':f'synthetic/v1/depth/{key}.png',
                'prompt':prompt,'caption':'nui_anime_style, '+row['title'].removeprefix('File:'),'seed':seed,'teacher_model':'stabilityai/stable-diffusion-xl-base-1.0','teacher_revision':assets['stabilityai/stable-diffusion-xl-base-1.0']['revision'],'teacher_license':'openrail++','accepted':False,'visual_review':'pending'}
        (root/'metadata'/f'{key}.json').write_text(json.dumps(result,indent=2));results.append(result)
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in results))
    del pipe,control;release()

if __name__=='__main__':main()
