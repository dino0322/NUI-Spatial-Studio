"""Real model inference. No placeholder Gaussian or untrained anime fallback."""
import gc
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from .config import ROOT, device

def release():
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def depth_image(image):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(ROOT/'checkpoints/depth', local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(ROOT/'checkpoints/depth', local_files_only=True).to(device()).eval()
    try:
        inputs = {k:v.to(device()) for k,v in processor(images=image, return_tensors='pt').items()}
        with torch.no_grad():
            prediction = model(**inputs).predicted_depth.unsqueeze(1)
            prediction = torch.nn.functional.interpolate(prediction, size=(image.height,image.width), mode='bicubic', align_corners=False)
        depth = prediction[0,0].cpu().numpy()
        # DAv2 predicts inverse relative depth: nearby pixels are bright, as ControlNet expects.
        low, high = np.percentile(depth, [2,98])
        depth = (np.clip((depth-low)/max(float(high-low),1e-6),0,1)*255).astype('uint8')
        return Image.fromarray(depth).convert('RGB')
    finally:
        del model
        release()

def stylize(image, depth, settings, variant='P0'):
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionControlNetImg2ImgPipeline, ControlNetModel
    adapter = ROOT/'checkpoints/style-lora/pytorch_lora_weights.safetensors'
    if variant != 'B0' and not adapter.exists():
        raise RuntimeError('학습된 Style LoRA가 없습니다. training/train_lora.py로 학습을 완료하세요.')
    dtype = torch.float16 if device() == 'cuda' else torch.float32
    kwargs = dict(torch_dtype=dtype, local_files_only=True)
    control = None
    if variant == 'P0':
        control = ControlNetModel.from_pretrained(ROOT/'checkpoints/controlnet-depth', **kwargs)
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(ROOT/'checkpoints/sd15', controlnet=control, **kwargs)
    else:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(ROOT/'checkpoints/sd15', **kwargs)
    try:
        if variant != 'B0':
            pipe.load_lora_weights(str(adapter.parent), weight_name='pytorch_lora_weights.safetensors', adapter_name='style')
            pipe.set_adapters('style', adapter_weights=settings.get('lora_scale',0.8))
        pipe.to(device())
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        args = dict(prompt=settings.get('prompt','nui_anime_style, Storybook Anime Style, detailed environment, soft colors'), image=image,
                    strength=settings.get('strength',0.45), num_inference_steps=settings.get('steps',30),
                    guidance_scale=7.0, generator=torch.Generator(device='cpu').manual_seed(settings.get('seed',42)))
        if variant == 'P0':
            args.update(control_image=depth,controlnet_conditioning_scale=settings.get('control_scale',0.85))
        return pipe(**args).images[0]
    finally:
        del pipe, control
        release()

def reconstruct(image_path, output_dir):
    cmd = [sys.executable, str(ROOT/'scripts/sharp_predict.py'), str(image_path), str(output_dir), '--device', device()]
    with (output_dir/'sharp.log').open('w') as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('SHARP 생성 실패. 작업 폴더의 sharp.log를 확인하세요.')
    if not (output_dir/'scene.ply').exists():
        raise RuntimeError('SHARP did not produce scene.ply')

def run(directory, mode, settings, progress):
    image = Image.open(directory/'input.png').convert('RGB')
    # One shared aspect-preserving transform for RGB and depth; dimensions multiple of 8.
    max_side = 512 if mode == 'anime' else 1536
    ratio = min(1,max_side/max(image.size))
    size = tuple(max(8,round(x*ratio/8)*8) for x in image.size)
    image = image.resize(size,Image.Resampling.LANCZOS)
    if mode == 'anime':
        progress('depth')
        depth = depth_image(image)
        depth.save(directory/'depth.png')
        progress('stylizing')
        image = stylize(image,depth,settings)
    image.save(directory/'image.png')
    progress('reconstructing')
    reconstruct(directory/'image.png', directory)
    from .completion import complete_scene
    complete_scene(directory,seed=settings.get('seed',42),progress=progress)
    progress('ready')
