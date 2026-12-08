"""10 real SD1.5 UNet adapter updates; diagnostic only, never production LoRA."""
import json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.config import device
import torch
from diffusers import UNet2DConditionModel,AutoencoderKL,DDPMScheduler,StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig,get_peft_model_state_dict
from transformers import CLIPTokenizer,CLIPTextModel
from PIL import Image
import numpy as np

def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    target=device();base=ROOT/'checkpoints/sd15';out=ROOT/'checkpoints/diagnostic-lora';out.mkdir(exist_ok=True)
    source=next((ROOT/'data/raw/public_style/storybook/images').glob('*.png'))
    im=Image.open(source).convert('RGB').resize((512,512))
    vae=AutoencoderKL.from_pretrained(base,subfolder='vae',local_files_only=True).to(target).requires_grad_(False)
    tokenizer=CLIPTokenizer.from_pretrained(base,subfolder='tokenizer',local_files_only=True)
    text=CLIPTextModel.from_pretrained(base,subfolder='text_encoder',local_files_only=True).to(target).requires_grad_(False)
    with torch.no_grad():
        rgb=torch.from_numpy(np.array(im).copy()).permute(2,0,1)[None].float().to(target)/127.5-1
        latent=vae.encode(rgb).latent_dist.sample()*vae.config.scaling_factor
        tokens=tokenizer('nui_anime_style, Storybook Anime Style, detailed environment',padding='max_length',max_length=tokenizer.model_max_length,truncation=True,return_tensors='pt').input_ids.to(target)
        embeddings=text(tokens)[0]
    del vae,text
    model=UNet2DConditionModel.from_pretrained(base,subfolder='unet',local_files_only=True).to(target).requires_grad_(False)
    model.add_adapter(LoraConfig(r=8,lora_alpha=8,init_lora_weights='gaussian',target_modules=['to_q','to_k','to_v','to_out.0']))
    model.enable_gradient_checkpointing();model.train()
    trainable=[p for p in model.parameters() if p.requires_grad]
    before={k:v.detach().clone() for k,v in get_peft_model_state_dict(model).items()}
    optimizer=torch.optim.AdamW(trainable,lr=1e-4)
    scheduler=DDPMScheduler.from_pretrained(base,subfolder='scheduler',local_files_only=True)
    report={'device':target,'resolution':512,'steps':[],'source':str(source.relative_to(ROOT)),'diagnostic_only':True}
    for i in range(10):
        start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
        noise=torch.randn_like(latent);steps=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device=target)
        prediction=model(scheduler.add_noise(latent,noise,steps),steps,embeddings).sample
        loss=torch.nn.functional.mse_loss(prediction.float(),noise.float());loss.backward()
        grads=[p.grad for p in trainable if p.grad is not None]
        finite=all(torch.isfinite(g).all().item() for g in grads)
        norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.0))
        if not finite or not torch.isfinite(loss):raise RuntimeError('Non-finite loss or gradients')
        optimizer.step()
        row={'step':i+1,'loss':loss.item(),'gradient_norm':norm,'seconds':time.perf_counter()-start};report['steps'].append(row)
        (out/'smoke-report.json').write_text(json.dumps(report,indent=2));print(row,flush=True)
    state=get_peft_model_state_dict(model)
    report['parameters_changed']=any(not torch.equal(v,before[k]) for k,v in state.items())
    StableDiffusionPipeline.save_lora_weights(out,unet_lora_layers=convert_state_dict_to_diffusers(state),safe_serialization=True)
    del model,optimizer,trainable,grads,state,before
    from backend.pipeline import release
    release()
    pipe=StableDiffusionPipeline.from_pretrained(base,local_files_only=True).to(target)
    pipe.load_lora_weights(out,weight_name='pytorch_lora_weights.safetensors',adapter_name='diagnostic');pipe.set_adapters('diagnostic',adapter_weights=.8)
    pipe.enable_attention_slicing();pipe.enable_vae_slicing()
    pipe(prompt='nui_anime_style, a quiet room with a window',num_inference_steps=4,generator=torch.Generator('cpu').manual_seed(42)).images[0].save(out/'reload-sample.png')
    report['saved_reloaded_generated']=True
    (out/'smoke-report.json').write_text(json.dumps(report,indent=2))
    print('LoRA smoke passed',flush=True)

if __name__=='__main__':main()
