from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.config import device
from backend.pipeline import release

def compare_images(source,styled,prompt='storybook anime background, cel animation, soft pastel colors'):
    import torch
    from transformers import CLIPModel,CLIPProcessor,AutoModel,AutoImageProcessor
    clip=CLIPModel.from_pretrained(ROOT/'checkpoints/eval-clip',local_files_only=True).to(device()).eval()
    processor=CLIPProcessor.from_pretrained(ROOT/'checkpoints/eval-clip',local_files_only=True)
    with torch.no_grad():
        inputs=processor(text=[prompt],images=styled,return_tensors='pt',padding=True).to(device())
        result=clip(**inputs)
        similarity=torch.nn.functional.cosine_similarity(result.image_embeds,result.text_embeds).item()
    del clip;release()
    dino=AutoModel.from_pretrained(ROOT/'checkpoints/eval-dino',local_files_only=True).to(device()).eval()
    processor=AutoImageProcessor.from_pretrained(ROOT/'checkpoints/eval-dino',local_files_only=True)
    with torch.no_grad():
        features=dino(**processor(images=[source,styled],return_tensors='pt').to(device())).last_hidden_state[:,0]
        content=torch.nn.functional.cosine_similarity(features[:1],features[1:]).item()
    del dino;release()
    return {'clip_style_cosine':similarity,'dino_content_cosine':content,'style_prompt':prompt}

def independent_depth(image):
    import torch
    from transformers import AutoImageProcessor,AutoModelForDepthEstimation
    model=AutoModelForDepthEstimation.from_pretrained(ROOT/'checkpoints/eval-depth',local_files_only=True).to(device()).eval()
    processor=AutoImageProcessor.from_pretrained(ROOT/'checkpoints/eval-depth',local_files_only=True)
    with torch.no_grad():
        depth=model(**processor(images=image,return_tensors='pt').to(device())).predicted_depth
        depth=torch.nn.functional.interpolate(depth[:,None].cpu(),size=(image.height,image.width),mode='bicubic',align_corners=False)[0,0].cpu().numpy()
    del model;release()
    return depth
