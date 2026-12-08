"""Small view-conditioned RGB-D residual pilot, not the production diffusion model."""
import torch
from torch import nn
from torch.nn import functional as F

def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
class SpatialCompletion(nn.Module):
    def __init__(self):
        super().__init__();self.a=block(20,24);self.b=block(24,48);self.c=block(48,96);self.d=block(144,48);self.e=block(72,24);self.out=nn.Conv2d(24,4,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,b):
        x=b['x'];pose=b['pose'][:,:,None,None].expand(-1,-1,*x.shape[-2:]);a=self.a(torch.cat([x,pose],1));c=self.b(F.avg_pool2d(a,2));d=self.c(F.avg_pool2d(c,2))
        d=self.d(torch.cat([F.interpolate(d,size=c.shape[-2:],mode='bilinear',align_corners=False),c],1));d=self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1));out=self.out(d)
        hole=1-b['known'];rgb=(b['base_rgb']+.5*torch.tanh(out[:,:3])*hole).clamp(0,1)
        depth=b['base_depth']*torch.exp(out[:,3:4].clamp(-3,3)*hole)
        return rgb,depth

def masked_mean(value,mask):return (value*mask).sum()/(mask.expand_as(value).sum().clamp_min(1))
def losses(rgb,depth,b):
    holes=1-b['known'];valid=b['valid']*holes
    color=masked_mean((rgb-b['target_rgb']).abs(),holes)
    geometry=masked_mean((torch.log1p(depth)-torch.log1p(b['target_depth'].clamp_min(0))).abs(),valid)
    return color+.2*geometry
