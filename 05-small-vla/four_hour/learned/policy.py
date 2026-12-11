"""Language-conditioned visual action-chunk policy. Inference sees two RGB views and hand sensors."""

import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def words(text):
    return re.findall(r'[a-z]+',text.lower())


def encode_words(text,vocab):
    tokens=[vocab.get(w,1) for w in words(text)][:24]
    return tokens+[0]*(24-len(tokens))


def hand_features(state):
    x=np.asarray(state,dtype=np.float32)
    angle=np.linalg.norm(x[...,3:6],axis=-1,keepdims=True)
    axis=x[...,3:6]/np.maximum(angle,1.e-6)
    a,b,c=np.moveaxis(axis,-1,0)
    sin=np.sin(angle[...,0]); cos=np.cos(angle[...,0]); d=1-cos
    # First two columns remove the equivalent +pi/-pi axis-angle discontinuity.
    rotation=np.stack((cos+a*a*d,a*b*d+c*sin,a*c*d-b*sin,a*b*d-c*sin,cos+b*b*d,b*c*d+a*sin),axis=-1)
    return np.concatenate((x[...,:3],rotation,x[...,6:8]),axis=-1).astype(np.float32)


class ResidualBlock(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.GroupNorm(8,cout),nn.SiLU(),
                                nn.Conv2d(cout,cout,3,1,1,bias=False),nn.GroupNorm(8,cout))
        self.skip=nn.Conv2d(cin,cout,1,stride,bias=False) if cin!=cout or stride!=1 else nn.Identity()

    def forward(self,x):
        return F.silu(self.conv(x)+self.skip(x))


class ChunkNet(nn.Module):
    def __init__(self, vocab_size, horizon=16):
        super().__init__()
        self.horizon=horizon
        self.word=nn.Embedding(vocab_size,48,padding_idx=0)
        self.language=nn.Sequential(nn.Linear(48,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128))
        self.state=nn.Sequential(nn.Linear(11,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128))
        self.vision=nn.Sequential(nn.Conv2d(3,24,5,2,2,bias=False),nn.GroupNorm(8,24),nn.SiLU(),
                                  ResidualBlock(24,32,2),ResidualBlock(32,48,2),ResidualBlock(48,80,2),ResidualBlock(80,80))
        self.film=nn.Linear(128,160)
        self.maps=nn.Conv2d(80,32,1)
        self.spatial=nn.Sequential(nn.Conv2d(80,24,1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,4)))
        self.fusion=nn.Sequential(nn.Linear(2*(32*2+24*16)+256,512),nn.LayerNorm(512),nn.SiLU())
        self.mlp=nn.Sequential(nn.Linear(512,768),nn.LayerNorm(768),nn.SiLU(),nn.Dropout(.05),nn.Linear(768,512))
        self.out=nn.Sequential(nn.LayerNorm(512),nn.SiLU(),nn.Linear(512,horizon*7+9))
        grid=torch.linspace(-1,1,6); y,x=torch.meshgrid(grid,grid,indexing='ij')
        self.register_buffer('xy',torch.stack((x.flatten(),y.flatten()),dim=1))

    def forward(self,rgb,state,tokens):
        b=state.size(0)
        e=self.word(tokens).sum(1)/torch.sqrt((tokens!=0).sum(1,keepdim=True).float().clamp_min(1))
        lang=self.language(e); hand=self.state(state)
        image=rgb.reshape(-1,*rgb.shape[2:]).permute(0,3,1,2).contiguous(memory_format=torch.channels_last).float().div(127.5).sub(1)
        feat=self.vision(image)
        mul,bias=self.film(lang).repeat_interleave(2,0).chunk(2,dim=1)
        feat=feat*(1+mul[:,:,None,None])+bias[:,:,None,None]
        keys=self.maps(feat).flatten(2).float().softmax(-1)@self.xy
        visual=torch.cat((keys.flatten(1),self.spatial(feat).flatten(1)),dim=-1).reshape(b,-1)
        mixed=self.fusion(torch.cat((visual,hand,lang),dim=-1))
        out=self.out(mixed+self.mlp(mixed))
        return out[:,:self.horizon*7].reshape(b,self.horizon,7),out[:,self.horizon*7:].reshape(b,3,3)


class Policy:
    def __init__(self,checkpoint,device='cpu'):
        file=Path(checkpoint)
        if file.is_dir(): file=file/'model.pt'
        self.device=torch.device(device)
        data=torch.load(file,map_location='cpu',weights_only=True)
        self.vocab=data['vocab']; self.execute=data['execute']
        self.net=ChunkNet(max(self.vocab.values())+1,data['horizon'])
        self.net.load_state_dict(data['net']); self.net.to(self.device).eval()
        self.mean=data['hand_mean'].to(self.device); self.scale=data['hand_scale'].to(self.device)
        self.act_scale=data['action_scale'].to(self.device); self.act_mean=data['action_mean'].to(self.device)
        self.tokens=None

    def reset(self,instruction):
        self.tokens=torch.tensor([encode_words(instruction,self.vocab)],device=self.device)

    @torch.inference_mode()
    def predict(self,rgb,state):
        image=np.asarray(rgb,dtype=np.uint8)
        assert image.shape==(128,256,3),image.shape
        views=np.stack([np.asarray(Image.fromarray(view).resize((96,96),Image.Resampling.BILINEAR)) for view in np.split(image,2,axis=1)])
        pixels=torch.from_numpy(views[None]).to(self.device)
        hand=torch.from_numpy(hand_features(state)[None]).to(self.device)
        pred,_=self.net(pixels,((hand-self.mean)/self.scale).clamp(-6,6),self.tokens)
        continuous=pred[0,:,:6]*self.act_scale+self.act_mean
        grip=torch.where(pred[0,:,6:]>0,1.,-1.)
        return torch.cat((continuous,grip),-1)[:self.execute].clamp(-1,1).cpu().numpy()
