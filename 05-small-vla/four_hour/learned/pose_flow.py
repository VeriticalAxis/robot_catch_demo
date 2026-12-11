"""Predict a sequence of future OSC pose targets; update the seven actual commands from fresh hand sensors."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from torch import nn

try:
    from .policy import ChunkNet,encode_words,hand_features
except ImportError:
    from policy import ChunkNet,encode_words,hand_features


class FlowNet(ChunkNet):
    def __init__(self,nv,horizon=16):
        super().__init__(nv,horizon)
        del self.out
        self.mean=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,horizon*7))
        self.enc=nn.Sequential(nn.Linear(horizon*7+32+512,640),nn.LayerNorm(640),nn.SiLU())
        self.res=nn.ModuleList([nn.Sequential(nn.Linear(640,768),nn.LayerNorm(768),nn.SiLU(),nn.Linear(768,640)) for _ in range(3)])
        self.drift=nn.Sequential(nn.LayerNorm(640),nn.SiLU(),nn.Linear(640,horizon*7))
        self.register_buffer('frequencies',torch.exp(torch.linspace(0,np.log(64.),16)))

    def features(self,rgb,state,tokens):
        b=state.size(0); e=self.word(tokens).sum(1)/torch.sqrt((tokens!=0).sum(1,keepdim=True).float().clamp_min(1))
        lang=self.language(e); hand=self.state(state)
        pixels=rgb.reshape(-1,*rgb.shape[2:]).permute(0,3,1,2).contiguous(memory_format=torch.channels_last).float().div(127.5).sub(1)
        feat=self.vision(pixels); mul,bias=self.film(lang).repeat_interleave(2,0).chunk(2,dim=1)
        feat=feat*(1+mul[:,:,None,None])+bias[:,:,None,None]
        keys=self.maps(feat).flatten(2).float().softmax(-1)@self.xy
        visual=torch.cat((keys.flatten(1),self.spatial(feat).flatten(1)),dim=-1).reshape(b,-1)
        x=self.fusion(torch.cat((visual,hand,lang),dim=-1)); return x+self.mlp(x)

    def coarse(self,condition):return self.mean(condition).reshape(-1,self.horizon,7)

    def velocity(self,condition,noisy,t):
        angle=t[:,None]*self.frequencies[None]*np.pi
        x=self.enc(torch.cat((condition,noisy.flatten(1),angle.cos(),angle.sin()),dim=-1))
        for layer in self.res:x=x+.5*layer(x)
        return self.drift(x).reshape(-1,self.horizon,7)

    def generate(self,condition,steps=8):
        x=torch.zeros((len(condition),self.horizon,7),dtype=condition.dtype,device=condition.device)
        for i in range(steps):
            t=torch.full((len(x),),i/steps,device=x.device)
            x=x+self.velocity(condition,x,t)/steps
        return x


class Policy:
    def __init__(self,checkpoint,device='cpu'):
        path=Path(checkpoint); d=torch.load(path,map_location='cpu',weights_only=True)
        self.device=torch.device(device); self.net=FlowNet(max(d['vocab'].values())+1); self.net.load_state_dict(d['net']); self.net.to(self.device).eval()
        self.vocab=d['vocab']; self.hm=d['hand_mean'].to(device);self.hs=d['hand_scale'].to(device)
        self.pm=d['pose_mean'].numpy();self.ps=d['pose_scale'].numpy();self.replan=d.get('replan',4);self.weight=d.get('ensemble',.40)
        self.flow_weight=d.get('flow_weight',.65)

    def reset(self,instruction):
        self.tokens=torch.tensor([encode_words(instruction,self.vocab)],device=self.device)
        self.plans=[]; self.tick=0

    @torch.inference_mode()
    def make_plan(self,rgb,state):
        views=np.stack([np.asarray(Image.fromarray(x).resize((96,96),Image.Resampling.BILINEAR)) for x in np.split(rgb,2,axis=1)])
        hand=torch.from_numpy(hand_features(state)[None]).to(self.device)
        condition=self.net.features(torch.from_numpy(views[None]).to(self.device),((hand-self.hm)/self.hs).clamp(-6,6),self.tokens)
        coarse=self.net.coarse(condition); generated=self.net.generate(condition) if self.flow_weight else coarse
        normalized=(coarse*(1-self.flow_weight)+generated*self.flow_weight)[0].cpu().numpy()
        predicted=normalized[:,:6]*self.ps+self.pm
        pos=state[:3]+predicted[:,:3]*.05
        orientation=(Rotation.from_rotvec(predicted[:,3:]*.5)*Rotation.from_rotvec(np.array(state[3:6],dtype=float))).as_matrix()
        self.plans.append((self.tick,pos,orientation,normalized[:,6]))

    def predict(self,rgb,state):
        if self.tick%self.replan==0:self.make_plan(rgb,state)
        cmd=[]; ratios=[]; current=Rotation.from_rotvec(np.array(state[3:6],dtype=float)).as_matrix()
        self.plans=[p for p in self.plans if self.tick-p[0]<min(12,len(p[1]))]
        for begin,pos,ori,grip in self.plans:
            i=self.tick-begin;cmd.append(np.r_[(pos[i]-state[:3])/.05,Rotation.from_matrix(ori[i]@current.T).as_rotvec()/.5,grip[i]])
            ratios.append(self.weight**(i//self.replan) if self.weight else float(i<self.replan))
        action=np.average(cmd,axis=0,weights=ratios);action[6]=1. if action[6]>0 else -1.;self.tick+=1
        return action.astype(np.float32).clip(-1,1)[None]
