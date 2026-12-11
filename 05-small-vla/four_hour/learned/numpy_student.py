"""CPU NumPy forward for the fixed CNN01 student, used only when generating fresh training data."""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def silu(x):return x/(1+np.exp(-np.clip(x,-50,50)))


class Policy:
    def __init__(self,folder):
        folder=Path(folder);self.vocab=json.loads((folder/'numpy-vocab.json').read_text())
        with np.load(folder/'numpy-forward.npz',allow_pickle=False) as file:self.w={k:file[k] for k in file.files}
        self.eye=self.w['xy'];self.epsilon=np.float32(1.e-5)

    def linear(self,x,name):return x@self.w[name+'.weight'].T+self.w[name+'.bias']

    def norm(self,x,name):
        mean=x.mean(axis=-1,keepdims=True);var=((x-mean)**2).mean(axis=-1,keepdims=True)
        return (x-mean)/np.sqrt(var+self.epsilon)*self.w[name+'.weight']+self.w[name+'.bias']

    def conv(self,x,name,stride=1,padding=0):
        # Input is NHWC. The patch flattening below preserves PyTorch's C,KH,KW storage order.
        w=self.w[name+'.weight'];cout,cin,kh,kw=w.shape
        if padding:x=np.pad(x,((0,0),(padding,padding),(padding,padding),(0,0)))
        patch=np.lib.stride_tricks.sliding_window_view(x,(kh,kw),axis=(1,2))[:,::stride,::stride]
        n,h,d=patch.shape[:3]
        result=(np.ascontiguousarray(patch).reshape(n*h*d,-1)@w.reshape(cout,-1).T).reshape(n,h,d,cout)
        bias=self.w.get(name+'.bias');return result if bias is None else result+bias

    def group(self,x,name):
        n,h,w,c=x.shape;g=x.reshape(n,h,w,8,c//8);m=g.mean((1,2,4),keepdims=True);v=((g-m)**2).mean((1,2,4),keepdims=True)
        return ((g-m)/np.sqrt(v+self.epsilon)).reshape(x.shape)*self.w[name+'.weight']+self.w[name+'.bias']

    def block(self,x,i,stride):
        prefix='vision.'+str(i);z=self.conv(x,prefix+'.conv.0',stride,1);z=silu(self.group(z,prefix+'.conv.1'))
        z=self.group(self.conv(z,prefix+'.conv.3',1,1),prefix+'.conv.4')
        skip=self.conv(x,prefix+'.skip',stride) if prefix+'.skip.weight' in self.w else x;return silu(z+skip)

    def reset(self,instruction):
        tok=[self.vocab.get(word,1) for word in re.findall('[a-z]+',instruction.lower())][:24]
        e=self.w['word.weight'][tok].sum(0,keepdims=True)/np.sqrt(np.float32(max(1,len(tok))))
        self.lang=self.linear(silu(self.norm(self.linear(e,'language.0'),'language.1')),'language.3')

    def predict(self,rgb,state):
        z=np.asarray(state,dtype=np.float32);a=z[3:6];n=np.linalg.norm(a);axis=a/np.maximum(n,1.e-6);ai,b,c=axis;s=np.sin(n);co=np.cos(n);d=1-co
        rot=np.array([co+ai*ai*d,ai*b*d+c*s,ai*c*d-b*s,ai*b*d-c*s,co+b*b*d,b*c*d+ai*s],dtype=np.float32)
        hand=np.r_[z[:3],rot,z[6:8]][None];hand=((hand-self.w['hand_mean'])/self.w['hand_scale']).clip(-6,6)
        h=self.linear(silu(self.norm(self.linear(hand,'state.0'),'state.1')),'state.3')
        v=np.stack([np.asarray(Image.fromarray(frame).resize((96,96),Image.Resampling.BILINEAR)) for frame in np.split(rgb,2,axis=1)]).astype(np.float32)/127.5-1
        v=silu(self.group(self.conv(v,'vision.0',2,2),'vision.1'))
        for i,st in ((3,2),(4,2),(5,2),(6,1)):v=self.block(v,i,st)
        mul,bias=np.split(self.linear(self.lang,'film'),2,axis=-1);v=v*(1+mul[:,None,None,:])+bias[:,None,None,:]
        key=self.conv(v,'maps').transpose(0,3,1,2).reshape(2,32,36);key=np.exp(key-key.max(-1,keepdims=True));key=key/key.sum(-1,keepdims=True)@self.eye
        y=silu(self.conv(v,'spatial.0'));pooled=np.empty((2,4,4,24),np.float32)
        for i in range(4):
            for j in range(4):pooled[:,i,j]=y[:,i*6//4:((i+1)*6+3)//4,j*6//4:((j+1)*6+3)//4].mean((1,2))
        vision=np.concatenate((key.reshape(2,-1),pooled.transpose(0,3,1,2).reshape(2,-1)),axis=-1).reshape(1,-1)
        x=silu(self.norm(self.linear(np.concatenate((vision,h,self.lang),axis=-1),'fusion.0'),'fusion.1'))
        m=self.linear(silu(self.norm(self.linear(x,'mlp.0'),'mlp.1')),'mlp.4');raw=self.linear(silu(self.norm(x+m,'out.0')),'out.2')[0,:112].reshape(16,7)
        fin=np.concatenate((raw[:,:6]*self.w['action_scale']+self.w['action_mean'],np.where(raw[:,6:]>0,1.,-1.)),axis=1)
        return fin[:8].clip(-1,1).astype(np.float32)
