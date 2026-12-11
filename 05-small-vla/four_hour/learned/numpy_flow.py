"""Compact CPU forward for the locally trained 5.49M pose-flow policy."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

try:
    from .numpy_student import Policy as Arrays,silu
except ImportError:
    from numpy_student import Policy as Arrays,silu


class Policy(Arrays):
    def __init__(self,checkpoint,device='cpu'):
        f=Path(checkpoint);super().__init__(f if f.is_dir() else f.parent)
        self.replan=4;self.weight=.4;self.flow_weight=.65

    def reset(self,instruction):
        super().reset(instruction);self.plans=[];self.tick=0

    def condition(self,rgb,state):
        z=np.asarray(state,dtype=np.float32);a=z[3:6];n=np.linalg.norm(a);axis=a/np.maximum(n,1.e-6);ai,b,c=axis;s=np.sin(n);co=np.cos(n);d=1-co
        rot=np.array([co+ai*ai*d,ai*b*d+c*s,ai*c*d-b*s,ai*b*d-c*s,co+b*b*d,b*c*d+ai*s],dtype=np.float32)
        hand=((np.r_[z[:3],rot,z[6:8]][None]-self.w['hand_mean'])/self.w['hand_scale']).clip(-6,6)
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
        return x+self.linear(silu(self.norm(self.linear(x,'mlp.0'),'mlp.1')),'mlp.4')

    def velocity(self,condition,noise,t):
        angle=np.float32(t*np.pi)*self.w['frequencies'][None]
        x=silu(self.norm(self.linear(np.concatenate((condition,noise.reshape(1,-1),np.cos(angle),np.sin(angle)),axis=-1),'enc.0'),'enc.1'))
        for i in range(3):
            key='res.'+str(i);x=x+.5*self.linear(silu(self.norm(self.linear(x,key+'.0'),key+'.1')),key+'.3')
        return self.linear(silu(self.norm(x,'drift.0')),'drift.2').reshape(16,7)

    def plan(self,rgb,state):
        condition=self.condition(rgb,state)
        coarse=self.linear(silu(self.linear(self.norm(condition,'mean.0'),'mean.1')),'mean.3').reshape(16,7)
        x=np.zeros((16,7),np.float32)
        for i in range(8):x+=self.velocity(condition,x,i/8)/8
        normed=(1-self.flow_weight)*coarse+self.flow_weight*x;relative=normed[:,:6]*self.w['pose_scale']+self.w['pose_mean']
        pos=state[:3]+relative[:,:3]*.05;ori=(Rotation.from_rotvec(relative[:,3:]*.5)*Rotation.from_rotvec(np.array(state[3:6],dtype=float))).as_matrix()
        self.plans.append((self.tick,pos,ori,normed[:,6]))

    def predict(self,rgb,state):
        if self.tick%self.replan==0:self.plan(rgb,state)
        self.plans=[p for p in self.plans if self.tick-p[0]<12];r=Rotation.from_rotvec(np.array(state[3:6],dtype=float)).as_matrix()
        cmds=[];weights=[]
        for begin,pos,ori,grip in self.plans:
            i=self.tick-begin;cmds.append(np.r_[(pos[i]-state[:3])/.05,Rotation.from_matrix(ori[i]@r.T).as_rotvec()/.5,grip[i]])
            weights.append(self.weight**(i//self.replan))
        out=np.average(cmds,axis=0,weights=weights);out[6]=1. if out[6]>0 else -1.;self.tick+=1
        return out.astype(np.float32).clip(-1,1)[None]
