"""Fit one image-and-language policy on the 400 previously selected complete demonstrations."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from policy import ChunkNet,encode_words,hand_features,words


ROOT=Path(__file__).resolve().parent


class MappedViews:
    def __init__(self,arrays):
        self.arrays=list(arrays)
        self.ends=np.cumsum([len(a) for a in arrays]); self.starts=np.r_[0,self.ends[:-1]]

    def __getitem__(self,indices):
        ids=np.asarray(indices); labels=np.searchsorted(self.ends,ids,side='right')
        result=np.empty((len(ids),*self.arrays[0].shape[1:]),dtype=self.arrays[0].dtype)
        for task in np.unique(labels):
            take=labels==task; result[take]=self.arrays[task][ids[take]-self.starts[task]]
        return result


class Dataset:
    def __init__(self):
        base=ROOT/'data'
        manifest=json.loads((base/'manifest.json').read_text()); self.tasks=manifest['tasks']
        texts=[]; tables={k:[] for k in ('rgb','state','action','future','valid','held')}
        ids=[]
        for i,t in enumerate(self.tasks):
            path=base/t
            texts.append(json.loads((path/'manifest.json').read_text())['instruction'])
            for k,items in tables.items(): items.append(np.load(path/(k+'.npy'),mmap_mode='r'))
            ids.extend([i]*len(tables['state'][-1]))
        self.vocab={w:i+2 for i,w in enumerate(sorted({w for text in texts for w in words(text)}))}
        self.text=np.array([encode_words(t,self.vocab) for t in texts],dtype=np.int64)
        self.task=np.array(ids,dtype=np.int32)
        for k,items in tables.items():
            setattr(self,k,MappedViews(items) if k=='rgb' else np.concatenate(items))
            items.clear()
        self.state=hand_features(self.state)
        train=~self.held
        self.hand_mean=self.state[train].mean(0); self.hand_scale=self.state[train].std(0).clip(.008)
        self.state=((self.state-self.hand_mean)/self.hand_scale).clip(-6,6)
        a=self.action[train,:1,:6]
        self.action_mean=a.mean(axis=(0,1)); self.action_scale=a.std(axis=(0,1)).clip(.055)
        self.action[:,:,:6]=(self.action[:,:,:6]-self.action_mean)/self.action_scale
        self.action[:,:,6]=(self.action[:,:,6]>0).astype(np.float32)
        self.future=self.future/.055
        self.train=[np.flatnonzero((self.task==i)&train) for i in range(len(texts))]
        self.validation=[np.flatnonzero((self.task==i)&self.held) for i in range(len(texts))]

    def batch(self,indices,device):
        arrays=(self.rgb[indices],self.state[indices],self.text[self.task[indices]],self.action[indices],self.future[indices],self.valid[indices])
        return [torch.from_numpy(a).to(device) for a in arrays]


def loss_fn(pred,future,action,position,valid):
    mask=valid.float(); denom=mask.sum().clamp_min(1)
    continuous=F.smooth_l1_loss(pred[:,:,:6].float(),action[:,:,:6],reduction='none',beta=.4)
    move=(continuous.mean(2)*mask).sum()/denom
    grip=F.binary_cross_entropy_with_logits(pred[:,:,6].float(),action[:,:,6],reduction='none')
    regulate=F.smooth_l1_loss(future.float(),position,beta=.4)
    return move+.6*(grip*mask).sum()/denom+.22*regulate


def train(args):
    torch.set_num_threads(2); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark=True
        torch.set_float32_matmul_precision('high')
    device=torch.device(args.device); rng=np.random.default_rng(args.seed)
    out=ROOT/'runs'/args.name; out.mkdir(exist_ok=True,parents=True)
    data=Dataset()
    net=ChunkNet(max(data.vocab.values())+1).to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.006,fused=device.type=='cuda')
    init=time.perf_counter()
    metadata={'args':vars(args),'parameters':sum(p.numel() for p in net.parameters()),
              'source':'goal40 lists, 40 whole train + 4 held demonstrations per task','train_samples':list(map(len,data.train)),
              'held_samples':list(map(len,data.validation)),'pretrained_weights':False,'real_inputs':['agentview_rgb','eye_in_hand_rgb','ee_states','gripper_states','instruction']}
    (out/'recipe.json').write_text(json.dumps(metadata,indent=2))
    print(metadata,flush=True)
    clocks=[]; steps=[]
    points=set(args.save)|{args.steps}
    for step in range(1,args.steps+1):
        begin=time.perf_counter()
        lr=args.lr*min(step/100.,1)*(.18+.82*(.5+.5*math.cos(math.pi*step/args.steps)))
        for group in opt.param_groups:group['lr']=lr
        task=rng.integers(0,len(data.tasks),size=args.batch)
        idx=np.array([rng.choice(data.train[t]) for t in task])
        rgb,hand,tokens,act,position,mask=data.batch(idx,device)
        if args.augment:
            # Per-batch shifts preserve alignment between views and all predicted steps.
            sy,sx=rng.integers(-2,3,size=2)
            rgb=torch.roll(rgb,(int(sy),int(sx)),dims=(2,3))
            rgb=(rgb.float()*torch.empty((len(idx),1,1,1,1),device=device).uniform_(.92,1.08)+torch.empty((len(idx),1,1,1,1),device=device).uniform_(-5,5)).clamp_(0,255)
            hand=hand+torch.randn_like(hand)*.018
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            pred,fp=net(rgb,hand,tokens)
            loss=loss_fn(pred,fp,act,position,mask)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if step%100==0 or step==1:
            v=float(loss.detach().cpu()); clocks.append(time.perf_counter()-init); steps.append((step,v))
            print(step,round(v,5),round(clocks[-1],1),flush=True)
        if step not in points: continue
        net.eval(); vals=[]
        with torch.inference_mode():
            vrng=np.random.default_rng(19273)
            val=np.concatenate([vrng.choice(v,48,replace=False) for v in data.validation]); vrng.shuffle(val)
            for start in range(0,len(val),args.batch):
                rgb,hand,tokens,act,position,mask=data.batch(val[start:start+args.batch],device)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    pred,fp=net(rgb,hand,tokens)
                err=(pred[:,:,:3].float()-act[:,:,:3])*torch.from_numpy(data.action_scale[:3]).to(device)
                vals.append((len(rgb),float(loss_fn(pred,fp,act,position,mask)),float(err.square().mean()),float(((pred[:,:,6]>0)==(act[:,:,6]>0)).float().mean())))
        weights={'net':{k:v.detach().cpu() for k,v in net.state_dict().items()},'vocab':data.vocab,'execute':8,'horizon':16,
                 **{k:torch.tensor(getattr(data,k)) for k in ('hand_mean','hand_scale','action_mean','action_scale')}}
        name='step-'+str(step).zfill(5)+'.pt'; tmp=out/(name+'.tmp'); torch.save(weights,tmp); tmp.replace(out/name)
        with (out/name).open('rb') as fh: ck=hashlib.file_digest(fh,'sha256').hexdigest()
        a=np.array(vals); summary={'step':step,'held_loss':float(np.average(a[:,1],weights=a[:,0])),
                  'held_position_rmse':float(np.sqrt(np.average(a[:,2],weights=a[:,0]))),'held_grip_accuracy':float(np.average(a[:,3],weights=a[:,0])),
                  'seconds':time.perf_counter()-init,'checkpoint_sha256':ck,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else None}
        (out/(name+'.json')).write_text(json.dumps(summary,indent=2)); print(name,summary,flush=True); net.train()
    (out/'loss.json').write_text(json.dumps(steps))


if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--name',default='cnn01'); a.add_argument('--steps',type=int,default=9000)
    a.add_argument('--batch',type=int,default=48); a.add_argument('--lr',type=float,default=.00045); a.add_argument('--seed',type=int,default=147)
    a.add_argument('--save',type=int,nargs='+',default=[500,1500,3500,6000]); a.add_argument('--device',default='cuda'); a.add_argument('--augment',action='store_true')
    train(a.parse_args())
