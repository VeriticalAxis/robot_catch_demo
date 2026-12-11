"""Train image-conditioned flow matching and a direct pose-target head on identical 400 training demos."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pose_flow import FlowNet
from train import Dataset


ROOT=Path(__file__).resolve().parent


def train(args):
    torch.set_num_threads(2);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed);torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=True
    out=ROOT/'runs'/args.name;out.mkdir(exist_ok=True,parents=True);device=torch.device('cuda')
    ds=Dataset();pose=np.concatenate([np.load(ROOT/'data'/task/'pose.npy',mmap_mode='r') for task in ds.tasks])
    pm=pose[~ds.held,:,:6].mean(0);ps=pose[~ds.held,:,:6].std(0).clip(.08);pose[:,:,:6]=(pose[:,:,:6]-pm)/ps
    net=FlowNet(max(ds.vocab.values())+1).to(device,memory_format=torch.channels_last)
    old=torch.load(ROOT/'runs/cnn01/step-09000.pt',map_location='cpu',weights_only=True); prior={k:v for k,v in old['net'].items() if k in net.state_dict() and net.state_dict()[k].shape==v.shape}
    net.load_state_dict(prior,strict=False)
    oldnames=set(prior); learned=[v for k,v in net.named_parameters() if k in oldnames]; new=[v for k,v in net.named_parameters() if k not in oldnames]
    opt=torch.optim.AdamW([{'params':learned,'scale':.45},{'params':new,'scale':1.}],lr=args.lr,weight_decay=.006,fused=True)
    recipe={'args':vars(args),'total_parameters':sum(p.numel() for p in net.parameters()),'source':'same 400 whole LIBERO demonstrations only',
            'initial_vision_and_language':'local cnn01, 9000 training updates','external_pretrained_parameters':0,
            'action_target':'original OSC pose goal relative to the hand at image time, .05m and .5rad per OSC unit',
            'validation':'48 fixed held examples per task, sampled only from 4 held demonstrations per task'}
    (out/'recipe.json').write_text(json.dumps(recipe,indent=2));print(recipe,flush=True)
    clock=time.perf_counter(); log=[]
    for step in range(1,args.steps+1):
        lr=args.lr*min(step/150.,1)*(.12+.88*(.5+.5*math.cos(math.pi*step/args.steps)))
        for group in opt.param_groups:group['lr']=lr*group['scale']
        choices=rng.integers(0,len(ds.tasks),size=args.batch); idx=np.array([rng.choice(ds.train[i]) for i in choices])
        rgb,hand,text,_,_,mask=ds.batch(idx,device);target=torch.from_numpy(pose[idx]).to(device)
        rgb=torch.roll(rgb,tuple(map(int,rng.integers(-2,3,size=2))),dims=(2,3)).float()
        rgb=(rgb*torch.empty((len(idx),1,1,1,1),device=device).uniform_(.92,1.08)+torch.empty((len(idx),1,1,1,1),device=device).uniform_(-5,5)).clamp_(0,255)
        hand+=torch.randn_like(hand)*.018
        eps=torch.randn_like(target);t=torch.rand(len(idx),device=device)*.999;c=t[:,None,None]; noisy=eps*(1-c)+target*c
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            features=net.features(rgb,hand,text);mean=net.coarse(features);velocity=net.velocity(features,noisy,t)
            cmask=mask[:,:,None].float(); denom=(cmask.sum()*7).clamp_min(1)
            flowloss=(((velocity.float()-(target-eps))**2)*cmask).sum()/denom
            direct=(F.smooth_l1_loss(mean.float(),target,reduction='none',beta=.4)*cmask).sum()/denom
            grip=F.binary_cross_entropy_with_logits(mean[:,:,6].float()*3.,(target[:,:,6]>0).float(),reduction='none')
            loss=flowloss+.7*direct+.12*(grip*mask).sum()/mask.sum()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        if step%200==0 or step==1:
            log.append([step,float(loss.detach()),time.perf_counter()-clock]);print(*log[-1],flush=True)
        if step not in args.save and step!=args.steps:continue
        net.eval(); values=[]
        with torch.inference_mode():
            vrng=np.random.default_rng(27182);vi=np.concatenate([vrng.choice(v,48,replace=False) for v in ds.validation]);vrng.shuffle(vi)
            for start in range(0,len(vi),args.batch):
                j=vi[start:start+args.batch]; rgb,hand,text,*_=ds.batch(j,device);tar=torch.from_numpy(pose[j]).to(device)
                features=net.features(rgb,hand,text);m=net.coarse(features);flow=net.generate(features);b=m*.35+flow*.65
                err=(b[:,:,:3]-tar[:,:,:3])*torch.from_numpy(ps[:,:3]).to(device)*.05
                values.append([len(j),float(err.square().mean()),float(((b[:,:,6]>0)==(tar[:,:,6]>0)).float().mean())])
        artifact={'net':{k:v.detach().cpu() for k,v in net.state_dict().items()},'vocab':ds.vocab,'replan':4,'ensemble':.4,'flow_weight':.65,
                  'hand_mean':torch.tensor(ds.hand_mean),'hand_scale':torch.tensor(ds.hand_scale),'pose_mean':torch.tensor(pm),'pose_scale':torch.tensor(ps)}
        name=f'step-{step:05d}.pt'; temp=out/(name+'.tmp');torch.save(artifact,temp);temp.replace(out/name)
        with (out/name).open('rb') as fh: sha=hashlib.file_digest(fh,'sha256').hexdigest()
        v=np.array(values);s={'step':step,'sha256':sha,'held_pose_xyz_rmse_m':float(np.sqrt(np.average(v[:,1],weights=v[:,0]))),
                             'held_grip_accuracy':float(np.average(v[:,2],weights=v[:,0])),'seconds':time.perf_counter()-clock,'peak_mib':torch.cuda.max_memory_reserved()/2**20}
        (out/(name+'.json')).write_text(json.dumps(s,indent=2));print(s,flush=True);net.train()
    (out/'history.json').write_text(json.dumps(log))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--name',default='poseflow01');a.add_argument('--steps',type=int,default=16000)
    a.add_argument('--batch',type=int,default=48);a.add_argument('--save',nargs='+',type=int,default=[1500,5000,10000]);a.add_argument('--lr',type=float,default=.00055)
    a.add_argument('--seed',type=int,default=629);train(a.parse_args())
