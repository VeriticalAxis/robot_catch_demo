"""Verify the memory-light PoseFlow implementation across contiguous 20 Hz sequences, including overlapping plans."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import h5py
import numpy as np
import torch

from numpy_flow import Policy as Compact
from pose_flow import Policy as Original


ROOT=Path(__file__).resolve().parent;LIB=ROOT.parents[1]/'libero_track'


def run(ck,folder):
    torch.set_num_threads(1);folder.mkdir(exist_ok=True)
    if (folder/'parity.json').exists():
        previous=json.loads((folder/'parity.json').read_text())['summary']
        if previous['source_model_sha256']!=hashlib.sha256(ck.read_bytes()).hexdigest():raise ValueError('Output already belongs to a different frozen model')
        if previous['arrays_sha256']!=hashlib.sha256((folder/'numpy-forward.npz').read_bytes()).hexdigest():raise ValueError('Stored flow export changed')
        print(previous,flush=True);return
    w=torch.load(ck,map_location='cpu',weights_only=True);assert (w['replan'],w['ensemble'],w['flow_weight'])==(4,.4,.65)
    arrays={k:v.numpy() for k,v in w['net'].items()};arrays.update({k:w[k].numpy() for k in ('hand_mean','hand_scale','pose_mean','pose_scale')})
    np.savez(folder/'numpy-forward.npz',**arrays);(folder/'numpy-vocab.json').write_text(json.dumps(w['vocab']))
    original=Original(ck);compact=Compact(folder);splits=json.loads((LIB/'goal40/dataset.json').read_text())['tasks'];rows=[];slow=[];fast=[]
    for task,meta in splits.items():
        with h5py.File(LIB/'assets/libero_goal'/(task+'_demo.hdf5')) as hf:
            for demo in meta['heldout_episodes'][:2]:
                g=hf['data'][demo];count=min(80,len(g['actions']));main=g['obs/agentview_rgb'][:count]; wrist=g['obs/eye_in_hand_rgb'][:count];states=np.c_[g['obs/ee_states'][:count],g['obs/gripper_states'][:count]].astype(np.float32)
                original.reset(meta['instruction']);compact.reset(meta['instruction']);mx=0;disagree=0;memory=0;nreplan=0
                for t in range(count):
                    im=np.concatenate((main[t,::-1,::-1],wrist[t,::-1,::-1]),axis=1).copy();a=original.predict(im,states[t]);clock=time.perf_counter();b=compact.predict(im,states[t]);elapsed=time.perf_counter()-clock
                    (slow if t%4==0 else fast).append(elapsed);nreplan+=int(t%4==0);memory=max(memory,len(compact.plans));mx=max(mx,float(np.max(np.abs(a[:,:6]-b[:,:6]))));disagree+=int(np.sum(a[:,6]!=b[:,6]))
                rows.append({'task':task,'held_demo':demo,'commands':count,'replans':nreplan,'max_simultaneous_cached_plans':memory,'max_abs_motion_difference':mx,'grip_disagreements':disagree})
    summary={'source_model_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'arrays_sha256':hashlib.sha256((folder/'numpy-forward.npz').read_bytes()).hexdigest(),
             'held_sequences':len(rows),'total_commands':sum(r['commands'] for r in rows),'vision_replans':sum(r['replans'] for r in rows),
             'maximum_cached_plans':max(r['max_simultaneous_cached_plans'] for r in rows),'max_abs_motion_difference':max(r['max_abs_motion_difference'] for r in rows),
             'gripper_disagreements':sum(r['grip_disagreements'] for r in rows),'median_vision_replan_cpu_seconds':float(np.median(slow)),'median_sensor_only_cpu_seconds':float(np.median(fast))}
    if summary['max_abs_motion_difference']>.001 or summary['gripper_disagreements']:raise RuntimeError(summary)
    (folder/'parity.json').write_text(json.dumps({'summary':summary,'trials':rows},indent=2));print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=ROOT/'runs/poseflow01/step-16000.pt');p.add_argument('--destination',type=Path,default=ROOT/'runs/poseflow01-compact')
    a=p.parse_args();run(a.checkpoint,a.destination)
