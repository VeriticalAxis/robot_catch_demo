"""Express recorded relative OSC commands as pose targets relative to the current camera observation."""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


ROOT=Path(__file__).resolve().parent
LIB=ROOT.parents[1]/'libero_track'


def prepare():
    raw=json.loads((LIB/'goal_manifest.json').read_text())['tasks']
    for task,x in raw.items():
        folder=ROOT/'data'/task
        episodes,frames=[np.load(folder/(key+'.npy')) for key in ('episode','frame')]
        targets=np.empty((len(frames),16,7),np.float32)
        with h5py.File(LIB/'assets'/x['file']) as file:
            for num in np.unique(episodes):
                mask=episodes==num; t=frames[mask].astype(int)
                g=file['data'][f'demo_{num}']; a=g['actions'][:]; hand=g['obs/ee_states'][:]; T=len(a)
                i=np.minimum(t[:,None]+np.arange(16),T-1); j=np.minimum(i+1,T-1)
                anchored=(hand[i,:3]-hand[t,None,:3])/.05+a[j,:3]
                r=Rotation.from_rotvec(hand[:,3:6]).as_matrix(); delta=Rotation.from_rotvec((a[j,3:6]*.5).reshape(-1,3)).as_matrix().reshape(*i.shape,3,3)
                target=delta@r[i]@r[t,None].transpose(0,1,3,2)
                ori=Rotation.from_matrix(target.reshape(-1,3,3)).as_rotvec().reshape(*i.shape,3)/.5
                targets[mask]=np.concatenate((anchored,ori,a[j,6:7]),axis=-1)
                # First target in any chunk must decode into the demonstrator's original command.
                assert np.allclose(targets[mask,0],a[np.minimum(t+1,T-1)],atol=1e-5)
        np.save(folder/'pose.npy',targets)
        print(task,flush=True)


if __name__=='__main__':prepare()
