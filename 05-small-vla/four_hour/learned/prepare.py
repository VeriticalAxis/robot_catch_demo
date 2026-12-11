"""Extract only RGB, hand sensors, original instructions and future controls from public demonstrations."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
LIB = ROOT.parents[1] / 'libero_track'
HORIZON = 16
SIZE = 96
STRIDE = 2


def frames(x):
    return np.stack([np.asarray(Image.fromarray(frame[::-1, ::-1]).resize((SIZE,SIZE),Image.Resampling.BILINEAR)) for frame in x])


def prepare():
    dest = ROOT/'data'
    dest.mkdir(parents=True,exist_ok=True)
    meta = json.loads((LIB/'goal40/dataset.json').read_text())
    manifest = json.loads((LIB/'goal_manifest.json').read_text())
    for task,split in meta['tasks'].items():
        out = dest/task
        out.mkdir(exist_ok=True)
        if (out/'manifest.json').exists():
            continue
        src = LIB/'assets'/manifest['tasks'][task]['file']
        with src.open('rb') as file:
            assert hashlib.file_digest(file,'sha256').hexdigest() == split['file_sha256']
        rows = {k:[] for k in ('rgb','state','action', 'future','valid','held','episode','frame')}
        with h5py.File(src) as file:
            for held, demos in ((False,split['train_episodes']),(True,split['heldout_episodes'])):
                for demo in demos:
                    g = file['data'][demo]
                    acts = np.array(g['actions'],dtype=np.float32)
                    hand = np.c_[g['obs/ee_states'][:],g['obs/gripper_states'][:]].astype(np.float32)
                    anchors = np.arange(0,len(acts)-1,STRIDE)
                    main, wrist = (frames(g[k][:][::STRIDE][:len(anchors)]) for k in ('obs/agentview_rgb','obs/eye_in_hand_rgb'))
                    indices = anchors[:,None]+np.arange(1,HORIZON+1)
                    rows['rgb'].append(np.stack([main,wrist],axis=1))
                    rows['state'].append(hand[anchors])
                    rows['valid'].append(indices<len(acts))
                    rows['action'].append(acts[indices.clip(max=len(acts)-1)])
                    rows['future'].append(hand[indices[:,[3,7,15]].clip(max=len(acts)-1),:3]-hand[anchors,None,:3])
                    rows['held'].append(np.full(len(anchors),held))
                    rows['episode'].append(np.full(len(anchors),int(demo.split('_')[-1]),np.int16))
                    rows['frame'].append(anchors.astype(np.int16))
        for key,parts in rows.items():
            array=np.concatenate(parts)
            np.save(out/(key+'.npy'),array)
            del array
            parts.clear()
        info = {**split,'source':manifest['tasks'][task]['file'],'size':SIZE,'future_action_offset':1,'horizon':HORIZON,'stride':STRIDE}
        (out/'manifest.json').write_text(json.dumps(info,indent=2))
        print(task,flush=True)
    (dest/'manifest.json').write_text(json.dumps({'tasks':list(meta['tasks']),'source':meta['source'],'revision':meta['revision'],'size':SIZE,'horizon':HORIZON,'stride':STRIDE},indent=2))


if __name__=='__main__':
    prepare()
