"""
Read dataset and create training examples.
"""

import json
from pathlib import Path
import numpy as np
import torch

USABLE = ("GOOD", "FIXABLE")

def window_start(T, grasp, release, L, train, rng=np.random):
    """
    Compute the start of the window for a given grasp and release time.
    """
    if T <= L:
        return 0
    low = max(0, min(T, release + 5) - L)
    high = min(max(0, grasp - 10), T - L)
    if low > high:
        low = max(0, min(T - L, grasp - L // 2))    # Center the window if handoveer > L

    if train:                                       # Randomly sample a window start for training
        return int(rng.randint(low, high + 1))
    else:
        return int(low + high ) // 2                # Center the window for evaluation


class HandoverClips:


    def __init__(self, root, split="train", L=160, directions=(0, 1), quality=USABLE, train=True, normalise=True):
        root = Path(root)
        z = np.load(root / f"{split}.npz", allow_pickle=True)
        self.feats, self.off = z["feats"], z["offsets"]
        n = len(self.off) - 1

        if "direction" in z.files:
            self.direction = z["direction"].astype(np.int64)
        else:
            self.direction = np.zeros(n, dtype=np.int64)

        self.side = z["side"].astype(np.int64)
        self.obj_id, self.betas = z["obj_id"].astype(np.int64), z["betas"].astype(np.float32)
        self.grasp, self.release = z["grasp"].astype(np.int64), z["release"].astype(np.int64)
        self.seq = z["seq"]
        keep = np.isin(z["quality"], list(quality)) & np.isin(self.direction, list(directions))
        self.clips = np.where(keep)[0]                         # indices of the clips

        o = np.load(root / "objects.npz", allow_pickle=True)
        self.obj_pc = np.concatenate([o["points"], o["normals"]], -1).astype(np.float32)   # [objects, N, 6]
        self.obj_bps, self.obj_radius = o["bps"].astype(np.float32), o["radius"].astype(np.float32)

        nz = np.load(root / "norm.npz")
        self.mean, self.std = nz["mean"].astype(np.float32), nz["std"].astype(np.float32)

        meta = json.load(open(root / "meta.json"))
        self.layout = {k: tuple(v) for k, v in meta["layout"].items()}

        self.D = int(meta.get("D", self.feats.shape[1]))
        self.root, self.split, self.L, self.train, self.normalise = root, split, L, train, normalise
        self._clip_meta = None


    def __len__(self):
        return len(self.clips)

    def clip_meta(self, i):
        """
        Information from <split>_meta.json for clip i, including MANO offset, side, etc.
        """
        if self._clip_meta is None:
            self._clip_meta = json.load(open(self.root / f"{self.split}_meta.json"))
        return self._clip_meta[i]

    def __getitem__(self, k):
        import torch
        i = int(self.clips[k])                                 # clip index in the split
        a, b = int(self.off[i]), int(self.off[i + 1])
        s = window_start(b - a, int(self.grasp[i]), int(self.release[i]), self.L, self.train)
        x = self.feats[a:b][s:s + self.L].astype(np.float32)
        if self.normalise:
            x = (x - self.mean) / self.std
        n = len(x)
        out = np.zeros((self.L, x.shape[1]), np.float32); out[:n] = x       # pad to L frames
        mask = np.zeros(self.L, np.float32); mask[:n] = 1
        o = int(self.obj_id[i])
        return {"x": torch.from_numpy(out), "mask": torch.from_numpy(mask),
                "direction": torch.tensor(int(self.direction[i])), "side": torch.tensor(int(self.side[i])),
                "betas": torch.from_numpy(self.betas[i]), "obj_points": torch.from_numpy(self.obj_pc[o]),
                "obj_bps": torch.from_numpy(self.obj_bps[o]), "obj_radius": torch.tensor(float(self.obj_radius[o])),
                "clip": i, "start_frame": s}

    def denormalise(self, x):
        """
        Convert from normalzied output to real units
        """
        if hasattr(x, "device"):        # If torch tensor -> move to same device
            return x * torch.as_tensor(self.std, device=x.device) + torch.as_tensor(self.mean, device=x.device)
        return x * self.std + self.mean


COND_KEYS = ("direction", "side", "betas", "obj_points", "obj_bps", "obj_radius")


def to_device(batch, device):
    """Move the tensors of a batch to the GPU (or CPU). leaves plain numbers alone."""
    return {k: (v.to(device, non_blocking=True) if hasattr(v, "to") else v) for k, v in batch.items()}