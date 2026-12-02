"""PyTorch dataset for joint human / robot / object handover motion (output of preprocess.py).

Each item is a fixed-length window x [L, 204] (normalised) + padding mask + conditions:
  direction   0 = human->robot (as recorded), 1 = robot->human (stage-8 role swap if the dataset has it, else time-reversed)
  side        0 right / 1 left human hand
  obj_id, obj_points [1024, 6] (object-frame surface points + normals), betas [10]
  phase       per-frame label 0 reach, 1 giver holds, 2 both hold, 3 receiver holds (in the window's own time order)
Windows: sequences longer than L are cropped so the window always contains the hand-over (grasp .. release);
shorter ones are zero-padded at the end (mask = 0).
Reversal (R->H): time is flipped; in the reversed clip the robot is the giver and the human the receiver.
The canonical frame keeps x = human -> robot, so `direction` alone tells the model who gives.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

USABLE = ("GOOD", "FIXABLE")


class HandoverDataset(Dataset):
    def __init__(self, root, split="train", L=160, quality=USABLE, reverse="random", train=True, normalise=True):
        """reverse: 'none' (H->R only), 'all' (R->H only), 'random' (50/50, training), 'both' (each clip twice)."""
        root = Path(root)
        z = np.load(root / f"{split}.npz")
        self.feats, self.off = z["feats"], z["offsets"]
        keep = np.isin(z["quality"], list(quality)) if quality else np.ones(len(z["seq"]), bool)
        self.idx = np.where(keep)[0]
        self.side, self.obj_id, self.betas = z["side"], z["obj_id"], z["betas"]
        self.grasp, self.h_on, self.release, self.seq = z["grasp"], z["h_on"], z["release"], z["seq"]
        # datasets built with ROLE_SWAP store a per-clip direction (R->H clips are real forward-time role swaps):
        # then nothing is time-reversed and every clip is used once with its own direction
        self.dirs = z["direction"] if "direction" in z else None
        self.src_seq = z["src_seq"] if "src_seq" in z else z["seq"]
        o = np.load(root / "objects.npz")
        self.obj_pc = np.concatenate([o["points"], o["normals"]], -1).astype(np.float32)
        self.obj_bps = o["bps"].astype(np.float32) if "bps" in o else None
        self.obj_radius = o["radius"].astype(np.float32) if "radius" in o else None
        n = np.load(root / "norm.npz"); self.mean, self.std = n["mean"], n["std"]
        self.meta = json.load(open(root / "meta.json"))
        self.L, self.reverse, self.train, self.normalise = L, reverse, train, normalise
        if self.dirs is not None:
            self.items = [(i, int(self.dirs[i])) for i in self.idx]
        else:
            self.items = [(i, r) for i in self.idx for r in ((0, 1) if reverse == "both" else (None,))]

    def __len__(self):
        return len(self.items)

    def _window(self, T, g, h_on, rel):
        if T <= self.L:
            return 0
        lo, hi = max(0, min(T, rel + 5) - self.L), min(max(0, g - 10), T - self.L)  # keep [g-10, rel+5)
        if lo > hi:
            lo = hi = max(0, min(T - self.L, g - self.L // 2))
        return int(np.random.randint(lo, hi + 1)) if self.train else (lo + hi) // 2

    def __getitem__(self, k):
        i, rev = self.items[k]
        a, b = self.off[i], self.off[i + 1]; T = b - a
        g, h_on, rel = int(self.grasp[i]), int(self.h_on[i]), int(self.release[i])
        x = self.feats[a:b].copy()
        ph = np.zeros(T, np.int64); ph[h_on:g] = 1; ph[g:rel] = 2; ph[rel:] = 3
        s = self._window(T, g, h_on, rel); x, ph = x[s:s + self.L], ph[s:s + self.L]
        if rev is None:
            rev = {"none": 0, "all": 1}.get(self.reverse, int(np.random.rand() < 0.5) if self.train else 0)
        flip = rev and self.dirs is None
        if flip:  # legacy R->H: play the recorded clip backwards; phases become reach(robot) .. receiver(human)
            x, ph = x[::-1].copy(), ph[::-1].copy()
        n = len(x)
        if self.normalise:
            x = (x - self.mean) / self.std
        out = np.zeros((self.L, x.shape[1]), np.float32); out[:n] = x
        mask = np.zeros(self.L, np.float32); mask[:n] = 1
        phase = np.full(self.L, -1, np.int64); phase[:n] = ph
        return {"x": torch.from_numpy(out), "mask": torch.from_numpy(mask), "phase": torch.from_numpy(phase),
                "direction": torch.tensor(rev, dtype=torch.long), "side": torch.tensor(int(self.side[i])),
                "obj_id": torch.tensor(int(self.obj_id[i])), "obj_points": torch.from_numpy(self.obj_pc[self.obj_id[i]]),
                **({"obj_bps": torch.from_numpy(self.obj_bps[self.obj_id[i]]),
                    "obj_radius": torch.tensor(self.obj_radius[self.obj_id[i]])} if self.obj_bps is not None else {}),
                "betas": torch.from_numpy(self.betas[i]), "seq": str(self.seq[i]), "start": s,
                "reversed": torch.tensor(int(flip)), "clip": torch.tensor(int(i))}

    def denormalise(self, x):
        return x * torch.as_tensor(self.std, device=x.device) + torch.as_tensor(self.mean, device=x.device)


if __name__ == "__main__":  # smoke test: python dataset.py <data_dir>
    import sys
    from torch.utils.data import DataLoader
    for sp in ("train", "val", "test"):
        ds = HandoverDataset(sys.argv[1], sp, train=sp == "train", reverse="random" if sp == "train" else "both")
        b = next(iter(DataLoader(ds, batch_size=32, shuffle=sp == "train", num_workers=2)))
        print(f"{sp}: {len(ds)} items | x {tuple(b['x'].shape)} mask mean {b['mask'].mean():.2f} | "
              f"dir {b['direction'].float().mean():.2f} | x mean {b['x'][b['mask'] > 0].mean():.3f} std {b['x'][b['mask'] > 0].std():.3f} "
              f"| phases {torch.bincount(b['phase'][b['phase'] >= 0]).tolist()}")
