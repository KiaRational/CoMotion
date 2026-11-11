"""Build the diffusion-model dataset from the refined DexH2R tracks.

Per sequence, every frame is expressed in a CANONICAL handover frame C:
  origin = object position at the robot grasp frame g (the handover point)
  z      = world up (gravity)
  x      = horizontal direction from the human wrist to the robot palm at frame g (giver -> receiver)
so the model never has to learn where the table/robot is in the room, and H->R / R->H share one frame.

Per-frame feature vector (D = 204), all in C:
  human  root joint pos 3 | global orient 6D 6 | 15 finger rotations 6D 90 | 21 joints (16 + 5 tips) 63   = 162
  robot  palm pos 3 | palm orient 6D 6 | 22 finger joint angles (WRJ2/WRJ1 dropped: always 0)          =  31
  object pos 3 | orient 6D 6                                                                             =   9
  contact human-object, robot-object (signed distance < 5 mm; 0/1)                                       =   2
Per sequence: side (0 right / 1 left), betas[10] (sequence mean), object id, phase marks (h_on, g, release),
quality class/reasons, split, canonical transform (to map back to the world), T.
Per object: 1024 surface points + normals in the object frame (condition for the model).

Output: <out>/{train,val,test}.npz  (ragged: feats [sum T, D] + offsets), objects.npz, meta.json
usage (cwd DexH2R/GraspAndMotionet, dexviz env):
  python preprocess.py <refined_root> <obj_dir> <mano_np_dir> <quality.csv> <dataset_split.json> <out_dir>
"""
import csv, json, sys
from pathlib import Path
import numpy as np, open3d as o3d, torch, trimesh
from scipy.spatial.transform import Rotation as Rot

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
import mano  # noqa: E402

root, obj_dir, mano_dir, qcsv, split_f, out = map(Path, sys.argv[1:7])
out.mkdir(parents=True, exist_ok=True)
NPTS, CONTACT = 1024, 0.005
TIPS = [745, 317, 444, 556, 673]
LAYOUT = {"h_root": (0, 3), "h_rot": (3, 9), "h_pose": (9, 99), "h_joints": (99, 162), "r_pos": (162, 165),
          "r_rot": (165, 171), "r_joints": (171, 193), "o_pos": (193, 196), "o_rot": (196, 202), "contact": (202, 204)}
D = 204
models = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                       flat_hand_mean=True) for s in ("left", "right")}
quality = {r["seq"]: r for r in csv.DictReader(open(qcsv))}
sp = json.load(open(split_f))
TRs, TRo, TEs, TEo = set(sp["train_sub_names"]), set(sp["train_obj"]), set(sp["test_sub_names"]), set(sp["test_obj"])
objects = sorted(sp["all_obj"]); OID = {o: i for i, o in enumerate(objects)}


def split_of(s, o):
    if s in TRs and o in TRo:
        return "train"
    return "val" if (s not in TEs and o not in TEo) else "test"


def rot6d(R):  # [...,3,3] -> [...,6] first two columns (Zhou et al.)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


# ---- object assets
pts_all, nrm_all, scenes = [], [], {}
for o in objects:
    m = trimesh.load(obj_dir / f"{o}.obj", force="mesh")
    p, fid = trimesh.sample.sample_surface(m, NPTS, seed=0)
    pts_all.append(p); nrm_all.append(m.face_normals[fid])
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    scenes[o] = rc
np.savez_compressed(out / "objects.npz", names=np.array(objects), points=np.array(pts_all, np.float32),
                    normals=np.array(nrm_all, np.float32))


def sdist(rc, P, op):  # P [T,N,3] world -> min signed distance per frame
    loc = np.einsum("tji,tnj->tni", op[:, :3, :3], P - op[:, None, :3, 3])
    T, N = loc.shape[:2]
    return rc.compute_signed_distance(o3d.core.Tensor(loc.reshape(-1, 3).astype(np.float32)), nsamples=3).numpy().reshape(T, N).min(1)


sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
hand = get_e3m5_handmodel("cpu")

buckets = {k: {"feats": [], "meta": []} for k in ("train", "val", "test")}
up_checks = []
for qp in sorted(root.glob("*/*/*/qpos.pt")):
    seq = qp.parent; s = "/".join(seq.parts[-3:]); subj, o, idx = s.split("/")
    if s not in quality:
        continue
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    q = torch.load(seq / "qpos.pt", weights_only=False).float()
    mp = torch.load(seq / f"{side}_mano.pt", weights_only=False).float()
    op = torch.load(seq / "obj_pose.pt", weights_only=False).float().numpy().astype(np.float64)
    g = int((seq / "motion_info.yaml").read_text().split(":")[1]); T = len(op)
    betas = mp[:, 51:].mean(0, keepdim=True)
    with torch.no_grad():
        mo = models[side](betas=betas.expand(T, -1), global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    hv = mo.vertices.numpy().astype(np.float64)
    J = np.concatenate([mo.joints.numpy(), hv[:, TIPS]], 1).astype(np.float64)  # [T,21,3]
    rv = np.concatenate([v.cpu().numpy()[:, ::3] for v in lv], 1).astype(np.float64)
    dH, dR = sdist(scenes[o], hv, op), sdist(scenes[o], rv, op)

    # ---- canonical frame
    gi = min(g, T - 1)
    origin = op[gi, :3, 3].copy()
    x = q[gi, :3].numpy() - J[gi, 0]; x[2] = 0.0; x /= np.linalg.norm(x) + 1e-9
    z = np.array([0.0, 0.0, 1.0]); y = np.cross(z, x)
    RC = np.stack([x, y, z])  # world -> C (rows)
    toC = lambda P: (P - origin) @ RC.T  # noqa: E731
    up_checks.append(float(J[:, 0, 2].mean() - op[:, 2, 3].mean()))

    Rg = Rot.from_rotvec(mp[:, 3:6].numpy()).as_matrix()
    Rp = Rot.from_rotvec(mp[:, 6:51].numpy().reshape(-1, 3)).as_matrix().reshape(T, 15, 3, 3)
    Rr = Rot.from_rotvec(q[:, 3:6].numpy()).as_matrix()
    f = np.zeros((T, D), np.float32)
    f[:, 0:3] = toC(J[:, 0]); f[:, 3:9] = rot6d(RC @ Rg); f[:, 9:99] = rot6d(Rp).reshape(T, 90)
    f[:, 99:162] = toC(J).reshape(T, 63)
    f[:, 162:165] = toC(q[:, :3].numpy()); f[:, 165:171] = rot6d(RC @ Rr); f[:, 171:193] = q[:, 8:30].numpy()
    f[:, 193:196] = toC(op[:, :3, 3]); f[:, 196:202] = rot6d(RC @ op[:, :3, :3])
    f[:, 202] = dH < CONTACT; f[:, 203] = dR < CONTACT

    c = dH < 0.02
    h_on = int(np.argmax(c)) if c.any() else 0
    aft = np.where(~c[g:])[0]; rel = int(g + aft[0]) if len(aft) else T
    Q = quality[s]
    sp_ = split_of(int(subj), o)
    buckets[sp_]["feats"].append(f)
    buckets[sp_]["meta"].append({"seq": s, "T": T, "side": side, "obj": o, "obj_id": OID[o], "subject": int(subj),
                                 "grasp": g, "h_on": h_on, "release": rel, "quality": Q["class"], "reasons": Q["reasons"],
                                 "betas": betas[0].numpy().round(5).tolist(), "origin": origin.tolist(), "R_world_to_C": RC.tolist(),
                                 # MANO rotates about the root joint, so root_world = J0(betas) + transl
                                 "mano_J0": (mo.joints[0, 0].numpy() - mp[0, :3].numpy()).tolist()})

for k, b in buckets.items():
    if not b["feats"]:
        continue
    lens = np.array([len(x) for x in b["feats"]])
    np.savez_compressed(out / f"{k}.npz", feats=np.concatenate(b["feats"]), offsets=np.r_[0, np.cumsum(lens)],
                        side=np.array([m["side"] == "left" for m in b["meta"]], np.int8),
                        obj_id=np.array([m["obj_id"] for m in b["meta"]]), betas=np.array([m["betas"] for m in b["meta"]], np.float32),
                        grasp=np.array([m["grasp"] for m in b["meta"]]), h_on=np.array([m["h_on"] for m in b["meta"]]),
                        release=np.array([m["release"] for m in b["meta"]]),
                        quality=np.array([m["quality"] for m in b["meta"]]), seq=np.array([m["seq"] for m in b["meta"]]))
    json.dump(b["meta"], open(out / f"{k}_meta.json", "w"))
    print(f"{k}: {len(lens)} seqs, {lens.sum()} frames, quality {dict(zip(*np.unique([m['quality'] for m in b['meta']], return_counts=True)))}")

# normalisation from usable training data (reversal does not change per-frame statistics)
tr = buckets["train"]
use = [f for f, m in zip(tr["feats"], tr["meta"]) if m["quality"] != "BAD"]
allf = np.concatenate(use)
mean, std = allf.mean(0), allf.std(0)
std[202:] = 1.0; mean[202:] = 0.0  # contacts stay 0/1
std = np.maximum(std, 1e-3)
np.savez(out / "norm.npz", mean=mean.astype(np.float32), std=std.astype(np.float32))
json.dump({"D": D, "layout": LAYOUT, "fps": 15, "contact_m": CONTACT, "objects": objects, "tips": TIPS,
           "frame": "origin=object@grasp, z=up, x=human wrist->robot palm (horizontal) at grasp",
           "up_check_wrist_minus_object_height_m": {"median": float(np.median(up_checks))}},
          open(out / "meta.json", "w"), indent=1)
print("up check (wrist z - object z, median m):", np.median(up_checks))
print("feature std (min/median/max):", std[:202].min(), np.median(std[:202]), std[:202].max())
