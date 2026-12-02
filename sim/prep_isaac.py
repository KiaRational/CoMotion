"""Prepare generated hand-overs for the Isaac Sim transfer test (runs in the dexviz venv, cwd = DexH2R/GraspAndMotionet).

Writes to <out>/:
  shadow_rh.urdf            the right Shadow hand alone, rooted at rh_forearm (the frame of qpos[:6]); wrist joints fixed
                            at 0 (as in the data), forearm / wrist / cable without geometry; absolute mesh paths
  clips/<name>.npz          per clip: obj_pose [T,4,4], qpos [T,30], joint_names [24] (order of qpos[6:]),
                            sph [T,S,3] human collision-sphere centres (MANO vertices moved inwards by the radius),
                            mano_v [T,778,3] + mano_f (visual), obj (mesh name), direction, fps
  clips.json                the list
usage: python prep_isaac.py <out> <role_swap object_model dir> <mano_np_dir> name=<sample dir> ...
"""
import json, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, torch, trimesh

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

out, obj_dir, mano_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
(out / "clips").mkdir(parents=True, exist_ok=True)
R_SPH, N_SPH, FPS = 0.005, 220, 15

# ---------------------------------------------------------------- Shadow URDF (right hand only)
desc = Path("assets/shadow_asserts/bi_shadow_hand_config/shadow_description")
root = ET.parse(desc / "bimanual_srhand_ur.urdf").getroot()
links = {l.get("name"): l for l in root.findall("link")}
joints = root.findall("joint")
children = {}
for j in joints:
    children.setdefault(j.find("parent").get("link"), []).append(j)
keep_l, keep_j, stack = ["rh_forearm"], [], ["rh_forearm"]
while stack:
    p = stack.pop()
    for j in children.get(p, []):
        c = j.find("child").get("link")
        keep_j.append(j); keep_l.append(c); stack.append(c)
new = ET.Element("robot", name="shadow_rh")
for n in keep_l:
    l = links[n]
    if n in ("rh_forearm", "rh_wrist") or any("${" in (m.get("filename") or "") for m in l.iter("mesh")):
        for tag in ("visual", "collision"):                 # not part of the generated geometry
            for e in l.findall(tag):
                l.remove(e)
    for m in l.iter("mesh"):
        m.set("filename", re.sub(r"^package://sr_description", str((desc / "sr_description").resolve()), m.get("filename")))
    new.append(l)
for j in keep_j:
    if j.get("name") in ("rh_WRJ1", "rh_WRJ2"):
        j.set("type", "fixed")
        for t in ("axis", "limit", "dynamics", "mimic"):
            for e in j.findall(t):
                j.remove(e)
    new.append(j)
ET.ElementTree(new).write(out / "shadow_rh.urdf")
hand = get_e3m5_handmodel("cpu")
jnames = hand.robot.get_joint_parameter_names()
print("joints", len(jnames), jnames[:4], "...", flush=True)

# ---------------------------------------------------------------- clips
models = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                       flat_hand_mean=True) for s in ("left", "right")}
tmpl = models["right"].v_template.numpy()
# farthest point sampling of MANO vertices (same topology both sides)
sel = [int(np.argmin(tmpl[:, 1]))]
d = np.linalg.norm(tmpl - tmpl[sel[0]], axis=1)
for _ in range(N_SPH - 1):
    i = int(np.argmax(d)); sel.append(i); d = np.minimum(d, np.linalg.norm(tmpl - tmpl[i], axis=1))
sel = np.array(sel)
listing, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
for arg in sys.argv[4:]:
    name, sd = arg.split("=", 1); sd = Path(sd)
    side = "left" if (sd / "left_mano.pt").exists() else "right"
    mp = torch.load(sd / f"{side}_mano.pt", weights_only=False).float()
    q = torch.load(sd / "qpos.pt", weights_only=False).float().numpy()
    op = torch.load(sd / "obj_pose.pt", weights_only=False).float().numpy()
    info = json.load(open(sd / "sample_info.json"))
    with torch.no_grad():
        o = models[side](betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
    V = o.vertices.numpy(); F = np.asarray(models[side].faces, np.int64)
    nrm = np.stack([trimesh.Trimesh(v, F, process=False).vertex_normals[sel] for v in V])
    sph = V[:, sel] - nrm * R_SPH
    LK = ["rh_palm", "rh_ffdistal", "rh_mfdistal", "rh_thdistal", "rh_lfdistal"]
    with torch.no_grad():
        hand.update_kinematics(torch.tensor(q[:, :30]))
        lk = np.stack([(hand.current_status[n].get_matrix()[:, :3, 3] @ hand.global_rotation.transpose(1, 2)[0 if False else slice(None)].squeeze(0) if False else
                        torch.einsum("tij,tj->ti", hand.global_rotation, hand.current_status[n].get_matrix()[:, :3, 3]) + hand.global_translation).numpy() for n in LK], 1)
    feat = np.load(sd / "features.npy"); flags = (feat[:, 301:303] > 0.5).astype(np.float32)   # predicted holding flags (human, robot)
    obj = sd.parts[-2]
    assert (obj_dir / f"{obj}.obj").exists(), obj
    np.savez_compressed(out / "clips" / f"{name}.npz", obj_pose=op, qpos=q, joint_names=np.array(jnames), sph=sph.astype(np.float32), nrm=nrm.astype(np.float32), flags=flags, link_pos=lk.astype(np.float32), link_names=np.array(LK),
                        mano_v=V.astype(np.float32), mano_f=F, obj=obj, direction=info["direction"], fps=FPS, r_sph=R_SPH,
                        src=str(sd))
    listing.append({"name": name, "obj": obj, "mesh": str((obj_dir / f"{obj}.obj").resolve()), "direction": info["direction"],
                    "T": len(op), "src": str(sd)})
    lo, hi = np.minimum(lo, op[:, :3, 3].min(0)), np.maximum(hi, op[:, :3, 3].max(0))
json.dump(listing, open(out / "clips.json", "w"), indent=1)
print(f"{len(listing)} clips; object position range lo {lo.round(3)} hi {hi.round(3)}", flush=True)
# which axis is up: the object starts / ends at rest heights; print a few frames
print("example obj pos first/last:", op[0, :3, 3].round(3), op[-1, :3, 3].round(3), "wrist", o.joints[0, 0].numpy().round(3))
