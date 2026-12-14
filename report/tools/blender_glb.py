"""Animated GLB of a handover sequence exported by export_seq.py (view in any glTF viewer, e.g. https://gltf-viewer.donmccurdy.com).
  human (MANO) + robot (Shadow): one shape key per frame (per-frame vertices), weights keyed one-hot -> morph-target animation
  object: rigid, keyed world transform per frame;  table: a static plane under the object
usage: blender -b --factory-startup -P blender_glb.py -- <seq.npz> <out.glb> [--fps 15] [--step 1]
"""
import argparse, sys
import bpy
import numpy as np
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--fps", type=int, default=15); ap.add_argument("--step", type=int, default=1)
ap.add_argument("--flipbook", type=int, default=0, help="1: one mesh per frame shown by scale keys (node animation only; PowerPoint ignores morph targets)")
ap.add_argument("--robot_ratio", type=float, default=0.25, help="flipbook: decimate the robot mesh to this fraction of faces")
a = ap.parse_args(argv)
D = np.load(a.npz)
frames = list(range(0, D["obj_pose"].shape[0], a.step))
print("frames", len(frames), "mano_v", D["mano_v"].shape, "robot_v", D["robot_v"].shape, "obj_v", D["obj_v"].shape, flush=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = a.fps; sc.frame_start = 0; sc.frame_end = len(frames) - 1


def material(name, color, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1); p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    return m


def mesh(name, v, f, mat):
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], f.tolist()); me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); me.materials.append(mat)
    return ob


def morph_anim(ob, V):
    """V [T,N,3]: base = frame 0, one shape key per later frame, weight 1 only on its own frame"""
    ob.shape_key_add(name="base")
    keys = []
    for i, fi in enumerate(frames[1:], 1):
        k = ob.shape_key_add(name=f"f{i:03d}", from_mix=False)
        k.data.foreach_set("co", V[fi].astype(np.float32).ravel()); keys.append(k)
    for i, k in enumerate(keys, 1):
        for t in {i - 1, i, i + 1}:
            if 0 <= t < len(frames):
                k.value = 1.0 if t == i else 0.0; k.keyframe_insert("value", frame=t)


skin = material("skin", (0.80, 0.55, 0.42), 0.55)
robot_m = material("robot", (0.55, 0.57, 0.60), 0.3, 0.6)
def flipbook(name, V, F, mat, ratio=1.0):
    """one mesh per frame; scale 1 on its own frame, 0 elsewhere (CONSTANT keys -> STEP in glTF)"""
    for i, fi in enumerate(frames):
        ob = mesh(f"{name}_{i:03d}", V[fi], F, mat)
        if ratio < 1:
            ob.modifiers.new("dec", "DECIMATE").ratio = ratio
        for t in (i - 1, i, i + 1):
            if 0 <= t < len(frames):
                ob.scale = (1, 1, 1) if t == i else (0, 0, 0); ob.keyframe_insert("scale", frame=t)
        for fc in ob.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


if a.flipbook:
    flipbook("human_MANO", D["mano_v"], D["mano_f"], skin)
    flipbook("robot_Shadow", D["robot_v"], D["robot_f"], robot_m, a.robot_ratio)
else:
    human = mesh("human_MANO", D["mano_v"][frames[0]], D["mano_f"], skin); morph_anim(human, D["mano_v"])
    robot = mesh("robot_Shadow", D["robot_v"][frames[0]], D["robot_f"], robot_m); morph_anim(robot, D["robot_v"])

if "obj_pcd_rgb" in D:
    rgb = D["obj_pcd_rgb"][0, :, :3].reshape(-1, 3).astype(np.float32) / 255.0
    col = tuple(float(c) for c in np.clip(np.median(rgb, 0) ** 2.2 * 1.3, 0, 1))
else:
    col = (0.2, 0.45, 0.8)
obj = mesh("object", D["obj_v"], D["obj_f"], material("object", col, 0.3))
for i, fi in enumerate(frames):
    obj.matrix_world = Matrix(D["obj_pose"][fi].astype(float).tolist())
    obj.keyframe_insert("location", frame=i); obj.rotation_mode = "QUATERNION"
    obj.keyframe_insert("rotation_quaternion", frame=i)

P0 = D["obj_pose"][0]
z = float((D["obj_v"] @ P0[:3, :3].T + P0[:3, 3])[:, 2].min())
c = D["obj_v"].mean(0) @ P0[:3, :3].T + P0[:3, 3]
bpy.ops.mesh.primitive_plane_add(size=1.2, location=(float(c[0]), float(c[1]), z - 0.001))
bpy.context.active_object.name = "table"; bpy.context.active_object.data.materials.append(material("table", (0.35, 0.3, 0.26), 0.8))

bpy.ops.export_scene.gltf(filepath=a.out, export_format="GLB", export_animations=True, export_morph=True,
                          export_morph_normal=False, export_apply=bool(a.flipbook), export_force_sampling=not a.flipbook, export_animation_mode="SCENE")
print("saved", a.out, flush=True)

# merge every animation into ONE clip (viewers play one animation at a time): concatenate samplers + channels
import json, struct
raw = open(a.out, "rb").read()
jl = struct.unpack_from("<I", raw, 12)[0]
G = json.loads(raw[20:20 + jl])
rest = raw[20 + jl:]
if len(G.get("animations", [])) > 1:
    samplers, channels = [], []
    for an in G["animations"]:
        off = len(samplers); samplers += an["samplers"]
        channels += [{**c, "sampler": c["sampler"] + off} for c in an["channels"]]
    for c in channels:  # visibility (scale) switches: hard cut, no shrinking between frames
        if c["target"]["path"] == "scale":
            samplers[c["sampler"]]["interpolation"] = "STEP"
    G["animations"] = [{"name": "handover", "samplers": samplers, "channels": channels}]
    js = json.dumps(G, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + len(rest)) + struct.pack("<II", len(js), 0x4E4F534A) + js + rest
    open(a.out, "wb").write(out)
print("animations:", [x["name"] for x in G["animations"]], flush=True)
