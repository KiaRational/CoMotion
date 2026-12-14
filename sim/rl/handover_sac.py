"""Human -> robot hand-over learned with SAC in Isaac Sim 6.2 / Isaac Lab 3.0 (physically simulated).

Scene per world (as in sim/handover_isaac.py, replicated over --num_envs parallel worlds):
  human   scripted: ~220 collision spheres on the MANO surface follow the motion (recorded or generated); while the human
          holds (and before the object is first lifted) the object is carried with it (attached)
  object  free rigid body (gravity, 0.15 kg, friction 1, convex decomposition) as soon as the human lets go
  robot   right Shadow hand (URDF), floating; the policy outputs a residual on the motion's robot reference:
          wrist pose residual (+-3 cm, +-0.25 rad; the wrist is driven) and 22 finger PD targets (+-0.4 rad, torque limited)
Reward: object tracking of the reference (dominant), wrist / joint tracking, fingertip placement on the object (object
frame) while the reference robot holds, action rate, termination penalty, end bonus. Curriculum: an object assist
(velocity blending towards the reference, only while the object is free) fades 1 -> 0 over the first --assist_frac of
training; the termination thresholds tighten 3x -> 1x with it.
Termination (object free only): position error > 10 cm or orientation error > 0.5 rad (x the curriculum scale).
Evaluation (--eval <ckpt>): no assist, deterministic policy, every world starts at frame 0:
  success = reaches the end + 1 s hold without termination, final error < 5 cm and < 30 deg (Isaac transfer criterion)
SAC: own vectorised implementation (GPU replay, twin critics with LayerNorm, auto entropy, running obs normalisation).

usage (GPU job): /scratch/kghasemz/isaaclab/v6/run.sh handover_sac.py --clip <npz> --urdf <shadow_rh.urdf> --mesh <obj>
                 --out <dir> [--iters N] [--eval <ckpt> [--video]]
"""
import argparse, json, math, os, time

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--clip", required=True); ap.add_argument("--urdf", required=True); ap.add_argument("--mesh", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--num_envs", type=int, default=256); ap.add_argument("--spacing", type=float, default=2.0)
ap.add_argument("--dt", type=float, default=1 / 150); ap.add_argument("--mass", type=float, default=0.15)
ap.add_argument("--friction", type=float, default=1.0); ap.add_argument("--stiffness", type=float, default=3.0)
ap.add_argument("--damping", type=float, default=0.1); ap.add_argument("--effort", type=float, default=2.0)
ap.add_argument("--hold_end", type=float, default=1.0)
ap.add_argument("--iters", type=int, default=40000); ap.add_argument("--updates", type=int, default=8)
ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--buffer", type=int, default=1_500_000)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--tau", type=float, default=0.005); ap.add_argument("--alpha0", type=float, default=0.05)
ap.add_argument("--warmup", type=int, default=50, help="iterations collected before updates start")
ap.add_argument("--assist_frac", type=float, default=0.5); ap.add_argument("--rand_start", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--save_every", type=int, default=2000)
ap.add_argument("--eval", default=None); ap.add_argument("--video", action="store_true")
ap.add_argument("--width", type=int, default=960); ap.add_argument("--height", type=int, default=720)
add_launcher_args(ap)
args = ap.parse_args()
if args.video:
    args.enable_cameras = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg  # noqa: E402

torch.manual_seed(args.seed); np.random.seed(args.seed)
name = os.path.basename(args.clip)[:-4]
C = np.load(args.clip, allow_pickle=False)
OP, Q, SPH, MV, MF = C["obj_pose"].astype(np.float64), C["qpos"].astype(np.float64), C["sph"], C["mano_v"], C["mano_f"]
JN = [str(j) for j in C["joint_names"]]
T, FPS, RS = len(OP), float(C["fps"]), float(C["r_sph"])
FLG = C["flags"].astype(np.float32)
LK = [str(x) for x in C["link_names"]]; LP = C["link_pos"].astype(np.float64)
TIPS = ["rh_ffdistal", "rh_mfdistal", "rh_thdistal", "rh_lfdistal"]
EVAL = args.eval is not None
NE = 1 if (EVAL and args.video) else args.num_envs


# ---------------------------------------------------------------- numpy rotation helpers (quaternion x, y, z, w)
def rotvec_to_mat(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True)[..., None]
    k = v / np.maximum(th[..., 0], 1e-12)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat_to_quat(R):
    R = np.asarray(R); q = np.zeros(R.shape[:-2] + (4,))
    t = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    w = np.sqrt(np.maximum(1 + t, 1e-12)) / 2
    x = np.sqrt(np.maximum(1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2], 0)) / 2
    y = np.sqrt(np.maximum(1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2], 0)) / 2
    z = np.sqrt(np.maximum(1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2], 0)) / 2
    q[..., 0] = np.copysign(x, R[..., 2, 1] - R[..., 1, 2]); q[..., 1] = np.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    q[..., 2] = np.copysign(z, R[..., 1, 0] - R[..., 0, 1]); q[..., 3] = w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_to_mat_np(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


# ---------------------------------------------------------------- torch rotation helpers (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a.unbind(-1); bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def qconj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def q_from_rotvec(v):
    th = v.norm(dim=-1, keepdim=True)
    k = v / th.clamp(min=1e-9)
    return torch.cat([k * torch.sin(th / 2), torch.cos(th / 2)], -1)


def rotvec_from_q(q):
    q = torch.where(q[..., 3:] < 0, -q, q)
    s = q[..., :3].norm(dim=-1, keepdim=True)
    th = 2 * torch.atan2(s, q[..., 3:])
    return q[..., :3] / s.clamp(min=1e-9) * th


def qslerp(q0, q1, u):
    d = (q0 * q1).sum(-1, keepdim=True); q1 = torch.where(d < 0, -q1, q1); d = d.abs().clamp(max=1.0)
    th = torch.acos(d); s = torch.sin(th)
    a = torch.where(s > 1e-6, torch.sin((1 - u) * th) / s.clamp(min=1e-9), 1 - u)
    b = torch.where(s > 1e-6, torch.sin(u * th) / s.clamp(min=1e-9), u)
    q = a * q0 + b * q1
    return q / q.norm(dim=-1, keepdim=True)


def rot_err(q0, q1):
    return 2 * torch.asin((qmul(q0, qconj(q1))[..., :3].norm(dim=-1)).clamp(max=1.0))


# ---------------------------------------------------------------- planned trajectories (as handover_isaac.py)
R_rot = rotvec_to_mat(Q[:, 3:6])
R_pos, R_q = Q[:, :3] - R_rot @ np.array([0.0, -0.010, 0.247]), mat_to_quat(R_rot)
O_pos, O_q = OP[:, :3, 3], mat_to_quat(OP[:, :3, :3])
moved = np.linalg.norm(O_pos - O_pos[0], axis=1) > 0.005
t_free = max(0, int(np.argmax(moved)) - 2) if moved.any() else 0
ATT = (np.arange(T) < t_free) | (FLG[:, 0] > 0.5)
n_end = int(round(args.hold_end * FPS))
TE = T + n_end                                   # frames incl. the final hold (last frame repeated)
ext = lambda a: np.concatenate([a, np.repeat(a[-1:], n_end, 0)], 0)  # noqa: E731
TIP_REF = LP[:, [LK.index(n) for n in TIPS]]
start_ok = np.nonzero(ATT[:-1])[0]               # random starts only where the object is carried by the human
release = int(np.nonzero(~ATT)[0][0]) if (~ATT).any() else T
print(f"[sac] {name}: T={T} (+{n_end} hold), object free from frame {t_free}, human releases at {release}, "
      f"robot holds {int(FLG[:, 1].sum())} frames, worlds {NE}", flush=True)


class Actor(nn.Module):
    def __init__(s, o, a):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(o, 512), nn.LayerNorm(512), nn.ELU(), nn.Linear(512, 512), nn.ELU(),
                              nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 2 * a))

    def forward(s, x, deterministic=False):
        mu, ls = s.net(x).chunk(2, -1); ls = ls.clamp(-5, 1)
        if deterministic:
            return torch.tanh(mu), None
        e = mu + ls.exp() * torch.randn_like(mu); a = torch.tanh(e)
        lp = (-0.5 * ((e - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
        lp = lp - (2 * (math.log(2) - e - nn.functional.softplus(-2 * e))).sum(-1)
        return a, lp


class Critic(nn.Module):
    def __init__(s, o, a):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(o + a, 512), nn.LayerNorm(512), nn.ELU(), nn.Linear(512, 512),  # noqa: E731
                                   nn.LayerNorm(512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 1))
        s.q1, s.q2 = mk(), mk()

    def forward(s, x, a):
        xa = torch.cat([x, a], -1)
        return s.q1(xa).squeeze(-1), s.q2(xa).squeeze(-1)


class Norm:
    def __init__(s, n, dev):
        s.m = torch.zeros(n, device=dev); s.v = torch.ones(n, device=dev); s.c = 1e-4

    def update(s, x):
        b = x.shape[0]; bm = x.mean(0); bv = x.var(0, unbiased=False); d = bm - s.m; tot = s.c + b
        s.m = s.m + d * b / tot; s.v = (s.v * s.c + bv * b + d ** 2 * s.c * b / tot) / tot; s.c = tot

    def __call__(s, x):
        return ((x - s.m) / s.v.clamp(min=1e-6).sqrt()).clamp(-10, 10)


def mesh_prim(stage, path, V, F, color):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(V, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F))); m.CreateFaceVertexIndicesAttr(Vt.IntArray(F.reshape(-1).tolist()))
    m.CreateDisplayColorAttr([Gf.Vec3f(*color)]); m.CreateSubdivisionSchemeAttr("none")
    return m


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device, gravity=(0.0, 0.0, -9.81))
    os.makedirs(args.out, exist_ok=True)
    with launch_simulation(sim_cfg, args):
        global Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
        sim = sim_utils.SimulationContext(sim_cfg)
        stage = sim_utils.get_current_stage()
        dev = sim.device
        sim_utils.DomeLightCfg(intensity=1500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=1500.0))
        floor_z = float(min(O_pos[:, 2].min(), SPH[..., 2].min())) - 0.6
        sim_utils.GroundPlaneCfg(color=(0.25, 0.25, 0.27)).func("/World/ground", sim_utils.GroundPlaneCfg(color=(0.25, 0.25, 0.27)),
                                                                translation=(0, 0, floor_z))
        mat = UsdShade.Material.Define(stage, "/World/PhysMat")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(args.friction); pm.CreateDynamicFrictionAttr(args.friction); pm.CreateRestitutionAttr(0.0)
        bind = lambda prim: UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")  # noqa: E731

        # world origins on a grid (x, y); every planned position is shifted by its world origin
        side = int(math.ceil(math.sqrt(NE)))
        org = np.array([[(i % side) * args.spacing, (i // side) * args.spacing, 0.0] for i in range(NE)])
        ORG = torch.tensor(org, dtype=torch.float32, device=dev)

        # ---- world 0 built with USD, then copied (Sdf.CopySpec) to the other worlds
        import trimesh
        om = trimesh.load(args.mesh, force="mesh")
        Rw = quat_to_mat_np(O_q[0]); vw = np.asarray(om.vertices) @ Rw.T + O_pos[0]
        top = float(vw[:, 2].min()); cx, cy = (float(v) for v in vw[:, :2].mean(0))
        UsdGeom.Xform.Define(stage, "/World/envs")
        e0 = "/World/envs/env_0000"
        UsdGeom.Xform.Define(stage, e0)
        ox = UsdGeom.Xform.Define(stage, f"{e0}/Object")
        ox.AddTranslateOp().Set(Gf.Vec3d(*O_pos[0])); ox.AddOrientOp().Set(Gf.Quatf(float(O_q[0, 3]), *[float(v) for v in O_q[0, :3]]))
        om_p = mesh_prim(stage, f"{e0}/Object/mesh", om.vertices, np.asarray(om.faces), (0.95, 0.55, 0.1))
        UsdPhysics.RigidBodyAPI.Apply(ox.GetPrim()); UsdPhysics.MassAPI.Apply(ox.GetPrim()).CreateMassAttr(args.mass)
        UsdPhysics.CollisionAPI.Apply(om_p.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(om_p.GetPrim()).CreateApproximationAttr("convexDecomposition")
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(om_p.GetPrim()).CreateMaxConvexHullsAttr(32)
        bind(om_p.GetPrim())
        tb = UsdGeom.Cube.Define(stage, f"{e0}/Table"); tb.CreateSizeAttr(1.0)
        tb.AddTranslateOp().Set(Gf.Vec3d(cx, cy, top - 0.025)); tb.AddScaleOp().Set(Gf.Vec3f(0.5, 0.5, 0.05))
        tb.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.45, 0.35)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim()); bind(tb.GetPrim())
        UsdGeom.Xform.Define(stage, f"{e0}/Human")
        S = SPH.shape[1]
        for k in range(S):
            s = UsdGeom.Sphere.Define(stage, f"{e0}/Human/s_{k:03d}")
            s.CreateRadiusAttr(RS); s.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in SPH[0, k]]))
            pr = s.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(pr); UsdPhysics.CollisionAPI.Apply(pr); UsdPhysics.MassAPI.Apply(pr).CreateMassAttr(0.05)
            PhysxSchema.PhysxRigidBodyAPI.Apply(pr).CreateDisableGravityAttr(True)
            bind(pr); UsdGeom.Imageable(pr).MakeInvisible()
        layer = stage.GetRootLayer()
        t0 = time.time()
        with Sdf.ChangeBlock():
            for i in range(1, NE):
                Sdf.CopySpec(layer, Sdf.Path(e0), layer, Sdf.Path(f"/World/envs/env_{i:04d}"))
        for i in range(NE):
            x = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/envs/env_{i:04d}"))
            x.ClearXformOpOrder(); x.AddTranslateOp().Set(Gf.Vec3d(*org[i]))
        print(f"[sac] built {NE} worlds in {time.time() - t0:.1f}s", flush=True)
        cg = UsdPhysics.CollisionGroup.Define(stage, "/World/human_group")
        inc = cg.GetCollidersCollectionAPI().CreateIncludesRel()
        for i in range(NE):
            inc.AddTarget(f"/World/envs/env_{i:04d}/Human")
        cg.CreateFilteredGroupsRel().AddTarget("/World/human_group")
        obj = RigidObject(RigidObjectCfg(prim_path="/World/envs/env_.*/Object", spawn=None))
        human = RigidObject(RigidObjectCfg(prim_path="/World/envs/env_.*/Human/s_.*", spawn=None))
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_.*/Robot",
            spawn=sim_utils.UrdfFileCfg(
                asset_path=args.urdf, fix_base=False, merge_fixed_joints=True, self_collision=False,
                collision_type="Convex Hull",
                joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                    gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=args.stiffness, damping=args.damping)),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=1.0),
                articulation_props=PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                        solver_velocity_iteration_count=1),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(R_pos[0]), rot=tuple(R_q[0])),
            actuators={"fingers": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=args.stiffness, damping=args.damping,
                                                      effort_limit_sim=args.effort)},
        ))
        mano = None; cam = None
        if args.video:
            mano = mesh_prim(stage, "/World/HumanMesh", MV[0], MF, (0.87, 0.68, 0.58))
            from isaaclab.sensors import TiledCamera, TiledCameraCfg
            hc = SPH.mean((0, 1)); rc = R_pos.mean(0); c = (hc + rc) / 2 * 0.5 + O_pos.mean(0) * 0.5
            ax = rc - hc; ax[2] = 0; ax /= max(np.linalg.norm(ax), 1e-6)
            perp = np.array([-ax[1], ax[0], 0.0])
            eye = c + perp * 0.85 + np.array([0, 0, 0.35]); tgt = c
            f = tgt - eye; f /= np.linalg.norm(f); left = np.cross([0, 0, 1.0], f); left /= np.linalg.norm(left); up = np.cross(f, left)
            cq = mat_to_quat(np.stack([f, left, up], 1))
            cam = TiledCamera(TiledCameraCfg(
                prim_path="/World/Cam", height=args.height, width=args.width, data_types=["rgb"], update_period=0.0,
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.02, 20.0)),
                offset=TiledCameraCfg.OffsetCfg(pos=tuple(eye), rot=tuple(cq), convention="world")))
        sim.reset()

        # ---- index bookkeeping (views may order worlds by path: names are zero padded, so path order = world order)
        hp = [p for p in human.root_view.prim_paths]
        assert len(hp) == NE * S, (len(hp), NE, S)
        perm = np.array([int(p.split("env_")[1][:4]) * S + int(p.split("/s_")[1]) for p in hp])
        HPERM = torch.tensor(np.argsort(perm), device=dev)   # view index of (world, sphere) in world-major order
        HINV = torch.tensor(perm, device=dev)                 # world-major index of each view entry
        for view, nm in ((obj.root_view.prim_paths, "object"), (robot.root_view.prim_paths if hasattr(robot.root_view, "prim_paths") else None, "robot")):
            if view is not None:
                ids = [int(p.split("env_")[1][:4]) for p in view[:NE]]
                assert ids == list(range(NE)), f"{nm} view order {ids[:8]}"
        jn = list(robot.joint_names); bn = list(robot.body_names)
        JIDX = [JN.index(n) for n in jn]
        tip_ids = [bn.index(n) for n in TIPS]
        lim = robot.data.joint_pos_limits.torch[0].to(dev)
        NJ = len(jn); NA = 6 + NJ

        tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
        Rp, Rq, Jr = tt(ext(R_pos)), tt(ext(R_q)), tt(ext(Q[:, 6:][:, JIDX]))
        Sp, Op, Oq = tt(ext(SPH)), tt(ext(O_pos)), tt(ext(O_q))
        Fl, At = tt(ext(FLG)), torch.tensor(ext(ATT), device=dev)
        Tip = tt(ext(TIP_REF))
        # reference fingertips in the reference object frame
        TipO = qrot(qconj(Oq)[:, None].expand(-1, 4, -1), Tip - Op[:, None])
        START = torch.tensor(start_ok, device=dev)
        envs = torch.arange(NE, device=dev)

        # ---- state
        k = torch.zeros(NE, dtype=torch.long, device=dev)
        prev_a = torch.zeros(NE, NA, device=dev); cur_a = torch.zeros(NE, NA, device=dev)
        ep_ret = torch.zeros(NE, device=dev); ep_len = torch.zeros(NE, device=dev)
        max_pe = torch.zeros(NE, device=dev); max_re = torch.zeros(NE, device=dev)
        sub = max(1, round(1.0 / (FPS * args.dt))); dt = 1.0 / (FPS * sub)

        def frame_state(kk, u):
            """interpolated reference (world-shifted) between frames kk and kk+1 at fraction u"""
            k1 = (kk + 1).clamp(max=TE - 1); w = torch.full((NE, 1), float(u), device=dev)
            rp = Rp[kk] * (1 - w) + Rp[k1] * w + ORG
            rq = qslerp(Rq[kk], Rq[k1], w)
            jr = Jr[kk] * (1 - w) + Jr[k1] * w
            sp = Sp[kk] * (1 - w[:, :, None]) + Sp[k1] * w[:, :, None] + ORG[:, None]
            op = Op[kk] * (1 - w) + Op[k1] * w + ORG
            oq = qslerp(Oq[kk], Oq[k1], w)
            return rp, rq, jr, sp, op, oq

        def wrist_target(rp, rq, a):
            return rp + 0.03 * a[:, :3], qmul(q_from_rotvec(0.25 * a[:, 3:6]), rq)

        def write_all(kk, u0, u1, a_prev, a_new, ids=None, first=False, assist=0.0):
            rp0, rq0, jr0, sp0, op0, oq0 = frame_state(kk, u0)
            rp1, rq1, jr1, sp1, op1, oq1 = frame_state(kk, u1)
            a0 = a_prev + (a_new - a_prev) * u0; a1 = a_prev + (a_new - a_prev) * u1
            wp0, wq0 = wrist_target(rp0, rq0, a0); wp1, wq1 = wrist_target(rp1, rq1, a1)
            robot.write_root_link_pose_to_sim_index(root_pose=torch.cat([wp0, wq0], -1))
            robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat([(wp1 - wp0) / dt, rotvec_from_q(qmul(wq1, qconj(wq0))) / dt], -1))
            jt = torch.max(torch.min(jr1 + 0.4 * a1[:, 6:], lim[:, 1]), lim[:, 0])
            if first:
                robot.write_joint_position_to_sim_index(position=torch.max(torch.min(jr0, lim[:, 1]), lim[:, 0]))
                robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(NE, NJ, device=dev))
            robot.set_joint_position_target_index(target=jt)
            hpose = torch.cat([sp0.reshape(-1, 3), torch.tensor([0, 0, 0, 1.0], device=dev).expand(NE * S, 4)], -1)[HINV]
            hvel = torch.cat([((sp1 - sp0) / dt).reshape(-1, 3), torch.zeros(NE * S, 3, device=dev)], -1)[HINV]
            human.write_root_link_pose_to_sim_index(root_pose=hpose); human.write_root_link_velocity_to_sim_index(root_velocity=hvel)
            att = At[kk] | first
            ov = torch.cat([(op1 - op0) / dt, rotvec_from_q(qmul(oq1, qconj(oq0))) / dt], -1)
            if att.any():
                ia = envs[att]
                obj.write_root_link_pose_to_sim_index(root_pose=torch.cat([op0, oq0], -1)[ia], env_ids=ia)
                obj.write_root_link_velocity_to_sim_index(root_velocity=ov[ia], env_ids=ia)
            if assist > 0 and (~att).any():
                fr = envs[~att]
                pose = obj.data.root_link_pose_w.torch[fr]; vel = obj.data.root_link_vel_w.torch[fr]
                vt = torch.cat([ov[fr, :3] + (op0[fr] - pose[:, :3]) / 0.1, ov[fr, 3:] + rotvec_from_q(qmul(oq0[fr], qconj(pose[:, 3:]))) / 0.1], -1)
                obj.write_root_link_velocity_to_sim_index(root_velocity=(1 - assist) * vel + assist * vt, env_ids=fr)
            robot.write_data_to_sim(); human.write_data_to_sim(); obj.write_data_to_sim()

        def observe():
            rp, rq, jr, sp, op, oq = frame_state(k, 0.0)
            k1 = (k + 1).clamp(max=TE - 1)
            root = robot.data.root_link_pose_w.torch; wp_, wq_ = root[:, :3], root[:, 3:]
            q = robot.data.joint_pos.torch; qd = robot.data.joint_vel.torch
            pose = obj.data.root_link_pose_w.torch; vel = obj.data.root_link_vel_w.torch
            iwq = qconj(wq_)
            o_in_w = qrot(iwq, pose[:, :3] - wp_); oq_in_w = qmul(iwq, pose[:, 3:])
            r_in_w = qrot(iwq, op - wp_); rq_in_w = qmul(iwq, oq)
            tips = robot.data.body_link_pose_w.torch[:, tip_ids, :3]
            tips_o = qrot(qconj(pose[:, 3:])[:, None].expand(-1, 4, -1), tips - pose[:, None, :3])
            ph = (k.float() / (TE - 1))[:, None]
            nwp = Rp[k1] + ORG
            ob = torch.cat([ph, Fl[k], Fl[k1], At[k].float()[:, None], q, 0.1 * qd, Jr[k1] - q, prev_a,
                            o_in_w, oq_in_w, r_in_w, rq_in_w, op - pose[:, :3], rotvec_from_q(qmul(oq, qconj(pose[:, 3:]))),
                            0.5 * vel, tips_o.reshape(NE, -1), TipO[k].reshape(NE, -1), nwp - rp,
                            torch.full((NE, 1), assist_now[0], device=dev)], -1)
            return torch.nan_to_num(ob, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100)

        def reset(ids, random_start):
            if len(ids) == 0:
                return
            ks = torch.zeros(len(ids), dtype=torch.long, device=dev)
            if random_start > 0 and len(START):
                r = torch.rand(len(ids), device=dev) < random_start
                ks[r] = START[torch.randint(len(START), (int(r.sum()),), device=dev)]
            k[ids] = ks
            prev_a[ids] = 0; cur_a[ids] = 0; ep_ret[ids] = 0; ep_len[ids] = 0; max_pe[ids] = 0; max_re[ids] = 0
            rp, rq, jr, sp, op, oq = frame_state(k, 0.0)
            robot.write_root_link_pose_to_sim_index(root_pose=torch.cat([rp, rq], -1)[ids], env_ids=ids)
            robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=dev), env_ids=ids)
            jp = torch.max(torch.min(jr, lim[:, 1]), lim[:, 0])[ids]
            robot.write_joint_position_to_sim_index(position=jp, env_ids=ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(len(ids), NJ, device=dev), env_ids=ids)
            robot.set_joint_position_target_index(target=jp, env_ids=ids)
            obj.write_root_link_pose_to_sim_index(root_pose=torch.cat([op, oq], -1)[ids], env_ids=ids)
            obj.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=dev), env_ids=ids)
            robot.write_data_to_sim(); obj.write_data_to_sim()

        assist_now = [0.0]
        term_scale = [1.0]

        def env_step(a, assist):
            """one control step for all worlds; returns reward, terminated, truncated, info"""
            nonlocal prev_a
            for s in range(sub):
                write_all(k, s / sub, (s + 1) / sub, prev_a, a, assist=assist)
                sim.step(render=(cam is not None and s == sub - 1))
                robot.update(dt); human.update(dt); obj.update(dt)
            k.add_(1).clamp_(max=TE - 1)
            rp, rq, jr, sp, op, oq = frame_state(k, 0.0)
            pose = obj.data.root_link_pose_w.torch
            pe = (pose[:, :3] - op).norm(dim=-1); re = rot_err(pose[:, 3:], oq)
            root = robot.data.root_link_pose_w.torch; q = robot.data.joint_pos.torch
            we = (root[:, :3] - rp).norm(dim=-1)
            je = (q - jr).abs().mean(-1)
            tips = robot.data.body_link_pose_w.torch[:, tip_ids, :3]
            tips_o = qrot(qconj(pose[:, 3:])[:, None].expand(-1, 4, -1), tips - pose[:, None, :3])
            te = (tips_o - TipO[k]).norm(dim=-1).mean(-1)
            free = ~At[k]
            bad = ~(torch.isfinite(pose).all(-1) & torch.isfinite(q).all(-1) & torch.isfinite(root).all(-1))
            pe = torch.nan_to_num(pe, nan=1.0); re = torch.nan_to_num(re, nan=3.0)
            max_pe.copy_(torch.where(free, torch.max(max_pe, pe), max_pe)); max_re.copy_(torch.where(free, torch.max(max_re, re), max_re))
            term = bad | (free & ((pe > 0.10 * term_scale[0]) | (re > 0.5 * term_scale[0])))
            trunc = (k >= TE - 1) & ~term
            r = (4.0 * torch.exp(-pe / 0.02) + 1.0 * torch.exp(-re / 0.2) + 1.0 * torch.exp(-torch.nan_to_num(we, nan=1.0) / 0.03)
                 + 0.5 * torch.exp(-torch.nan_to_num(je, nan=1.0) / 0.15)
                 + 2.0 * Fl[k, 1] * torch.exp(-torch.nan_to_num(te, nan=1.0) / 0.02)
                 - 0.01 * ((a - prev_a) ** 2).sum(-1) - 50.0 * term.float()
                 + trunc.float() * 50.0 * torch.exp(-pe / 0.03) * torch.exp(-re / 0.3))
            r = torch.nan_to_num(r, nan=0.0).clamp(-100, 100)
            prev_a = a.clone()
            ep_ret.add_(r); ep_len.add_(1)
            succ = trunc & (pe < 0.05) & (re < math.radians(30))
            return r, term, trunc, dict(pe=pe, re=re, succ=succ)

        # ---------------------------------------------------------------- evaluation
        if EVAL:
            ck = torch.load(args.eval, map_location=dev)
            OD = ck["obs_dim"]; actor = Actor(OD, NA).to(dev); actor.load_state_dict(ck["actor"])
            norm = Norm(OD, dev); norm.m, norm.v = ck["norm_m"].to(dev), ck["norm_v"].to(dev)
            assist_now[0] = 0.0; term_scale[0] = 1.0
            reset(envs, 0.0)
            for _ in range(2):
                write_all(k, 0.0, 1.0 / sub, prev_a, prev_a, first=True); sim.step(render=False)
                robot.update(dt); human.update(dt); obj.update(dt)
            done = torch.zeros(NE, dtype=torch.bool, device=dev); succ = torch.zeros_like(done); chord = torch.zeros_like(done)
            pe_sum = torch.zeros(NE, device=dev); re_sum = torch.zeros(NE, device=dev); n_steps = torch.zeros(NE, device=dev)
            final_pe = torch.zeros(NE, device=dev); final_re = torch.zeros(NE, device=dev); end_frame = torch.zeros(NE, device=dev)
            writer = None
            if cam is not None:
                import imageio.v2 as iio
                writer = iio.get_writer(os.path.join(args.out, f"{name}_policy.mp4"), fps=int(FPS))
                t_end = time.time() + 5.0
                while time.time() < t_end:
                    sim.render()
            with torch.no_grad():
                for step in range(TE - 1):
                    a, _ = actor(norm(observe()), deterministic=True)
                    r, term, trunc, info = env_step(a, 0.0)
                    live = ~done
                    pe_sum += info["pe"] * live; re_sum += info["re"] * live; n_steps += live.float()
                    newly = live & (term | trunc)
                    final_pe = torch.where(newly, info["pe"], final_pe); final_re = torch.where(newly, info["re"], final_re)
                    end_frame = torch.where(newly, k.float(), end_frame)
                    succ |= live & info["succ"]; chord |= live & trunc
                    done |= term | trunc
                    if writer is not None:
                        cam.update(dt)
                        mano.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(MV[min(int(k[0]), T - 1)], np.float32)))
                        writer.append_data(cam.data.output["rgb"][0, ..., :3].to(torch.uint8).cpu().numpy())
                    if bool(done.all()):
                        break
            if writer is not None:
                writer.close()
            res = {"clip": name, "worlds": NE, "checkpoint": args.eval,
                   "success_rate": float(succ.float().mean()),            # end reached, final < 5 cm / 30 deg (Isaac criterion)
                   "completion_rate": float(chord.float().mean()),         # end reached without exceeding 10 cm / 0.5 rad
                   "mean_obj_pos_err_cm": float((pe_sum / n_steps.clamp(min=1)).mean() * 100),
                   "mean_obj_rot_err_deg": float(torch.rad2deg((re_sum / n_steps.clamp(min=1)).mean())),
                   "final_pos_err_cm": float(final_pe.mean() * 100), "final_rot_err_deg": float(torch.rad2deg(final_re.mean())),
                   "mean_end_frame": float(end_frame.mean()), "frames": TE - 1, "human_release_frame": release}
            tag = "video" if args.video else "eval"
            json.dump(res, open(os.path.join(args.out, f"{name}_{tag}.json"), "w"), indent=1)
            print("[sac] EVAL", json.dumps(res), flush=True)
            return

        # ---------------------------------------------------------------- SAC training
        reset(envs, args.rand_start)
        for _ in range(2):
            write_all(k, 0.0, 1.0 / sub, prev_a, prev_a, first=True); sim.step(render=False)
            robot.update(dt); human.update(dt); obj.update(dt)
        o = observe(); OD = o.shape[1]
        print(f"[sac] obs {OD}, actions {NA}, joints {NJ}, substeps {sub}", flush=True)
        actor, critic, critic_t = Actor(OD, NA).to(dev), Critic(OD, NA).to(dev), Critic(OD, NA).to(dev)
        critic_t.load_state_dict(critic.state_dict())
        oa, oc = torch.optim.Adam(actor.parameters(), lr=args.lr), torch.optim.Adam(critic.parameters(), lr=args.lr)
        log_alpha = torch.tensor(math.log(args.alpha0), device=dev, requires_grad=True)
        oalpha = torch.optim.Adam([log_alpha], lr=args.lr); target_ent = -float(NA) / 2
        norm = Norm(OD, dev)
        B = args.buffer; bo = torch.zeros(B, OD, device=dev); bo2 = torch.zeros(B, OD, device=dev)
        ba = torch.zeros(B, NA, device=dev); br = torch.zeros(B, device=dev); bd = torch.zeros(B, device=dev)
        ptr, full = 0, False
        log = open(os.path.join(args.out, "train_log.csv"), "w")
        log.write("iter,env_steps,assist,term_scale,reward,ep_return,ep_len,success,terminated,alpha,q_loss,pi_loss,fps\n")
        stats = dict(ret=[], len=[], succ=[], term=[]); ql = pl = float("nan"); t0 = time.time()
        for it in range(args.iters):
            frac = it / max(1, args.iters)
            assist = max(0.0, 1.0 - frac / args.assist_frac) if args.assist_frac > 0 else 0.0
            assist_now[0] = assist; term_scale[0] = 1.0 + 2.0 * assist
            with torch.no_grad():
                norm.update(o)
                a, _ = actor(norm(o))
            r, term, trunc, info = env_step(a, assist)
            o2 = observe()
            n = NE; idx = (torch.arange(n, device=dev) + ptr) % B
            bo[idx] = o; ba[idx] = a; br[idx] = r; bd[idx] = term.float(); bo2[idx] = o2
            ptr = (ptr + n) % B; full = full or ptr < n
            ended = term | trunc
            if ended.any():
                ie = envs[ended]
                stats["ret"] += ep_ret[ie].tolist(); stats["len"] += ep_len[ie].tolist()
                stats["succ"] += info["succ"][ie].float().tolist(); stats["term"] += term[ie].float().tolist()
                reset(ie, args.rand_start)
                o2 = observe()
            o = o2
            if it >= args.warmup:
                size = B if full else ptr
                for _ in range(args.updates):
                    j = torch.randint(size, (args.batch,), device=dev)
                    x, x2 = norm(bo[j]), norm(bo2[j]); aa, rr, dd = ba[j], br[j], bd[j]
                    alpha = log_alpha.exp().detach()
                    with torch.no_grad():
                        a2, lp2 = actor(x2); q1t, q2t = critic_t(x2, a2)
                        y = rr + args.gamma * (1 - dd) * (torch.min(q1t, q2t) - alpha * lp2)
                    q1, q2 = critic(x, aa); lq = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
                    if not torch.isfinite(lq):
                        continue
                    oc.zero_grad(); lq.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 10.0); oc.step()
                    an, lp = actor(x); q1n, q2n = critic(x, an)
                    lpi = (alpha * lp - torch.min(q1n, q2n)).mean()
                    if torch.isfinite(lpi):
                        oa.zero_grad(); lpi.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 10.0); oa.step()
                        la = -(log_alpha * (lp.detach() + target_ent)).mean()
                        oalpha.zero_grad(); la.backward(); oalpha.step()
                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), critic_t.parameters()):
                            pt.mul_(1 - args.tau).add_(args.tau * p)
                    ql, pl = float(lq), float(lpi)
            if (it + 1) % 100 == 0:
                m = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
                fps = 100 * NE / (time.time() - t0); t0 = time.time()
                line = (f"{it + 1},{(it + 1) * NE},{assist:.3f},{term_scale[0]:.2f},{float(r.mean()):.3f},{m(stats['ret']):.2f},"
                        f"{m(stats['len']):.1f},{m(stats['succ']):.3f},{m(stats['term']):.3f},{float(log_alpha.exp()):.4f},"
                        f"{ql:.3f},{pl:.3f},{fps:.0f}")
                log.write(line + "\n"); log.flush()
                if (it + 1) % 500 == 0:
                    print("[sac]", line, flush=True)
                stats = dict(ret=[], len=[], succ=[], term=[])
            if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
                ck = dict(actor=actor.state_dict(), critic=critic.state_dict(), norm_m=norm.m, norm_v=norm.v, obs_dim=OD,
                          iter=it + 1, env_steps=(it + 1) * NE, args=vars(args))
                torch.save(ck, os.path.join(args.out, "last.pt"))
                if (it + 1) % (args.save_every * 5) == 0:
                    torch.save(ck, os.path.join(args.out, f"ckpt_{it + 1}.pt"))
        print(f"[sac] done {args.iters} iterations, {args.iters * NE} env steps", flush=True)


if __name__ == "__main__":
    main()
