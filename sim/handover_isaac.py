"""Physical transfer test of a generated hand-over in Isaac Sim 6.2 / Isaac Lab 3.0.

The object is a free rigid body (gravity, mass, friction, convex-decomposition collider). Nothing holds it except
contact with the two hands, so it only reaches the receiver if the generated grasps are physically able to carry it:
  robot   right Shadow hand from its URDF; palm pose follows the generated trajectory (root driven), the 22 finger
          joints are PD-controlled towards the generated angles (torque-limited, so a bad grasp cannot squeeze through)
  human   ~220 collision spheres on the MANO surface (moved inwards by their radius so they end at the skin), driven
          along the generated hand motion; the MANO mesh itself is shown for the video
Per frame the simulated object pose is compared with the generated one. Success = the object follows the plan to the
end (final position error < 5 cm, rotation error < 30 deg) and never drops (> 10 cm below the plan).
Writes <out>/<clip>.json (metrics), <out>/<clip>_track.npz (simulated object poses) and <out>/<clip>.mp4.
usage (GPU job): /scratch/kghasemz/isaaclab/v6/run.sh handover_isaac.py --clip <npz> --urdf <shadow_rh.urdf>
                 --mesh <obj> --out <dir> [--video --enable_cameras]
"""
import argparse, json, math, os, re, time

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--clip", required=True); ap.add_argument("--urdf", required=True); ap.add_argument("--mesh", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--dt", type=float, default=1 / 240)
ap.add_argument("--mass", type=float, default=0.15); ap.add_argument("--friction", type=float, default=1.0)
ap.add_argument("--stiffness", type=float, default=3.0); ap.add_argument("--damping", type=float, default=0.1)
ap.add_argument("--effort", type=float, default=2.0)
ap.add_argument("--squeeze_mm", type=float, default=2.0, help="human: spheres pushed out along the skin normal while it holds")
ap.add_argument("--close_rad", type=float, default=0.15, help="robot: extra finger flexion target while it holds")
ap.add_argument("--video", action="store_true"); ap.add_argument("--width", type=int, default=960); ap.add_argument("--height", type=int, default=720)
ap.add_argument("--hold_end", type=float, default=1.0, help="seconds to keep simulating with the final hand poses")
add_launcher_args(ap)
args = ap.parse_args()
if args.video:
    args.enable_cameras = True  # Isaac Lab 3.0: no CLI flag; set before launch (as in tutorials/04_sensors)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg  # noqa: E402


name = os.path.basename(args.clip)[:-4]
C = np.load(args.clip, allow_pickle=False)
OP, Q, SPH, MV, MF = C["obj_pose"].astype(np.float64), C["qpos"].astype(np.float64), C["sph"], C["mano_v"], C["mano_f"]
JN = [str(j) for j in C["joint_names"]]
T, FPS, RS = len(OP), float(C["fps"]), float(C["r_sph"])
NRM, FLG = C["nrm"], C["flags"]
# grip squeeze: soft-finger style pre-load while a hand holds (planned contacts sit at 0-5 mm, i.e. no normal force)
SPH = SPH + NRM * (FLG[:, :1, None] * args.squeeze_mm / 1000.0)
direction = str(C["direction"])


# ---------------------------------------------------------------- rotation helpers (quaternion x, y, z, w)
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


def quat_to_mat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def slerp(q0, q1, u):
    d = np.sum(q0 * q1, -1, keepdims=True); q1 = np.where(d < 0, -q1, q1); d = np.abs(d)
    th = np.arccos(np.clip(d, -1, 1)); s = np.sin(th)
    a = np.where(s > 1e-6, np.sin((1 - u) * th) / np.maximum(s, 1e-12), 1 - u)
    b = np.where(s > 1e-6, np.sin(u * th) / np.maximum(s, 1e-12), u)
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def ang_vel(q0, q1, dt):
    """angular velocity (world) taking orientation q0 to q1 in dt"""
    R = quat_to_mat(q1) @ np.swapaxes(quat_to_mat(q0), -1, -2)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1); th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)[..., None]
    return np.where(s > 1e-6, v * th[..., None] / np.maximum(2 * s, 1e-12), v / 2) / dt


# planned trajectories
R_rot = rotvec_to_mat(Q[:, 3:6])
# DexH2R FK (pytorch_kinematics chain rooted at rh_wrist) leaves out the forearm -> wrist -> palm joint offsets
# (0, -0.010, 0.213) + (0, 0, 0.034) (their palm_inv_transform); the URDF articulation keeps them, so shift its root
R_pos, R_q = Q[:, :3] - R_rot @ np.array([0.0, -0.010, 0.247]), mat_to_quat(R_rot)
O_pos, O_q = OP[:, :3, 3], mat_to_quat(OP[:, :3, :3])


def at(t):
    """planned state at continuous frame time t (frames)"""
    t = min(max(t, 0.0), T - 1.0); i = min(int(t), T - 2); u = t - i
    lerp = lambda a: a[i] * (1 - u) + a[i + 1] * u  # noqa: E731
    return dict(r_pos=lerp(R_pos), r_q=slerp(R_q[i], R_q[i + 1], u), joints=lerp(Q[:, 6:]), sph=lerp(SPH),
                o_pos=lerp(O_pos), o_q=slerp(O_q[i], O_q[i + 1], u))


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
        global Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt  # available once the app runs
        sim = sim_utils.SimulationContext(sim_cfg)
        stage = sim_utils.get_current_stage()
        p0 = at(0)
        sim_utils.DomeLightCfg(intensity=1500.0, color=(0.95, 0.95, 0.95)).func("/World/light", sim_utils.DomeLightCfg(intensity=1500.0))
        floor_z = float(min(O_pos[:, 2].min(), SPH[..., 2].min())) - 0.6
        sim_utils.GroundPlaneCfg(color=(0.25, 0.25, 0.27)).func("/World/ground", sim_utils.GroundPlaneCfg(color=(0.25, 0.25, 0.27)),
                                                                translation=(0, 0, floor_z))
        # physics material shared by object, robot and human proxies
        mat = UsdShade.Material.Define(stage, "/World/PhysMat")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(args.friction); pm.CreateDynamicFrictionAttr(args.friction); pm.CreateRestitutionAttr(0.0)
        bind = lambda prim: UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")  # noqa: E731

        # ---- object: free rigid body, convex decomposition of its mesh
        import trimesh
        om = trimesh.load(args.mesh, force="mesh")
        ox = UsdGeom.Xform.Define(stage, "/World/Object")
        ox.AddTranslateOp().Set(Gf.Vec3d(*p0["o_pos"]))
        ox.AddOrientOp().Set(Gf.Quatf(float(p0["o_q"][3]), *[float(v) for v in p0["o_q"][:3]]))
        om_p = mesh_prim(stage, "/World/Object/mesh", om.vertices, np.asarray(om.faces), (0.95, 0.55, 0.1))
        UsdPhysics.RigidBodyAPI.Apply(ox.GetPrim())
        UsdPhysics.MassAPI.Apply(ox.GetPrim()).CreateMassAttr(args.mass)
        UsdPhysics.CollisionAPI.Apply(om_p.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(om_p.GetPrim()).CreateApproximationAttr("convexDecomposition")
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(om_p.GetPrim()).CreateMaxConvexHullsAttr(32)
        bind(om_p.GetPrim())
        obj = RigidObject(RigidObjectCfg(prim_path="/World/Object", spawn=None))

        # ---- table: the windows start with the object resting on the table (giver has not picked it up yet);
        # static box whose top is at the object's lowest point in the first frame
        Rw = quat_to_mat(p0["o_q"]); vw = np.asarray(om.vertices) @ Rw.T + p0["o_pos"]
        top = float(vw[:, 2].min()); cx, cy = (float(v) for v in vw[:, :2].mean(0))
        tb = UsdGeom.Cube.Define(stage, "/World/Table"); tb.CreateSizeAttr(1.0)
        tb.AddTranslateOp().Set(Gf.Vec3d(cx, cy, top - 0.025)); tb.AddScaleOp().Set(Gf.Vec3f(0.5, 0.5, 0.05))
        tb.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.45, 0.35)])
        UsdPhysics.CollisionAPI.Apply(tb.GetPrim()); bind(tb.GetPrim())

        # ---- human: collision spheres (no gravity, no collision among themselves) + visual MANO mesh
        UsdGeom.Xform.Define(stage, "/World/Human")
        for k in range(SPH.shape[1]):
            s = UsdGeom.Sphere.Define(stage, f"/World/Human/s_{k:03d}")
            s.CreateRadiusAttr(RS); s.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in p0["sph"][k]]))
            s.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.65, 0.55)])
            pr = s.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(pr); UsdPhysics.CollisionAPI.Apply(pr); UsdPhysics.MassAPI.Apply(pr).CreateMassAttr(0.05)
            PhysxSchema.PhysxRigidBodyAPI.Apply(pr).CreateDisableGravityAttr(True)
            bind(pr)
            UsdGeom.Imageable(pr).MakeInvisible()                  # the MANO mesh is drawn instead
        cg = UsdPhysics.CollisionGroup.Define(stage, "/World/human_group")
        cg.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget("/World/Human")
        cg.CreateFilteredGroupsRel().AddTarget("/World/human_group")
        mano = mesh_prim(stage, "/World/HumanMesh", MV[0], MF, (0.87, 0.68, 0.58))
        human = RigidObject(RigidObjectCfg(prim_path="/World/Human/s_.*", spawn=None))

        # ---- robot: Shadow hand from URDF, floating root driven along the plan, PD fingers
        robot = Articulation(ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UrdfFileCfg(
                asset_path=args.urdf, fix_base=False, merge_fixed_joints=True, self_collision=False,
                collision_type="Convex Hull",
                joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                    gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=args.stiffness, damping=args.damping)),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=1.0),
                articulation_props=PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                        solver_velocity_iteration_count=1),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(p0["r_pos"]), rot=tuple(p0["r_q"])),
            actuators={"fingers": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=args.stiffness, damping=args.damping,
                                                      effort_limit_sim=args.effort)},
        ))
        bind(stage.GetPrimAtPath("/World/Robot"))

        cam = None
        if args.video:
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
        dev = sim.device
        tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
        jidx = [JN.index(n) for n in robot.joint_names]
        CLOSE = np.array([args.close_rad if re.match(r"rh_(FF|MF|RF|LF)J[123]$|rh_THJ[12]$", n) else 0.0 for n in robot.joint_names])
        print(f"[isaac] {name}: T={T} frames, robot joints {len(robot.joint_names)}, spheres {human.num_instances}, "
              f"dir {direction}", flush=True)

        def drive(t0, t1, dt, first=False):
            """put every driven body at its planned pose for t0 with the velocity that reaches t1 after dt"""
            a, b = at(t0), at(t1)
            robot.write_root_link_pose_to_sim_index(root_pose=tt(np.r_[a["r_pos"], a["r_q"]])[None])
            robot.write_root_link_velocity_to_sim_index(root_velocity=tt(np.r_[(b["r_pos"] - a["r_pos"]) / dt, ang_vel(a["r_q"], b["r_q"], dt)])[None])
            jb = b["joints"][jidx] + CLOSE * FLG[min(int(round(t1)), T - 1), 1]
            jt = tt(jb)[None]
            if first:
                robot.write_joint_position_to_sim_index(position=tt(a["joints"][jidx])[None])
            robot.set_joint_position_target_index(target=jt)
            n = human.num_instances
            hp = np.concatenate([a["sph"], np.tile([0, 0, 0, 1.0], (n, 1))], 1)
            human.write_root_link_pose_to_sim_index(root_pose=tt(hp))
            human.write_root_link_velocity_to_sim_index(root_velocity=tt(np.concatenate([(b["sph"] - a["sph"]) / dt, np.zeros((n, 3))], 1)))
            robot.write_data_to_sim(); human.write_data_to_sim()

        # initial object state = plan at frame 0, at rest
        obj.write_root_link_pose_to_sim_index(root_pose=tt(np.r_[p0["o_pos"], p0["o_q"]])[None])
        obj.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
        sub = max(1, round(1.0 / (FPS * args.dt))); dt = 1.0 / (FPS * sub)
        # the window starts with the object resting on the table; it is held at its planned pose until the plan lifts
        # it (moves > 5 mm from its start = the giver picks it up), then it is free and only contact can carry it
        moved = np.linalg.norm(O_pos - O_pos[0], axis=1) > 0.005
        t_free = max(0, int(np.argmax(moved)) - 2) if moved.any() else 0
        # the human is scripted: while it holds (contact flag), the object moves with it (attached); otherwise the object
        # is a free body and only the simulated robot grasp can carry it
        ATT = (np.arange(T) < t_free) | (FLG[:, 0] > 0.5)
        robot_only = (~ATT) & (FLG[:, 1] > 0.5)
        print(f"[isaac] object free from frame {t_free}; attached to the human in {int(ATT.sum())} frames, robot alone {int(robot_only.sum())}", flush=True)
        frames, sim_pos, sim_q, writer = [], [], [], None
        if cam is not None:
            import imageio.v2 as iio
            writer = iio.get_writer(os.path.join(args.out, f"{name}.mp4"), fps=int(FPS))
            end = time.time() + 5.0
            while time.time() < end:                                   # let RTX stream textures in
                sim.render()
        n_end = int(args.hold_end * FPS)
        for f in range(T - 1 + n_end):
            for k in range(sub):
                t0 = f + k / sub
                drive(t0, t0 + 1.0 / sub, dt, first=(f == 0 and k == 0))
                if ATT[min(f, T - 1)]:
                    a_, b_ = at(t0), at(t0 + 1.0 / sub)
                    obj.write_root_link_pose_to_sim_index(root_pose=tt(np.r_[a_["o_pos"], a_["o_q"]])[None])
                    obj.write_root_link_velocity_to_sim_index(root_velocity=tt(np.r_[(b_["o_pos"] - a_["o_pos"]) / dt, ang_vel(a_["o_q"], b_["o_q"], dt)])[None])
                    obj.write_data_to_sim()
                sim.step(render=(cam is not None and k == sub - 1))
                robot.update(dt); human.update(dt); obj.update(dt)
            pose = obj.data.root_link_pose_w.torch[0].cpu().numpy()
            if f == 0:
                bn = list(robot.body_names); bp = robot.data.body_link_pose_w.torch[0].cpu().numpy()
                for n_, p_ in zip([str(x) for x in C["link_names"]], C["link_pos"][1]):
                    if n_ in bn:
                        print(f"[isaac] link {n_}: isaac {bp[bn.index(n_), :3].round(4)} dexh2r {p_.round(4)} err {np.linalg.norm(bp[bn.index(n_), :3] - p_) * 1000:.1f} mm", flush=True)
                    else:
                        print(f"[isaac] link {n_} not a body (merged); bodies: {bn}", flush=True)
            if f in (0, 1, 2, 10):
                rp = robot.data.root_link_pose_w.torch[0].cpu().numpy(); hp = human.data.root_link_pose_w.torch.cpu().numpy()
                print(f"[isaac] dbg f{f}: obj sim {pose[:3].round(3)} plan {O_pos[f + 1].round(3)} | robot sim {rp[:3].round(3)} plan {R_pos[f + 1].round(3)} | "
                      f"spheres sim {hp[:, :3].mean(0).round(3)} plan {SPH[f + 1].mean(0).round(3)} | mano {MV[f + 1].mean(0).round(3)}", flush=True)
            sim_pos.append(pose[:3]); sim_q.append(pose[3:])
            if cam is not None:
                cam.update(dt)
                fi = min(f + 1, T - 1)
                mano.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(MV[fi], np.float32)))
                writer.append_data(cam.data.output["rgb"][0, ..., :3].to(torch.uint8).cpu().numpy())
        if writer is not None:
            writer.close()

        sim_pos, sim_q = np.array(sim_pos), np.array(sim_q)
        idx = np.minimum(np.arange(1, len(sim_pos) + 1), T - 1)
        pe = np.linalg.norm(sim_pos - O_pos[idx], axis=1) * 100
        dq = np.abs(np.sum(sim_q * O_q[idx], 1)); rerr = np.degrees(2 * np.arccos(np.clip(dq, -1, 1)))
        drop = (O_pos[idx, 2] - sim_pos[:, 2]) > 0.10
        ro = np.where(robot_only[idx])[0]
        r = {"clip": name, "direction": direction, "T": T, "t_free": t_free, "robot_only_frames": int(len(ro)), "robot_phase_max_err_cm": float(pe[ro].max()) if len(ro) else -1.0, "final_pos_err_cm": float(pe[T - 2]), "final_rot_err_deg": float(rerr[T - 2]),
             "after_hold_pos_err_cm": float(pe[-1]), "max_pos_err_cm": float(pe.max()), "mean_pos_err_cm": float(pe[:T - 1].mean()),
             "dropped": int(drop.any()), "first_drop_frame": int(np.argmax(drop)) if drop.any() else -1}
        r["success"] = int(r["final_pos_err_cm"] < 5 and r["final_rot_err_deg"] < 30 and not r["dropped"]
                           and r["after_hold_pos_err_cm"] < 5)
        json.dump(r, open(os.path.join(args.out, f"{name}.json"), "w"), indent=1)
        np.savez(os.path.join(args.out, f"{name}_track.npz"), sim_pos=sim_pos, sim_q=sim_q, plan_pos=O_pos, plan_q=O_q, pos_err_cm=pe)
        print("[isaac] RESULT", json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
