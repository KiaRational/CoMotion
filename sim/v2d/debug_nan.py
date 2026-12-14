"""Find where the FlashCHORD reward turns non-finite for one sequence (same scene / env build as train_flash_sac.py).
Steps the env with random actions at several VOC scales and reports, at the first non-finite reward, which objective
terms, observation entries and body states are non-finite, for which worlds. Hydra overrides as train_flash_sac.py.
"""
import os
import numpy as np
import hydra
import warp as wp
from omegaconf import DictConfig

from flash_chord.configuration import instantiate_typed
from flash_chord.embodiments.base import Embodiment
from flash_chord.envs.rl import RLEnv, RLEnvConfig
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.scene.setup import setup_scene
from flash_chord.training.flash_sac.config import TrainingConfig


def nf(a):
    return ~np.isfinite(a)


@hydra.main(version_base="1.3", config_path="/workspace/src/flash_chord/configs", config_name="train_flash_sac")
def main(cfg: DictConfig) -> None:
    env_config = instantiate_typed(cfg.env, RLEnvConfig)
    embodiment = instantiate_typed(cfg.embodiment, Embodiment)
    collision = instantiate_typed(cfg.collision, CollisionPolicy)
    training = instantiate_typed(cfg.training, TrainingConfig)
    with wp.ScopedDevice(training.device):
        setup = setup_scene(
            parquet=cfg.task.parquet, control_fps=env_config.sim.fps, motion_speed=cfg.task.motion_speed,
            embodiment=embodiment, collision=collision, world_count=cfg.scene.world_count,
            include_support=cfg.scene.support, decompose_objects=cfg.scene.decompose_objects,
            object_scale_min=cfg.scene.object_scale_min, object_scale_max=cfg.scene.object_scale_max,
            object_scale_seed=cfg.scene.object_scale_seed, contact_friction=cfg.scene.get("contact_friction", 1.0),
            object_free_joint_damping=cfg.scene.get("object_free_joint_damping", 0.0),
            source_frame_playback=bool(cfg.task.source_frame_playback),
            motion_start_frame=int(cfg.task.motion_start_frame), motion_end_frame=int(cfg.task.motion_end_frame))
        env = RLEnv(setup.scene, setup.reference, config=env_config)
        W = env.world_count
        names = env.objective.term_names
        print("worlds", W, "action", env.action_input.shape, "terms", names, flush=True)
        ref = setup.reference
        for side in ("left", "right"):
            try:
                cp = np.asarray(ref.contact_pos_w(side)); cn = np.asarray(ref.contact_normal_w(side))
                cb = np.asarray(ref.contact_part_ids(side))
                bad_n = nf(cn).any(-1); zero_n = np.linalg.norm(np.nan_to_num(cn), axis=-1) < 1e-9
                act = cb > 0
                print(f"parquet {side}: contact shape {cp.shape}; pos nonfinite {int(nf(cp).any(-1).sum())} "
                      f"(active {int((nf(cp).any(-1) & act).sum())}); normal nonfinite {int(bad_n.sum())} "
                      f"(active {int((bad_n & act).sum())}); zero normal active {int((zero_n & act).sum())}; "
                      f"frames with bad active normal {np.nonzero((bad_n | zero_n) & act)[0][:30]}", flush=True)
            except Exception as e:  # noqa: BLE001
                print("parquet", side, "check failed", e, flush=True)
        v = env.objective.v2d
        tb = v.target_body.numpy(); tp = v.target_pos.numpy(); tn = v.target_normal.numpy()
        print("targets: body>=0", int((tb >= 0).sum()), "pos nonfinite", int(nf(tp).any(-1).sum()),
              "normal nonfinite", int(nf(tn).any(-1).sum()), "normal nonfinite & active",
              int((nf(tn).any(-1) & (tb >= 0)).sum()), flush=True)
        env.reset()
        o = env.observation.numpy(); print("obs after reset: nonfinite", int(nf(o).sum()), "of", o.size, flush=True)
        bq = env.state_0.body_q.numpy(); print("body_q after reset: nonfinite", int(nf(bq).sum()), flush=True)
        rng = np.random.default_rng(0)
        counts = np.zeros(len(names), int); first = None
        for voc in (1.0, 0.05, 0.0):
            env.set_voc_scale(voc)
            for t in range(int(os.environ.get("NSTEP", 300))):
                a = rng.uniform(-1, 1, env.action_input.shape).astype(np.float32) * float(os.environ.get("ASCALE", 1.0))
                env.step(wp.array(a, dtype=wp.float32))
                r = env.reward.numpy(); bad = nf(r)
                terms = env.objective.terms.numpy().reshape(W, -1)
                tb = nf(terms)
                counts += tb.sum(0)[: len(names)]
                if bad.any() or tb.any():
                    if first is None:
                        first = (voc, t)
                        w = int(np.nonzero(bad | tb.any(1))[0][0])
                        print(f"FIRST non-finite at voc={voc} step={t}: reward worlds {int(bad.sum())}, "
                              f"term worlds {int(tb.any(1).sum())}", flush=True)
                        print("  world", w, "terms:", {n: float(v) for n, v in zip(names, terms[w])}, flush=True)
                        print("  score", float(env.objective.score.numpy()[w]), "reward", float(r[w]), flush=True)
                        o = env.observation.numpy().reshape(W, -1); print("  obs nonfinite idx", np.nonzero(nf(o[w]))[0][:40], flush=True)
                        bq = env.state_0.body_q.numpy(); nb = bq.shape[0] // W
                        bqw = bq.reshape(W, nb, -1)[w]
                        print("  body_q nonfinite bodies", np.nonzero(nf(bqw).any(1))[0], flush=True)
                        print("  body_q last bodies (object?)", bqw[-3:], flush=True)
                        print("  timestep", env.timestep.numpy()[w] if env.timestep.shape[0] == W else env.timestep.numpy()[:4], flush=True)
            o = env.observation.numpy()
            print(f"voc={voc}: steps done; obs nonfinite {int(nf(o).sum())}; reward nonfinite worlds now {int(nf(env.reward.numpy()).sum())}; "
                  f"cumulative term nonfinite counts {dict((n, int(c)) for n, c in zip(names, counts) if c)}", flush=True)
        print("first:", first, flush=True)


if __name__ == "__main__":
    main()
