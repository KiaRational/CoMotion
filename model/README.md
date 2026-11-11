# Stage 2 — CoMotion diffusion model

One diffusion model that **jointly** generates human hand (MANO), robot hand (Shadow) and object motion for a
handover, in both directions (H→R as recorded, R→H by time reversal). The design follows
[DiffH2O](https://arxiv.org/abs/2403.17827) (Christen et al., SIGGRAPH Asia 2024) where it applies, adapted to three agents.

## Design (and where it comes from)

| Choice | Ours | DiffH2O evidence / reason |
|---|---|---|
| Frame | origin = object position at the robot-grasp frame, z up, x = human → robot | their "first-frame relative" variant generalises best to unseen objects (Tab. 4) |
| Features (303 / frame) | human: root, 6D orient, 15×6D fingers, 21 joints · robot: palm pos, 6D orient, 22 joints, 6 keypoints · object: pos + 6D · **distance vectors** keypoint → closest object point (21 human + 6 robot) · 2 contact flags | removing the distance features raises interpenetration (Tab. 4) |
| Finger pose | 6D per joint (not PCA-24) | PCA "may hinder fine-grained finger manipulation"; the robot has no PCA. PCA-24 is an ablation |
| Stages | **single joint model** (two-stage kept as an ablation) | their two-stage gain appears only together with grasp guidance (Tab. 3); a handover has no static-object grasp phase |
| Target | x₀ prediction, T = 400, cosine schedule, fixed small variance | their interaction model (Tab. 6) |
| Backbone | 1D UNet + adaptive group norm (default base 256, mults 1,2,2); MDM-style transformer as an alternative | UNet best on unseen subjects; the transformer is close and better on penetration for unseen objects (Tab. 1) |
| Conditions | direction token, hand side, MANO betas, object **BPS** (1,024 basis points) + radius, timestep; 10 % joint dropout → classifier-free guidance | they use CLIP text + BPS; we have no text, and direction replaces the action prompt |
| Conditional generation | imputation of known streams at every step (e.g. human + object → robot) | their subsequence imputing (Eq. 5) |
| Extra loss | contact-rigidity: the object does not move in the holding hand's frame | handover-specific; masked velocity loss as in MDM |
| Guidance (sampling) | penetration (object SDF) and target-grasp guidance: hooks in `diffusion.Diffusion.sample(guide=...)` | grasp guidance: grasp error 0.49 → 0.06 m (Tab. 3) |

## Network input

| Input | Shape | Notes |
|---|---|---|
| noisy motion `x_t` | [L=160, 303] | human 226 (root, 6D orient, 15×6D fingers, 21 joints, 21 joint→object vectors, contact) · robot 68 (palm pos, 6D orient, 22 joints, 6 keypoints, 6 keypoint→object vectors, contact) · object 9 (pos, 6D) |
| **start pose** | frame 0 of all three agents | always given clean (`--start 1`); also a per-agent start token in `interact` |
| given agent (optional) | human+object or robot+object, all frames | trained with `--p_known 0.5` → robot \| human (H→R policy), human \| robot |
| direction | H→R / R→H | |
| hand side, MANO betas | | |
| object shape | BPS (1024) + radius; **point cloud + normals** (1024×6, `interact` only) → 64 local tokens the hands cross-attend to | |
| timestep | | |

Direction, side, betas, object shape and the start token are dropped together (10 %) for classifier-free guidance.

### `interact` architecture (human ↔ robot awareness)

Human hand, robot hand and object are separate token sequences (start token + one token per frame). Each of the 8 blocks:
temporal self-attention within an agent → **cross-attention to the other agents' whole motion and the object-shape
tokens** → FFN, all with adaptive LayerNorm on (timestep + conditions). Weights are shared across agents
(agent + "given/generated" embeddings). Extra loss: human-joint ↔ robot-keypoint distance map (pairs < 30 cm, `--w_dm`).

## Files

* `diffusion.py`: schedule, q-sample, ancestral sampler with CFG, imputation and gradient guidance
* `networks.py`: `UNet1D` (AdaGN), `TransformerDenoiser`, `InteractionDenoiser` (`--arch interact`), point-cloud and condition encoders
* `features.py`: feature layout and streams, 6D→matrix, rigidity loss, decoding to world tracks
* `train.py` / `train.sh`: training (AdamW 1e-4, wd 1e-2, EMA 0.9999, batch 64, grad clip 1); resumable; logs to `log.jsonl`
* `sample.py` / `sample.sh`: write samples in DexH2R format, so `preprocess/03_visualize` (viewer) and
  `preprocess/06_audit` (penetration, contact, handover failures) evaluate them directly

```bash
cd $PCGML_ROOT
RUN=unet_v0 sbatch --export=ALL CoMotion/model/train.sh                       # data/handover_v2, 200k steps
RUN=tf_v0   sbatch --export=ALL CoMotion/model/train.sh --arch transformer
RUN=int_v0  sbatch --export=ALL CoMotion/model/train.sh --arch interact
RUN=unet_v0 sbatch --export=ALL CoMotion/model/sample.sh --split val --n 32 --modes gt,joint,robot,human
```

## Evaluation plan

* Physics: interpenetration depth and volume, contact ratio (hand vertices < 5 mm). Run the audit on `samples/<mode>`.
* Handover structure: release after the robot grasps, no object drop or float, co-hold length (audit rules).
* Diversity: pairwise wrist-trajectory distance across k samples (SD) and across conditions (OD), as in DiffH2O.
* Conditional modes: robot | human + object (the H→R robot policy use case), human | robot + object (R→H).
* Ablations: transformer vs UNet; without distance features; PCA-24; two-stage + grasp guidance; without reversal augmentation.
