# Stage 1 — Preprocessing: from the raw DexH2R download to a diffusion-ready dataset

This folder takes DexH2R from **download** to a **verified PyTorch dataloader**. Every step is a Slurm job
(Alliance/Vulcan: account `aip-mtaylor3`, L40S GPUs only where noted). Submit everything **from `$PCGML_ROOT`**.
Job logs go to `$PCGML_ROOT/logs/`.

```bash
export PCGML_ROOT=/scratch/$USER/PCGML    # change if needed; also COMOTION if the repo is elsewhere
cd $PCGML_ROOT && mkdir -p logs/{audit,refine_all,gfm_all}
```

| # | Stage | Script(s) | Output (under `$PCGML_ROOT`) | Cost |
|---|---|---|---|---|
| 0 | Environment, MANO | `00_setup/setup_dexviz.sh` | `$SCRATCH/venvs/dexviz`, `mano_model_np/` | CPU, ~20 min |
| 1 | Download motion only | `01_download/fetch_motion.sh` | `DexH2R/dataset/DexH2R_motion/` (3,965 episodes) | CPU, hours (Drive quota) |
| 2 | Inspect | `02_inspect/*.sh` | `logs/stats_all.json`, `logs/hand_plausibility.json` | CPU, minutes |
| 3 | 4D viewer | `03_visualize/viz4d.sh` | `viz_out/viz4d/*.html` | CPU, ~1 min / episode |
| 4 | Baselines | `04_baselines/{geneoh,choir}` | `geneoh_io/`, `DexH2R/dataset/DexH2R_gfm/` | GPU |
| 5 | Refinement (ours) | `05_refine/refine_v2_all.sh` | `DexH2R/dataset/DexH2R_refined_v21/` | CPU, 38 jobs × ~3.5 h |
| 6 | Quality audit + stats | `06_audit/audit.sh`, `stats.sh` | `logs/audit_refined/quality.csv`, `logs/dataset_stats.md` | CPU, ~1 h |
| 7 | Build dataset | `07_build_dataset/preprocess.sh` | `data/handover_v2/` (594 MB) | CPU, ~2.4 h |
| 8 | Role swap (R→H data) | `08_role_swap/role_swap_all.sh` | `data/role_swap_v1/` (R→H episodes in DexH2R format) | CPU, 60 jobs × ~2 h |

---

## 0. Setup

* Code: clone the official DexH2R repo into `$PCGML_ROOT/DexH2R` (`4DVLab/DexH2R`; we use its Shadow-hand model
  `GraspAndMotionet/utils/e3m5_hand_model.py`, which resolves assets relative to the working directory, so the
  job scripts `cd $G` first). Baselines: `third_party/CHOIR` and `third_party/GeneOH-Diffusion`.
* MANO v1.2 (`MANO_LEFT/RIGHT.pkl`, licence from mano.is.tue.mpg.de) → `GraspAndMotionet/visualize_dataset/mano_model/`.
  `00_setup/mano_nochumpy.py` converts them to plain-numpy pickles (`mano_model_np/`) because chumpy does not import on Python 3.12.
* `sbatch preprocess/00_setup/setup_dexviz.sh` — Python 3.12.4 venv with torch 2.4.1, pytorch3d 0.7.8, open3d 0.19,
  trimesh, pytorch_kinematics, MANO layer (`otaheri/MANO`). Used by every CPU stage.
* Never run Python on the login node; everything below is `sbatch`.

## 1. Download (motion data only)

DexH2R is 39 per-subject zips on Google Drive, **3.42 TB** in total, almost all camera images. We only need ~40 KB per episode.
`fetch_motion.py` opens each remote zip through HTTP range requests (a seekable file object backed by Drive),
reads the zip index, and extracts only:

```
qpos.pt [T,30]            robot: palm translation 3 | palm axis-angle 3 | WRJ2, WRJ1 (always 0) | 22 finger joints
{left|right}_mano.pt [T,61]  human: transl 3 | global orient 3 | 45 finger axis-angle (no PCA, flat mean) | 10 betas
obj_pose.pt [T,4,4]       object pose          motion_info.yaml   grasp_begin_frame_index (robot grasp frame)
forearm_pos.pt, calibration/ (camera extrinsics; Kinect 0 is used by the CHOIR baseline)
```

```bash
sbatch preprocess/01_download/fetch_motion.sh            # all subjects (ids in 01_download/subject_ids.txt)
sbatch preprocess/01_download/fetch_motion.sh 34 36 39   # retry specific subjects
```

Object meshes (`object_model.zip`, 56 `.obj` + URDF) and `dataset_split.json` are small and downloaded directly into
`DexH2R/dataset/`. Data: 15 fps, T = 44–302 frames (median 120). Folder `0` holds a left hand, `1` a right hand.

**Known gap:** Drive's download quota hit subjects 34, 36, 38 and 39. 38 is missing, and 34/36/39 are partial. Re-run the
fetch after ~24 h or use rclone with your own account.

## 2. Inspect

`survey.py`, `curves.py` (one subject), `stats_all.py` (all), `hand_plausibility.py`.
Findings that shaped everything below:

* Phases of every episode: the human picks the object up (frame ~8), carries it while the robot approaches (~96 frames),
  the robot grasps at ~86 % of T, ~5 frames co-hold, release, ~11 frames robot only.
* Reach-in and withdraw peak speeds are similar (~1.1 m/s each), so time reversal gives plausible R→H motion.
* The MANO reading (axis-angle, `flat_hand_mean=True`, 45 comps) is the only variant that produces contact. Even so,
  **the human hand penetrates the object by ~25 mm (median p90)**. The robot penetrates by 15 mm, which means the
  object pose itself is off, since the robot pose is exact. Some episodes are tracking failures.

## 3. 4D viewer

`viz4d.py` writes one self-contained three.js HTML per episode, with no Blender:
* robot links as rigid per-frame transforms;
* MANO vertices per frame, object pose per frame;
* signed hand/robot–object distances, phase bar, H→R / reversed (R→H) playback toggle;
* a dropdown that overlays alternative tracks (raw, ours, GFM, GFM→ours, GeneOH, hybrid; set via `REFINED`, `GFM_ROOT`, `GFM_OURS_ROOT`, `GENEOH_IO`).

```bash
sbatch preprocess/03_visualize/viz4d.sh 23/air_duster/0 21/cosmetics/0
OUTDIR=$PCGML_ROOT/viz_out/x REFINED=... sbatch --export=ALL preprocess/03_visualize/viz4d_out.sh <seq> ...
```
Open the HTML locally: download it from OnDemand or scp it. OnDemand's file viewer shows the HTML source, not the page.

## 4. Baselines for fixing hand–object contact

| Method | What it changes | Setup |
|---|---|---|
| **GeneOH-Diffusion** (ICLR'24, pretrained, TACO settings) | human hand only | `geneoh/setup_env.sh`, `to_geneoh.sh` (convert), `run_geneoh_seqs.sh`, `rerun_reconstruct.sh` |
| **Open-CHOIR stage 2, GraspFlowMatching** (pretrained) | slides the hand along the camera ray | `choir/setup_gfm.sh`, `run_gfm.sh` / `run_gfm_all.sh` (4 GPUs, ~3 h for all) |
| TOCH | — | no released weights, not run |

GeneOH notes:
* Environment: Python 3.11, torch 2.4.1 + torch_cluster, numpy<2 plus a numpy-alias shim, and chumpy-free MANO.
* Upstream import bug #8 is patched.
* GeneOH's parameter "smoothing" holds frame 0's finger pose, which freezes the fingers. It is disabled with `GENEOH_PARAM_SMOOTH=0`.

GFM implementation:
* We reproduce CHOIR's test-time input. The camera is DexH2R Kinect 0, read from the per-sequence calibration (world→kinect, so the position is −Rᵀt).
* The frame is gravity-aligned. Left hands are mirrored.
* Inputs: 4,096 object points with normals, and 21 manotorch joints.
* Sampling: dopri5 ODE with CFG 4; the per-frame offsets are smoothed with CHOIR's (1,4,6,4,1) kernel.

Human penetration p90 on the 12 hard test episodes (evaluation v1, `logs/compare_all_v4.json`, median over episodes):

| raw | GeneOH | hybrid (our object + GeneOH hand) | GFM alone | ours v1 | GFM→ours v1 |
|---|---|---|---|---|---|
| 34.6 mm | 33.0 mm | 31.3 mm | 28.3 mm | 2.1 mm | 1.6 mm |

Neither baseline fixes the object pose, which is the main error source.

## 5. Refinement — our optimiser (v2.1, `05_refine/refine_v2.py`)

Per episode, every frame is optimised jointly with Adam, in two stages with early stopping. The **start** is
the GFM output and the **anchor** is the raw measurement.

* **Object:** raw pose ∘ (one shared 6-DoF offset per episode + a small smooth per-frame residual).
* **Human:** MANO translation, global orientation and finger pose. **Robot:** fixed, because its pose is exact.
* **Losses:**
  * penetration: top-32 deepest points + 0.1 × all-vertex mean, for the human and a dense robot surface, using an adaptive SDF grid cached per mesh;
  * anatomical contact: thumb pad + an opposing finger pad (CHOIR contact indices);
  * rigidity: the object stays fixed in the robot palm frame after the robot grasps, and stays nearly fixed in the wrist frame while the human holds it;
  * no sliding of in-contact finger pads;
  * human–robot clearance;
  * data term: anisotropic Charbonnier to the raw measurement, looser along the camera ray;
  * acceleration terms.
* **Phases:** detected from the raw data with hysteresis (enter at 5 mm, exit at 15 mm); loss weights ramp in over 5 frames.
* **Guardrail:** flag the episode if the wrist p95 shift is more than 120 mm or the object moved more than 80 mm / 35°. When a GFM-started run is flagged, it is re-run from raw and the smaller-change result is kept.

```bash
sbatch --array=0-37%25 preprocess/05_refine/refine_v2_all.sh     # one subject per task, resumable; writes refine_v2.json per episode
# evaluation (independent of the optimiser's own losses):
sbatch preprocess/05_refine/compare_v2.sh <out.json> raw_name=dir ... -- <seq> ...
```

Evaluation v2 on the 12 test episodes (`logs/compare_v21.json`; median over episodes of the per-episode p90):

| | human pen. | robot pen. | thumb–finger opposition (mean) |
|---|---|---|---|
| raw | 35.0 mm | 21.9 mm | 12 % |
| ours v1 | 2.2 mm | 2.7 mm | 40 % |
| **GFM→ours v2.1** | **1.5 mm** | **0.9 mm** | **58 %** |

Also for GFM→ours v2.1:

* object drift in the palm: 0.5 mm / 0.5° per frame;
* wrist shift p95: 58 mm.

The design review that led from v1 to v2.1 is in `docs/optimizer_review.md`. v1 (`refine.py`) is kept for ablation.

## 6. Quality audit (`06_audit/`)

`audit.py` measures every episode, raw or refined; thresholds live separately in `classify.py`. It records:
* per-frame exact signed distances (Open3D) for every MANO vertex and the robot surface;
* phases;
* contact gaps, floating objects, frozen hands, tracking jumps (> 3 m/s, > 30°/frame);
* penetration;
* human–robot interpenetration, tested against a wrist-capped (closed) MANO mesh.

```bash
AUDIT_ROOT=$D/DexH2R_refined_v21 AUDIT_OUT=$PCGML_ROOT/logs/audit_refined sbatch --export=ALL --array=0-11 preprocess/06_audit/audit.sh
AUDIT_ROOT=$D/DexH2R_motion      AUDIT_OUT=$PCGML_ROOT/logs/audit_raw2    sbatch --export=ALL --array=0-11 preprocess/06_audit/audit.sh
sbatch preprocess/06_audit/stats.sh      # classify raw + refined, then dataset_stats.py -> logs/dataset_stats.{md,json}
```

| | GOOD | FIXABLE | BAD |
|---|---|---|---|
| raw | 17 | 2,805 | 1,143 |
| **refined** | **2,545** | **200** | **1,220** |

BAD reasons after refinement (an episode can have several):

| Reason | Episodes |
|---|---|
| tracking jumps | 483 |
| residual penetration (human > 5 mm or robot > 10 mm) | 480 |
| no handover | 219 |
| extreme penetration (> 45 mm) | 153 |
| optimiser guard flag | 134 |
| too short | 133 |
| human–robot intersection | 21 |

* The worst objects are goji_jar, kangaroo_toy, thunder_toy and crisps.
* Visual examples per rule were made with the viewer (`viz_out/gallery/`).

**Still open:** the rotation-flip (symmetric objects), no-handover and extreme-penetration thresholds need a human pass over that gallery.

## 7. Build the dataset (`07_build_dataset/`)

```bash
sbatch preprocess/07_build_dataset/preprocess.sh   # preprocess.py -> verify_prep.py (round trip) -> dataset.py smoke test
```

**Canonical handover frame (per episode):**
* origin = object position at the robot grasp frame;
* z = up;
* x = horizontal direction from the human wrist to the robot palm at that frame.

H→R and R→H share this frame. The transform back to the world is stored per episode.

**Per-frame features, D = 303 (v2):**

| Block | Content | Dims |
|---|---|---|
| human | root-joint position 3, global orient (6D) 6, 15 finger rotations (6D) 90, 21 joint positions (16 + 5 tips) 63 | 162 |
| robot | palm position 3, palm orient (6D) 6, 22 finger joints | 31 |
| object | position 3, orient (6D) 6 | 9 |
| human distances | vector from each of the 21 joints to its closest object-surface point (DiffH2O-style) | 63 |
| robot keypoints | palm + 5 distal-link centroids | 18 |
| robot distances | vector from each robot keypoint to its closest object-surface point | 18 |
| contact | human–object, robot–object (signed distance < 5 mm) | 2 |

**Conditions:** direction (H→R / R→H), hand side, MANO betas, object point cloud (1,024 points + normals, object frame),
object BPS (1,024 basis points in a 0.25 m ball, distance to the mesh) + radius, and a per-frame phase label
(reach / giver holds / both / receiver holds).

**Splits** follow the official DexH2R rule: train = train subject AND train object; the rest goes to val/test by unseen subject or object.

| Split | Episodes | Usable (GOOD + FIXABLE) | Frames |
|---|---|---|---|
| train | 2,632 | 1,908 | 332k |
| val | 586 | 395 | 69k |
| test | 747 | 442 | 96k |

**Outputs** (`data/handover_v2/`):

| File | Contents |
|---|---|
| `{train,val,test}.npz` | ragged `feats [ΣT, 303]` + `offsets`, side, obj_id, betas, phase marks, quality |
| `*_meta.json` | per-episode canonical transform, MANO root J0, quality reasons |
| `objects.npz` | 1,024 surface points + normals per object, BPS distances + basis, radius |
| `norm.npz` | per-feature mean/std from usable training data |
| `meta.json` | feature layout |

**`HandoverDataset`** (`dataset.py`):
* fixed windows of L = 160 frames that always contain grasp → release; shorter episodes are padded with a mask;
* quality filter, default GOOD + FIXABLE;
* reversal: `reverse='random'` for training, `'both'` for evaluation;
* normalisation.

**Verification:** decoding the features back to the world reproduces the refined MANO vertices, robot pose and object pose to < 0.001 mm.
The dataloader yields `x [B,160,303]` with mean ≈ 0 and std ≈ 1.

**Known limitation of time reversal:** a reversed H→R episode is not a realistic R→H one. The robot starts already
holding the object at the handover point (it held it for only ~11 frames after the grasp) and then the human "carries it
away" for ~96 frames. Stage 8 replaces reversal with role-swapped episodes.

---

## 8. Role swap: R→H episodes from H→R recordings (`08_role_swap/`)

Every recorded H→R episode is turned into an R→H episode **in forward time** by exchanging the roles of the two hands:

| | Recorded H→R | Role-swapped R→H |
|---|---|---|
| giver (carries the object in, ~96 frames) | human | **robot**, retargeted from the human giver |
| receiver (reaches, grasps, holds, ~11 frames) | robot | **human**, retargeted from the robot receiver |
| object | recorded trajectory | the same trajectory, unchanged |

```bash
cd $PCGML_ROOT
bash CoMotion/preprocess/08_role_swap/role_swap_all.sh        # all GOOD + FIXABLE episodes -> data/role_swap_v1/
# one episode / a few:  sbatch --export=ALL,OUTR=$PCGML_ROOT/data/rs_test CoMotion/preprocess/08_role_swap/role_swap.sh 0/oreo_big/1
# viewer pages (recorded H->R vs role-swapped R->H):  OUTR=... VIZ=... sbatch --export=ALL CoMotion/preprocess/08_role_swap/viz_pilot.sh
```

Input is the **refined** data (`DexH2R_refined_v21`, stage 5) and the stage-6 quality labels, so contacts start clean.

**Retargeting (`role_swap.py`)** is one optimisation per episode over all frames, for each direction
(human giver → Shadow giver, then Shadow receiver → MANO receiver):

* **Contact (default `CONTACT=dense`):** while the source hand holds the object, every source-hand point within 5 mm of
  the surface becomes a contact point on the object (object frame), labelled by hand part: palm and 3 phalanges per
  finger (MANO vertices by skinning weight, Shadow by link). The matching part of the new hand must reach those exact
  locations. `CONTACT=tips` uses fingertips only.
* **Follow** the source wrist/palm pose through a fixed MANO-wrist ↔ Shadow-palm offset (from aligning the flat hands'
  knuckles, 3.9 mm residual) and the source fingertips (weak, and weaker while holding).
* **Physics and priors:** no object penetration (object SDF grid), human–robot clearance, joint limits, acceleration
  smoothness, object fixed in the robot palm while it holds, MANO pose prior = this subject's own grasp / free-hand pose.
* **Left-hand episodes** are mirrored (x → −x), so the robot giver is always the right Shadow; they are saved in the
  mirrored world with object `<obj>_mirror` (mesh in `data/role_swap_v1/object_model/`) and a left human receiver.

**Output:** `data/role_swap_v1/<subj>/<obj>/<idx>/` in DexH2R format (`qpos.pt` robot giver, `<side>_mano.pt` human
receiver, `obj_pose.pt`, `motion_info.yaml` with the human's grasp frame) + `role_swap.json` metrics; `summary.md`.

**Pilot, 50 right-hand GOOD episodes (one per object):**

| | Dense contact | Fingertips |
|---|---|---|
| robot giver: source contact points reproduced within 5 mm | 50 % | 50 % |
| human receiver: source contact points reproduced within 5 mm | **81 %** | 68 % |
| penetration p90, giver / receiver | **1.6 / 2.2 mm** | 2.0 / 3.3 mm |
| in contact while holding, giver / receiver | 100 / 100 % | 100 / 100 % |
| object supported ≥ 95 % of frames | 98 % of episodes | 98 % |
| human–robot clash (≥ 3 frames within 5 mm) | 18 % of episodes | 8 % |

Shadow's fingers and palm are larger than a human hand, so about half of a human contact patch is reachable exactly.
Known follow-ups: stronger clearance while both hands hold; patch-level (not point-level) contact for the robot.

**To verify:** world z = up is assumed (from the CHOIR camera setup). A gravity check on the object trajectories is still to be run.
