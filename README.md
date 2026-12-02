# CoMotion — joint human / robot / object motion generation for handovers

**Results:** see [`results/RESULTS.md`](results/RESULTS.md) (tables, figures, Isaac Sim videos, 4D viewers).

Course project (PCGML). A diffusion model that **jointly** generates the motion of a human hand, a robot hand
(Shadow Hand) and the handed-over object, in **both directions**:

- **H→R** human gives, robot receives (as recorded in [DexH2R](https://github.com/4DVLab/DexH2R))
- **R→H** robot gives, human receives (role swap: the recorded human giver is retargeted to the robot and the
  recorded robot receiver to a human hand, in forward time; time reversal was the first, weaker version)

```
CoMotion/
├── preprocess/          stage 1: download → inspect → visualise → baselines → refine → audit → dataset
│   ├── config.sh        all paths (PCGML_ROOT = data root, COMOTION = this repo)
│   ├── 00_setup/        Python env + MANO conversion
│   ├── 01_download/     fetch only the motion files out of the 3.4 TB DexH2R zips
│   ├── 02_inspect/      data survey, per-sequence statistics, hand-plausibility tests
│   ├── 03_visualize/    interactive 4D (3D + time) HTML viewer, no Blender
│   ├── 04_baselines/    GeneOH-Diffusion and Open-CHOIR stage 2 (GraspFlowMatching) on DexH2R
│   ├── 05_refine/       our physics-aware optimiser (v1, v2.1) + evaluation
│   ├── 06_audit/        GOOD / FIXABLE / BAD classification of every episode, dataset statistics
│   ├── 07_build_dataset/ diffusion-ready features, PyTorch Dataset, round-trip verification
│   ├── 08_role_swap/    R→H episodes by contact-based retargeting human ↔ Shadow (left hands mirrored)
│   └── report/          HTML comparison report
├── docs/                results (dataset statistics, optimiser design review)
└── model/               stage 2: joint diffusion model (UNet / transformer), sampling, evaluation tools
```

**Status (Nov 2026):** preprocessing finished — 3,965 episodes refined, audited and converted;
**2,745 usable episodes (6.4 h)**; dataloader verified. Full walkthrough: [`preprocess/README.md`](preprocess/README.md).
Dataset statistics: [`docs/dataset_stats.md`](docs/dataset_stats.md).

## Quick start (Alliance / Vulcan cluster)

```bash
export PCGML_ROOT=/scratch/$USER/PCGML           # data, third-party code and logs live here (not in git)
git clone https://github.com/KiaRational/CoMotion.git $PCGML_ROOT/CoMotion
cd $PCGML_ROOT                                    # submit every job from here (job logs go to ./logs)
# then follow preprocess/README.md stage by stage
```

Using the finished dataset only:

```python
import sys; sys.path.insert(0, "CoMotion/preprocess/07_build_dataset")
from dataset import HandoverDataset
ds = HandoverDataset("data/handover_v2", split="train", L=160, reverse="random")   # GOOD + FIXABLE episodes
item = ds[0]   # x [160, 303] normalised, mask, phase, direction (0 H->R / 1 R->H), side, obj_points [1024, 6], betas
```

Third-party code (cloned into `$PCGML_ROOT`, not part of this repo): DexH2R (`4DVLab/DexH2R@43c5e5c`),
CHOIR (`hxwork/CHOIR@dda0d72`), GeneOH-Diffusion (`Meowuu7/GeneOH-Diffusion@f14a566`), MANO v1.2 (licence required).
