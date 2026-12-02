**Baselines vs ours (DDPM-hold + guidance + projection) — 64 test windows × 2 directions × 4 samples**

| Method | Pen. H (mm) ↓ | Pen. R (mm) ↓ | Float (%) ↓ | Spin H (°/fr) ↓ | Spin R (°/fr) ↓ | Untouched motion (mm/fr) ↓ | Order acc. (%) ↑ | Success (%) ↑ | Isaac transfer H→R (%) ↑ | FID ↓ | Diversity (cm) ↑ | Reaction ADE R (cm) ↓ | Nearest train (cm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recorded (test) | 2.13 | 1.25 | 0.1 | 3.28 | 2.59 | 0.70 | 98 | 79 | 83 (5/6) | 507 | – | – | 12.1 |
| Independent | 16.70 | 17.29 | 32.3 | 2.30 | 2.33 | 16.99 | 77 | 0 | – | **461** | 0.94 | 11.91 | 10.7 |
| DDPM | 9.04 | 6.00 | 2.1 | 2.15 | 1.95 | 11.95 | 94 | 11 | – | 647 | 1.82 | 8.29 | 10.2 |
| FM | 8.12 | 5.79 | 2.1 | 2.15 | 1.77 | 13.17 | 92 | 14 | – | 574 | 1.96 | 8.16 | 10.2 |
| DDPM + projection | 1.84 | 1.64 | 0.1 | 2.81 | 2.54 | 11.63 | 97 | 63 | – | 648 | 1.87 | 8.23 | 10.2 |
| FM + guidance + projection | 1.17 | **0.12** | 0.1 | 2.71 | 2.16 | 12.73 | 95 | **80** | – | 573 | **2.02** | 8.14 | 10.3 |
| DDPM + guidance + projection | **1.14** | 0.27 | 0.1 | 2.52 | 2.34 | 11.57 | 96 | 73 | 33 (2/6) | 651 | 1.88 | 8.24 | 10.2 |
| DDPM-hold + guidance + projection | 1.46 | 0.37 | **0.1** | **1.02** | **0.90** | **0.80** | **98** | 76 | **50 (3/6)** | 730 | 1.61 | **8.04** | 10.2 |

Independent = one model per agent (human / robot / object), each sees only the start pose. DDPM + projection = PhysDiff-style physics projection on the last 4 denoising steps. Isaac transfer = after the scripted human lets go, the simulated Shadow grasp carries the object to the end (+1 s) without dropping it (6 windows; R→H fails for the recorded role-swap data as well, see the full table). Spin / untouched motion: recorded data contain tracking noise, lower than recorded is better. FID uses a motion encoder trained to recognise objects + hand-over phases; the Independent baseline scoring best shows it is not sensitive to interaction quality, so read FID as single-agent motion realism only.
