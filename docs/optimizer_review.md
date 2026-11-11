# Independent review of scripts/refine/refine.py (2026-11-10)
Reviewer: separate agent, read-only review of refine.py, compare.py, audit.py, classify.py, run_gfm.py.
Verified against the code before acting.

Key findings (adopted in refine_v2.py):
1. Robot penetration / touch / human-robot term used every 6th robot vertex -> under-measured. (v2: dense ::2 for penetration)
2. Evaluation partly circular (same holding windows/contact rule as the losses); tips metric counted buried tips. (eval v2)
3. Weight imbalance: pen = sum over vertices (mm^2, ~1e4) vs data means (~1-10) -> drift 20-31 mm. (v2: per-vertex means, rebalanced)
4. Object: free 6-DoF per frame, no rotation smoothing, rotation about mesh origin. (v2: shared offset + smooth residual about centroid)
5. Candidate/stability vertex sets fixed from input; touch = any vertex. (v2: thumb + opposing-finger pad contact; rigid attachment priors)
6. Hard 2 cm phase masks computed from the input (GFM output in the cascade). (v2: hysteresis from RAW, ramped weights)
7. No guardrail against cm-scale "fixes". (v2: wrist p95 >30 mm / object >20 mm or >10 deg -> flag)
8. Cascade anchored to GFM output. (v2: init from GFM, data term on RAW, anisotropic along camera ray)
Not adopted yet: physics simulation check, multi-view reprojection/point-cloud agreement, B-spline object residual,
finger joint-limit table, per-subject betas, phase re-estimation after a first pass.
