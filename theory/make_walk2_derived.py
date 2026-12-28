#!/usr/bin/env python
"""make_walk2_derived.py -- compress the 965 MB of walk2 per-coordinate arrays
into the handful of scalar statistics that the paper's Appendix F needs.

Reads results_walk2/walk2_*.npz and writes results_walk2/walk2_derived.json:
  key = file stem (walk2_<sur>_lr<lr>_eps<eps>_seed<seed>)
  value = {flip_hit_perstep, flip_surv_perstep, sat_eps,
           pmax_gt_0p1, pmax_gt_0p2}
so that theory/make_walk_tables.py can rebuild walk_numbers.tex without the
npz files (the derived json is ~100 KB and ships in the artifact).
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = os.path.join(ROOT, "results_walk2")
out = {}
for f in sorted(glob.glob(os.path.join(d, "walk2_*.npz"))):
    stem = os.path.basename(f)[:-4]
    z = np.load(f)
    tau = z["tau"].astype(np.int32)
    fl = z["sign_flips"].astype(np.int32)
    act = z["active_steps"].astype(np.int32)
    uT = z["u_T"].astype(np.float32)
    hit = tau > 0
    surv = ~hit
    eps = float(stem.split("_")[-2][3:])
    mx = np.abs(z["u_snap"].astype(np.float32)).max(axis=0)
    rec = dict(
        flip_hit_perstep=(float(np.median(fl[hit] / np.maximum(act[hit], 1))) if hit.any() else None),
        flip_surv_perstep=(float(np.median(fl[surv])) / 200.0 if surv.any() else None),
        sat_eps=float((np.abs(uT) >= eps - 1e-4).mean()),
        pmax_gt_0p1=float((mx > 0.1).mean()),
        pmax_gt_0p2=float((mx > 0.2).mean()),
    )
    out[stem] = rec
p = os.path.join(d, "walk2_derived.json")
json.dump(out, open(p, "w"))
print("wrote", p, len(out), "cells", os.path.getsize(p), "bytes")
