"""E11 second dataset: VNAT VPN windows <-> ISCX VPN windows, on the 3 classes both have (chat, voip, filetransfer).

Usage: python cross_dataset.py <flows.npz (VNAT)> <flows_iscx.npz> <out_dir> [n_seeds=3]

Three settings, all 8 models of Table 1 (same code as the other tests):
  same dataset   train and test on VNAT VPN windows (3 classes), split by capture file (like L2)
  VNAT -> ISCX   train on all VNAT VPN windows (3 classes), test on all ISCX windows
  ISCX -> VNAT   train on all ISCX windows, test on all VNAT VPN windows (3 classes)
Output: results_crossdata.csv
The two datasets are put in one file (data/flows_cross.npz) so that fair_eval.py can be reused as it is.
"""
import os
import sys

import numpy as np
import pandas as pd

KEEP = ["chat", "voip", "filetransfer"]
FIELDS = ["size", "dir", "iat", "stats", "pay", "ports", "fid", "vpn", "cat", "app"]
out_dir = sys.argv[3]
cross_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "flows_cross.npz")

# ---- 1. build the combined file: VNAT VPN windows of the 3 classes + all ISCX windows
V = np.load(sys.argv[1], allow_pickle=True)
I = np.load(sys.argv[2], allow_pickle=True)
mv = (V["vpn"] == 1) & np.isin(V["cat"], KEEP)
mi = np.isin(I["cat"], KEEP)
comb = {k: np.concatenate([V[k][mv], I[k][mi]]) for k in FIELDS}
comb["fid"] = np.concatenate([V["fid"][mv], I["fid"][mi] + 1000])       # file ids must not clash
comb["src"] = np.concatenate([np.zeros(mv.sum(), int), np.ones(mi.sum(), int)])   # 0 = VNAT, 1 = ISCX
np.savez_compressed(cross_path, **comb)
print("VNAT VPN windows:", int(mv.sum()), " ISCX windows:", int(mi.sum()), flush=True)

# ---- 2. reuse fair_eval.py (features, models) and extra.py (by-file split, run all models)
sys.argv = [sys.argv[0], cross_path, out_dir, sys.argv[4] if len(sys.argv) > 4 else "3"]
import fair_eval as F          # noqa: E402  (reads sys.argv at import, so the combined file is used)
import extra as E              # noqa: E402

src, y = comb["src"], F.y
N_SEEDS = min(3, F.N_SEEDS)
rows = []
for seed in range(N_SEEDS):
    vn, ix = np.where(src == 0)[0], np.where(src == 1)[0]
    settings = {"same dataset (VNAT, split by file)": E.split_masked("L2", seed, src == 0),
                "VNAT to ISCX": (vn, ix),
                "ISCX to VNAT": (ix, vn)}
    for setting, (tr, te) in settings.items():
        for name, p, tt in E.run_all(tr, te, seed):
            m = F.metrics(y[te], p)
            rows.append(dict(setting=setting, model=name, seed=seed, n_train=len(tr), n_test=len(te),
                             acc=m["acc"], macro_f1=m["macro_f1"]))
            print(f"E11 {setting:36s} {name:22s} s{seed} f1={m['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "results_crossdata.csv"), index=False)
print("done")
