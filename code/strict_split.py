"""E12 stricter L2 ("L2-session"): hold out one whole recording SESSION of every application.

Usage: python strict_split.py <flows.npz> <out_dir> [n_seeds=3]

Session rule (from the capture file names): nonvpn_netflix_capture2.pcap and vpn_netflix_capture2.pcap are the VPN and
non-VPN copy of the same recording, so they share the session key "capture2" ("newcapture1", "long_capture1" are their own
sessions). For every application with at least 2 sessions, the seed picks ONE session; ALL its files (VPN and non-VPN)
are the test set, everything else is training. An application with a single session (Vimeo) stays in training.
Compared with L2 (30% of the files of each class) this also keeps the VPN copy of a test recording out of training.
All 8 models of Table 1. Output: results_strict.csv
"""
import os

import numpy as np
import pandas as pd

import extra as E
import fair_eval as F

y, fid, app, files = F.y, F.fid, F.D["app"], [str(f) for f in F.D["files"]]
N_SEEDS = min(3, F.N_SEEDS)

app_of_file = {int(f): str(app[np.where(fid == f)[0][0]]) for f in np.unique(fid)}


def session_key(f):
    rest = files[f][:-5].split("_", 1)[1]                      # drop "vpn_" / "nonvpn_"
    return rest[len(app_of_file[f]):].replace("_", "")          # e.g. "capture2", "newcapture1"


def split_session(seed):
    rng = np.random.RandomState(seed)
    test_files, held = set(), []
    for a in sorted(set(app_of_file.values())):
        fs = [f for f in app_of_file if app_of_file[f] == a]
        keys = sorted(set(session_key(f) for f in fs))
        if len(keys) < 2:
            continue                                            # single session: cannot be held out
        k = keys[rng.randint(len(keys))]
        test_files |= {f for f in fs if session_key(f) == k}
        held.append(f"{a}:{k}")
    te = np.isin(fid, list(test_files))
    return np.where(~te)[0], np.where(te)[0], "; ".join(held)


rows = []
for seed in range(N_SEEDS):
    tr, te, held = split_session(seed)
    print(f"seed {seed}: train {len(tr)}, test {len(te)}, classes in test {sorted(set(F.CATS[c] for c in np.unique(y[te])))}, held out: {held}", flush=True)
    for name, p, tt in E.run_all(tr, te, seed):
        m = F.metrics(y[te], p)
        rows.append(dict(level="L2-session", model=name, seed=seed, n_test=len(te), acc=m["acc"], macro_f1=m["macro_f1"], held_out=held))
        print(f"E12 {name:22s} s{seed} f1={m['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(F.OUT, "results_strict.csv"), index=False)
print("done")
