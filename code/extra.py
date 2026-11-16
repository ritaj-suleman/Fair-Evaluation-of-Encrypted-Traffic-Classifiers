"""Extra experiments.

E7  non-VPN-only study: all models at L1/L2 on non-VPN flows only (payload bytes are
    meaningful there), 5 seeds.   -> results_nonvpn.csv
E8  unseen-application test: train without one application, test only on it. -> results_unseen_app.csv

E9  DF-CNN on non-VPN-only data with 10 and 30 epochs.       -> results_dfcnn_epochs.csv

Usage: python extra.py <flows.npz> <out_dir> [n_seeds] [e7|e8|both|e9]   ("both" = e7 + e8)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import fair_eval as F

y, fid, vpn = F.y, F.fid, F.vpn
app = F.D["app"]
OUT = F.OUT
N_SEEDS = F.N_SEEDS
WHICH = sys.argv[4] if len(sys.argv) > 4 else "both"


def split_masked(level, seed, mask):
    idx = np.where(mask)[0]
    if level == "L1":
        return train_test_split(idx, test_size=0.3, stratify=y[idx], random_state=seed)
    rng = np.random.RandomState(seed)
    test_files = set()
    for c in range(len(F.CATS)):
        fs = np.unique(fid[mask & (y == c)])
        rng.shuffle(fs)
        test_files |= set(fs[: max(1, int(round(0.3 * len(fs))))].tolist())
    te = np.isin(fid[idx], list(test_files))
    return idx[~te], idx[te]


def run_all(tr, te, seed):
    """Yield (model name, predictions, train_s) for every model on this split."""
    for name, make in F.tab_models(seed).items():
        p, tt, _, _ = F.run_tabular(name, make, F.SET_A, tr, te, seed, scale=(name == "KNN"))
        yield name, p, tt
    for name in ["DF-CNN", "CEMA-Net-lite"]:
        p, tt, _, _ = F.run_nn(name, tr, te, seed)
        yield name, p, tt
    ph, po, tt, _, _ = F.run_aeccn(tr, te, seed)
    yield "AECCN", ph, tt
    yield "AECCN (oracle label)", po, tt


def e7():
    rows = []
    mask = vpn == 0
    for seed in range(N_SEEDS):
        for level in ["L1", "L2"]:
            tr, te = split_masked(level, seed, mask)
            for name, p, tt in run_all(tr, te, seed):
                m = F.metrics(y[te], p)
                rows.append(dict(level=level, model=name, seed=seed, acc=m["acc"], macro_f1=m["macro_f1"], n_test=len(te)))
                print(f"E7 nonVPN {level} {name:22s} s{seed} f1={m['macro_f1']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_nonvpn.csv"), index=False)


def e8():
    rows = []
    apps = ["netflix", "vimeo", "youtube", "rdp", "ssh", "rsync", "scp", "sftp"]
    for seed in range(min(3, N_SEEDS)):
        for a in apps:
            te = np.where(app == a)[0]
            tr = np.where(app != a)[0]
            for name, p, tt in run_all(tr, te, seed):
                ok = p == y[te]
                wrong = np.bincount(p[~ok], minlength=len(F.CATS))
                rows.append(dict(app=a, true_class=F.CATS[y[te][0]], model=name, seed=seed, n_test=len(te),
                                 recall=ok.mean(), recall_nonvpn=ok[vpn[te] == 0].mean() if (vpn[te] == 0).any() else np.nan,
                                 recall_vpn=ok[vpn[te] == 1].mean() if (vpn[te] == 1).any() else np.nan,
                                 main_wrong=F.CATS[int(wrong.argmax())] if wrong.sum() else ""))
                print(f"E8 unseen {a:8s} {name:22s} s{seed} recall={ok.mean():.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_unseen_app.csv"), index=False)


def e9():
    """Does a longer training budget explain the weak DF-CNN on non-VPN-only data?
    Same splits as E7, DF-CNN trained for 10 epochs (the budget of every other test) and for 30 epochs.
    We also score the model on its own training samples, to see if it is under-fitted."""
    rows = []
    mask = vpn == 0
    for seed in range(N_SEEDS):
        for level in ["L1", "L2"]:
            tr, te = split_masked(level, seed, mask)
            trc = F.cap_train(tr, seed)
            for epochs in (10, 30):
                F.torch.manual_seed(seed)
                net = F.fit_net(F.DFCNN(len(F.CATS)), F.SET_C[trc], y[trc], seed, epochs=epochs)
                f1_te = F.metrics(y[te], F.predict_net(net, F.SET_C[te]))["macro_f1"]
                f1_tr = F.metrics(y[trc], F.predict_net(net, F.SET_C[trc]))["macro_f1"]
                rows.append(dict(level=level, epochs=epochs, seed=seed, test_macro_f1=f1_te, train_macro_f1=f1_tr))
                print(f"E9 DF-CNN nonVPN {level} ep{epochs} s{seed} test={f1_te:.3f} train={f1_tr:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_dfcnn_epochs.csv"), index=False)


if __name__ == "__main__":
    if WHICH in ("e7", "both"):
        e7()
    if WHICH in ("e8", "both"):
        e8()
    if WHICH == "e9":
        e9()
    print("done")
