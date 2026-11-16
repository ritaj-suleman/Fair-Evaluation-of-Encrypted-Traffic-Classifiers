"""Fair Evaluation Protocol: same models, three fairness levels, shortcut ablation, cost.

Usage: python fair_eval.py <flows.npz> <out_dir> [n_seeds=10] [levels, e.g. L3a,L3b] [start_seed=0, to resume]

Levels
  L1  random stratified flow split (what many papers do)
  L2  split by capture file (per category, ~30 % of files held out)
  L3a train on non-VPN captures, test on VPN captures  (cross-condition)
  L3b train on VPN captures, test on non-VPN captures
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(os.cpu_count() or 4)
NN_TRAIN_CAP = 20000
EPOCHS = int(os.environ.get("EPOCHS", 10))

D = np.load(sys.argv[1], allow_pickle=True)
OUT = sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
os.makedirs(OUT, exist_ok=True)

CATS = sorted(set(D["cat"].tolist()))
y = np.array([CATS.index(c) for c in D["cat"]])
fid, vpn = D["fid"], D["vpn"]
size, dirn, iat, stats, pay, ports = (D[k] for k in ["size", "dir", "iat", "stats", "pay", "ports"])

# ---------------------------------------------------------------- features
SET_A = np.hstack([size, iat, dirn, stats]).astype(np.float32)          # numeric
SET_B = (pay.astype(np.float32) / 255.0).reshape(-1, 1, 28, 28)         # 28x28 payload image
SET_C = np.stack([size / 1500.0, dirn, np.log1p(iat * 1000) / 5.0], 1).astype(np.float32)  # (N,3,20)
ALL = np.hstack([size, iat, dirn, stats, pay / 255.0, ports]).astype(np.float32)
_o = np.cumsum([0, 20, 20, 20, 6, 784, 3])
GROUPS = {                                   # column indices inside ALL
    "sizes": list(range(_o[0], _o[1])) + [_o[3] + 1, _o[3] + 2],
    "timing": list(range(_o[1], _o[2])) + [_o[3] + 5],
    "direction": list(range(_o[2], _o[3])) + [_o[3] + 3],
    "payload bytes": list(range(_o[4], _o[5])) + [_o[3] + 4],
    "first 100 payload bytes": list(range(_o[4], _o[4] + 100)),
    "ports/protocol": list(range(_o[5], _o[6])),
}


# ---------------------------------------------------------------- splits
def split(level, seed):
    n = len(y)
    idx = np.arange(n)
    if level == "L1":
        return train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
    if level == "L2":
        rng = np.random.RandomState(seed)
        test_files = set()
        for c in range(len(CATS)):
            fs = np.unique(fid[y == c])
            rng.shuffle(fs)
            test_files |= set(fs[: max(1, int(round(0.3 * len(fs))))].tolist())
        te = np.isin(fid, list(test_files))
        return idx[~te], idx[te]
    if level == "L3a":
        return idx[vpn == 0], idx[vpn == 1]
    if level == "L3b":
        return idx[vpn == 1], idx[vpn == 0]
    raise ValueError(level)


def cap_train(tr, seed, cap=NN_TRAIN_CAP):
    if len(tr) <= cap:
        return tr
    rng = np.random.RandomState(seed)
    per = cap // len(CATS)
    keep = []
    for c in range(len(CATS)):
        ids = tr[y[tr] == c]
        keep.append(rng.choice(ids, min(per, len(ids)), replace=False))
    return np.concatenate(keep)


def metrics(yt, yp):
    return dict(acc=accuracy_score(yt, yp),
                macro_f1=f1_score(yt, yp, average="macro", labels=range(len(CATS)), zero_division=0),
                per_class=f1_score(yt, yp, average=None, labels=range(len(CATS)), zero_division=0).tolist())


# ---------------------------------------------------------------- tabular models
def tab_models(seed):
    return {
        "Majority": lambda: DummyClassifier(strategy="most_frequent"),
        "KNN": lambda: KNeighborsClassifier(5, n_jobs=-1),
        "RandomForest": lambda: RandomForestClassifier(200, n_jobs=-1, random_state=seed),
        "GradBoost": lambda: HistGradientBoostingClassifier(max_iter=150, random_state=seed),
    }


def run_tabular(name, make, X, tr, te, seed, scale=False):
    Xtr, Xte = X[tr], X[te]
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = make()
    t0 = time.time(); m.fit(Xtr, y[tr]); tt = time.time() - t0
    t0 = time.time(); p = m.predict(Xte); ti = (time.time() - t0) / len(te)
    n_par = {"RandomForest": sum(t.tree_.node_count for t in m.estimators_) if hasattr(m, "estimators_") else 0,
             "GradBoost": sum(len(p_) for p_ in m._predictors) if hasattr(m, "_predictors") else 0}.get(name, 0)
    return p, tt, ti, n_par


# ---------------------------------------------------------------- neural models
class DFCNN(nn.Module):
    """Deep-Fingerprinting-style 1D CNN on the packet sequence (Set C)."""
    def __init__(self, k):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(),
                                 nn.Conv1d(o, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(),
                                 nn.MaxPool1d(2), nn.Dropout(0.1))
        self.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 64))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(64 * 2, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, k))

    def forward(self, x):
        return self.h(self.f(x))


class SmallCNN(nn.Module):
    """AECCN classifier: small 2D CNN on the 28x28 image (+ AE reconstruction channel)."""
    def __init__(self, k, cin):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(32 * 49, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, k))

    def forward(self, x):
        return self.f(x)


class CEMALite(nn.Module):
    """CEMA-Net-style: conv positional encoding (depthwise residual) + multi-scale
    depthwise attention + channel attention. Simplified re-implementation (no official code)."""
    def __init__(self, k, c=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, c, 3, stride=2, padding=1), nn.BatchNorm2d(c), nn.ReLU())
        self.pos = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.ms = nn.ModuleList([nn.Conv2d(c, c, s, padding=s // 2, groups=c) for s in (3, 5, 7)])
        self.mix = nn.Conv2d(c, c, 1)
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // 4, 1), nn.ReLU(), nn.Conv2d(c // 4, c, 1), nn.Sigmoid())
        self.down = nn.Sequential(nn.Conv2d(c, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
                                  nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, k))

    def forward(self, x):
        x = self.stem(x)
        x = x + self.pos(x)
        a = sum(m(x) for m in self.ms)
        x = x * torch.sigmoid(self.mix(a))
        x = x * self.ca(x)
        return self.head(self.down(x))


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU())
        self.d = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 784), nn.Sigmoid())

    def forward(self, x):
        return self.d(self.e(x)).view(-1, 1, 28, 28)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def fit_net(net, X, yy, seed, epochs=EPOCHS, bs=256, lr=2e-3):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(X) + bs - 1) // bs))
    Xt, yt = torch.from_numpy(X), torch.from_numpy(yy).long()
    cw = torch.tensor(len(yy) / (len(CATS) * np.maximum(np.bincount(yy, minlength=len(CATS)), 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=cw)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad(); lossf(net(Xt[b]), yt[b]).backward(); opt.step(); sched.step()
    return net


@torch.no_grad()
def predict_net(net, X, bs=2048):
    net.eval()
    out = [net(torch.from_numpy(X[i:i + bs])).argmax(1).numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)


def run_nn(name, tr, te, seed):
    tr = cap_train(tr, seed)
    torch.manual_seed(seed)
    if name == "DF-CNN":
        net = DFCNN(len(CATS)); Xtr, Xte = SET_C[tr], SET_C[te]
    elif name == "CEMA-Net-lite":
        net = CEMALite(len(CATS)); Xtr, Xte = SET_B[tr], SET_B[te]
    t0 = time.time(); fit_net(net, Xtr, y[tr], seed); tt = time.time() - t0
    t0 = time.time(); p = predict_net(net, Xte); ti = (time.time() - t0) / len(te)
    return p, tt, ti, n_params(net)


def run_aeccn(tr, te, seed):
    """Returns predictions for the label-free test and for the oracle (true class at test)."""
    tr = cap_train(tr, seed)
    torch.manual_seed(seed)
    K = len(CATS)
    aes, t0 = [], time.time()
    for c in range(K):
        ids = tr[y[tr] == c]
        ae = AE()
        if len(ids) > 1:
            Xc = SET_B[ids]
            opt = torch.optim.Adam(ae.parameters(), 2e-3)
            for _ in range(15):
                perm = torch.randperm(len(Xc))
                for i in range(0, len(Xc), 128):
                    b = torch.from_numpy(Xc[perm[i:i + 128].numpy()])
                    opt.zero_grad(); nn.functional.mse_loss(ae(b), b).backward(); opt.step()
        aes.append(ae.eval())

    @torch.no_grad()
    def recon(X, cls):                       # reconstruct each sample with the AE of class cls[i]
        out = np.zeros_like(X)
        for c in range(K):
            m = cls == c
            if m.any():
                out[m] = aes[c](torch.from_numpy(X[m])).numpy()
        return out

    @torch.no_grad()
    def best_ae(X):                          # label-free: AE with lowest reconstruction error
        errs = np.stack([((aes[c](torch.from_numpy(X)).numpy() - X) ** 2).reshape(len(X), -1).mean(1) for c in range(K)], 1)
        return errs.argmin(1)

    Xtr = np.concatenate([SET_B[tr], recon(SET_B[tr], y[tr])], 1)
    net = SmallCNN(K, 2)
    fit_net(net, Xtr, y[tr], seed)
    tt = time.time() - t0
    Xte = SET_B[te]
    t0 = time.time()
    p_honest = predict_net(net, np.concatenate([Xte, recon(Xte, best_ae(Xte))], 1))
    ti = (time.time() - t0) / len(te)
    p_oracle = predict_net(net, np.concatenate([Xte, recon(Xte, y[te])], 1))
    npar = n_params(net) + sum(n_params(a) for a in aes)
    return p_honest, p_oracle, tt, ti, npar


# ---------------------------------------------------------------- main loops
rows, preds = [], {}


def record(level, model, seed, te, p, tt, ti, npar):
    m = metrics(y[te], p)
    rows.append(dict(level=level, model=model, seed=seed, n_train=None, n_test=len(te), acc=m["acc"],
                     macro_f1=m["macro_f1"], per_class=json.dumps(m["per_class"]),
                     params=npar, train_s=tt, infer_ms=ti * 1000))
    if seed == 0:
        preds[f"{level}|{model}"] = np.stack([te, p])
    print(f"{level} {model:22s} s{seed} acc={m['acc']:.3f} f1={m['macro_f1']:.3f}  train={tt:.1f}s", flush=True)


def save():
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_main.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "preds_seed0.npz"), **preds)


if __name__ == "__main__":
    print("classes:", CATS, "N =", len(y), "files:", len(np.unique(fid)))
    levels = sys.argv[4].split(",") if len(sys.argv) > 4 else ["L1", "L2", "L3a", "L3b"]
    start = int(sys.argv[5]) if len(sys.argv) > 5 else 0       # resume: keep finished seeds < start, run the rest
    old = os.path.join(OUT, "results_main.csv")
    if start > 0 and os.path.exists(old):
        prev = pd.read_csv(old)
        rows.extend(prev[prev.seed < start].to_dict("records"))
        preds.update(dict(np.load(os.path.join(OUT, "preds_seed0.npz"))))
    for seed in range(start, N_SEEDS):
        for level in levels:
            tr, te = split(level, seed)
            for name, make in tab_models(seed).items():
                p, tt, ti, npar = run_tabular(name, make, SET_A, tr, te, seed, scale=(name == "KNN"))
                record(level, name, seed, te, p, tt, ti, npar)
            for name in ["DF-CNN", "CEMA-Net-lite"]:
                p, tt, ti, npar = run_nn(name, tr, te, seed)
                record(level, name, seed, te, p, tt, ti, npar)
            ph, po, tt, ti, npar = run_aeccn(tr, te, seed)
            record(level, "AECCN", seed, te, ph, tt, ti, npar)
            record(level, "AECCN (oracle label)", seed, te, po, tt, ti, npar)
            save()
    save()
    print("done")
