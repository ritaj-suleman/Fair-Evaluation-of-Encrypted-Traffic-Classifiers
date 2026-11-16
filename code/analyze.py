"""Tables, statistics and figures from results_*.csv.   Usage: python analyze.py <out_dir> <flows.npz>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy import stats as st
from sklearn.metrics import confusion_matrix, f1_score

OUT, NPZ = sys.argv[1], sys.argv[2]
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
D = np.load(NPZ, allow_pickle=True)
CATS = sorted(set(D["cat"].tolist()))
y = np.array([CATS.index(c) for c in D["cat"]])
files, fid, app = D["files"], D["fid"], D["app"]
npk = D["stats"][:, 0]

M = pd.read_csv(os.path.join(OUT, "results_main.csv"))
P = np.load(os.path.join(OUT, "preds_seed0.npz"))
LV = ["L1", "L2", "L3a", "L3b"]
LVN = {"L1": "L1 random split", "L2": "L2 split by file", "L3a": "L3a non-VPN→VPN", "L3b": "L3b VPN→non-VPN"}
PAL = ["#2E7D5B", "#E9A03B", "#3B82A0", "#D9534F", "#8E6BBF", "#7FB77E", "#F2C94C", "#555555"]  # frog-green led
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
models = [m for m in ["Majority", "KNN", "RandomForest", "GradBoost", "DF-CNN", "CEMA-Net-lite", "AECCN", "AECCN (oracle label)"]
          if m in set(M.model)]
col = {m: PAL[i % len(PAL)] for i, m in enumerate(models)}

# ------------------------------------------------------------ main table
g = M.groupby(["level", "model"]).macro_f1.agg(["mean", "std"]).reset_index()
acc = M.groupby(["level", "model"]).acc.agg(["mean", "std"]).reset_index()


def boot_ci(level, model, n=300):
    key = f"{level}|{model}"
    if key not in P.files:
        return (np.nan, np.nan)
    te, p = P[key]
    rng = np.random.RandomState(0)
    vals = [f1_score(y[te][i], p[i], average="macro", labels=range(len(CATS)), zero_division=0)
            for i in (rng.randint(0, len(te), len(te)) for _ in range(n))]
    return tuple(np.percentile(vals, [2.5, 97.5]))


rows = []
for m in models:
    r = {"model": m}
    for lv in LV:
        a = g[(g.level == lv) & (g.model == m)]
        b = acc[(acc.level == lv) & (acc.model == m)]
        if len(a):
            lo, hi = boot_ci(lv, m)
            r[f"{lv} macro-F1"] = f"{a['mean'].iloc[0]:.3f} ± {a['std'].iloc[0]:.3f}"
            r[f"{lv} 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
            r[f"{lv} acc"] = f"{b['mean'].iloc[0]:.3f}"
    mm = {lv: g[(g.level == lv) & (g.model == m)]["mean"].iloc[0] for lv in LV if len(g[(g.level == lv) & (g.model == m)])}
    r["optimism gap (L1 - worst)"] = round(mm["L1"] - min(mm.values()), 3)
    cost = M[(M.model == m) & (M.level == "L2")]
    # median over seeds: a few runs were slowed by other programs on the laptop, the median ignores such outliers
    r["params/nodes"] = int(cost.params.mean()); r["train s (L2)"] = round(cost.train_s.median(), 1)
    r["ms/flow (L2)"] = round(cost.infer_ms.median(), 4)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "table_main.csv"), index=False)
print(T.to_string())

# ------------------------------------------------------------ statistics
stat_rows = []
for lv in LV:
    sub = g[(g.level == lv) & (~g.model.str.contains("oracle")) & (g.model != "Majority")].sort_values("mean", ascending=False)
    if len(sub) < 2:
        continue
    a, b = sub.model.iloc[0], sub.model.iloc[1]
    xa = M[(M.level == lv) & (M.model == a)].sort_values("seed").macro_f1.values
    xb = M[(M.level == lv) & (M.model == b)].sort_values("seed").macro_f1.values
    try:
        w = st.wilcoxon(xa, xb).pvalue if np.any(xa != xb) else 1.0
    except ValueError:
        w = np.nan
    ta, pa = P[f"{lv}|{a}"]; tb, pb = P[f"{lv}|{b}"]
    ca, cb = pa == y[ta], pb == y[tb]
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    mc = st.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    stat_rows.append(dict(level=lv, best=a, second=b, mean_best=xa.mean(), mean_second=xb.mean(),
                          wilcoxon_p=w, mcnemar_b=n01, mcnemar_c=n10, mcnemar_p=mc))
S = pd.DataFrame(stat_rows)
S.to_csv(os.path.join(OUT, "table_stats.csv"), index=False)
print(S.to_string())

# ------------------------------------------------------------ Fig 1 grouped bars
fig, ax = plt.subplots(figsize=(9, 3.8))
w = 0.8 / len(models)
for i, m in enumerate(models):
    mu = [g[(g.level == lv) & (g.model == m)]["mean"].iloc[0] for lv in LV]
    sd = [g[(g.level == lv) & (g.model == m)]["std"].iloc[0] for lv in LV]
    ax.bar(np.arange(4) + i * w, mu, w, yerr=sd, color=col[m], label=m, capsize=1.5)
ax.set_xticks(np.arange(4) + 0.4 - w / 2, [LVN[l] for l in LV])
ax.set_ylabel(f"macro-F1 (mean ± std, {M.seed.nunique()} seeds)"); ax.set_ylim(0, 1.05)
ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
ax.set_title("Same models at fairness levels L1 (easy) to L3 (hard)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_levels.png"); plt.close()

# ------------------------------------------------------------ Fig 2 optimism gap
gap = T.set_index("model")["optimism gap (L1 - worst)"].drop("Majority", errors="ignore")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.barh(gap.index, gap.values, color=[col[m] for m in gap.index])
for i, v in enumerate(gap.values):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel("optimism gap = L1 macro-F1 − worst-level macro-F1"); ax.invert_yaxis()
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_optimism_gap.png"); plt.close()

# ------------------------------------------------------------ Fig 3 confusion matrices (best honest model)
best = g[(g.level == "L2") & (~g.model.str.contains("oracle")) & (g.model != "Majority")].sort_values("mean").model.iloc[-1]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, lv in zip(axs, ["L1", "L2", "L3a"]):
    te, p = P[f"{lv}|{best}"]
    cm = confusion_matrix(y[te], p, labels=range(len(CATS)), normalize="true")
    ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(CATS)), CATS, rotation=45, ha="right"); ax.set_yticks(range(len(CATS)), CATS)
    for i in range(len(CATS)):
        for j in range(len(CATS)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.5 else "black")
    ax.set_title(f"{best} — {LVN[lv]}", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_confusion.png"); plt.close()

# ------------------------------------------------------------ Fig 4 per-class F1 heatmap (L2 and L3a)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, lv in zip(axs, ["L2", "L3a"]):
    H = []
    for m in models:
        pcs = np.array([json.loads(s) for s in M[(M.level == lv) & (M.model == m)].per_class]).mean(0)
        H.append(pcs)
    ax.imshow(np.array(H), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(CATS)), CATS, rotation=45, ha="right"); ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(CATS)):
            ax.text(j, i, f"{H[i][j]:.2f}", ha="center", va="center", fontsize=7, color="white" if H[i][j] < 0.6 else "black")
    ax.set_title(f"per-class F1 — {LVN[lv]}", fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_per_class.png"); plt.close()

# ------------------------------------------------------------ Fig 5 ablation
AB = os.path.join(OUT, "results_ablation.csv")
if os.path.exists(AB):
    A = pd.read_csv(AB)
    ag = A.groupby(["level", "variant"]).macro_f1.agg(["mean", "std"]).reset_index()
    order = list(dict.fromkeys(A.variant))
    ag.to_csv(os.path.join(OUT, "table_ablation.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, lvs in zip(axs, [["L1", "L2"], ["L3a", "L3b"]]):
        w = 0.38
        for k, lv in enumerate(lvs):
            s = ag[ag.level == lv].set_index("variant").loc[order]
            ax.barh(np.arange(len(order)) + k * w, s["mean"], w, xerr=s["std"], label=LVN[lv], color=PAL[k * 3], capsize=1.5)
        ax.set_yticks(np.arange(len(order)) + w / 2, order); ax.invert_yaxis(); ax.set_xlim(0, 1.02)
        ax.set_xlabel("macro-F1 (GradBoost, mean ± std)")
        ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))   # below the plot
    axs[0].set_title("Ablation: remove / keep one input group"); fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_ablation.png", bbox_inches="tight"); plt.close()

# ------------------------------------------------------------ Fig 6 cost vs accuracy
c = M[M.level == "L2"].groupby("model").agg(f1=("macro_f1", "mean"), t=("train_s", "mean"), ms=("infer_ms", "mean"),
                                           par=("params", "mean")).drop("Majority", errors="ignore")
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
# label positions (dx, dy in points, alignment), chosen by hand per panel so that crowded points do not overlap
OFFS = {"t": {"KNN": (6, 6, "left"), "RandomForest": (-6, 9, "right"), "GradBoost": (6, 9, "left"), "DF-CNN": (9, -3, "left"),
              "AECCN": (-6, 7, "right"), "CEMA-Net-lite": (6, -13, "left"), "AECCN (oracle label)": (-6, -13, "right")},
        "ms": {"KNN": (6, 6, "left"), "RandomForest": (-6, 9, "right"), "GradBoost": (6, 9, "left"), "DF-CNN": (-9, -3, "right"),
               "AECCN": (-4, -14, "right"), "CEMA-Net-lite": (-6, 7, "right"), "AECCN (oracle label)": (-6, -13, "right")}}
for ax, xk, lab in zip(axs, ["t", "ms"], ["training time (s, log scale)", "inference (ms per flow, log scale)"]):
    for m, r in c.iterrows():
        dx, dy, ha = OFFS[xk].get(m, (6, 6, "left"))
        ax.scatter(r[xk], r.f1, s=40 + 90 * np.log10(max(r.par, 10)) / 6, color=col[m])
        ax.annotate(m, (r[xk], r.f1), fontsize=7, xytext=(dx, dy), textcoords="offset points", ha=ha)
    ax.set_xscale("log"); ax.set_xlabel(lab); ax.set_ylabel("macro-F1 at L2")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))     # plain numbers, no 6x10^-3 style
    ax.xaxis.set_minor_formatter(NullFormatter())                            # no crowded minor tick labels
    ax.margins(x=0.4, y=0.12)
fig.suptitle("Accuracy vs cost (marker size ~ parameters / tree nodes)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_cost.png", bbox_inches="tight"); plt.close()

# ------------------------------------------------------------ Fig 7 robustness
RB = os.path.join(OUT, "results_robustness.csv")
if os.path.exists(RB):
    R = pd.read_csv(RB)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, kind in zip(axs, ["timing jitter", "size padding"]):
        base = R[R.perturbation == "none"]
        for m in R.model.unique():
            sub = pd.concat([base.assign(strength=0), R[R.perturbation == kind]])
            s = sub[sub.model == m].groupby("strength").macro_f1.agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], s["std"], marker="o", label=m, color=col.get(m), capsize=2)
        ax.set_xlabel("log-normal σ on gaps" if "timing" in kind else "max random padding (bytes)")
        ax.set_title(kind)
    axs[0].set_ylabel("macro-F1 at L2"); axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig7_robustness.png"); plt.close()

# ------------------------------------------------------------ error analysis (best model, L2)
te, p = P[f"L2|{best}"]
cm = confusion_matrix(y[te], p, labels=range(len(CATS)))
pairs = sorted([(cm[i, j], CATS[i], CATS[j]) for i in range(len(CATS)) for j in range(len(CATS)) if i != j], reverse=True)[:6]
pd.DataFrame(pairs, columns=["count", "true", "predicted"]).to_csv(os.path.join(OUT, "table_confused_pairs.csv"), index=False)
bins = [(2, 4), (5, 9), (10, 19), (20, 20)]
lens = []
for lo, hi in bins:
    mk = (npk[te] >= lo) & (npk[te] <= hi)
    if mk.sum() > 10:
        present = np.unique(np.concatenate([y[te][mk], p[mk]]))
        lens.append(dict(packets=f"{lo}-{hi}", n=int(mk.sum()), classes_present=len(present),
                         accuracy=(y[te][mk] == p[mk]).mean(),
                         macro_f1_present_classes=f1_score(y[te][mk], p[mk], average="macro", labels=present, zero_division=0)))
pd.DataFrame(lens).to_csv(os.path.join(OUT, "table_f1_by_length.csv"), index=False)
wrong = np.where(p != y[te])[0]
rng = np.random.RandomState(0)
pick = rng.choice(wrong, min(20, len(wrong)), replace=False)
pd.DataFrame([dict(file=files[fid[te[i]]], app=app[te[i]], true=CATS[y[te[i]]], predicted=CATS[p[i]],
                   n_packets=int(npk[te[i]]), first5_sizes=D["size"][te[i]][:5].astype(int).tolist(),
                   first5_dirs=D["dir"][te[i]][:5].astype(int).tolist()) for i in pick]
             ).to_csv(os.path.join(OUT, "table_20_errors_for_manual_check.csv"), index=False)

# ------------------------------------------------------------ comparison with published results
pub = pd.DataFrame([
    ["Paper 3 CLET", "ISCX-VPN", "random split", 0.886, "accuracy"],
    ["Paper 7 CEMA-Net", "ISCX-VPN2016", "random split", 0.982, "accuracy"],
    ["Paper 8 AECCN", "USTC-TFC2016", "random split", 0.98, "accuracy"],
    ["Paper 9 CL-MetaFlow", "ISCX VPN+Tor", "5-way 5-shot, new classes", 0.620, "macro-F1"],
    ["Paper 4 (shallow baseline vs big models)", "ISCX-VPN, USTC-TFC", "correct per-flow split", np.nan, "scores collapse"],
], columns=["work", "dataset", "protocol", "reported", "metric"])
ours = []
for m in ["RandomForest", "GradBoost", "DF-CNN", "CEMA-Net-lite", "AECCN"]:
    if m in models:
        for lv in ["L1", "L2", "L3a"]:
            ours.append(["This work: " + m, "VNAT (subset)", LVN[lv],
                         g[(g.level == lv) & (g.model == m)]["mean"].iloc[0], "macro-F1"])
pd.concat([pub, pd.DataFrame(ours, columns=pub.columns)]).to_csv(os.path.join(OUT, "table_comparison.csv"), index=False)
print("analysis done; best honest model at L2:", best)

# ------------------------------------------------------------ E7 non-VPN only and E8 unseen application
NV = os.path.join(OUT, "results_nonvpn.csv")
if os.path.exists(NV):
    N = pd.read_csv(NV)
    ng = N.groupby(["level", "model"]).macro_f1.agg(["mean", "std"]).reset_index()
    ng.to_csv(os.path.join(OUT, "table_nonvpn.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ms = [m for m in models if m in set(N.model)]
    w = 0.38
    for k, lv in enumerate(["L1", "L2"]):
        s = ng[ng.level == lv].set_index("model").loc[ms]
        ax.bar(np.arange(len(ms)) + k * w, s["mean"], w, yerr=s["std"], capsize=2, label=LVN[lv], color=PAL[k * 3])
    ax.set_xticks(np.arange(len(ms)) + w / 2, ms, rotation=25, ha="right")
    ax.set_ylabel(f"macro-F1 (mean ± std, {N.seed.nunique()} seeds)"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))      # outside, right of the bars
    ax.set_title("Non-VPN flows only (payload bytes are meaningful)")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig8_nonvpn_only.png", bbox_inches="tight"); plt.close()

UA = os.path.join(OUT, "results_unseen_app.csv")
if os.path.exists(UA):
    U = pd.read_csv(UA)
    piv = U.groupby(["app", "model"]).recall.mean().unstack().round(3)
    order = ["netflix", "vimeo", "youtube", "rdp", "ssh", "rsync", "scp", "sftp"]
    piv = piv.loc[[a for a in order if a in piv.index], [m for m in models if m in piv.columns]]
    piv.to_csv(os.path.join(OUT, "table_unseen_app.csv"))
    wrong = U[U.model == "GradBoost"].groupby("app").main_wrong.agg(lambda s: s.value_counts().index[0])
    wrong.to_csv(os.path.join(OUT, "table_unseen_app_main_wrong_gradboost.csv"))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.imshow(piv.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right"); ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.6 else "black")
    ax.set_title("Unseen application: recall on an application the model never saw in training")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig9_unseen_app.png"); plt.close()

# ------------------------------------------------------------ E9 DF-CNN 10 vs 30 epochs (non-VPN only)
DE = os.path.join(OUT, "results_dfcnn_epochs.csv")
if os.path.exists(DE):
    E = pd.read_csv(DE)
    de = E.groupby(["level", "epochs"])[["test_macro_f1", "train_macro_f1"]].agg(["mean", "std"])
    de.columns = ["_".join(c) for c in de.columns]
    de.reset_index().to_csv(os.path.join(OUT, "table_dfcnn_epochs.csv"), index=False)

# ------------------------------------------------------------ E10 duplicates (L1, with / without exact-duplicate removal)
DDP = os.path.join(OUT, "results_dedup.csv")
if os.path.exists(DDP):
    Q = pd.read_csv(DDP)
    dd = Q.groupby(["model", "data"]).agg(n=("n", "first"), n_repeated=("n_repeated", "first"),
                                          f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                                          acc_mean=("acc", "mean")).reset_index()
    dd.to_csv(os.path.join(OUT, "table_dedup.csv"), index=False)
    print(dd.to_string())

# ------------------------------------------------------------ L3 with non-VPN also cut into 20-packet windows (Table 7)
WIN = os.path.join(OUT, "l3_windows", "results_main.csv")
if os.path.exists(WIN):
    Wd = pd.read_csv(WIN)
    Dw = np.load(os.path.join(os.path.dirname(NPZ), "flows_allwin.npz"), allow_pickle=True)
    rows = []
    for m in [m for m in models if "oracle" not in m]:
        r = {"model": m}
        for lv in ["L3a", "L3b"]:
            for tag, src in [("original", M), ("windows", Wd)]:
                v = src[(src.level == lv) & (src.model == m)].macro_f1
                r[f"{lv} {tag}"] = f"{v.mean():.3f} ± {v.std():.3f}"
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_l3_windows.csv"), index=False)
    pd.DataFrame([dict(data="original", train_nonvpn=int((D["vpn"] == 0).sum()), vpn=int((D["vpn"] == 1).sum())),
                  dict(data="windows", train_nonvpn=int((Dw["vpn"] == 0).sum()), vpn=int((Dw["vpn"] == 1).sum()))]
                 ).to_csv(os.path.join(OUT, "table_l3_windows_sizes.csv"), index=False)

# ------------------------------------------------------------ E11 second dataset (Table 8, Figure 10)
CDP = os.path.join(OUT, "results_crossdata.csv")
if os.path.exists(CDP):
    Cd = pd.read_csv(CDP)
    SET3 = ["same dataset (VNAT, split by file)", "VNAT to ISCX", "ISCX to VNAT"]
    cg = Cd.groupby(["model", "setting"]).macro_f1.agg(["mean", "std"])
    tab = pd.DataFrame({m: {s: f"{cg.loc[(m, s), 'mean']:.3f} ± {cg.loc[(m, s), 'std']:.3f}" for s in SET3} for m in models}).T
    tab.index.name = "model"; tab.to_csv(os.path.join(OUT, "table_crossdata.csv"))
    ms = [m for m in models if "oracle" not in m]
    fig, ax = plt.subplots(figsize=(8.5, 3.6)); w = 0.27
    for k, s in enumerate(SET3):
        ax.bar(np.arange(len(ms)) + k * w, [cg.loc[(m, s), "mean"] for m in ms], w,
               yerr=[cg.loc[(m, s), "std"] for m in ms], capsize=2, label=s, color=PAL[[0, 3, 2][k]])
    ax.set_xticks(np.arange(len(ms)) + w, ms, rotation=25, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"macro-F1, 3 classes (mean ± std, {Cd.seed.nunique()} seeds)")
    ax.set_title("Second dataset: same dataset against a new dataset")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig10_crossdata.png", bbox_inches="tight"); plt.close()

# ------------------------------------------------------------ E12 stricter L2 (Table 9, Figure 11)
STP = os.path.join(OUT, "results_strict.csv")
if os.path.exists(STP):
    St = pd.read_csv(STP)
    old = M[(M.level == "L2") & (M.seed.isin(St.seed.unique()))]            # current L2, same seeds
    rows = []
    for m in models:
        a = old[old.model == m].macro_f1; b = St[St.model == m].macro_f1
        rows.append(dict(model=m, l2_mean=a.mean(), l2_std=a.std(), session_mean=b.mean(), session_std=b.std(), drop=a.mean() - b.mean()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_strict.csv"), index=False)
    ms = [m for m in models if "oracle" not in m]
    sx_ = pd.DataFrame(rows).set_index("model").loc[ms]
    fig, ax = plt.subplots(figsize=(8.5, 3.6)); w = 0.38
    ax.bar(np.arange(len(ms)), sx_.l2_mean, w, yerr=sx_.l2_std, capsize=2, label="L2 split by file (same seeds)", color=PAL[0])
    ax.bar(np.arange(len(ms)) + w, sx_.session_mean, w, yerr=sx_.session_std, capsize=2, label="L2-session (one whole session held out)", color=PAL[3])
    ax.set_xticks(np.arange(len(ms)) + w / 2, ms, rotation=25, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"macro-F1 (mean ± std, {St.seed.nunique()} seeds)"); ax.set_title("Stricter test: hold out a whole recording session")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig11_strict.png", bbox_inches="tight"); plt.close()

# ------------------------------------------------------------ E13 shortcut test (Table 10)
SCP = os.path.join(OUT, "results_shortcut.csv")
if os.path.exists(SCP):
    Sc = pd.read_csv(SCP)
    Sc.groupby(["shortcut", "model", "level"]).macro_f1.agg(["mean", "std"]).reset_index().to_csv(os.path.join(OUT, "table_shortcut.csv"), index=False)

# ------------------------------------------------------------ E14 padding training (Table 11, Figure 12)
PTP = os.path.join(OUT, "results_padtrain.csv")
if os.path.exists(PTP) and os.path.exists(os.path.join(OUT, "results_robustness.csv")):
    Pt = pd.read_csv(PTP); Rb = pd.read_csv(os.path.join(OUT, "results_robustness.csv"))
    clean_tr = pd.concat([Rb[Rb.perturbation == "none"].assign(test_pad=0),
                          Rb[Rb.perturbation == "size padding"].assign(test_pad=lambda d: d.strength.astype(int))])
    rows = []
    for m in ["GradBoost", "RandomForest", "DF-CNN"]:
        for pad in (0, 32, 128, 512):
            rows.append(dict(model=m, test_pad=pad,
                             trained_on_clean=clean_tr[(clean_tr.model == m) & (clean_tr.test_pad == pad)].macro_f1.mean(),
                             trained_on_padded_128=Pt[(Pt.model == m) & (Pt.test_pad == pad)].macro_f1.mean()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_padtrain.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for m in ["GradBoost", "RandomForest", "DF-CNN"]:
        s = pd.DataFrame(rows); s = s[s.model == m]
        ax.plot(s.test_pad, s.trained_on_clean, "o--", color=col[m], label=f"{m}, trained on clean")
        ax.plot(s.test_pad, s.trained_on_padded_128, "s-", color=col[m], label=f"{m}, trained on padded (128)")
    ax.set_xlabel("max random padding in the test flows (bytes)"); ax.set_ylabel("macro-F1 at L2"); ax.set_ylim(0, 1.0)
    ax.set_title("Does training on padded flows help?")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(f"{FIG}/fig12_padtrain.png", bbox_inches="tight"); plt.close()

# ------------------------------------------------------------ E15 packets needed (Figure 13)
PKP = os.path.join(OUT, "results_packets.csv")
if os.path.exists(PKP):
    Pk = pd.read_csv(PKP)
    pg = Pk.groupby(["model", "packets"]).macro_f1.agg(["mean", "std"]).reset_index()
    pg.to_csv(os.path.join(OUT, "table_packets.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for m in pg.model.unique():
        s = pg[pg.model == m]
        ax.errorbar(s.packets, s["mean"], s["std"], marker="o", capsize=2, color=col.get(m), label=m)
    ax.set_xticks(sorted(pg.packets.unique())); ax.set_xlabel("number of packets the model sees"); ax.set_ylabel("macro-F1 at L2")
    ax.set_ylim(0, 1.0); ax.set_title("How many packets are needed?")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig13_packets.png", bbox_inches="tight"); plt.close()
