# Phase 3: Fair evaluation of encrypted traffic classifiers (VNAT + ISCX)

Computer Networks research project. Hamna Daud (24i-0039), Ritaj Suleman (24i-0112).

Question: do the high scores of encrypted-traffic classifiers survive a fair test? We run the same 7 models
(majority baseline, KNN, Random Forest, Gradient Boosting, DF-CNN, CEMA-Net-lite, AECCN) on the public VNAT dataset
with four test levels (L1 random split, L2 split by capture file, L3a non-VPN to VPN, L3b VPN to non-VPN), 10 seeds,
plus ablation, noise, unseen-application, duplicate, shortcut, padding and second-dataset (ISCX) tests.

## Contents of this zip

| Path | What it is |
|---|---|
| `Phase3_Report_24i0039_24i0112.pdf` | The report (results, methods, contribution, limitations) |
| `README.md` | This file |
| `requirements.txt` | Python packages |
| `code/` | All scripts, `run_pipeline.sh` and the Kaggle notebook `Phase3_Kaggle_Reproduce.ipynb` |
| `results/` | Every result file behind the report: `results_*.csv` (raw, one row per seed), `table_*.csv` (final tables), `figures/`, logs, `iscx_map.csv` |

You can read all the numbers in `results/` without running anything. Table N in the report comes from the file listed under "Where each result comes from" below.

## Datasets (both public, not included in the zip)

1. **VNAT** (main dataset), MIT Lincoln Laboratory, 165 pcap captures, 10 applications, with and without VPN.
   - Page: https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat
   - File: https://archive.ll.mit.edu/datasets/vnat/VNAT_release_1.zip (34.5 GB)
   - You do **not** need the whole file. `code/download_vnat.py` reads the zip index with HTTP range requests and
     downloads only the first 25 MiB of each capture (about 231 MB transferred, about 1.2 GB on disk). It needs internet access.
2. **ISCX VPN-nonVPN 2016** (second dataset, only for the cross-dataset test), Draper-Gil et al., ICISSP 2016.
   - Page: https://www.unb.ca/cic/datasets/vpn.html
   - The original zips are very large, so we used the Kaggle copy named **`vpn-pcaps-iscx`** (search that name on Kaggle, Datasets tab).
   - Copy only these 9 `.pcap` files into `data/iscx_pcaps/`: `vpn_facebook_audio2`, `vpn_facebook_chat1a`, `vpn_facebook_chat1b`,
     `vpn_ftps_A`, `vpn_ftps_B`, `vpn_hangouts_audio1`, `vpn_hangouts_audio2`, `vpn_hangouts_chat1a`, `vpn_hangouts_chat1b`.
     (`data3.csv` and `dataprep.csv` in that dataset are not used.) The class of each file is in `results/iscx_map.csv`.
   - If you skip ISCX, everything else still runs; only `cross_dataset.py` (Table 8) needs it.

## Setup

```
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd code                                                    # run every command below from this folder
```

Folders created while running (relative to `code/`): `../data/vnat_pcaps/` (captures), `../data/*.npz` (flows made by `preprocess.py`), `../results/` (outputs).

## Run everything (about 4 hours on a 16-thread laptop CPU, no GPU)

```
./run_pipeline.sh            # or run the commands below one by one; do not run them in parallel (timings get distorted)
```

Exact commands (the number after the output folder is the number of seeds, seeds are 0 to n-1):

```
python download_vnat.py ../data/vnat_pcaps 25                       # first 25 MiB of each VNAT capture
python preprocess.py ../data/vnat_pcaps ../data/flows.npz main     # flows + the three input sets (used in the report)
python preprocess.py ../data/vnat_pcaps ../data/flows_allwin.npz allwin     # non-VPN also cut into 20-packet windows (Table 7)
python preprocess.py ../data/vnat_pcaps ../data/flows_nodedup.npz nodedup   # exact duplicates kept (duplicate test)
python preprocess.py ../data/iscx_pcaps ../data/flows_iscx.npz iscx         # 9 ISCX VPN captures (needs data/iscx_pcaps)
python fair_eval.py ../data/flows.npz ../results 10                          # main experiment: L1, L2, L3a, L3b
python fair_eval.py ../data/flows_allwin.npz ../results/l3_windows 10 L3a,L3b
python ablation.py ../data/flows.npz ../results 3 both                       # input ablation + noise/padding robustness
python extra.py ../data/flows.npz ../results 5 both                          # non-VPN only (5 seeds), unseen application (3 seeds)
python extra.py ../data/flows.npz ../results 5 e9                            # DF-CNN 10 vs 30 epochs
python dedup_test.py ../data/flows.npz ../data/flows_nodedup.npz ../results 10
python cross_dataset.py ../data/flows.npz ../data/flows_iscx.npz ../results 3   # second dataset (Table 8)
python strict_split.py ../data/flows.npz ../results 3                        # hold out a whole session (Table 9)
python shortcut_test.py ../data/flows.npz ../results 3                       # capture position / time / ports only (Table 10)
python padding_train.py ../data/flows.npz ../results 3                       # training on padded flows (Table 11)
python packet_curve.py ../data/flows.npz ../results 3                        # first 5, 10, 20 packets (Figure 13)
python analyze.py ../results ../data/flows.npz                               # tables, statistics, figures
```

If `fair_eval.py` is stopped, resume with: `python fair_eval.py ../data/flows.npz ../results 10 L1,L2,L3a,L3b <first_unfinished_seed>`.

Approximate times (16-thread laptop CPU): download a few minutes; each `preprocess.py` variant about 5 minutes; main experiment (10 seeds) about 1.5 hours;
L3 windows about 30 minutes; ablation + extra about 1 hour; dedup about 10 minutes; cross_dataset about 25 minutes; each of strict, shortcut, padding, packet curve about 10 minutes; analyze a few minutes.

## Reproduce everything on Kaggle (one notebook)

`code/Phase3_Kaggle_Reproduce.ipynb` re-runs the whole study with the report's seeds (main experiment 10 seeds, L3 windows 10, duplicates 10,
non-VPN-only 5, DF-CNN epochs 5, all other tests 3) and compares every new number with `results/`.

1. Upload this zip as a Kaggle Dataset (Datasets > New Dataset; Kaggle unzips it). Optional: also add the Kaggle dataset `vpn-pcaps-iscx` (needed only for the ISCX test).
2. New notebook > File > Import Notebook > `code/Phase3_Kaggle_Reproduce.ipynb`. Add Input: your dataset (and `vpn-pcaps-iscx`).
3. Settings: Internet On, Accelerator None, Persistence Files only. Then Save Version > Save & Run All (Commit).
   Data: if VNAT (the zip or extracted .pcap files) and the ISCX pcaps are attached as Kaggle inputs, the notebook uses them and cuts every VNAT capture to its first 25 MiB (what the report used); otherwise it downloads VNAT itself (needs Internet On).
4. Read the last cells: a table with PASS / DIFF per level and model, the number of rows within tolerance, and `STATUS: COMPLETE` or `PENDING steps`.
5. Kaggle has 4 CPU cores and a 12-hour limit; the full study needs roughly 12 to 16 hours there (4 hours on a 16-thread laptop). The notebook keeps a time budget,
   finishes the steps that fit and stops cleanly. If it prints `PENDING steps`, add the previous version's output (Add Input > Your Work > this notebook) and commit again; finished steps are skipped.
   Most likely two commits are enough.

Output files: `results/` (new results and logs), `reproducibility_rows.csv` (every compared number), `reproducibility_summary.csv` (main experiment).
Tolerance: 0.01 macro-F1 for Majority, KNN, Random Forest and Gradient Boosting (they should match almost exactly); 0.05 for the neural networks
(library versions and thread order change them slightly). Training times are not compared.

## Reproduction check (done on Kaggle, all tests and seeds)

`results/reproducibility_kaggle_summary.csv` holds the result of re-running the main experiment (10 seeds) on Kaggle with the notebook above.
KNN, Random Forest and Majority are identical at all four levels (same data, samples and splits). 27 of 32 level/model pairs matched on every seed
(0.01 for classic models, 0.05 for neural networks); 92.0 % of the 1,211 compared rows were within tolerance. The 5 other pairs are all at L3 and are judged on the worst
single seed: Gradient Boosting L3b (0.323 vs 0.316), DF-CNN L3b (0.364 vs 0.326), AECCN L3b (0.087 vs 0.063), AECCN with oracle label L3a (0.558 vs 0.539) and L3b
(0.089 vs 0.164; one seed differs strongly). These are weak, high-variance cases; library versions and thread order are the likely cause. The report's numbers come from the original run,
and the main conclusions are unchanged in the re-run.

## Where each result comes from (`results/`)

| Report item | File |
|---|---|
| Tables 1-3, Figures 1-5 | `results_main.csv` |
| Table 4, Figure 6 | `results_ablation.csv` |
| Figure 7 | `results_robustness.csv` |
| Table 5, Figure 8 | `results_nonvpn.csv` |
| Table 6, Figure 9 | `results_unseen_app.csv` |
| Table 7 | `l3_windows/results_main.csv` |
| Section 6.4 | `results_dfcnn_epochs.csv` |
| Section 3 (duplicates) | `results_dedup.csv` |
| Table 8, Figure 10 | `results_crossdata.csv` (+ `iscx_map.csv`) |
| Table 9, Figure 11 | `results_strict.csv` |
| Table 10 | `results_shortcut.csv` |
| Table 11, Figure 12 | `results_padtrain.csv` |
| Figure 13 | `results_packets.csv` |
| Section 8 (statistics) | `table_stats.csv` (made by `analyze.py`) |
| Section 10 (Kaggle re-run) | `reproducibility_kaggle_summary.csv` |

`table_*.csv` and `figures/` are the final tables and figures of the report, already included; `analyze.py` regenerates them from the `results_*.csv` files.
`results_main.csv` timing columns (Table 3) are medians over seeds; a few runs were slowed by other programs, so times are not exactly repeatable.

## Scripts (one line each, all in `code/`)

| Script | Purpose |
|---|---|
| `remote_zip.py` | reads single files out of the big VNAT zip over HTTP range requests (helper) |
| `list_vnat.py` | lists the captures inside the VNAT zip |
| `download_vnat.py` | downloads the first N MiB of every VNAT capture (we use 25) |
| `preprocess.py` | pcap to flows/windows, then input sets A (66 numbers), B (784 payload bytes), C (packet sequence). Variants: `main`, `allwin`, `nodedup`, `iscx` |
| `fair_eval.py` | main experiment: all models at L1, L2, L3a, L3b |
| `ablation.py` | input-group ablation and robustness (jitter, padding) |
| `extra.py` | non-VPN-only test, unseen-application test, DF-CNN epochs |
| `dedup_test.py` | L1 with and without exact duplicates |
| `cross_dataset.py` | VNAT VPN to ISCX VPN and back, 3 shared classes |
| `strict_split.py` | stricter L2: whole recording session held out |
| `shortcut_test.py` | models that see only capture position, time or ports |
| `padding_train.py` | training on padded flows |
| `packet_curve.py` | only the first 5, 10 or 20 packets |
| `analyze.py` | tables, bootstrap CI, Wilcoxon, McNemar, figures |
| `run_pipeline.sh` | all of the above in order |
| `Phase3_Kaggle_Reproduce.ipynb` | Kaggle check of the main results |

## Known limits (short; see Section 9.3 of the report)

One dataset for the main results (VNAT, first 25 MiB of each capture); the ISCX test has 3 classes and 9 VPN captures; CEMA-Net-lite and AECCN are our own smaller re-implementations;
VPN versus non-VPN also changes the sample unit (tested in Table 7); few recordings per application, so the split by file may still be optimistic.
