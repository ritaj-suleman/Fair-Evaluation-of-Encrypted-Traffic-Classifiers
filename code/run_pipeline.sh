#!/bin/bash
# Runs every experiment, one after another (so timings are not distorted).
# Run from the code folder:  ./run_pipeline.sh      (needs data/vnat_pcaps and data/iscx_pcaps, see README.md)
# Total: about 4 hours on a laptop CPU. Remove the lines you do not need.
set -e
mkdir -p ../results

# 1. data -> flows (about 5 minutes each)
python preprocess.py ../data/vnat_pcaps ../data/flows.npz main
python preprocess.py ../data/vnat_pcaps ../data/flows_allwin.npz allwin
python preprocess.py ../data/vnat_pcaps ../data/flows_nodedup.npz nodedup
python preprocess.py ../data/iscx_pcaps ../data/flows_iscx.npz iscx

# 2. main experiment, 10 seeds (about 1.5 hours), and L3 with windows on both sides (about 30 minutes)
python fair_eval.py ../data/flows.npz ../results 10 > ../results/log_main.txt 2>&1
python fair_eval.py ../data/flows_allwin.npz ../results/l3_windows 10 L3a,L3b > ../results/log_l3_windows.txt 2>&1

# 3. extra tests
python ablation.py ../data/flows.npz ../results 3 both > ../results/log_ablation.txt 2>&1       # 3 seeds (fixed inside the script)
python extra.py ../data/flows.npz ../results 5 both > ../results/log_extra.txt 2>&1              # e7 non-VPN only: 5 seeds; e8 unseen application: 3 seeds
python extra.py ../data/flows.npz ../results 5 e9 > ../results/log_dfcnn_epochs.txt 2>&1         # e9 DF-CNN 10 vs 30 epochs: 5 seeds
python dedup_test.py ../data/flows.npz ../data/flows_nodedup.npz ../results 10 > ../results/log_dedup.txt 2>&1

# 4. second dataset and stricter tests, 3 seeds each
python cross_dataset.py ../data/flows.npz ../data/flows_iscx.npz ../results 3 > ../results/log_crossdata.txt 2>&1
python strict_split.py ../data/flows.npz ../results 3 > ../results/log_strict.txt 2>&1
python shortcut_test.py ../data/flows.npz ../results 3 > ../results/log_shortcut.txt 2>&1
python padding_train.py ../data/flows.npz ../results 3 > ../results/log_padtrain.txt 2>&1
python packet_curve.py ../data/flows.npz ../results 3 > ../results/log_packets.txt 2>&1

# 5. tables, statistics and figures
python analyze.py ../results ../data/flows.npz > ../results/log_analyze.txt 2>&1

echo ALLDONE
