#!/bin/bash
# AU-CoM classifier fix (user approved 24/11): MC maps for LIDC + NLST, then retrain/evaluate the classifier.
cd /home/smart/paper_lcomdiff; PY=/home/smart/lung-nodule-ai-8001/backend/venv/bin/python; L=logs/progress.txt; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY src/mc_maps.py --set lidc > logs/mc_lidc.log 2>&1; echo "$(date -u '+%F %T') mc_maps lidc exit $?" >> $L
$PY src/mc_maps.py --set nlst > logs/mc_nlst.log 2>&1; echo "$(date -u '+%F %T') mc_maps nlst exit $?" >> $L
if [ -f src/train_aucom.py ]; then $PY src/train_aucom.py > logs/train_aucom.log 2>&1; echo "$(date -u '+%F %T') train_aucom exit $?" >> $L; fi
$PY src/eval_all.py model_l_com_diff --mc 10 --steps 50 --slice_bs 32 --sets lidc_dev --tag _full > logs/eval_lcom_full552.log 2>&1; echo "$(date -u "+%F %T") eval lcom 10x50 FULL 552 exit $?" >> $L
echo "$(date -u '+%F %T') FIX CHAIN DONE" >> $L
