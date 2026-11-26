#!/bin/bash
cd /home/smart/paper_lcomdiff; PY=/home/smart/lung-nodule-ai-8001/backend/venv/bin/python; L=logs/progress.txt
for m in model_standard model_emv_3d_cnn model_sanet model_transunet model_swinunetr model_comdec model_nodulenet model_deeplung; do
  $PY src/eval_all.py $m > logs/eval_$m.log 2>&1; echo "$(date -u '+%F %T') eval $m exit $?" >> $L
done
for m in model_l_com_diff model_medsegdiff; do
  $PY src/eval_all.py $m --mc 5 --steps 12 --slice_bs 64 > logs/eval_$m.log 2>&1; echo "$(date -u '+%F %T') eval $m mc5x12 exit $?" >> $L
done
$PY src/eval_all.py model_l_com_diff --mc 10 --steps 50 --slice_bs 64 --sets lidc_dev --limit 50 --tag _mc10x50 > logs/eval_lcom_mc10x50.log 2>&1; echo "$(date -u '+%F %T') eval lcom mc10x50 subset exit $?" >> $L
echo "$(date -u '+%F %T') EVAL CHAIN DONE" >> $L
