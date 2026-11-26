#!/bin/bash
# user 25/11: one job at a time on the GPU. bài-5 v2 training is paused (SIGSTOP) while L-CoM-Diff jobs run, then resumed.
L=/home/smart/paper_lcomdiff/logs/progress.txt; cd /home/smart/paper_lcomdiff
while systemctl --user is-active -q lcom_full552b; do sleep 120; done
/home/smart/paper_fm/venv/bin/python src/eval_all.py model_medsegdiff --mc 5 --steps 12 --slice_bs 64 --sets nlst_ext > logs/eval_model_medsegdiff_nlst.log 2>&1
echo "$(date -u '+%F %T') eval medsegdiff nlst_ext mc5x12 exit $?" >> $L
systemctl --user kill -s SIGCONT cf_chain_v2; echo "$(date -u '+%F %T') bai5 v2 training resumed (SIGCONT)" >> $L
