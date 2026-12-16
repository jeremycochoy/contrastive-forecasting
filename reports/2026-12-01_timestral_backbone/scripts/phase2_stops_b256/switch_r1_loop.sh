#!/bin/bash
# cf#513, 2026-12-16, on cf-513aj: wait for the end of the running R1 40k b4 score (its summary), then stop the old score
# loop of R1 (PID 198768, all scores of the box count) and start score_loop_gpu.sh of R1 on GPU 1.
R=/workspace/cf513/timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k; S=$R/eval/40k/b4_3c5e53e4/gift_eval_results/summary.txt
until [ -s "$S" ]; do sleep 5; done
sleep 2; kill 198768 && echo "$(date -u +%FT%TZ) switch: the old score loop of R1 (198768) stopped after the 40k b4 score"
sleep 2; pgrep -af "python3 .*/[s]core[.]py .*timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k" && echo "a score of R1 runs: no switch" && exit 2
cd $R && CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_loop_gpu.sh >> logs/score_loop.log 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) switch: score_loop_gpu.sh of R1 started on GPU 1"
