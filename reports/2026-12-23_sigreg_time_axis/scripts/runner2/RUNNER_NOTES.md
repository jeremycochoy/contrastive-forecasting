# Runner notes: cf#528 run 2 (run_brief_r2.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run2/run_brief_r2.md. Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528`. This runner: `experiment: https://github.com/jeremycochoy/contrastive-forecasting/issues/528`.
Go: PR #529 comment 8048591303, code 0efdb47f (code files = a000b0f6). Worktree /tmp/contrastive-forecasting-528, branch
feature/contrastive-forecasting-528.

## Box

- cf-528b = vast 67822681, machine 48293, 2 x RTX PRO 6000 Blackwell Server Edition (97,887 MiB), Texas, 3.8556 USD/h (with
  the 1,050 GB disk), download 0.0027 USD/GB. ssh -p 24973 root@154.59.156.9. CPU quota 61.4 (cgroup v1), nproc 256.
- Rented 22:41:40 UTC with `vastrun-forward --force create instance 28705698 --ssh --direct --disk 1050 ...` (vastrun-kit#45:
  vastrun-provision has --disk 60 only), key attached with `vastrun-forward --force attach ssh`, marker with
  `vastrun-rename 67822681 cf-528b --force`. First box 67821915 (machine 48308, 60 GB enforced): destroyed 22:41 UTC, 5 min, 0.30 USD.
- Destroy at the end by hand: `vastrun-destroy 67822681 cf-528b` (after the last score on elisa and each save in S3).
- Tonk: machine cf-528b; gpu-booking GPU 0 did:key:z6Mk6zFgmDtQvrriHnWgE9213YirRC59bwNPeTfS6AZR7csK, GPU 1
  did:key:z6MkjLaC12pVZTJrgFtnvuEktBbMMBvzrKd2tQkN4nLsTsN. Retract all at the end.

## State

- Copy: copy_gift_anon.sh (main, 16 workers) + copy_gift_part.sh part_a and part_b (16 workers each), from 22:45-22:51 UTC;
  about 360 MB/s together. Then start_box.sh step 1 runs check_local_copy.py --sha256.
- Base: setup_box2.sh done 22:50 (gcc, GIFT-Eval data md5 match, imports, code md5 3cabb37a113defb03b121e2bb8522543 MATCH).
- GPU tests 0efdb47f: both GPUs, test_kernels 127 passed, test_sigreg_batch 9 passed, test_sigreg_time 6 passed.
- Speed (speed_synth2.sh, GPU 0, synthetic rows): run 2 about 8.97 steps/s, 5,443 MiB; run 1 about 9.04 steps/s, 5,171 MiB.
- args_check.py: PASS (logs/args_check.txt).
- No 2k save: latent2.sh measures the 1k and 5k saves. [S64] across 0.0907 (1k), 0.1068 (5k); run 1 0.2959 (1k), 0.9480 (5k).

## Next

1. start_box.sh (logs/start_box.log): copy check, code md5, run folder, GPUs free, supervise + jobs_box + puller, trainer checks.
2. 2k check: check_2k.py + latent2.sh (after the 5k save is on elisa). PR comment + message.
3. 10k and 20k scores (ts, ts_c8192, ts_c1024): PR comment + message for each.
4. End: FINAL file for pull.sh, md5 check, collect.sh, commit, destroy, Tonk retract, last comment with uptime and cost.

## Reference scores (GM-MASE / GM-CRPS, 97 configurations; ts = context 32,768)

| stop | label | [S64] | run 1 |
|---|---|---|---|
| 10k | ts | 1.0282 / 0.7015 | 1.7958 / 1.2206 |
| 10k | ts_c8192 | 1.0088 / 0.6865 | 1.7148 / 1.1698 |
| 10k | ts_c1024 | 1.0098 / 0.6917 | 1.5707 / 1.0581 |
| 20k | ts | 0.9436 / 0.6499 | 1.8006 / 1.2189 |
| 20k | ts_c8192 | 0.9359 / 0.6447 | 1.7134 / 1.1606 |
| 20k | ts_c1024 | 1.0007 / 0.6850 | 1.5800 / 1.0661 |
| 80k | ts | 0.8909 / 0.6024 | 1.8044 / 1.3233 |
| 80k | ts_c8192 | 0.8910 / 0.6014 | 1.7213 / 1.2645 |
| 80k | ts_c1024 | 0.9523 / 0.6504 | 1.5776 / 1.1591 |

PR comment drafts: /home/jupyter/cf_runs/cf-528/runner2_drafts/ (never in the report folder).

## Reference latent cosines (2 series at the same patch / lag 1 / lag 512; results/latent_position.csv of run 1)

| stop | [S64] | run 1 |
|---|---|---|
| 10k | 0.0974 / 0.2208 / 0.0242 | 0.9885 / 0.4926 / -0.0667 |
| 20k | 0.0930 / 0.2290 / -0.0111 | 0.9484 / 0.4084 / -0.0415 |
| 40k | 0.0923 / 0.2471 / -0.0135 | 0.9214 / 0.4420 / -0.0641 |
| 60k | 0.0901 / 0.2484 / -0.0132 | 0.8940 / 0.4417 / -0.0600 |
| 80k | 0.0891 / 0.2464 / -0.0199 | 0.8805 / 0.4708 / -0.0575 |

The Orchestrator, 2026-12-24 23:5x UTC: continue to 80k with no change; at each stop, the 3 cosines beside the scores; send the
10k and 20k scores as soon as each exists. Credit: 84.42 USD at 23:43 UTC; message the Orchestrator if under 25 USD before the 80k scores.

## Events

- 00:40 UTC: SCORE FAILED 10k ts: score.py reads paper/data/gift_eval/seasonal_naive.csv, and the code copy had no paper/.
  00:42: the file (git 0efdb47f, md5 f2a6debaecc39fce06ecec7b22828e7d, = 6d0067a1) added to both copies; tree md5 b91fc7f5ad05c8dbb868696ff3560599
  on both sides (logs/code_fix_naive.log). 00:43: fix_score.sh 10 ts 1 (score.py --resume: 97 rows reused), end ok.
- 10k ts: GM-MASE 1.6173, GM-CRPS 1.1332; cosines 0.055 / 0.999 / 0.963. PR comment 8051186335, message sent.
- Latent run 2: 20k 0.036 / 1.000 / 0.937; 40k 0.027 / 1.000 / 0.974.
- Credit 176.71 USD at 00:44 UTC (a top-up). cf-528b 7.86 USD at 2 h 2 min.
- 01:13 UTC: TRAINER END (code 0, 80k). 20k ts: 1.5348 / 1.1899 (PR comment 8052180955). 80k ts: 1.7263 / 1.3266.
- 02:1x UTC, the Orchestrator: do NOT destroy cf-528b at the end of run 2. Keep it with /workspace/gift for a possible run 3
  (do nothing for run 3 before its go with FLAGS). Message the Orchestrator when run 2 is complete and both GPUs are free. With no
  go by 04:00 UTC, the Orchestrator destroys the box itself.
- 02:1x UTC: run 3 brief (run_brief_r3.md, d873fe98). Prepared: runner3/ scripts, code_d873fe98 on elisa and box (tree md5
  815ea6280ce12a351534f4fc75f86f4e), the run folder box_run/<run 3> on elisa, latent_r2.py with the 5k references (R2: [S64]
  0.496, run 1 0.905, run 2 0.997). 02:18 UTC the user: "Wait. We talk": run 3 on hold, no trainer, no GPU tests.
- 80k: ts 1.7263 / 1.3266, c8192 1.6669 / 1.2806, c1024 1.5601 / 1.2144. 40k ts 1.6413 / 1.2582.
- 02:5x UTC, the Orchestrator: run 3 new design, new code (--sigreg-residual 1, SIGReg of r = h_{t+1} - f_t on the batch axis,
  target N(0, 0.73/K)); FLAGS --teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1, new run3.env with the
  go commit. The 5k stop rule is dropped (only NaN/inf stops). New 5k check: the variance of each coordinate of r against 0.73.
  Keep cf-528b until 04:30 UTC. Still on hold until the go. The runner3/ scripts need the new commit and FLAGS at the go.
- Correction of PR comment 8054374694 ("4 saves"): md5_record.tsv has 53 rows for 48 files: 5 more copies of 15k, 30k (2 times), 45k and the 50k optimizer file, each with the md5 of its first copy (0 files with 2 md5). s3_record.tsv has 49 rows for 48 files: the 80k head again ("already in S3"). The cause: `cut | grep -q` under pipefail in pull.sh can give a false "not recorded" or "not in S3". No file on elisa or in S3 changed.
