# Runner notes: 4 runs on cf-528e (run_brief_4runs.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run3/run_brief_4runs.md (2026-12-25 14:51 UTC). Orchestrators: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528` (3Sphere, 3Clean) and `orchestrate: jeremycochoy/contrastive-forecasting#513
[590f85]` ([S64+Lrep], [S64-muP-1.45M]).

| Name | Run (on disk) | Code | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|
| 3Sphere | run 3b, resumed 50k to 80k | 33e5df3d | 60 80 | /workspace/cf528/<run 3b> | cf-528/3sphere_cf-528e | manual/cf_runs/cf-528/<run 3b>/ckpt |
| [S64+Lrep] | ..._rep1c_sphere_..._d2z80k | 4f5f4dc7 | 10 20 40 80 | /workspace/cf513/<run> | cf-513/<run> (+ results_box/) | manual/cf_runs/cf-513/<run>/ckpt |
| [S64-muP-1.45M] | ..._d128h4_..._mups64_..._d2z80k | 4f5f4dc7 | 10 20 40 80 | /workspace/cf513/<run> | cf-513/<run> (+ results_box/) | manual/cf_runs/cf-513/<run>/ckpt |
| 3Clean | run 3d, ..._sigregresprespherec095_... | the go commit | 10 20 40 60 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

## Box

- cf-528e = vast 67946192, machine 154851, 4 x RTX 5090 (32,607 MiB), Ontario CA, 224 CPU threads (cgroup quota 107.5), 281 GB
  RAM, disk 1,050 GB. 3.0117 USD/h + disk 0.2917 USD/h = 3.3034 USD/h; download 2.6 USD/TB. ssh -p 40325 root@76.71.90.228.
  torch 2.9.1+cu130 (pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime, as runs 1 to 3c).
- The ranking: offers4.py (offers_total.py of run 3b with WORK_H 4.1 h; logs/offers_4gpu_all.txt): 23.19 USD for the job, the
  lowest of the 4-GPU offers of 32 GB or more (the second: 25.64 USD, Illinois, a copy of 3.1 h).
- Rented 14:54:13 UTC: rent4.sh (vastrun-forward create instance --disk 1050, vastrun-kit#45 is open), then the kit boot and
  ssh functions, vastrun-rename (logs/rent_cf-528e.log). The grep of rent4.sh missed the contract ID (the output has single
  quotes now): the boot and ssh steps ran by hand; the instance API key is removed from the log.
- Tonk: machine cf-528e did:key:z6MkHGqUYc3tjAjKeQqnowZFJZt1ArzVWAXoPQB19YwXkhnm; gpu-booking GPU 0
  did:key:z6MkBfTz3nQDnqzfH5CS3kyuH9xHisxdYvwf1FF8VRs4XChS, GPU 1 did:key:z6Mk3kgnWyT9NC5W24EbguXhzp9YUxdUUX2XumxJ8pCtJJ5L,
  GPU 2 did:key:z6MkHxJNzeJXiESdxKrJoPUi1spp7DAMrVpb2ypFCYAd6gT4, GPU 3 did:key:z6Mk6awKGWdW25rNSdJ4roQci1Gg5zubgpyYLnqW5Yf5Vc6W
  (`tonk retract gpu-booking <id>`, then `tonk retract machine <id>`).
- About 15:05 to 15:10 UTC the box was offline (vast status "offline", ssh timed out; the host did not reboot). The copy
  continued: part_a and part_b failed one try (name resolution) and started again. setup_box4.sh ran a second time (try 1:
  the GIFT-Eval md5 check failed on the broken ssh).
- Destroy at the end by hand: `vastrun-destroy 67946192 cf-528e`, after the last score of each run on elisa and each save in S3
  (sizes and md5). Then retract the Tonk entries.

## Before the trainers

- Copy: copy_gift_anon.sh (main, 16 workers) + copy_gift_part.sh part_a and part_b (16 workers each), from 14:56:36 UTC.
- Base: setup_box4.sh (setup_box3b.sh of run 3b): gcc; GIFT-Eval data md5 match; imports rc 0; code 33e5df3d tree md5
  4045c5bf525f603d15093bdd087b6c3a (= run 3b) and 4f5f4dc7 cce912e983b5cb5923f7f692e939450a: MATCH on the box.
- Run folders: make_run4.sh (logs/make_run4_<tag>.log). The 6 scripts of [S64], unchanged. 3Sphere: the run.env of run 3b with
  STOPS 60 80 and MAX_HEADS=4, and the 50k pair of run 3b in checkpoints/ (md5 298d469d... and 3b62bb42... = md5_record.tsv
  of run 3b). lrep and mup: the [S64] run.env with the brief FLAGS, code 4f5f4dc7, no Hub token, HF_HUB_OFFLINE=1,
  STOPS 10 20 40 80, MAX_HEADS=4.
- Args checks (args_check4.py, logs/args_check_<tag>.txt): all PASS. 3Sphere: 76 args = run 3b, 0 differ; the arch_config =
  the 50k save; the RATE_FLAGS = the 50k optimizer file (linear, 80,000, 1e-3, 10,000). lrep: only rep_weight (0 -> 1),
  rep_positive (pair -> constant), run_name. mup: only width (64 -> 128), mup, mup_rule, mup_init_input (0.3 -> 1),
  mup_init_output (0 -> 1), run_name; 1,450,315 parameters. 3Clean (79a3b5cc, before the go): only residual_before_sphere,
  residual_variance (0.72 -> 0.95), run_name. 4f5f4dc7 against f2c21236 on the [S64] FLAGS: the same 68 keys; new: completep
  false, the 4 mup_* constants, mup_rule None.
- muP check before the start (mup_check.py on a CPU build): 1,450,315 parameters; lr_mult 0.5 on 28 hidden weights (0.5015 on
  the 6 mlp.w3: SwiGLU 341/171); attention scale 0.125 in 6 layers; no weight of the muP class "output" (34 hidden, 8 input),
  thus no output init factor. The cf#513 orchestrator (15:2x UTC): "my brief was wrong on that item"; start with the brief
  FLAGS, and run the same check on the real 0k save.
- GPU tests (gpu_tests4.sh, 15:13:49 to 15:20:27 UTC, during the copy): 33e5df3d on GPUs 0 and 3: test_kernels 128 passed,
  test_sigreg_residual 11 passed. 4f5f4dc7 on GPUs 1, 2 and 3: test_kernels 137 passed. All rc 0.
- The queue: jobs4.py (the order of the brief; jobs_box.sh of runs 1 to 3c for 4 GPUs). A test on elisa with fake run folders
  (fake trainers, heads and scores): the 3 trainers on GPUs 0, 1, 2; the order of the groups; a late run (3Clean) on the first
  free GPU; RUN END of each run; QUEUE END only with no file HOLD.

PR comment drafts: /home/jupyter/cf_runs/cf-528/runner4_drafts/ (never in the report folder).

## Run

- 15:26:37 UTC: the copy ends (925 GB in 30 min, 519 MB/s; the main copy and both parts: rc 0, try 2 after the drop).
  15:35:14 UTC: COPY CHECK PASS (check_local_copy.py --sha256, 24 workers): 6,370 of 6,370 files with the size and the sha256
  of the Hub (8.0 min, 1,916 MB/s).
- start4.sh: the codes (md5 = elisa), the GPU tests (rc 0), the 3 run folders (md5 on both sides; 3Sphere holds the 50k pair,
  md5 298d469d... and 3b62bb42...), the 4 GPUs free, jobs4.py (pid 23026, 15:36:17 UTC) with the file HOLD, the files go.
- 15:37:17 UTC: TRAINER START (jobs4.py): 3Sphere GPU 0, lrep GPU 1, mup GPU 2.
- INCIDENT (15:40:50 and 15:42:04 UTC): the 3Sphere trainer stopped at step 50,001, 2 times: "contrastive_forecasting::
  attention_backward() expected at most 12 argument(s) but received 14". 33e5df3d declares the operation with 12 arguments,
  4f5f4dc7 with 14 (dropout and seed). The trainers shared the torch.compile cache /tmp/torchinductor_root, and the 3Sphere
  process loaded a backward graph that a 4f5f4dc7 process compiled. Fix (15:42:5x UTC): `export TORCHINDUCTOR_CACHE_DIR=
  /workspace/inductor_cache/<tag>` in each run.env (box and box_run4/), before the 3rd start. No FLAG and no code changed. The
  2 lrep and mup trainers keep the shared cache in their running processes; their heads and scores use their own caches.
  Each start of the resume adds _r<n> (train.py run_name): the 2 failed starts left 2 empty CSVs (<run 3b>_r2_losses.csv,
  _r3_losses.csv); the training start is _r4 (saves <run 3b>_r4_60k, _r4_80k).
- start4.sh ended with ABORT at step 7 (15:41 UTC: the PID of the first 3Sphere start ended). start4_late.sh (steps 7 and 8 of
  start4.sh) at 15:44 UTC: each trainer has its GPU and the environment of run.env, nvidia-smi lists it on its GPU; the pullers.
- The 3Sphere check (check_resume.py, logs/resume_check/): "resumed <50k save> at step 50000", "the GPU generator continues
  from the save"; step 50,001 reads hf_rows_consumed 2,650,053 = run 3b at step 50,001. The mean of the terms: run 3b steps
  49,001 to 50,000 / the resume 50,001 to 50,400: loss 39.33 / 39.28, l_align 0.2616 / 0.2612, sigreg_e 2.75 / 2.68, sigreg_t
  4.52 / 4.51, sigreg_batch 9.75 / 9.81, sigreg_residual 11.85 / 11.84. The train.log loss is the loss of one step (68.73 at
  50,200: one step; run 3b has single steps of 60.76).
- The muP check on the real 0k save (step 250, logs/mup_check_0k.txt): = the CPU build; init factors 1.00 +/- 0.004.
- The rates: 6 to 8.6 steps/s each while the host load was 100 to 215 (15:45 UTC), then 9.5 (3Sphere), 12.9 (lrep) and 12.1
  (mup) steps/s at load 16 (15:50 UTC), GPUs 0 to 2 at 80 to 94 %.
- BUG of pull4.sh (15:45 to 15:50 UTC): line 36 (the PY line of the run-3c puller) set PREFIX=manual/cf_runs/cf-528/<run>/ckpt
  for each run, thus the first saves of lrep and mup (0k, 1k and their optimizer files: 8 objects) went to the cf-528 prefix.
  Fix: the PREFIX of line 36 removed; the lrep and mup pullers stopped by PID and started again (3Sphere and 3Clean have
  that prefix anyway: its puller did not stop). They put each save again under manual/cf_runs/cf-513/<run>/ckpt/ (size and
  ETag = elisa). The 8 objects under the cf-528 prefix: deleted after a check that each copy under cf-513 has the same size and
  ETag; 0 objects remain there (logs/s3_wrong_prefix_delete.txt; the old records: logs/s3_record_wrong_prefix_<tag>.tsv).
- 3Clean, prepared before the go (15:52 to 15:55 UTC): the clean pass of the code review is at cdbf3977 (PR #529, 15:49 UTC;
  against 79a3b5cc: train.py +4 lines, test_sigreg_residual.py, README.md; kernels.py = 33e5df3d). Code cdbf3977 on the box
  (SKIP_BASE=1 setup_box4.sh: tree md5 97b45798e3fc61e347dda9e98e96d88f MATCH). GPU tests of cdbf3977 on GPU 3 (own compile
  cache): test_kernels 128 passed, test_sigreg_residual 18 passed. The folder: make_run4.sh 3clean cdbf3977 (the 79a3b5cc folder
  moved to box_run4_prep/), on the box at /workspace/cf528/<run 3d> (md5 744a4a1f8cae287130037284a7054f97 both sides). Args
  check (logs/args_check_3clean.txt): PASS, only residual_before_sphere (false -> true), residual_variance (0.72 -> 0.95),
  run_name. Not in jobs4.json before the go.
- SLOWDOWN from about 16:20 UTC: the host disk. nvme0n1 is one consumer SSD (Lexar ARES 4TB) for the containers of the host;
  io.weight of this container on it: 100. At 16:35 UTC the device read 1,339 MB/s (21,274 IO/s, 61 KB) and this container 9
  MB/s; at 16:41 UTC the device 40 MB/s and this container 12 MB/s. io.pressure of the container: full avg10 77 to 86 %
  (16:34 to 16:57 UTC), with dips (14 % at 16:49 UTC). The progress (CSV rows): 3Sphere 4.6 to 6.7 steps/s, lrep and mup 4.8
  to 8.7 steps/s (normal 9.5 / 13 / 12); the lrep 10k head 57 min (2 to 7 steps/s), normal 37 min. Decision: keep cf-528e (a
  new box costs about the same: a copy of 30 min and a new setup). Fallback offer if it gets worse: 67171717 (Minnesota, 4 x
  RTX 5090, 4.11 USD/h, 2.6 USD/TB, 7 Gbps, reliability 0.9994).
- 16:53:00 UTC: TRAINER END of 3Sphere (80k, code 0; the 80k save and the final save). 16:53:22 UTC: HEAD END lrep 10k (GPU 3);
  then HEAD START 3Sphere 60k (GPU 3) and, 16:54:22 UTC, 80k (GPU 0): group 0 first (the brief).
- 16:5x UTC, the cf#528 orchestrator: no go of 3Clean; the vast credit is low (50.01 USD at 16:53 UTC); destroy cf-528e at once
  after the last score of 3Sphere and of the 2 cf#513 runs on elisa and each save in S3. The file HOLD removed (16:57 UTC).
- 17:41 UTC: the device read 38 MB/s at 729 IO/s in total; this container 5 to 6 MB/s at io.pressure 84 to 88 %. Trainers 4.3
  steps/s, heads 1.7 to 2.2 steps/s. The proposal (a partial move of the 7 cf#513 heads to offer 67171717) to the cf#528
  orchestrator. Its answer (17:5x UTC): no new box now (credit 43.14 USD at 17:42 UTC; the account spends 7 to 8.4 USD/h;
  rnd-1042-diff needs about 31 USD to 06:00 UTC). On cf-528e only: the 2 cf#513 trainers to 80k, the 3Sphere heads 60k and
  80k with their 6 scores, the 3 lrep 10k scores. The 7 heads (mup 10k; lrep and mup 20k, 40k, 80k) run later from the S3
  saves on a box with a fast disk. The partial move is a go only if vastrun-balance shows 70 USD or more before the end.
- 17:5x UTC: claim files on the box for the 7 heads (logs/claims/head_<k>k of lrep and mup: "held, no GPU"): jobs4.py starts
  none of them; RUN END of lrep after its 10k scores, of mup after its trainer. vastrun-balance 42.39 USD (17:50 UTC).
- 18:39:39 UTC: HEAD END 3Sphere 60k (GPU 3) and 80k (GPU 0) (15,000 steps; 1.2 to 7 steps/s). Then SCORE START 60k ts (GPU 0)
  and 60k ts_c8192 (GPU 3). The scores also wait on the disk (score.py in D state; 46 of about 200 log lines after 9 min; 229
  it/s against 761 it/s on cf-528d).
- 18:49 UTC: a copy of /workspace/gift-eval-data (1.5 GB) in RAM at /dev/shm/gift-eval-data (8 s; md5 of the tree
  17fcc7a62603f1e055467a83ac39e591 on both), and GIFT_EVAL=/dev/shm/gift-eval-data at the end of the run.env of 3Sphere and
  lrep (box and box_run4/). The next scores read the same data from RAM; the 2 running scores keep /workspace.
- 18:39:39 to 19:05:42 UTC: the 6 scores of 3Sphere (the GIFT-Eval data in RAM from 18:49 UTC): 60k ts 1.2243 / 0.8707, ts_c8192
  1.2060 / 0.8509, ts_c1024 1.3011 / 0.8876; 80k ts 1.1518 / 0.8199, ts_c8192 1.1413 / 0.8063, ts_c1024 1.2506 / 0.8522
  (GM-MASE / GM-CRPS, 97 configurations). RUN END 3Sphere 19:05:42 UTC. The final pair also in cf-528/permanent/
  (<run 3b>_3sphere_80k_final.pth and _final_optimizer.pth, md5 = md5_record.tsv).
- 18:57:09 UTC lrep and 18:57:21 UTC mup: TRAINER END at 80k (lrep code 0; mup code 143, the SIGTERM of stop_at.sh after its
  80k pair loaded; its final pair exists too). Each stop pair of both on elisa (md5 = box) and in S3.
- 18:5x UTC, the cf#528 orchestrator: the hold is off (the user, cf#513 session 18:51 UTC: "You use the credit." and "You are
  suppsoed to score as they come!"): the partial move is a go. 19:0x UTC: 3Clean is a go (credit 129.80 USD at 18:57 UTC), on
  its own GPU; then (19:1x UTC) no start with cdbf3977: a new commit (SIGReg on f before the sphere, the user) comes with the
  go in about 1 h. Keep its GPU free and its folder ready.
- Boxes: offer 67171717 (Minnesota) failed at the create (success False, intended_status stopped, "preempted"): contract
  67978403 destroyed with --force (my own create call, label cf-528f, no marker: ssh refused; 0.05 USD).
  cf-528f = vast 67978581, offer 65791009, machine 160743, Finland, 4 x RTX 5090, 4.219 USD/h with the disk, 2.6 USD/TB, 8.7
  Gbps; disk md0 of 2 KIOXIA KCD8XRUG3T84 (enterprise NVMe): 5.7 GB/s write, 4.1 GB/s read, random 64 KB O_DIRECT QD1 11,438
  IO/s (750 MB/s), io.pressure 0; 128 threads (quota 61), 503 GB RAM. Rented 18:57:27 UTC. Job: the 7 cf#513 heads.
  cf-528g = vast 67979214, offer 28705698, machine 48293, Texas datacenter, 2 x RTX PRO 6000 Blackwell Server (97,887 MiB),
  3.856 USD/h, 2.67 USD/TB, 18 Gbps; Samsung PM1743 + PM9A3 NVMe: 3.0 GB/s write, 4.0 GB/s read, random 64 KB QD1 8,698 IO/s
  (570 MB/s); 256 threads, 1 TB RAM. Rented 19:01 UTC. Job: 3Clean (GPU 0 the trainer; GPU 1 up to 3 heads or scores at once:
  jobs4.py "slot_gpu", tested with fake runs). The 8-GPU offers had 0.7 to 2.7 Gbps (a copy of 1 to 2.5 h): 2 boxes are faster.
- Copies: cf-528f from 19:01:22 UTC, cf-528g from 19:03:59 UTC (3 processes each, 0.5 to 0.6 GB/s). setup_box4.sh of both
  (19:05 to 19:07 UTC): GIFT-Eval md5 match, imports rc 0, code 4f5f4dc7 (cf-528f) and cdbf3977 (cf-528g) MATCH.
- cf-528f run folders: box_run4f/<run>: run.env, score.env and the scripts of cf-528e; the saves of the 7 stops (md5 =
  md5_record.tsv of the cf-528e copy); logs/trainer.end (no trainer there). jobs4f.json: one group, the stops in the order of
  the brief, each head then its 3 scores. Pullers: PULL_D=/home/jupyter/cf_runs/cf-513/box_cf-528f/<run>, RESULTS_BOX = the
  results_box/ of the run. start4f.sh: the GPU tests during the copy, the copy check, the RAM copy of the GIFT-Eval data, the
  folders, jobs4.py, the pullers.
- 19:08:44 UTC: PULL END mup (cf-528e): 64 files, 0 mismatch; 38 .pth files on elisa, 38 in S3.
- 19:10:43 to 19:12:43 UTC: the 3 lrep 10k scores (ts 0.9989 / 0.6885, ts_c8192 0.9814 / 0.6778, ts_c1024 1.0114 / 0.6924);
  QUEUE END of cf-528e 19:12:43 UTC. PULL END: 3sphere 102 files, mup 64, lrep 95, each 0 mismatch; audit_s3.py: 20, 38, 40
  .pth files, 0 problem; fetch_box_logs4.sh: 22 files, 0 mismatch.
- 19:20:20 UTC: cf-528e destroyed by hand (`vastrun-destroy 67946192 cf-528e`): uptime 4 h 26 min, 13.36 USD, plus about 2.4
  USD of download. Its Tonk entries retracted (the machine, 4 GPU bookings).
- 19:2x UTC: commit a9e3397a (3Sphere: scores.csv +6 rows, the r4 losses, eval/60k and 80k, the head losses, the logs, the
  runner scripts), pushed; only these paths (`git commit -- <paths>`: the worktree is shared with the orchestrator).
- 3Clean: the go at 19:2x UTC with 6ca9d28a (SIGReg of f before the sphere: --sigreg-f-t 1 --sigreg-f-batch 1), then 19:2x UTC
  0ba21599 (c = 0.73 in place of 0.95; the code outside reports/ = 6ca9d28a: the tree md5 b0c31720abd543c06440ab078279edd9 of
  both). GPU tests of that tree on cf-528g GPUs 0 and 1: test_kernels 128, test_sigreg_residual 18, test_sigreg_f 9 passed.
  Args check (logs/cf-528g/args_check_3clean_0ba21599.txt): PASS, only residual_before_sphere, residual_variance (0.72 ->
  0.73), sigreg_f_t, sigreg_f_batch (0 -> 1) and run_name. The folders of 79a3b5cc, cdbf3977 and 6ca9d28a: box_run4_prep/,
  never run. start4g.sh stopped by hand once (PID 2551214) for the new run name, then started again.
- cf-528f GPU tests: GPU 1 failed at the start ("ABORT: no pytest": the 4 tests made the venv at the same time); run again at
  19:25:42 UTC: 137 passed (the first log: gpu_tests_4f5f4dc7_gpu1_try1.txt on the box). gpu_tests4.sh now takes a lock (flock)
  around the venv.
- cf-528f (19:32 to 21:43 UTC): the copy 925 GB in 30 min; copy check PASS (6,370 of 6,370, about 1.5 min); test_kernels of
  4f5f4dc7 137 passed on each GPU; /dev/shm GIFT-Eval md5 = cf-528e. 19:34:56 UTC the 4 first heads (mup 10k, lrep 20k, mup 20k,
  lrep 40k: 7.0 steps/s lrep, 5.7 steps/s mup), then each head's 3 scores, then mup 40k, lrep 80k, mup 80k. RUN END lrep
  21:21:59 UTC (9 of 9), mup 21:32:59 UTC (12 of 12); QUEUE END 21:32:59 UTC. ts (32,768), GM-MASE / GM-CRPS: lrep 20k 0.9344 /
  0.6386, 40k 0.9042 / 0.6126, 80k 0.8896 / 0.6052; mup 10k 0.9441 / 0.6381, 20k 0.8776 / 0.6001, 40k 0.8617 / 0.5888, 80k
  0.8637 / 0.5916 ([S64] 80k 0.8909 / 0.6024). All 24 score files in /home/jupyter/cf_runs/cf-513/<run>/results_box/.
  PULL END (box_cf-528f/<run>): lrep 110 files, mup 142 files, 0 mismatch; audit_s3: 12 and 16 .pth files, 0 problem;
  fetch_box_logs4.sh (logs/cf-528f/box): 20 files, 0 mismatch. 21:42:59 UTC: cf-528f destroyed by hand (`vastrun-destroy
  67978581 cf-528f`): 2 h 45 min, 11.65 USD, plus about 2.4 USD of download. Tonk entries retracted.
- cf-528g (3Clean): the copy 925 GB in 40 min (19:44:02 UTC); copy check PASS (1.3 min, 12 GB/s). 19:47:34 UTC TRAINER START (GPU
  0, PID 15675). start4g.sh stopped at its CSV check by error (the header ends with \r\n: the last column did not match); the
  CSV has sigreg_f_t and sigreg_f_batch, 747 finite rows at 19:50 UTC; the puller started by hand (19:50:15 UTC). 7.1 to 7.4
  steps/s, GPU 0 at 72 to 93 %: the 2 more SIGReg terms of 3Clean (run 3b on an RTX 5090 of cf-528d: 12.1 steps/s). The 1k and
  5k saves on elisa and in S3 at 20:02 UTC. Heads at once on GPU 1 (2 heads at a time: 3.4 steps/s each, the same total rate).
  10k scores: ts 1.7570 / 1.1961, ts_c8192 1.6622 / 1.1360, ts_c1024 1.5702 / 1.0631.
- 3Clean end: TRAINER END 22:55:15 UTC (80k, code 0; 80,000 CSV rows, 0 non-finite). Heads 10k to 80k and 15 of 15 scores; RUN
  END and QUEUE END 23:48:50 UTC. ts (32,768), GM-MASE / GM-CRPS: 10k 1.7570 / 1.1961, 20k 1.7920 / 1.2045, 40k 1.7946 /
  1.2923, 60k 1.7989 / 1.2392, 80k 1.7927 / 1.2181. PULL END: 212 files, 0 mismatch; audit_s3.py: 48 .pth files, 0 problem;
  fetch_box_logs4.sh (logs/cf-528g/box): 18 files, 0 mismatch. The final pair also in cf-528/permanent/ (md5 = md5_record.tsv).
  23:53:43 UTC: cf-528g destroyed by hand (`vastrun-destroy 67979214 cf-528g`): 4 h 51 min, 18.72 USD, plus about 2.5 USD of
  download. Tonk entries retracted. No box and no Tonk entry of this runner remains. vastrun-balance: 76.31 USD at 23:54 UTC.
- The cost of the 3 boxes: cf-528e 13.36 + cf-528f 11.65 + cf-528g 18.72 + the failed contract 0.05 = 43.78 USD (vastrun-status
  "Spent"), plus about 7.3 USD for the 3 downloads of 924 GB.
- The ste-lint gate of the report (rnd .vale/ste-lint.sh: the comments and docstrings of each Python file) passes on
  scripts/runner4/*.py. Commit 15b32413 of the orchestrator removed 9 semicolons from 3 of them. The same fixes are in this folder.
