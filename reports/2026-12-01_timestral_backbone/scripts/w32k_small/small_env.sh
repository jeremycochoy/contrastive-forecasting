# cf#513, 2026-12-21 (run_small_elisa_brief.md): the names of the small runs. Source it after TAG=S64, S128, S64S or S128S.
# S64S and S128S: the sphere runs (the order of the orchestrator, about 13:5x UTC: the FLAGS of S64 or S128 with
# --latent-sphere true, from step 0, on the reviewed sphere commit). It sets RUN, D (the elisa run folder), OTHER (the tag
# of the other run of the same kind), ORUN, BASE (the tag of the run of the same size with no sphere), WIDTH, HEADS,
# PARAMS (the trainable parameters of the brief, with no sphere), CF, W.
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_small
S64_RUN=timestral_w32768_d64h4_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
S128_RUN=timestral_w32768_d128h8_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
S64S_RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128S_RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
case ${TAG:-} in
  S64) RUN=$S64_RUN; OTHER=S128; ORUN=$S128_RUN; BASE=S64; WIDTH=64; HEADS=4; PARAMS=369536;;
  S128) RUN=$S128_RUN; OTHER=S64; ORUN=$S64_RUN; BASE=S128; WIDTH=128; HEADS=8; PARAMS=1450240;;
  S64S) RUN=$S64S_RUN; OTHER=S128S; ORUN=$S128S_RUN; BASE=S64; WIDTH=64; HEADS=4; PARAMS=369536;;
  S128S) RUN=$S128S_RUN; OTHER=S64S; ORUN=$S64S_RUN; BASE=S128; WIDTH=128; HEADS=8; PARAMS=1450240;;
  *) echo "small_env.sh: TAG must be S64, S128, S64S or S128S" >&2; return 2 2> /dev/null || exit 2;;
esac
D=$CF/elisa_train/$RUN
