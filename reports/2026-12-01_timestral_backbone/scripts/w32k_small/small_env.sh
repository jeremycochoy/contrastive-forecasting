# cf#513, 2026-12-21 (run_small_elisa_brief.md): the names of the 2 small runs. Source it after TAG=S64 or TAG=S128.
# It sets RUN, D (the elisa run folder), OTHER (the tag of the other run), ORUN, WIDTH, HEADS, PARAMS, CF, W.
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_small
S64_RUN=timestral_w32768_d64h4_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
S128_RUN=timestral_w32768_d128h8_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
case ${TAG:-} in
  S64) RUN=$S64_RUN; OTHER=S128; ORUN=$S128_RUN; WIDTH=64; HEADS=4; PARAMS=369536;;
  S128) RUN=$S128_RUN; OTHER=S64; ORUN=$S64_RUN; WIDTH=128; HEADS=8; PARAMS=1450240;;
  *) echo "small_env.sh: TAG must be S64 or S128" >&2; return 2 2> /dev/null || exit 2;;
esac
D=$CF/elisa_train/$RUN
