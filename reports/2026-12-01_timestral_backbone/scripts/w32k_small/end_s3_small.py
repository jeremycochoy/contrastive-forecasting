"""cf#513, 2026-12-21 (run_small_elisa_brief.md): end_s3_rep1c.py of w32k_c_rep1c for a small run (TAG S64 or S128): the
end copy (send: the logs of the trainer, the eval folders, the head finals and their optimizer files, one PUT each, ETag =
MD5) and the S3 complete check (check) of s3://model.artifacts/manual/cf_runs/cf-513/<run>/. end_s3_rep1c.py reads RUN and D
when it runs, thus this file sets them for the small run.
    /home/jupyter/rnd/.venv/bin/python3 end_s3_small.py <TAG> send|check [--stops "10 20 40 60 80"]
"""
import sys

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/w32k_c_rep1c")
import end_s3_rep1c as E  # noqa: E402

RUNS = {"S64": "timestral_w32768_d64h4_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k",
        "S128": "timestral_w32768_d128h8_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"}

if __name__ == "__main__":
    tag = sys.argv.pop(1)
    E.RUN = RUNS[tag]
    E.D = f"/home/jupyter/cf_runs/cf-513/elisa_train/{E.RUN}"
    sys.exit(E.main())
