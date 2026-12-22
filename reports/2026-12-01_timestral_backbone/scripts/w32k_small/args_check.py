"""cf#513, 2026-12-21 (run_small_elisa_brief.md): checks 1 and 2 of a small run of the recipe of run C, on the CPU of elisa.
  1. The resolved args (vars(parse_args(FLAGS)) of the code folder) of the small run differ from those of run C only in
     width, heads, encoder_layers, forecaster_layers, run_name and data_root.
  2. parse_args gives the layers, the width and the heads of the brief, patch 16 and forecast block 64.
It also counts the trainable parameters of the model (train.build on the CPU, --compile false), the count of the brief
(run C: 11,531,264). Exit code 0: PASS, 1: FAIL.
    python3 args_check.py <code folder> <run.env of run C> <run.env of the small run> <encoder> <forecaster> <width> <heads>
        <parameters of the brief>
"""
import subprocess
import sys

ALLOWED = {"width", "heads", "encoder_layers", "forecaster_layers", "run_name", "data_root"}


def flags(path):
    out = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", path],
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def main():
    code, env_c, env_s = sys.argv[1:4]
    enc, fc, width, heads, params = map(int, sys.argv[4:9])
    sys.path.insert(0, code)
    import torch
    import train
    a_c, a_s = vars(train.parse_args(flags(env_c))), vars(train.parse_args(flags(env_s)))
    bad = 0
    print("Check 1: the resolved args (vars(parse_args)) that differ from run C:")
    for k in sorted(set(a_c) | set(a_s)):
        if a_c.get(k, "(absent)") != a_s.get(k, "(absent)"):
            ok = k in ALLOWED
            bad += not ok
            print(f"  {k}: run C {a_c.get(k, '(absent)')}, small run {a_s.get(k, '(absent)')}: "
                  f"{'allowed' if ok else 'NOT ALLOWED'}")
    same = sum(1 for k in a_c if k in a_s and a_c[k] == a_s[k])
    print(f"  {same} args equal; {'PASS' if not bad else 'FAIL'}: the differences are only in {', '.join(sorted(ALLOWED))}")
    s = train.parse_args(flags(env_s))
    got = (s.encoder_layers, s.forecaster_layers, s.width, s.heads, s.patch, s.forecast_block)
    want = (enc, fc, width, heads, 16, 64)
    ok2 = got == want
    print(f"Check 2: parse_args gives encoder {s.encoder_layers} + forecaster {s.forecaster_layers} layers, width "
          f"{s.width}, {s.heads} heads (head size {s.width // s.heads}), patch {s.patch}, forecast block "
          f"{s.forecast_block} patches = {s.forecast_block * s.patch} values, window {s.window}, batch {s.batch_size}, "
          f"data_root {s.data_root}: {'PASS' if ok2 else 'FAIL'} (the brief: {enc} + {fc} layers, width {width}, "
          f"{heads} heads, patch 16, forecast block 64)")
    model, _ = train.build(train.parse_args(flags(env_s) + ["--compile", "false"]), torch.device("cpu"))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ok3 = n == params
    print(f"Trainable parameters: {n:,} ({'the count of the brief' if ok3 else f'NOT the {params:,} of the brief'})")
    sys.exit(0 if (not bad and ok2 and ok3) else 1)


if __name__ == "__main__":
    main()
