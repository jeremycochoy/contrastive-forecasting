"""cf#513, 2026-12-21 (the order of the orchestrator for the sphere runs): check a of a sphere run, on the CPU of elisa.
The resolved args (vars(parse_args(FLAGS)) of the code folder of the sphere commit) of the sphere run differ from those of
the run of the same size with no sphere (S64 or S128, parsed by the same code) only in latent_sphere and run_name. It
also prints the layers, the width, the heads, the patch and the forecast block (check 2 of run_small_elisa_brief.md), and
the trainable parameters (train.build on the CPU, --compile false). Exit code 0: PASS, 1: FAIL.
    python3 args_check_sphere.py <code folder> <run.env of the run with no sphere> <run.env of the sphere run> <encoder>
        <forecaster> <width> <heads>
"""
import subprocess
import sys

ALLOWED = {"latent_sphere", "run_name"}


def flags(path):
    out = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", path],
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def main():
    code, env_base, env_s = sys.argv[1:4]
    enc, fc, width, heads = map(int, sys.argv[4:8])
    sys.path.insert(0, code)
    import torch
    import train
    a_b, a_s = vars(train.parse_args(flags(env_base))), vars(train.parse_args(flags(env_s)))
    bad = 0
    print("Check a: the resolved args (vars(parse_args) of the sphere commit) that differ from the run with no sphere:")
    for k in sorted(set(a_b) | set(a_s)):
        if a_b.get(k, "(absent)") != a_s.get(k, "(absent)"):
            ok = k in ALLOWED
            bad += not ok
            print(f"  {k}: no sphere {a_b.get(k, '(absent)')}, sphere run {a_s.get(k, '(absent)')}: "
                  f"{'allowed' if ok else 'NOT ALLOWED'}")
    ok_s = a_s.get("latent_sphere") in (True, "true")
    same = sum(1 for k in a_b if k in a_s and a_b[k] == a_s[k])
    print(f"  {same} args equal; {'PASS' if not bad and ok_s else 'FAIL'}: the differences are only in "
          f"{', '.join(sorted(ALLOWED))}, and latent_sphere is {a_s.get('latent_sphere')}")
    s = train.parse_args(flags(env_s))
    got = (s.encoder_layers, s.forecaster_layers, s.width, s.heads, s.patch, s.forecast_block)
    ok2 = got == (enc, fc, width, heads, 16, 64)
    print(f"Check 2: parse_args gives encoder {s.encoder_layers} + forecaster {s.forecaster_layers} layers, width "
          f"{s.width}, {s.heads} heads (head size {s.width // s.heads}), patch {s.patch}, forecast block "
          f"{s.forecast_block} patches = {s.forecast_block * s.patch} values, window {s.window}, batch {s.batch_size}, "
          f"data_root {s.data_root}: {'PASS' if ok2 else 'FAIL'}")
    model, _ = train.build(train.parse_args(flags(env_s) + ["--compile", "false"]), torch.device("cpu"))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n:,}")
    sys.exit(0 if (not bad and ok_s and ok2) else 1)


if __name__ == "__main__":
    main()
