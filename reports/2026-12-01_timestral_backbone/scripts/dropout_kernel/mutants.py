"""cf#513: each new test of the dropout fails on at least one mutant. Each mutant is one text change in a copy of the
code. The runner prints the new tests that fail on each mutant, from the FAILED lines of pytest. A mutant can also name
tests that must pass on it.

W, the reference test at the shapes of the dropout run, has forecast blocks of 1 to 64 patches. On the mutant
dkdv_reach_of_one_tile, a dK/dV program reads 2 tiles of query tokens from its first key on. This is correct for
blocks of up to 33 patches only. W fails on it, and A (blocks of 1 to 9 patches) passes.

    CUDA_VISIBLE_DEVICES=0 python3 mutants.py <code dir> <work dir> [mutant names]
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

K = "kernels.py"
NEW_TESTS = {
    "A": "tests/test_kernels.py::test_attention_with_dropout",
    "W": "tests/test_kernels.py::test_attention_dropout_at_the_shapes_of_the_run",
    "R": "tests/test_kernels.py::test_dropout_keeps_each_weight_with_the_keep_probability",
    "M": "tests/test_kernels.py::test_dropout_keeps_the_mean_output",
    "S": "tests/test_kernels.py::test_the_seed_gives_the_mask",
    "Z": "tests/test_kernels.py::test_dropout_0_is_the_attention_without_dropout",
    "H": "tests/test_kernels.py::test_dropout_needs_the_kernels_of_all_heads",
    "C": "tests/test_speed.py::test_the_timestral_backbone_compiles_also_with_dropout",
    "B": "tests/test_speed.py::test_the_compiled_layers_with_dropout_keep_all_the_values_for_their_backward",
    "F": "tests/test_speed.py::test_a_compiled_layer_with_dropout_gives_the_gradient_of_its_own_forward",
    "T": "tests/test_speed.py::test_a_compiled_step_with_dropout_runs_the_fused_attention_and_repeats_with_the_same_seeds",
    "P": "tests/test_speed.py::test_a_save_of_the_eager_dropout_path_resumes_on_the_fused_kernels",
}
# The query tokens that a dK/dV program of the kernels of all heads reads (_heads_dkdv).
DKDV_QUERY_TOKENS = """            seed = tl.load(SEED)
        padding = j0 + BN <= tl.load(FIRST + n)
        context_end = tl.where(padding, j0 + BN, tl.where(j0 + BN <= T, T, S))
        for own in tl.static_range(2):
            if own:
                i_from = tl.maximum(j0, skip)
                i_to = tl.minimum(tl.where(j0 < T, context_end, j0 + BN + tl.load(REACH) - 1), S)"""
# name: (file, old text, new text, the tests that must fail[, the tests that must pass]). A mutant of the random
# numbers that all the kernels share keeps a mask that is the same in the forward and the backward: only the
# statistical test R can see it.
MUTANTS = {
    "z_from_dropped_weights": (K, """                z = z * alpha + tl.sum(p, 2)
                if DROP:
                    p = tl.where(_heads_keep(seed, n, h0, i, j0, threshold, H, G, BN), p, 0.0)
""", """                if DROP:
                    p = tl.where(_heads_keep(seed, n, h0, i, j0, threshold, H, G, BN), p, 0.0)
                z = z * alpha + tl.sum(p, 2)
""", "AMW"),
    "no_scale_in_forward": (K, "o * (inv_keep / z)[:, :, None]", "o / z[:, :, None]", "AMW"),
    "dq_without_mask": (K, """                if DROP:
                    dp = tl.where(_heads_keep(seed, n, h0, i, j0, threshold, H, G, BN), dp * inv_keep, 0.0)
""", "", "AW"),
    "dv_without_mask": (K, "                    kept_p = tl.where(keep, p, 0.0)\n", "", "AW"),
    "dkdv_other_keys": (K, "                    keep = _heads_keep(seed, n, h0, i, j0, threshold, H, G, BN)",
                        "                    keep = _heads_keep(seed, n, h0, i, j0 + 8, threshold, H, G, BN)", "AW"),
    "backward_other_seed": (K, "*tensors, ctx.n_ctx, ctx.scale, ctx.dropout, seed)",
                            "*tensors, ctx.n_ctx, ctx.scale, ctx.dropout, seed + 1)", "AW"),
    "tokens_share_numbers": (K, "group[None, None, :], i[None, :, None], head, 0)",
                             "group[None, None, :], (i // 2)[None, :, None], head, 0)", "R"),
    "heads_share_numbers": (K, "head = (n * H + h0 + tl.arange(0, G))[:, None, None]",
                            "head = (n * H + h0 + 0 * tl.arange(0, G))[:, None, None]", "R"),
    "halves_equal": (K, "tl.join(r & 0xFFFF, r >> 16)", "tl.join(r & 0xFFFF, r & 0xFFFF)", "R"),
    "threshold_off": (K, "threshold = round((1 - p) * DROPOUT_LEVELS)",
                      "threshold = round((1 - p) * DROPOUT_LEVELS) - 2000", "R"),
    "seed_not_used": (K, "r0, r1, r2, r3 = tl.philox(seed,", "r0, r1, r2, r3 = tl.philox(seed * 0,", "S"),
    "dropout_lost_with_seed": (K, "return attention_op(q, k, v, start, first, c_end, reach, n_ctx, scale, dropout, seed)[0]",
                               "return attention_op(q, k, v, start, first, c_end, reach, n_ctx, scale, 0.0, seed)[0]",
                               "SAMW"),
    "seed_drawn_at_p0": (K, "    if dropout and seed is None:\n        seed = dropout_seed(q.device)",
                         "    if seed is None:\n        seed = dropout_seed(q.device)", "Z"),
    "constant_seed": (K, "return torch.randint(torch.iinfo(torch.int64).max, (1,), device=device)",
                      "return torch.ones(1, dtype=torch.int64, device=device)", "Z"),
    "dropout_at_head_64": (K, "sizes = set(HEADS_SIZES) if dropout else", "sizes = {64, *HEADS_SIZES} if dropout else",
                           "H"),
    "budget_half_with_dropout": ("model.py", "DROPOUT_MEMORY_BUDGET = 1.0", "DROPOUT_MEMORY_BUDGET = 0.5", "BF"),
    "no_compile_with_dropout": ("train.py", 'a.compile = a.arch == "timestral" if a.compile is None',
                                'a.compile = a.arch == "timestral" and a.dropout == 0 if a.compile is None', "C"),
    "not_fused_with_dropout": ("train.py", 'if args.arch == "timestral" and args.kernels == "fused":',
                               'if args.arch == "timestral" and args.kernels == "fused" and args.dropout == 0:', "TP"),
    "blocks_drop_no_weight": ("timestral_blocks.py", "out = kernels.attention(q, k, v, *mask, scale, dropout)",
                              "out = kernels.attention(q, k, v, *mask, scale)", "TP"),
    "resume_reseeds_the_gpu": ("train.py", "gpu = None if reseed_gpu else state.get(\"rng_state_cuda\")",
                               "gpu = None", "P"),
    "dkdv_reach_of_one_tile": (K, DKDV_QUERY_TOKENS, DKDV_QUERY_TOKENS.replace("j0 + BN + tl.load(REACH) - 1",
                                                                                "j0 + 2 * BN - 1"), "W", "A"),
}


def pytest_run(copy, tests):
    """(the exit status, the output) of pytest on the tests of the letters ``tests`` in the copy of the code."""
    ids = [NEW_TESTS[t] for t in tests]
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *ids], cwd=copy,
                            capture_output=True, text=True)
    return result.returncode, result.stdout


def run_mutant(code, work, name):
    file, old, new, tests, *passing = MUTANTS[name]
    passing = "".join(passing)
    copy = work / name
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(code, copy, ignore=shutil.ignore_patterns("reports", "experiments", "paper", ".git", "__pycache__"))
    text = (copy / file).read_text()
    if text.count(old) != 1:
        return f"{name}: the text to change is not in {file} once"
    (copy / file).write_text(text.replace(old, new))
    out = pytest_run(copy, tests)[1]
    failed = {t for t in tests if re.search(rf"^FAILED {re.escape(NEW_TESTS[t])}(\[| |$)", out, re.M)}
    passes = not passing or pytest_run(copy, passing)[0] == 0
    shutil.rmtree(copy)
    other = f", {'passes' if passes else 'fails'} {passing}" if passing else ""
    ok = failed == set(tests) and passes
    return f"{name}: fails {''.join(sorted(failed)) or '-'} of {tests}{other} {'PASS' if ok else 'CHECK'}"


def main():
    code, work = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or MUTANTS:
        print(run_mutant(code, work, name), flush=True)


if __name__ == "__main__":
    main()
