"""The roles of the rows of the first batches of the stream of --covariates (#513): the 204 GiftEvalPretrain rows of
a step of the run at --batch-size 256, from the Hub, at the seed of train.py and the start of a run. It prints one
line for each batch and the share of the past covariate rows over all the batches.

    HF_TOKEN=... python3 first_batches.py [batches] [window]
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import data  # noqa: E402
import train  # noqa: E402

n, window = int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 4096
real = data.step_rows(256, "timestral", 0.0, 0.1, 0.1, 0)["real"]
seed = train.parse_args([]).seed
counts = []
for k, (_, _, _, group_ids, roles) in enumerate(itertools.islice(data.real_draw_batches(real, [seed, 0],
                                                                                        window=window), n)):
    counts.append(data.role_counts(group_ids, roles))
    print(json.dumps({"batch": k, "rows": real, "draws": int(group_ids.max()) + 1, **counts[-1]}), flush=True)
total = {key: sum(c[key] for c in counts) for key in counts[0]}
print(json.dumps({"batches": n, **total, "past_covariate_share": total["past_covariate"] / (n * real)}), flush=True)
