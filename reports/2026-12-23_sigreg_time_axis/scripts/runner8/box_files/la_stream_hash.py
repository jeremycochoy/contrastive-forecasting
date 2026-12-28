"""cf#528 λ=1/10 (runner7): stream_hash.py of the orchestrator (run6/), unchanged, with the look-ahead of train_lookahead.py of
cf#513 (deepen() of head_lookahead.py, md5 282b0955: DEPTH chunks in flight for each large family, THREADS read threads). It gives
the trainer stream rate with the look-ahead, and the sha256 of its first K batches (they must equal hash_old.txt).
    python3 la_stream_hash.py <DEPTH> <THREADS> <stream_hash.py> <code dir> <batches> <K> <hash file>
"""
import os
import runpy
import sys

depth, threads, script, code = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_lookahead import deepen  # noqa: E402

sys.path.insert(0, code)
import data  # noqa: E402

deepen(data, depth, threads)
print(f"la_stream_hash: {depth} chunks in flight for each large family, {threads} read threads", flush=True)
sys.argv = [script] + sys.argv[4:]
runpy.run_path(script, run_name="__main__")
