"""Profile warmed production GVS forward dynamics with Nsight's NVTX capture.

Example: NSYS_NVTX_PROFILER_REGISTER_ONLY=0 nsys profile --trace=cuda,nvtx --cuda-graph-trace=node
--capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop
python tools/benchmarks/profile_gvs_recursive.py --case eight_links --batch 64
"""

import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--case", default="eight_links")
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--source-root", type=Path)
args = parser.parse_args()
if args.source_root:
    sys.path.insert(0, str(args.source_root / "src"))
import jax
import jax.numpy as jnp
import warp as wp
from benchmark_gvs_recursive import CASES, compile_loop, make_model, state

jax.config.update("jax_enable_x64", True)
CASES["long16"] = (16, 2, 7, False, False)
model = make_model(args.case)
q, v = state(model)
q = jnp.tile(q, (args.batch, 1))
v = jnp.tile(v, (args.batch, 1))
fn = jax.vmap(
    lambda q, v: model.forward_dynamics(0.0, model.pack_state(q, v), backend="warp")
)
loop, _ = compile_loop(fn, q, v, 10)
for _ in range(3):
    jax.block_until_ready(loop(q, v))
with wp.ScopedTimer("measure", use_nvtx=True, print=False):
    jax.block_until_ready(loop(q, v))
