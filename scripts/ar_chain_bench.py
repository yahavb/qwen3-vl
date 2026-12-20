"""The decode all-reduce alone at TP16 (LNC2): ARB_N chained x = x + all_reduce(x * c) of [1, 2048] bf16 (4 KB, the
size of each layer's two decode all-reduces) in one graph, all 16 ranks in lockstep with no kernel between them.
Per all-reduce: (T_N - T_1) / (N - 1) on rank 0, wall clock, so the graph launch drops out (includes the two small
elementwise ops). ARB_PROFILE_DIR: device profile of the N-deep graph on the ranks in ARB_PROFILE_RANKS (default all);
its CcOp table gives each all-reduce's trigger-to-end time and algorithm. Run with NEURON_RT_CC_ALG_TYPES set to
compare the runtime's collective algorithms.

  torchrun --nproc-per-node 16 scripts/ar_chain_bench.py      (ARB_N=96)
"""
import json
import os
import statistics
import sys
import time

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
os.environ["NEURON_RT_VISIBLE_CORES"] = str(rank)
os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62183")
os.environ["SGLANG_NEURON_CPU_MODE"] = "0"
root = os.environ.get("ARB_CACHE", "/tmp/arb_cache")
for name, sub in (("TORCH_NEURONX_NEFF_CACHE_DIR", "neff"), ("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR", "neff_local"),
                  ("NKI_COMPILE_CACHE_URL", "nki"), ("TORCH_NEURONX_HLO_CACHE_DIR", "hlo")):
    os.environ[name] = os.path.join(root, sub, f"rank{rank}")

from sglang_neuron.process_init import init_stack  # noqa: E402

init_stack()
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from sglang_neuron.backend import stack  # noqa: E402
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK  # noqa: E402
from sglang_neuron.parallel import collectives  # noqa: E402
from sglang_neuron.parallel.neuron_init import init_neuron_ranks  # noqa: E402
from sglang_neuron.parallel.state import _make_group  # noqa: E402

torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 64
init_neuron_ranks(rank, world, rank, world)
dist.init_process_group("gloo", rank=rank, world_size=world)
group = _make_group([list(range(world))], rank, "arb_tp")
dev = torch.device("neuron", rank)
N = int(os.environ.get("ARB_N", "96"))
KINDS = ("xla",)
PROFILE_RANKS = os.environ.get("ARB_PROFILE_RANKS")
WINDOW, WINDOWS = 20, 9


def log(msg):
    if rank == 0:
        print(msg, flush=True)


def make(kind, n):
    def run(x):
        for _ in range(n):
            x = x + collectives.all_reduce_pg(group.device_group, x * 0.03125, "sum", world)
        return x
    return run


# ARB_SHAPES: the all-reduced shapes, rows x columns (default the 1-row decode size); per shape the chain is rebuilt
SHAPES = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("ARB_SHAPES", "1x2048").split(",")]
res = {}
for kind, (R, Cc) in [(k, sh) for sh in SHAPES for k in KINDS]:
    x = (torch.randn(R, Cc, generator=torch.Generator().manual_seed(0)) * 0.5).to(torch.bfloat16).to(dev)
    for n in (1, N):
        fn = torch.compile(make(kind, n), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                           options=dict(_NO_EAGER_FALLBACK))
        try:
            with stack.compile_scope(COMPILER_ARGS):
                fn(x).cpu()
        except Exception as err:  # noqa: BLE001
            print(f"ARB rank {rank} {kind} n={n}: FAILED {type(err).__name__}: {str(err)[:2000]}", flush=True)
            sys.exit(1)
        if os.environ.get("ARB_PROFILE_DIR") and n == N and (
                PROFILE_RANKS is None or str(rank) in PROFILE_RANKS.split(",")):
            from sglang_neuron.model_executor.profiling import device_profile

            with device_profile(os.path.join(os.environ["ARB_PROFILE_DIR"], f"{kind}_{R}x{Cc}_r{rank}")):
                for _ in range(3):
                    o = fn(x)
                o.cpu()
        times = []
        for _ in range(WINDOWS):
            dist.barrier()
            t = time.perf_counter()
            for _ in range(WINDOW):
                o = fn(x)
            o.cpu()
            times.append((time.perf_counter() - t) / WINDOW * 1e6)
        res[(kind, n)] = statistics.median(times)
        log("ARB " + json.dumps(dict(kind=kind, shape=f"{R}x{Cc}", n=n, us=round(res[(kind, n)], 1),
                                     spread_us=round(max(times) - min(times), 1))))
    log(f"ARB RESULT {kind} shape={R}x{Cc} bytes={R * Cc * 2} alg_types={os.environ.get('NEURON_RT_CC_ALG_TYPES', 'default')} "
        f"per_ar_us={(res[(kind, N)] - res[(kind, 1)]) / (N - 1):.2f}")
log("ARB DONE")
dist.barrier()
dist.destroy_process_group()
