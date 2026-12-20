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
import torch.distributed._functional_collectives as funcol  # noqa: E402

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
# ARB_KINDS: the reduction under test (default the bf16 all-reduce, "xla"); the narrow ones (fp8 payloads) are
# xla | ar_e4m3 | ar_e5m2 (all-reduce cast to fp8 and back) | ag_e4m3 (all-gather of fp8 partials with a bf16 scale
# per row packed in the payload, local fp32 sum) | ag2_e4m3 (the same with the scales in a second all-gather) |
# rsag_bf16 (reduce-scatter + all-gather, bf16) | rsag_e4m3 (reduce-scatter bf16 + all-gather fp8 with packed scales;
# the packed uint8 bitcast fails to compile or miscompiles on sdk 2.33) | rsag2_e4m3 (scales in a second all-gather) |
# rs_bf16, ag_f8only (each half alone, timing only)
KINDS = tuple(os.environ.get("ARB_KINDS", "xla").split(","))
F8 = {"e4m3": (torch.float8_e4m3fn, 448.0), "e5m2": (torch.float8_e5m2, 57344.0)}
PROFILE_RANKS = os.environ.get("ARB_PROFILE_RANKS")
WINDOW, WINDOWS = 20, 9


def log(msg):
    if rank == 0:
        print(msg, flush=True)


def _quant(t, fmt):
    """t [R, C] -> (fp8 [R, C], bf16 scale [R, 1]) with t ~= q * scale (amax per row maps to the fp8 max)."""
    dt, fmax = F8[fmt]
    amax = t.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-30)
    scale = (amax / fmax).to(torch.bfloat16)
    return (t.float() / scale.float()).to(dt), scale


def _pack(q, scale):
    """fp8 [R, C] and bf16 [R, 1] as one uint8 [R, C + 2] payload."""
    return torch.cat([q.view(torch.uint8), scale.view(torch.uint8)], dim=-1)


def _unpack(p, fmt, C):
    q = p[:, :C].contiguous().view(F8[fmt][0]).float()
    return q * p[:, C:].contiguous().view(torch.bfloat16).float()


def _gather0(t):
    return funcol.all_gather_tensor(t.contiguous(), 0, group.device_group)


def reduce(kind, t):
    """The sum of t [R, C] over the ranks, as bf16 [R, C], by the method ``kind``."""
    R, C = t.shape
    if kind == "xla":
        return collectives.all_reduce_pg(group.device_group, t, "sum", world)
    if kind.startswith("ar_"):
        return collectives.all_reduce_pg(group.device_group, t.to(F8[kind[3:]][0]), "sum", world).to(torch.bfloat16)
    if kind in ("ag_e4m3", "ag2_e4m3"):
        q, scale = _quant(t, "e4m3")
        if kind == "ag_e4m3":
            parts = _unpack(_gather0(_pack(q, scale)), "e4m3", C)
        else:
            parts = _gather0(q).float() * _gather0(scale).float()
        return parts.reshape(world, R, C).sum(0).to(torch.bfloat16)
    if kind == "rs_bf16":  # the reduce-scatter half alone (timing only: each rank's slice tiled back to [R, C])
        mine = funcol.reduce_scatter_tensor(t.t().contiguous(), "sum", 0, group.device_group).t()
        return mine.repeat(1, world)
    if kind == "rsag2_e4m3":  # reduce-scatter bf16 + all-gather fp8, the row scales in a second all-gather
        mine = funcol.reduce_scatter_tensor(t.t().contiguous(), "sum", 0, group.device_group).t()
        q, scale = _quant(mine, "e4m3")
        g = _gather0(q).float() * _gather0(scale).float()
        return g.reshape(world, R, C // world).permute(1, 0, 2).reshape(R, C).to(torch.bfloat16)
    if kind == "ag_f8only":  # timing only: the fp8 all-gather of the [R, C/world] slices, no quantize
        return _gather0(t[:, : C // world].to(F8["e4m3"][0])).float().reshape(world, R, C // world).permute(
            1, 0, 2).reshape(R, C).to(torch.bfloat16)
    if kind.startswith("rsag_"):
        src = t.t().contiguous()  # [C, R]: rank i keeps columns i*C/world ..
        mine = funcol.reduce_scatter_tensor(src, "sum", 0, group.device_group).t()  # [R, C/world]
        if kind == "rsag_bf16":
            g = _gather0(mine)  # [world*R, C/world]
        else:
            q, scale = _quant(mine, kind[5:])
            g = _unpack(_gather0(_pack(q, scale)), kind[5:], C // world)
        return g.reshape(world, R, C // world).permute(1, 0, 2).reshape(R, C).to(torch.bfloat16)
    raise ValueError(kind)


def make(kind, n):
    def run(x):
        for _ in range(n):
            x = x + reduce(kind, x * 0.03125)
        return x
    return run


def partials(r, R, C):
    """Rank r's realistic partial sum: N(0, 0.05) with 4 outlier columns per row shared by all ranks (~2-3)."""
    g = torch.Generator().manual_seed(1000 + r)
    p = torch.randn(R, C, generator=g) * 0.05
    cols = torch.randint(0, C, (R, 4), generator=torch.Generator().manual_seed(7))
    p.scatter_add_(1, cols, 2.0 + torch.randn(R, 4, generator=g))
    return p.to(torch.bfloat16)


def accuracy(kind, R, C):
    """One reduction of distinct per-rank partials against the fp32 sum (rank 0): max abs, rel-RMS, nonfinite."""
    fn = torch.compile(lambda t: reduce(kind, t), backend=stack.compile_backend_name(), fullgraph=True,
                       dynamic=False, options=dict(_NO_EAGER_FALLBACK))
    with stack.compile_scope(COMPILER_ARGS):
        out = fn(partials(rank, R, C).to(dev)).cpu().float()
    if rank == 0:
        ref = sum(partials(r, R, C).float() for r in range(world))
        fin = torch.isfinite(out)
        d = (out - ref)[fin]
        log("ARB ACC " + json.dumps(dict(kind=kind, shape=f"{R}x{C}", nonfinite=int((~fin).sum()),
                                         max_abs=round(float(d.abs().max()), 5) if d.numel() else None,
                                         rel_rms=float((d.pow(2).mean() / ref[fin].pow(2).mean()).sqrt())
                                         if d.numel() else None, ref_absmax=round(float(ref.abs().max()), 3))))


# ARB_SHAPES: the all-reduced shapes, rows x columns (default the 1-row decode size); per shape the chain is rebuilt
SHAPES = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("ARB_SHAPES", "1x2048").split(",")]
res = {}
for kind, (R, Cc) in [(k, sh) for sh in SHAPES for k in KINDS]:
    if os.environ.get("ARB_ACC", "1") == "1":
        try:
            accuracy(kind, R, Cc)
        except Exception as err:  # noqa: BLE001
            print(f"ARB rank {rank} {kind} accuracy: FAILED {type(err).__name__}: {str(err)[:2000]}", flush=True)
            sys.exit(1)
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
