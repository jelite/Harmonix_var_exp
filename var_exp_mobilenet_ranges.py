import argparse
import random
import time
from typing import List

import torch
import torch.fx as fx
import torchvision


def get_densenet_block(
    model: torch.nn.Module,
    block_name: str,
) -> torch.nn.Module:
    features = model.features
    prefix = [features.conv0, features.norm0, features.relu0, features.pool0]
    blocks = {
        "block0": prefix,
        "block1": [features.denseblock1, features.transition1],
        "block2": [features.denseblock2, features.transition2],
        "block3": [features.denseblock3, features.transition3],
        "block4": [features.denseblock4],
    }
    if block_name not in blocks:
        raise ValueError(f"Unknown DenseNet block: {block_name}")
    return torch.nn.Sequential(*blocks[block_name])


def build_densenet_input(
    model: torch.nn.Module,
    block_name: str,
    batch: int,
    device: torch.device,
) -> torch.Tensor:
    features = model.features
    prefix = [features.conv0, features.norm0, features.relu0, features.pool0]
    preblock = {
        "block0": [],
        "block1": prefix,
        "block2": prefix + [features.denseblock1, features.transition1],
        "block3": prefix + [features.denseblock1, features.transition1, features.denseblock2, features.transition2],
        "block4": prefix
        + [
            features.denseblock1,
            features.transition1,
            features.denseblock2,
            features.transition2,
            features.denseblock3,
            features.transition3,
        ],
    }
    if block_name not in preblock:
        raise ValueError(f"Unknown DenseNet block: {block_name}")
    if not preblock[block_name]:
        return torch.randn(batch, 3, 224, 224, device=device)
    prep = torch.nn.Sequential(*preblock[block_name]).to(device)
    prep.eval()
    with torch.no_grad():
        x = torch.randn(batch, 3, 224, 224, device=device)
        out = prep(x)
    return torch.randn_like(out)


def capture_graph(
    module: torch.nn.Module,
    static_input: torch.Tensor,
    stream: torch.cuda.Stream,
) -> torch.cuda.CUDAGraph:
    module.eval()
    with torch.no_grad():
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = module(static_input)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                _ = module(static_input)
        torch.cuda.synchronize()
    return graph


def get_duration(graph: torch.cuda.CUDAGraph) -> float:
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    graph.replay()
    end_evt.record()
    torch.cuda.synchronize()
    return start_evt.elapsed_time(end_evt)


def run_multi_stream(
    dense_graph: torch.cuda.CUDAGraph,
    mobile_graph: torch.cuda.CUDAGraph,
    stream_dense: torch.cuda.Stream,
    stream_mobile: torch.cuda.Stream,
    num_iters: int,
) -> dict:
    def percentile_ms(values: List[float], pct: float) -> float:
        if not values:
            return 0.0
        vals = sorted(values)
        idx = int(round((pct / 100.0) * (len(vals) - 1)))
        return vals[idx]

    denseblock_time = get_duration(dense_graph)
    mobileblock_time = get_duration(mobile_graph)

    mobile_times_ms = []
    for _ in range(num_iters):
        with torch.cuda.stream(stream_dense):
            torch.cuda.nvtx.range_push("dense_group")
            for _ in range(int(mobileblock_time // denseblock_time+1)*6):
                dense_graph.replay()
            torch.cuda.nvtx.range_pop()

        with torch.cuda.stream(stream_mobile):
            time.sleep(random.uniform(0.0, denseblock_time / 1000 * (2 / 3)))
            torch.cuda.nvtx.range_push("mobile_group")
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            mobile_graph.replay()
            end_evt.record()
            torch.cuda.nvtx.range_pop()

        torch.cuda.synchronize()
        mobile_times_ms.append(start_evt.elapsed_time(end_evt))

    if not mobile_times_ms:
        return {
            "avg_ms": 0.0,
            "var_ms2": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "p50_ms": 0.0,
            "p99_ms": 0.0,
            "p99_p50_ms": 0.0,
        }
    avg_ms = sum(mobile_times_ms) / len(mobile_times_ms)
    var_ms2 = sum((t - avg_ms) ** 2 for t in mobile_times_ms) / len(mobile_times_ms)
    p50_ms = percentile_ms(mobile_times_ms, 50.0)
    p99_ms = percentile_ms(mobile_times_ms, 99.0)
    return {
        "avg_ms": avg_ms,
        "var_ms2": var_ms2,
        "min_ms": min(mobile_times_ms),
        "max_ms": max(mobile_times_ms),
        "p50_ms": p50_ms,
        "p99_ms": p99_ms,
        "p99_p50_ms": p99_ms - p50_ms,
    }


def count_mobilenet_ops(model: torch.nn.Module) -> int:
    model.eval()
    traced = fx.symbolic_trace(model)
    op_count = 0
    for node in traced.graph.nodes:
        if node.op in ("call_module", "call_function", "call_method"):
            op_count += 1
    return op_count


def build_mobilenet_prefix(model: torch.nn.Module, num_ops: int) -> torch.nn.Module:
    model.eval()
    traced = fx.symbolic_trace(model)
    new_graph = fx.Graph()
    env = {}
    op_count = 0
    last_op_node = None
    output_node = None

    for node in traced.graph.nodes:
        if node.op == "placeholder":
            env[node] = new_graph.placeholder(node.name)
            continue
        if node.op == "output":
            break

        new_node = new_graph.node_copy(node, lambda n: env[n])
        env[node] = new_node

        if node.op in ("call_module", "call_function", "call_method"):
            op_count += 1
            last_op_node = new_node
            if op_count == num_ops:
                output_node = new_node
                break

    if output_node is None:
        output_node = last_op_node
    if output_node is None:
        raise RuntimeError("Failed to build MobileNet prefix graph.")

    new_graph.output(output_node)
    return fx.GraphModule(traced, new_graph)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-stream CUDA-graph experiment")
    parser.add_argument("--dense-block", default="block1", choices=["block0", "block1", "block2", "block3", "block4"])
    parser.add_argument("--dense-batch", type=int, default=64)
    parser.add_argument("--mobile-batch", type=int, default=16)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mobile-ops", default="1,5,10,20,40,80,100,150")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda")

    densenet = torchvision.models.densenet121(weights=None).to(device)
    mobilenet = torchvision.models.mobilenet_v2(weights=None).to(device)

    dense_group = get_densenet_block(densenet, args.dense_block).to(device)
    dense_x = build_densenet_input(densenet, args.dense_block, args.dense_batch, device)

    stream_dense = torch.cuda.Stream()

    dense_graph = capture_graph(dense_group, dense_x, stream_dense)

    total_ops = count_mobilenet_ops(mobilenet)
    print(f"mobilenet_total_ops={total_ops}")

    mobile_ops = [int(v.strip()) for v in args.mobile_ops.split(",") if v.strip()]
    mobile_ops = sorted(set(mobile_ops))

    for num_ops in mobile_ops:
        if num_ops > total_ops:
            print(f"mobile_ops={num_ops} skipped (total_ops={total_ops})")
            continue
        mobile_group = build_mobilenet_prefix(mobilenet, num_ops).to(device)
        mobile_x = torch.randn(args.mobile_batch, 3, 224, 224, device=device)
        stream_mobile = torch.cuda.Stream()

        mobile_graph = capture_graph(mobile_group, mobile_x, stream_mobile)

        start = time.time()
        mobile_stats = run_multi_stream(
            dense_graph,
            mobile_graph,
            stream_dense,
            stream_mobile,
            num_iters=args.iters,
        )
        elapsed = time.time() - start
        print(
            f"mobile_ops={num_ops} "
            f"avg={mobile_stats['avg_ms']:.3f} "
            f"var={mobile_stats['var_ms2']:.3f} "
            f"min={mobile_stats['min_ms']:.3f} "
            f"max={mobile_stats['max_ms']:.3f} "
            f"p50={mobile_stats['p50_ms']:.3f} "
            f"p99={mobile_stats['p99_ms']:.3f} "
            f"p99-p50={mobile_stats['p99_p50_ms']:.3f} "
            f"elapsed={elapsed:.3f}s"
        )
        print(
            f"{num_ops},"
            f"{mobile_stats['avg_ms']:.3f},"
            f"{mobile_stats['var_ms2']:.3f},"
            f"{mobile_stats['min_ms']:.3f},"
            f"{mobile_stats['max_ms']:.3f},"
            f"{mobile_stats['p50_ms']:.3f},"
            f"{mobile_stats['p99_ms']:.3f},"
            f"{mobile_stats['p99_p50_ms']:.3f}"
        )
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
