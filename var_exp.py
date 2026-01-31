import argparse
import random
import time
from typing import List, Tuple

import torch
import torchvision



class Mobile(torch.nn.Module):
    def __init__(self, op_name: str, iter) -> None:
        super().__init__()
        ops = {
            "conv1": torch.nn.Conv2d(24, 144, kernel_size=1, stride=1, bias=False),
            "conv2": torch.nn.Conv2d(96, 576, kernel_size=1, stride=1, bias=False),
            "conv3": torch.nn.Conv2d(64, 384, kernel_size=1, stride=1, bias=False),
            "bn1": torch.nn.BatchNorm2d(144, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
            "bn2": torch.nn.BatchNorm2d(384, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
            "bn3": torch.nn.BatchNorm2d(960, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
        }
        input_shapes = {
            "conv1": (24, 56, 56),
            "conv2": (96, 14, 14),
            "conv3": (64, 14, 14),
            "bn1": (144, 56, 56),
            "bn2": (384, 14, 14),
            "bn3": (960, 7, 7),
        }
        self.iter = iter
        if op_name not in ops:
            raise ValueError(f"Unknown op_name: {op_name}")
        self.op_name = op_name
        self.block = ops[op_name]
        self.input_shape = input_shapes[op_name]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.iter):
            _ = self.block(x)

    def make_input(self, batch: int, device: torch.device) -> torch.Tensor:
        c, h, w = self.input_shape
        return torch.randn(batch, c, h, w, device=device)


def get_densenet_block(
    model: torch.nn.Module,
    block_name: str,
) -> torch.nn.Module:
    # Extensible mapping for different blocks. Prefix keeps input channel alignment.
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


def build_inputs(
    densenet_model: torch.nn.Module,
    dense_block: str,
    dense_batch: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dense_x = build_densenet_input(
        densenet_model,
        dense_block,
        dense_batch,
        device,
    )
    return dense_x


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
) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    # Capture a CUDA graph for the module on the given stream.
    module.eval()
    with torch.no_grad():
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            # Warmup to stabilize kernels
            for _ in range(3):
                _ = module(static_input)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = module(static_input)
        torch.cuda.synchronize()
    return graph, out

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

    # Launch DenseNet group repeatedly; schedule MobileNet group randomly in parallel.
    denseblock_time = get_duration(dense_graph) 
    mobileblock_time = get_duration(mobile_graph)


    mobile_times_ms = []
    for _ in range(num_iters):
        with torch.cuda.stream(stream_dense):
            torch.cuda.nvtx.range_push("dense_group")
            for _ in range(int(mobileblock_time // denseblock_time+1) * 8):
                dense_graph.replay()
            torch.cuda.nvtx.range_pop()

        with torch.cuda.stream(stream_mobile):
            time.sleep(random.uniform(0.0, denseblock_time/1000))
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-stream CUDA-graph experiment")
    parser.add_argument("--dense-block", default="block1", choices=["block0", "block1", "block2", "block3", "block4"])
    parser.add_argument("--dense-batch", type=int, default=64)
    parser.add_argument("--mobile-block", default="conv1", choices=["conv1", "conv2", "conv3", "bn1", "bn2", "bn3"])
    parser.add_argument("--mobile-batch", type=int, default=16)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--mobile-iter", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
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

    dense_group = get_densenet_block(
        densenet,
        args.dense_block,
    ).to(device)

    mobile_group = Mobile(args.mobile_block, args.mobile_iter).to(device)
    dense_x = build_inputs(
        densenet,
        args.dense_block,
        args.dense_batch,
        device,
    )
    mobile_x = mobile_group.make_input(batch=args.mobile_batch, device=device)
    stream_dense = torch.cuda.Stream()
    stream_mobile = torch.cuda.Stream()

    dense_graph, _ = capture_graph(dense_group, dense_x, stream_dense)
    mobile_graph, _ = capture_graph(mobile_group, mobile_x, stream_mobile)

    start = time.time()
    mobile_stats = run_multi_stream(
        dense_graph,
        mobile_graph,
        stream_dense,
        stream_mobile,
        num_iters=args.iters,
    )
    print(
        "mobile_graph ms:"
        f" avg={mobile_stats['avg_ms']:.3f}"
        f" var={mobile_stats['var_ms2']:.3f}"
        f" min={mobile_stats['min_ms']:.3f}"
        f" max={mobile_stats['max_ms']:.3f}"
        f" p50={mobile_stats['p50_ms']:.3f}"
        f" p99={mobile_stats['p99_ms']:.3f}"
        f" p99-p50={mobile_stats['p99_p50_ms']:.3f}"
    )
    print(
        f"{mobile_stats['avg_ms']:.3f},"
        f"{mobile_stats['var_ms2']:.3f},"
        f"{mobile_stats['min_ms']:.3f},"
        f"{mobile_stats['max_ms']:.3f},"
        f"{mobile_stats['p50_ms']:.3f},"
        f"{mobile_stats['p99_ms']:.3f},"
        f"{mobile_stats['p99_p50_ms']:.3f}"
    )
    elapsed = time.time() - start
    # print(f"Done. iters={args.iters} elapsed={elapsed:.4f}s")


if __name__ == "__main__":
    main()
