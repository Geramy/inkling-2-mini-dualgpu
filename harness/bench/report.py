import argparse
import json
import statistics
import sys

Q8_ROW = 2448
BF16_ROW = 4608
NVFP4_EXPERT = 2239488
Q8_EXPERT = 4230144
CONTROLLER = 2359296
LIVE = 8
EXPERT_FLOPS_PER_ROUTE = 2 * 2304 * 3 * 576


def stream(elements, factor):
    return {"bytes": factor * elements * 4, "flops": 0, "calls": 0}


def gemm(rows, k, columns, weight_bytes, input_bytes, output_bytes):
    return {"bytes": weight_bytes + input_bytes + output_bytes, "flops": 2 * rows * k * columns, "calls": 0}


def gemv(rows, k, weight_bytes):
    return {"bytes": weight_bytes, "flops": 2 * rows * k * LIVE, "calls": 0}


def experts(batch, expert_bytes, calls):
    routes = ACTIVE_ROUTES * batch
    return {"bytes": routes * expert_bytes, "flops": routes * EXPERT_FLOPS_PER_ROUTE, "calls": calls}


ACTIVE_ROUTES = 8

WORK = {
    "stream_read_4mib": stream(1048576, 1),
    "stream_read_16mib": stream(4194304, 1),
    "stream_read_64mib": stream(16777216, 1),
    "stream_read_256mib": stream(67108864, 1),
    "stream_read_1gib": stream(268435456, 1),
    "stream_copy_64mib": stream(16777216, 2),
    "stream_copy_256mib": stream(67108864, 2),
    "stream_copy_1gib": stream(268435456, 2),
    "dispatch_empty_1": {"bytes": 0, "flops": 0, "calls": 0},
    "dispatch_empty_96": {"bytes": 0, "flops": 0, "calls": 0},
    "dispatch_empty_1024": {"bytes": 0, "flops": 0, "calls": 0},
    "dispatch_empty_8192": {"bytes": 0, "flops": 0, "calls": 0},
    "dispatch_chain": {"bytes": 0, "flops": 0, "calls": 0},
    "wmma_1536x2304x2048": gemm(1536, 2304, 2048, 3538944 * 2, 2048 * 2304 * 4, 2048 * 1536 * 4),
    "wmma_8192x4096x2048": gemm(8192, 4096, 2048, 8192 * 4096 * 2, 2048 * 4096 * 4, 2048 * 8192 * 4),
    "qkv_group_local": gemv(4300, 2304, 4288 * Q8_ROW + 12 * BF16_ROW) | {"calls": 40},
    "qkv_group_global": gemv(4332, 2304, 4288 * Q8_ROW + 44 * BF16_ROW) | {"calls": 8},
    "oproj_decode": gemv(2304, 1536, 2304 * 1632) | {"calls": 48},
    "head_decode_whole": gemv(200058, 2304, 200058 * Q8_ROW) | {"calls": 1},
    "head_decode_split": gemv(100029, 2304, 100029 * Q8_ROW) | {"calls": 1},
    "rms_norm_decode": {"bytes": 2 * LIVE * 2304 * 4 + 2304 * 4, "flops": 0, "calls": 49},
    "gemm_q_prefill": gemm(1536, 2304, 2048, 1536 * Q8_ROW, 2048 * 2304 * 4, 2048 * 1536 * 4) | {"calls": 48},
    "gemm_oproj_prefill": gemm(2304, 1536, 2048, 2304 * 1632, 2048 * 1536 * 4, 2048 * 2304 * 4) | {"calls": 48},
    "experts_decode_nvfp4_n1": experts(1, NVFP4_EXPERT, 44),
    "experts_decode_nvfp4_n2": experts(2, NVFP4_EXPERT, 44),
    "experts_decode_nvfp4_n4": experts(4, NVFP4_EXPERT, 44),
    "experts_decode_nvfp4_n8": experts(8, NVFP4_EXPERT, 44),
    "experts_decode_q8_n1": experts(1, Q8_EXPERT, 4),
    "experts_decode_q8_n8": experts(8, Q8_EXPERT, 4),
    "experts_prefill_nvfp4_n2048": {"bytes": 128 * NVFP4_EXPERT, "flops": 2048 * ACTIVE_ROUTES * EXPERT_FLOPS_PER_ROUTE, "calls": 44},
    "router_logits_n1": {"bytes": 294912 * 4 + 2304 * 4, "flops": 2 * 128 * 2304, "calls": 48},
    "router_logits_n8": {"bytes": 294912 * 4 + 8 * 2304 * 4, "flops": 2 * 128 * 2304 * 8, "calls": 48},
    "router_logits_n2048": {"bytes": 294912 * 4 + 2048 * 2304 * 4, "flops": 2 * 128 * 2304 * 2048, "calls": 48},
    "ctrl_qkv_decode_global": {"bytes": 3 * CONTROLLER, "flops": 2 * 3 * 589824 * LIVE, "calls": 4},
    "ctrl_qkv_decode_local": {"bytes": 3 * CONTROLLER, "flops": 2 * 3 * 589824 * LIVE, "calls": 20},
    "ctrl_ffn_decode": {"bytes": CONTROLLER, "flops": 2 * 589824 * LIVE, "calls": 24},
}

DECODE_STEP = [
    "qkv_group_local",
    "qkv_group_global",
    "oproj_decode",
    "head_decode_whole",
    "rms_norm_decode",
    "router_logits_n8",
    "ctrl_qkv_decode_global",
    "ctrl_qkv_decode_local",
    "ctrl_ffn_decode",
    "experts_decode_nvfp4_n8",
    "experts_decode_q8_n8",
]


def timings(paths):
    samples = {}
    for path in paths:
        with open(path) as handle:
            document = json.load(handle)
        for item in document.get("work_items", []):
            measurement = item.get("measurement") or {}
            timing = measurement.get("operation_timing_ns") or measurement.get("timing_ns")
            if timing and "p50" in timing:
                samples.setdefault(item["benchmark"], []).append(timing["p50"])
    return samples


def table(rows):
    header = "| benchmark | p50 ns | spread | GB/s | % of bandwidth ceiling | TFLOP/s | % of FLOP ceiling |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for name, p50, spread, gbs, bandwidth_pct, tflops, flop_pct in rows:
        lines.append(f"| {name} | {p50:.0f} | {spread:.1f}% | {gbs:.1f} | {bandwidth_pct} | {tflops:.2f} | {flop_pct} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="*")
    parser.add_argument("--bandwidth-gbs", type=float, default=0)
    parser.add_argument("--tflops", type=float, default=0)
    parser.add_argument("--work", action="store_true")
    parser.add_argument("--rank", action="store_true")
    args = parser.parse_args()
    if args.work:
        print("| benchmark | bytes per launch | FLOPs per launch | calls per step |")
        print("|---|---|---|---|")
        for name, work in WORK.items():
            print(f"| {name} | {work['bytes']} | {work['flops']} | {work['calls'] or '-'} |")
        return
    samples = timings(args.results)
    rows = []
    saved = []
    for name, values in sorted(samples.items()):
        work = WORK.get(name)
        if work is None:
            continue
        p50 = statistics.median(values)
        spread = (max(values) - min(values)) / p50 * 100 if len(values) > 1 else 0.0
        seconds = p50 * 1e-9
        gbs = work["bytes"] / seconds / 1e9
        tflops = work["flops"] / seconds / 1e12
        bandwidth_pct = f"{gbs / args.bandwidth_gbs * 100:.0f}%" if args.bandwidth_gbs and work["bytes"] else "-"
        flop_pct = f"{tflops / args.tflops * 100:.0f}%" if args.tflops and work["flops"] else "-"
        rows.append((name, p50, spread, gbs, bandwidth_pct, tflops, flop_pct))
        floor = max(work["bytes"] / (args.bandwidth_gbs * 1e9) if args.bandwidth_gbs else 0, work["flops"] / (args.tflops * 1e12) if args.tflops else 0)
        if work["calls"]:
            saved.append((name, work["calls"], seconds, floor))
    print(table(rows))
    if args.rank:
        total = sum(calls * seconds for name, calls, seconds, _ in saved if name in DECODE_STEP)
        print()
        print("| benchmark | calls per step | measured ms per step | ceiling ms per step | share of step | recoverable ms per step |")
        print("|---|---|---|---|---|---|")
        ranked = sorted((item for item in saved if item[0] in DECODE_STEP), key=lambda item: item[1] * (item[2] - item[3]), reverse=True)
        for name, calls, seconds, floor in ranked:
            print(f"| {name} | {calls} | {calls * seconds * 1e3:.3f} | {calls * floor * 1e3:.3f} | {calls * seconds / total * 100:.0f}% | {calls * (seconds - floor) * 1e3:.3f} |")
        print(f"\nsum of benchmarked kernels per step: {total * 1e3:.3f} ms")


main()
