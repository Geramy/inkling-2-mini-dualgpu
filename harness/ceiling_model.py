import argparse
import math

HIDDEN = 2304
EXPERTS = 128
ACTIVE = 8
EXPERT_CHANNELS = 1152
VISITS = 48
GLOBAL_VISITS = 8
LOCAL_VISITS = 40
CONTROLLED_VISITS = 24
NVFP4_VISITS = 44
Q8_VISITS = 4
WINDOW = 1024
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
VOCAB = 200058
Q8_ROW_BYTES = 2448
BF16_ROW_BYTES = 4608
NVFP4_GATE_UP_ROW = 1296
ROUTER_BYTES = EXPERTS * HIDDEN * 4
CONTROLLER_BYTES = (64 * 4608 + 2 * HIDDEN * 64) * 4
CONTROLLERS_PER_VISIT = 4
MESSAGE_QUERY_BYTES = 4 * HIDDEN * 4
SMALL_VECTOR_BYTES = 4 * (3 * HIDDEN + HIDDEN + 2 * HIDDEN + 3072 + 384 + 2 * 4096 + 2 * 9216 + 16384 + 3 * 128)
EMBED_ROW_BYTES = Q8_ROW_BYTES + 4 * HIDDEN
EXCHANGE_POINTS = 2 * VISITS
EXCHANGE_BYTES_PER_ROW = HIDDEN * 2
SLOT_BYTES = 171606016
PREFILL_CAPACITY = 2048
PEAK_BANDWIDTH_GBS = 384 / 8 * 1124e6 * 16 / 1e9
PCIE4_X16_GBS = 16e9 * 16 * 128 / 130 / 8 / 1e9


class Shape:
    def __init__(self, shards):
        self.shards = shards
        self.q_heads = HEADS // shards
        self.kv_heads = KV_HEADS // shards
        self.qkv_rows = self.q_heads * (128 + 16 + 128) + 2 * self.kv_heads * 128
        self.sink_rows = self.q_heads
        self.conv_rows = 2 * self.kv_heads * 4
        self.oproj_columns = self.q_heads * HEAD_DIM
        self.expert_channels = EXPERT_CHANNELS // shards
        self.nvfp4_expert = 2 * self.expert_channels * NVFP4_GATE_UP_ROW + HIDDEN * self.expert_channels * 9 // 16
        self.q8_expert = 2 * self.expert_channels * Q8_ROW_BYTES + HIDDEN * self.expert_channels * 17 // 16
        self.kv_bytes_per_position_visit = self.kv_heads * 512

    def attention_dense(self, global_visit):
        total = self.qkv_rows * Q8_ROW_BYTES + self.sink_rows * BF16_ROW_BYTES
        total += HIDDEN * (self.oproj_columns // 32) * 34
        if global_visit:
            total += self.conv_rows * BF16_ROW_BYTES
        return total

    def dense_per_token(self):
        total = GLOBAL_VISITS * self.attention_dense(True) + LOCAL_VISITS * self.attention_dense(False)
        total += VISITS * (ROUTER_BYTES + SMALL_VECTOR_BYTES)
        total += CONTROLLED_VISITS * (CONTROLLERS_PER_VISIT * CONTROLLER_BYTES + 2 * MESSAGE_QUERY_BYTES)
        return total

    def head_bytes(self, split):
        rows = VOCAB // self.shards if split else VOCAB
        return rows * Q8_ROW_BYTES

    def expert_bytes(self, distinct_nvfp4, distinct_q8):
        return NVFP4_VISITS * distinct_nvfp4 * self.nvfp4_expert + Q8_VISITS * distinct_q8 * self.q8_expert

    def kv_read(self, context):
        per_position = self.kv_bytes_per_position_visit
        return per_position * (GLOBAL_VISITS * context + LOCAL_VISITS * min(context, WINDOW))

    def kv_pool_per_position(self):
        return GLOBAL_VISITS * self.kv_bytes_per_position_visit

    def step_bytes(self, batch, context, split_head):
        distinct = distinct_experts(batch)
        return (
            self.dense_per_token()
            + self.expert_bytes(distinct, distinct)
            + self.head_bytes(split_head)
            + batch * (EMBED_ROW_BYTES + self.kv_read(context))
        )

    def flops_per_token(self):
        attention = 2 * HIDDEN * (self.qkv_rows + self.sink_rows + self.oproj_columns)
        router = 2 * EXPERTS * HIDDEN
        experts = ACTIVE * 2 * HIDDEN * 3 * self.expert_channels
        controller = 2 * CONTROLLER_BYTES // 4
        total = VISITS * (attention + router + experts)
        total += GLOBAL_VISITS * 2 * HIDDEN * self.conv_rows
        total += CONTROLLED_VISITS * CONTROLLERS_PER_VISIT * controller
        return total

    def attention_flops(self, position):
        per_key = 4 * self.q_heads * HEAD_DIM
        return per_key * (GLOBAL_VISITS * (position + 1) + LOCAL_VISITS * min(position + 1, WINDOW))

    def prefill_weight_bytes(self):
        total = self.dense_per_token()
        total += NVFP4_VISITS * EXPERTS * self.nvfp4_expert + Q8_VISITS * EXPERTS * self.q8_expert
        return total


def distinct_experts(batch):
    return EXPERTS * (1 - (1 - ACTIVE / EXPERTS) ** batch)


def prefill_attention_total(shape, tokens):
    per_key = 4 * shape.q_heads * HEAD_DIM
    global_keys = tokens * (tokens + 1) // 2
    window = min(tokens, WINDOW)
    local_keys = window * (window + 1) // 2 + (tokens - window) * WINDOW
    return per_key * (GLOBAL_VISITS * global_keys + LOCAL_VISITS * local_keys)


def mb(value):
    return f"{value / 1e6:.1f}"


def gib(value):
    return f"{value / 2**30:.2f}"


def decode_table(shape, split_head):
    contexts = [1024, 8192, 32768, 262144]
    rows = ["| batch B | distinct experts per visit | context | bytes per step per card (MB) | per generated token (MB) | tok/s at peak bandwidth (not achievable) | tok/s per 100 GB/s achieved |", "|---|---|---|---|---|---|---|"]
    for batch in [1, 2, 4, 8]:
        for context in contexts:
            step = shape.step_bytes(batch, context, split_head)
            per_token = step / batch
            rate = lambda bw: bw * 1e9 / per_token
            rows.append(f"| {batch} | {distinct_experts(batch):.1f} | {context} | {mb(step)} | {mb(per_token)} | {rate(PEAK_BANDWIDTH_GBS):.0f} | {rate(100):.0f} |")
    return "\n".join(rows)


def components(shape, batch, context, split_head):
    distinct = distinct_experts(batch)
    items = [
        ("attention dense (Q8_0 q, rel, gate, k, v, o; BF16 sink and conv)", GLOBAL_VISITS * shape.attention_dense(True) + LOCAL_VISITS * shape.attention_dense(False)),
        ("router matrices", VISITS * ROUTER_BYTES),
        ("small vectors", VISITS * SMALL_VECTOR_BYTES),
        ("loop controllers", CONTROLLED_VISITS * (CONTROLLERS_PER_VISIT * CONTROLLER_BYTES + 2 * MESSAGE_QUERY_BYTES)),
        ("experts NVFP4 (44 visits)", NVFP4_VISITS * distinct * shape.nvfp4_expert),
        ("experts Q8_0 (4 visits)", Q8_VISITS * distinct * shape.q8_expert),
        ("output head", shape.head_bytes(split_head)),
        ("embedding rows and K/V reads", batch * (EMBED_ROW_BYTES + shape.kv_read(context))),
    ]
    rows = ["| component | MB per step per card |", "|---|---|"]
    rows += [f"| {name} | {mb(value)} |" for name, value in items]
    rows.append(f"| total | {mb(sum(value for _, value in items))} |")
    return "\n".join(rows)


def exchange_table():
    rows = ["| rows | bytes per reduce per direction | bytes per step per direction (96 reduces) |", "|---|---|---|"]
    for rows_live in [1, 2, 4, 8, 2048]:
        per_reduce = rows_live * EXCHANGE_BYTES_PER_ROW
        rows.append(f"| {rows_live} | {per_reduce} | {per_reduce * EXCHANGE_POINTS} |")
    return "\n".join(rows)


def prefill_summary(shape):
    flops = shape.flops_per_token()
    lines = [
        f"- dense and expert FLOPs per token per card: {flops / 1e9:.3f} GFLOP",
        f"- attention FLOPs per token per card at position 0, 1k, 8k, 32k, 262143: "
        + ", ".join(f"{shape.attention_flops(p) / 1e6:.2f}" for p in [0, 1023, 8191, 32767, 262143])
        + " MFLOP",
        f"- weight bytes read per 2048-token pass per card (all experts touched): {shape.prefill_weight_bytes() / 1e9:.2f} GB",
        f"- exchange bytes per 2048-token pass per direction: {PREFILL_CAPACITY * EXCHANGE_BYTES_PER_ROW * EXCHANGE_POINTS / 1e6:.1f} MB",
        f"- exchange bytes per token per direction: {EXCHANGE_BYTES_PER_ROW * EXCHANGE_POINTS}",
    ]
    return "\n".join(lines)


def prefill_scaling(shape, anchor_pps, anchor_position):
    flops = shape.flops_per_token()
    anchor_flops = flops + shape.attention_flops(anchor_position)
    rate = anchor_pps * anchor_flops
    rows = ["| prompt tokens | total FLOPs per card (TFLOP) | attention share | rate at constant FLOP/s (pps) | time at that rate (s) | time at constant 4800 pps (s) |", "|---|---|---|---|---|---|"]
    for tokens in [2048, 8192, 32768, 65536, 131072, 262144]:
        attention = prefill_attention_total(shape, tokens)
        total = tokens * flops + attention
        seconds = total / rate
        rows.append(f"| {tokens} | {total / 1e12:.1f} | {attention / total * 100:.0f}% | {tokens / seconds:.0f} | {seconds:.1f} | {tokens / anchor_pps:.1f} |")
    return f"implied matrix FLOP/s per card at {anchor_pps} pps and position {anchor_position}: {rate / 1e12:.2f} TFLOP/s\n\n" + "\n".join(rows)


def parking_table(shards, pps):
    shape = Shape(shards)
    per_position = shape.kv_pool_per_position()
    rows = ["| tokens | snapshot per card (MiB) | recompute (s) | from RAM at 10 GB/s (s) | at PCIe 4.0 x16 theoretical (s) | from NVMe direct 1 stream (s) | NVMe buffered cold (s) | policy default disk 1 GB/s (s) |", "|---|---|---|---|---|---|---|---|"]
    for tokens in [1024, 4096, 16384, 65536, 262144]:
        size = per_position * tokens + SLOT_BYTES
        total = size * shards
        rows.append(
            f"| {tokens} | {size / 2**20:.0f} | {tokens / pps:.1f} | {size / 10e9:.2f} | {size / (PCIE4_X16_GBS * 1e9):.2f} | {total / 5.914e9:.2f} | {total / 2.153e9:.2f} | {total / 1e9:.2f} |"
        )
    return "\n".join(rows)


def break_even(shards, pps, bandwidth_gbs):
    per_position = Shape(shards).kv_pool_per_position()
    margin = 1 / pps - per_position / (bandwidth_gbs * 1e9)
    return math.inf if margin <= 0 else SLOT_BYTES / (bandwidth_gbs * 1e9) / margin


def capacity(vram_mib, weights_gib, transient_gb, ram_gib, disk_tb):
    shape = Shape(2)
    free = vram_mib - weights_gib * 1024 - transient_gb * 1e9 / 2**20
    rows = [f"- VRAM per card {vram_mib} MiB, weights {weights_gib} GiB, transient {transient_gb} GB: {free:.0f} MiB left for K/V and slots per card"]
    for context in [32768, 262144]:
        per_user_card = (shape.kv_pool_per_position() * context + SLOT_BYTES) / 2**20
        per_user_pair = 2 * per_user_card
        rows.append(f"- context {context}: {per_user_card:.1f} MiB per user per card, {per_user_pair / 1024:.2f} GiB per user across the pair, {math.floor(free / per_user_card)} users resident per pair")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-pps", type=float, default=4800)
    parser.add_argument("--anchor-position", type=int, default=450)
    args = parser.parse_args()
    for shards in (2, 1):
        shape = Shape(shards)
        print(f"## shards {shards}\n")
        print(f"- attention dense bytes per local visit {shape.attention_dense(False)}, per global visit {shape.attention_dense(True)}")
        print(f"- expert bytes: NVFP4 {shape.nvfp4_expert}, Q8_0 {shape.q8_expert}")
        print(f"- dense and router and controller bytes per step {shape.dense_per_token()}")
        print(f"- K/V pool bytes per position {shape.kv_pool_per_position()}")
        print()
        print(components(shape, 1, 1024, False))
        print()
        print(decode_table(shape, False))
        print()
        print(components(shape, 8, 1024, False))
        print()
        print(prefill_summary(shape))
        print()
        print(prefill_scaling(shape, args.anchor_pps, args.anchor_position))
        print()
    print("## exchange\n")
    print(exchange_table())
    print()
    print(f"peak memory bandwidth {PEAK_BANDWIDTH_GBS:.1f} GB/s, PCIe 4.0 x16 {PCIE4_X16_GBS:.2f} GB/s per direction\n")
    print("## parking, 2 shards\n")
    print(parking_table(2, 4800))
    print()
    print("## parking, 1 shard\n")
    print(parking_table(1, 3317))
    print()
    for shards, pps in ((2, 4800), (1, 3317)):
        for bandwidth in (1, 2.153, 5.914, 10):
            print(f"break-even tokens, {shards} shard, {bandwidth} GB/s: {break_even(shards, pps, bandwidth):.0f}")
    print()
    print(capacity(46064, 12.3, 2.95, 498, 3.4))
    print()
    for batch in (1, 2, 4, 8):
        print(f"expected distinct experts for batch {batch}: {distinct_experts(batch):.2f}")


main()
