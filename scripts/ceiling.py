"""Theoretical ceilings for a local llama.cpp server (decode is bandwidth-bound).

Why this exists: we used to hill-climb a preset ladder with no denominator, so
"29.6 t/s" could be 40% or 90% of what the card can do. This prints the ceiling
and the measured number as a percentage of it.

Theory (per the inference-optimisation skill, references/ceilings.md):
  decode  tok/s = bandwidth / bytes read per emitted token
  bytes   = dense weights + active routed experts + LM head + KV read at ctx
  prefill tok/s = mfu * peak_tflops / flops per token (2 * active params + attn)

Bandwidth must be MEASURED, not taken from the spec sheet. On this box a dense
14 GB model fully in VRAM runs 35.9 t/s on ik_llama, i.e. 14*35.9 = 502 GB/s
effective (75% of the 672 GB/s nominal) - use that as the prior.

Examples
  # what our Qwen3.6-35B-A3B (Bee MoE) preset achieves vs its ceiling
  python scripts/ceiling.py --bandwidth 502 --dense-mb 1900 --expert-mb 24700 \
      --experts 256 --active 8 --kv-bytes-per-token 54000 --measured 29.6

  # dense model fully resident
  python scripts/ceiling.py --bandwidth 502 --dense-mb 14336 --measured 35.9
"""
import argparse
import sys


def decode_ceiling_gbs(bandwidth_gbs: float, dense_mb: float, expert_mb: float,
                       experts: int, active: int, kv_bytes_per_token: float,
                       head_mb: float = 0.0,
                       offload_frac: float = 0.0,
                       host_bandwidth_gbs: float = 0.0,
                       cache_hit: float = 0.0) -> float:
    """tok/s ceiling for a single stream.

    MoE with offloaded experts is NOT one bandwidth: the share of active expert
    bytes that lives in RAM is read over PCIe / computed by the CPU, which is an
    order of magnitude slower than VRAM. Counting those bytes at GPU bandwidth
    (the first version of this script did) overstates the ceiling by ~5x.

    The limit is the SLOWEST stage, so the two streams add up in time:
        t = gpu_bytes / gpu_bw + host_bytes / host_bw
    """
    active_expert_mb = expert_mb * (active / experts) if experts else 0.0
    # Cache hits are served from VRAM, so only the misses count as host traffic.
    eff_offload = offload_frac * (1.0 - max(0.0, min(1.0, cache_hit)))
    host_expert_mb = active_expert_mb * eff_offload
    gpu_expert_mb = active_expert_mb - host_expert_mb
    gpu_bytes = (dense_mb + head_mb + gpu_expert_mb) * 1024 * 1024 + kv_bytes_per_token
    host_bytes = host_expert_mb * 1024 * 1024
    t = 0.0
    if gpu_bytes > 0:
        t += gpu_bytes / (bandwidth_gbs * 1e9)
    if host_bytes > 0:
        if host_bandwidth_gbs <= 0:
            return 0.0
        t += host_bytes / (host_bandwidth_gbs * 1e9)
    return 1.0 / t if t > 0 else 0.0


def prefill_ceiling(mfu: float, peak_tflops: float, active_params_b: float,
                    layers: int, hidden: int, ctx: int) -> float:
    """tok/s ceiling for prefill (compute bound, single stream)."""
    if peak_tflops <= 0 or active_params_b <= 0:
        return 0.0
    flops_linear = 2.0 * active_params_b * 1e9
    # attention pair per token grows with position: ~4 * layers * hidden * pos
    flops_attn = 4.0 * layers * hidden * max(ctx, 1)
    return mfu * peak_tflops * 1e12 / (flops_linear + flops_attn)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bandwidth", type=float, required=True,
                    help="effective GB/s (measured; 502 on this box)")
    ap.add_argument("--dense-mb", type=float, default=0.0,
                    help="non-expert weights that are read every token")
    ap.add_argument("--expert-mb", type=float, default=0.0,
                    help="ALL routed expert weights (MoE only)")
    ap.add_argument("--experts", type=int, default=0, help="routed experts per layer")
    ap.add_argument("--active", type=int, default=0, help="experts used per token")
    ap.add_argument("--kv-bytes-per-token", type=float, default=0.0,
                    help="KV read per token at the working context")
    ap.add_argument("--head-mb", type=float, default=0.0, help="LM head if untied")
    ap.add_argument("--cache-hit", type=float, default=0.0,
                    help="hit rate of --moe-cache-mib (0..1); hits are served from VRAM")
    ap.add_argument("--offload-frac", type=float, default=0.0,
                    help="share of the ACTIVE expert bytes kept off-GPU (0..1); "
                         "for --n-cpu-moe N use N/block_count")
    ap.add_argument("--host-bandwidth", type=float, default=25.0,
                    help="GB/s for the offloaded share (PCIe 4.0 x16 ~25; "
                         "CPU-computed experts are slower)")
    ap.add_argument("--measured", type=float, default=0.0,
                    help="measured decode tok/s, for the percentage")
    ap.add_argument("--mfu", type=float, default=0.5, help="prefill efficiency (0.5)")
    ap.add_argument("--tflops", type=float, default=0.0,
                    help="peak FP16 TFLOPS (enables the prefill ceiling)")
    ap.add_argument("--active-params-b", type=float, default=0.0,
                    help="active params in billions (MoE: total*(active/experts))")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=0)
    a = ap.parse_args()

    if a.experts and a.active and a.active > a.experts:
        print("ERROR: --active cannot exceed --experts", file=sys.stderr)
        return 1

    overhead_mb = a.dense_mb + a.head_mb
    active_expert_mb = (a.expert_mb * a.active / a.experts
                        if a.experts and a.active else 0.0)
    overhead_mb += active_expert_mb
    bytes_per_token = overhead_mb * 1024 * 1024 + a.kv_bytes_per_token
    ceiling = decode_ceiling_gbs(a.bandwidth, a.dense_mb, a.expert_mb,
                                 a.experts, a.active, a.kv_bytes_per_token,
                                 a.head_mb, a.offload_frac, a.host_bandwidth,
                                 a.cache_hit)

    print(f"bandwidth          : {a.bandwidth:.0f} GB/s GPU, "
          f"{a.host_bandwidth:.0f} GB/s host")
    print(f"bytes per token    : {bytes_per_token/1e6:.1f} MB"
          f"  (weights {overhead_mb:.0f} MB + KV {a.kv_bytes_per_token/1e6:.1f} MB)")
    if active_expert_mb:
        host_mb = active_expert_mb * a.offload_frac * (1.0 - a.cache_hit)
        print(f"active experts     : {active_expert_mb:.0f} MB/token, "
              f"{host_mb:.0f} MB of it off-GPU ({a.offload_frac*100:.0f}%)")
    print(f"decode ceiling     : {ceiling:8.1f} t/s")
    if a.measured and ceiling > 0:
        pct = a.measured / ceiling * 100
        print(f"measured           : {a.measured:8.1f} t/s  = {pct:.0f}% of ceiling")
        if pct >= 95:
            print("                       (at the ceiling — check the inputs are not "
                  "calibrated from this same measurement)")
        elif pct >= 75:
            print("                       (close: remaining gap needs engine/kernel work)")
        else:
            print(f"                       ({ceiling - a.measured:.1f} t/s of headroom — "
                  "worth hunting)")

    if a.tflops and a.active_params_b:
        pc = prefill_ceiling(a.mfu, a.tflops, a.active_params_b,
                             a.layers, a.hidden, a.ctx or 4096)
        print(f"prefill ceiling    : {pc:8.1f} t/s  "
              f"({a.mfu*100:.0f}% MFU at {a.tflops:.0f} TFLOPS, "
              f"ctx {a.ctx or 4096})")
    else:
        print("prefill ceiling    : skipped (needs --tflops and --active-params-b)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
