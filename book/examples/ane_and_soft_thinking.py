# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Chapter 13 verification: ANE FP16, Marlin RMS, Speculative Soft Thinking."""

import math
import struct

MIB = 1024**2
LAYERS, H, W = 40, 5120, 2304


def decode_e4m3(code: int) -> float | None:
    sign = -1.0 if (code >> 7) & 1 else 1.0
    exp, mant = (code >> 3) & 0xF, code & 0x7
    if exp == 15 and mant == 7:
        return None  # OCP E4M3 NaN
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def fp16_roundtrip(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def rms(vec: tuple[float, ...]) -> float:
    return math.sqrt(sum(v * v for v in vec) / len(vec))


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


if __name__ == "__main__":
    # 1. 40-layer Shared Expert FP16 weight size and lossless E4M3 x E8M0 -> FP16
    layer_weights = 3 * W * H
    total_fp16_mib = LAYERS * layer_weights * 2 / MIB
    assert layer_weights == 35_389_440 and total_fp16_mib == 2700.0

    inexact, checked = 0, 0
    for code in range(256):
        base = decode_e4m3(code)
        if base is None or base == 0.0:
            continue
        for scale_exp in range(-14, 7):
            val = base * (2.0**scale_exp)
            if 2.0**-14 <= abs(val) <= 65504.0:
                checked += 1
                if fp16_roundtrip(val) != val:
                    inexact += 1
    assert checked > 0 and inexact == 0

    limit = 10.0
    swiglu_max = (limit / (1.0 + math.exp(-limit))) * limit
    assert 99.99 < swiglu_max < 100.0 < 65504.0

    b_soc, d_soc, gpu_delta, ane_used = 9506.1, 8984.5, -539.7, 45.95
    net_saved = round(b_soc - d_soc, 1)
    assert net_saved == 521.6 and round(-gpu_delta / ane_used, 1) == 11.7

    # 2. Convex combination RMS shrinkage vs Marlin RMS=pre alignment
    probs = (0.4, 0.3, 0.2, 0.1)
    basis = ((2.0, 0.0, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0),
             (0.0, 0.0, 2.0, 0.0), (0.0, 0.0, 0.0, 2.0))
    assert all(rms(e) == 1.0 for e in basis)
    z_soft = tuple(sum(p * e[d] for p, e in zip(probs, basis)) for d in range(4))
    assert math.isclose(rms(z_soft), math.sqrt(0.30), rel_tol=1e-12)
    z_pre = tuple(v / rms(z_soft) for v in z_soft)
    assert math.isclose(rms(z_pre), 1.0, rel_tol=1e-12)

    # 3. Phase 0 DSpark MTP break-even thinking-step reduction (4-task aggregate)
    c_think_s, c_ans_s = 30.752, 4.737
    d_think_s, d_ans_s = 16.906, 2.474
    red_full = 1.0 - (d_think_s + d_ans_s - c_ans_s) / c_think_s
    red_seg = 1.0 - d_think_s / c_think_s
    red_ovh = 1.0 - ((d_think_s - 0.4) * 0.97) / c_think_s
    assert (round(red_full * 100, 1), round(red_seg * 100, 1)) == (52.4, 45.0)
    assert round(red_ovh * 100, 1) == 47.9

    # 4. Pure soft_cos vs anchor-inflated full_cos & 24-task Draft-Soft results
    e_a, u_soft, v_soft = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    z_tgt = tuple(0.5 * a + 0.5 * u for a, u in zip(e_a, u_soft))
    z_drf = tuple(0.5 * a + 0.5 * v for a, v in zip(e_a, v_soft))
    assert cosine(u_soft, v_soft) == 0.0 and math.isclose(cosine(z_tgt, z_drf), 0.5)

    t_round_s, r_dspark_think = 0.042837, 64.59
    r_25, r_27 = 2.50 / t_round_s, 2.70 / t_round_s
    req_25, req_27 = 1.0 - r_25 / r_dspark_think, 1.0 - r_27 / r_dspark_think
    assert round(r_25, 1) == 58.4 and round(req_25 * 100, 1) == 9.6
    assert round(r_27, 1) == 63.0 and round(req_27 * 100, 1) == 2.4 < 2.64

    g1_wall_s, s_star_wall_s, d_wall_s = 1281.88, 842.96, 844.86
    wall_red_pct = (1.0 - s_star_wall_s / g1_wall_s) * 100
    assert round(wall_red_pct, 1) == 34.2 and s_star_wall_s < d_wall_s

    # 5. ANEBinaryPoint Q12.20 headroom & multi-turn Soft KV cache parity
    b_point, l39_peak = 20, 17.982
    q12_20_max = 2.0 ** (31 - b_point)
    headroom = q12_20_max / l39_peak
    l20_rmse_red = (1.0 - 0.000482 / 0.000511) * 100
    assert q12_20_max == 2048.0 and round(headroom, 1) == 113.9
    assert round(l20_rmse_red, 1) == 5.7

    ttft_no_keep, ttft_keep = 4.777, 0.469
    uncached_keep = 51 + 83 + 115
    assert round(ttft_no_keep / ttft_keep, 1) == 10.2
    assert uncached_keep == 249 < 757

    print(f"ANE FP16: {total_fp16_mib:.1f} MiB, E4M3xE8M0 inexact={inexact}/{checked}")
    print(f"ANE Q12.20: range=+-{q12_20_max:.0f}, L39 headroom={headroom:.1f}x")
    print(f"Soft RMS: raw={rms(z_soft):.4f}, pre={rms(z_pre):.4f}; "
          f"orth soft_cos={cosine(u_soft, v_soft):.2f} vs full_cos={cosine(z_tgt, z_drf):.2f}")
    print(f"Speculative Soft S*: 24-task wall {g1_wall_s:.1f}s -> {s_star_wall_s:.1f}s "
          f"(-{wall_red_pct:.1f}%), tool TTFT {ttft_no_keep:.2f}s -> {ttft_keep:.2f}s")
