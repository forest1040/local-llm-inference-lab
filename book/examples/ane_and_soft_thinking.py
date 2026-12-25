# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Chapter 13 verification: ANE FP16 shared expert, Marlin RMS, DSpark break-even."""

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


if __name__ == "__main__":
    # 1. 40-layer Shared Expert FP16 weight size and lossless E4M3 x E8M0 -> FP16
    layer_weights = 3 * W * H
    total_fp16_mib = LAYERS * layer_weights * 2 / MIB
    assert layer_weights == 35_389_440 and total_fp16_mib == 2700.0

    inexact = 0
    checked = 0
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

    # Clamped-SwiGLU bound (swiglu_limit = 10.0) vs FP16 max (65504)
    limit = 10.0
    swiglu_max = (limit / (1.0 + math.exp(-limit))) * limit
    assert 99.99 < swiglu_max < 100.0 < 65504.0

    # 32K Prefill SoC energy balance (IOReport median, Joules)
    b_soc, d_soc, gpu_delta, ane_used = 9506.1, 8984.5, -539.7, 45.95
    net_saved = round(b_soc - d_soc, 1)
    assert net_saved == 521.6 and round(-gpu_delta / ane_used, 1) == 11.7

    # 2. Convex combination RMS shrinkage vs Marlin RMS=pre alignment
    probs = (0.4, 0.3, 0.2, 0.1)
    basis = ((2.0, 0.0, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0),
             (0.0, 0.0, 2.0, 0.0), (0.0, 0.0, 0.0, 2.0))
    assert all(rms(e) == 1.0 for e in basis)
    z_soft = tuple(sum(p * e[d] for p, e in zip(probs, basis)) for d in range(4))
    expected_shrink = math.sqrt(sum(p * p for p in probs))
    assert math.isclose(rms(z_soft), expected_shrink, rel_tol=1e-12)
    z_pre = tuple(v * (1.0 / rms(z_soft)) for v in z_soft)
    assert math.isclose(rms(z_pre), 1.0, rel_tol=1e-12)

    # 3. Phase 0 DSpark MTP break-even thinking-step reduction (4-task aggregate)
    c_think_s, c_ans_s = 30.752, 4.737
    d_think_s, d_ans_s = 16.906, 2.474
    red_full_plain = 1.0 - (d_think_s + d_ans_s - c_ans_s) / c_think_s
    red_seg_c0 = 1.0 - d_think_s / c_think_s
    red_seg_ovh = 1.0 - ((d_think_s - 0.4) * 0.97) / c_think_s
    assert round(red_full_plain * 100, 1) == 52.4
    assert round(red_seg_c0 * 100, 1) == 45.0
    assert round(red_seg_ovh * 100, 1) == 47.9

    # 4. Speculative Soft Thinking (Draft-Soft Batch Verify) break-even target
    t_round_s, r_dspark_think = 0.042837, 64.59
    r_spec_25, r_spec_27 = 2.50 / t_round_s, 2.70 / t_round_s
    req_25 = 1.0 - r_spec_25 / r_dspark_think
    req_27 = 1.0 - r_spec_27 / r_dspark_think
    assert round(r_spec_25, 1) == 58.4 and round(req_25 * 100, 1) == 9.6
    assert round(r_spec_27, 1) == 63.0 and round(req_27 * 100, 1) == 2.4 < 2.64

    print(f"ANE FP16 weights: {layer_weights:,}/layer, {total_fp16_mib:.1f} MiB/40 layers")
    print(f"E4M3xE8M0->FP16 normal pairs checked={checked}, inexact={inexact}")
    print(f"Clamped-SwiGLU max={swiglu_max:.4f} (< 65504), 32K net saved={net_saved:.1f} J")
    print(f"Soft RMS: unscaled={rms(z_soft):.4f}, Marlin RMS=pre={rms(z_pre):.4f}")
    print(f"Break-even reduction: full-plain={red_full_plain*100:.1f}%, "
          f"segment(C=0)={red_seg_c0*100:.1f}%, segment(+ovh)={red_seg_ovh*100:.1f}%")
    print(f"Speculative Soft (T_round=42.837ms): m=2.5->{r_spec_25:.1f} tok/s "
          f"(req {req_25*100:.1f}%), m=2.7->{r_spec_27:.1f} tok/s (req {req_27*100:.1f}%)")
