# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""DeepSeek V4.1 Flash: Chapter 12 buffer sizes in bytes (commit 34e4b90)."""

MIB = 1024**2
# (input width, output width, groups), in the order of ds41_loop_shape.
LORA_SITES = (
    (5120, 1280, 1), (5120, 512, 1), (1280, 32768, 1), (4096, 1024, 8),
    (8192, 5120, 1), (5120, 2304, 1), (2304, 5120, 1), (5120, 2304, 1),
)


def buffer_bytes(context, recurrent):
    """Default Metal, one session, 32K or 128K allocation, packed masks."""
    if context not in (32768, 131072):
        raise ValueError("This exercise covers the 32K and 128K configurations.")
    owner_rows = sum(context // ratio + 1 for ratio in (2, 2, 2, 1))
    candidates = (context + 7) // 8
    mask_words = (candidates + 31) // 32
    # ds41_carry_cap: compact residual plus HC, split, index IDs and mask.
    carry_row_bytes = 4 * (4 * 5120 // 2 + 4 + 24 + 512 + mask_words)
    carry_rows = min(context, 32768, 3 * 1024**3 // carry_row_bytes)
    carry_rows -= carry_rows % 2048
    assert carry_rows == 32768
    entry_words = 2 * (5120 * 4) + 3 * 5120 * 128
    layer_words = sum(16 * groups * (i + o) for i, o, groups in LORA_SITES)
    return {
        "base windows": 40 * 128 * 512 * 4,
        "compressed KV": owner_rows * 512 * 4,
        "index F32 + BF16": owner_rows * 128 * (4 + 2),
        "packed masks": (1 + 8192 + carry_rows) * mask_words * 4,
        "extra windows": 12 * 128 * 512 * 4 if recurrent else 0,
        "adapter weights": (entry_words + 16 * layer_words) * 4 if recurrent else 0,
        "loop scratch": (5 * 5120 * 4 + 4 * (2 + 128)) * 4 if recurrent else 0,
    }


if __name__ == "__main__":
    for context in (32768, 131072):
        normal = buffer_bytes(context, False)
        loop = buffer_bytes(context, True)
        assert loop["extra windows"] == 3 * MIB
        assert normal["compressed KV"] == (context * 5 // 2 + 4) * 2048
        print(f"ctx={context:>6}                 normal MiB    loop MiB")
        for name in normal:
            print(f"{name:24} {normal[name]/MIB:10.3f} {loop[name]/MIB:11.3f}")
        print(f"{'subtotal':24} {sum(normal.values())/MIB:10.3f} {sum(loop.values())/MIB:11.3f}")
