# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""第5章の重み共有ループ例と第12章の1ビット候補マスクを検算する。

uv run book/examples/loop_and_mask.py で実行。
"""


def matvec(mat, vec):
    return (mat[0][0] * vec[0] + mat[0][1] * vec[1],
            mat[1][0] * vec[0] + mat[1][1] * vec[1])


a = ((1, 1), (1, 0))
b = ((1, 0), (1, 1))
h0 = (1, 0)
h1 = matvec(a, h0)
h2_shared = matvec(a, h1)
h2_indep = matvec(b, h1)
assert h1 == (1, 1) and h2_shared == (2, 1) and h2_indep == (1, 2)
print(f"looped h2={h2_shared}, independent h2'={h2_indep}")

n_candidates = 1024
flags = [j in (0, 31, 37, 1023) for j in range(n_candidates)]
words = [0] * (n_candidates // 32)
for j, active in enumerate(flags):
    if active:
        words[j // 32] |= 1 << (j % 32)

assert (37 // 32, 37 % 32) == (1, 5)
assert (words[1] >> 5) & 1 == 1
assert n_candidates * 4 == 4096 and len(words) * 4 == 128
assert all(bool((words[j // 32] >> (j % 32)) & 1) == flags[j]
           for j in range(n_candidates))
print(f"mask words={len(words)} ({len(words) * 4} bytes vs {n_candidates * 4} bytes), bit(37)=(1, 5)")
