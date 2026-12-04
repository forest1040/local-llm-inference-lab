# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""索引の代表キーを一つ変え、選択ブロックと主枝の出力を検算する。

uv run book/examples/msa2_selection.py で実行。
"""
from math import exp, isclose, log

# 各行が1ブロック。索引のクエリと主枝のクエリはどちらも1。
index_keys = [(0.1, 0.2), (0.8, 0.3), (0.4, 0.7), (0.2, 0.1)]
keys = [(0, log(2)), (0, log(2)), (0, log(4)), (0, log(2))]
values = [((1, 0), (1, 0)), ((3, 0), (0, 3)),
          ((0, 4), (2, 0)), ((0, 1), (0, 1))]


def attend(index_keys):
    scores = [max(row) for row in index_keys]
    winner = max((1, 2), key=scores.__getitem__)
    blocks = (0, winner, 3)
    terms = [(exp(key), value) for b in blocks
             for key, value in zip(keys[b], values[b], strict=True)]
    denominator = sum(weight for weight, _ in terms)
    output = tuple(sum(w * v[d] for w, v in terms) / denominator
                   for d in range(2))
    return blocks, denominator, output


for new_key, expected_blocks, expected_z, expected_output in [
    (0.7, (0, 1, 3), 9, (2/3, 1)),
    (0.9, (0, 2, 3), 11, (1, 7/11)),
]:
    index_keys[2] = (0.4, new_key)
    blocks, z, output = attend(index_keys)
    assert blocks == expected_blocks and isclose(z, expected_z)
    assert all(isclose(a, b) for a, b in zip(output, expected_output))
    print(f"blocks={blocks}, Z={z:g}, output={output}")
