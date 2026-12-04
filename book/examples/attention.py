# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""小さなCausal Self-AttentionとMoEルーティング。uv run book/examples/attention.py で実行。"""
import numpy as np

# 3トークン、2次元。Q、K、Vの射影は単位行列。
x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
wq = wk = wv = np.eye(2)
q, k, v = x @ wq, x @ wk, x @ wv


def attend(query, indices):
    logits = (k[indices] @ query) / np.sqrt(k.shape[1])
    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()
    return weights, weights @ v[indices]


# 3番目の位置では、因果マスク上は0、1、2の全位置を参照できる。
dense_weights, dense = attend(q[2], [0, 1, 2])
sparse_weights, sparse = attend(q[2], [0, 2])
np.testing.assert_allclose(dense_weights, [0.24825508, 0.24825508, 0.50348984])
np.testing.assert_allclose(dense, [0.75174492, 0.75174492])
np.testing.assert_allclose(sparse_weights, [0.33023845, 0.66976155])
np.testing.assert_allclose(sparse, [1.0, 0.66976155])
# 行はクエリ位置、列はキー位置。未来の列を正規化の前に除く。
scores = q @ k.T / np.sqrt(k.shape[1])
future = np.triu(np.ones_like(scores, dtype=bool), k=1)
scores[future] = -np.inf
probs = np.exp(scores - scores.max(axis=1, keepdims=True))
probs /= probs.sum(axis=1, keepdims=True)
all_outputs = probs @ v
np.testing.assert_allclose(all_outputs[0], [1.0, 0.0])
np.testing.assert_allclose(all_outputs[1], [0.33023845, 0.66976155])
np.testing.assert_allclose(all_outputs[2], dense)
print("dense weights:", dense_weights, "output:", dense)
print("sparse weights:", sparse_weights, "output:", sparse)

# 親和度をシグモイドで作る。バイアスは選択にだけ使う。
affinity = np.array([0.6, 0.5, 0.4])
logits = np.log(affinity / (1 - affinity))
scores = 1 / (1 + np.exp(-logits))
bias = np.array([0.0, -0.2, 0.1])
selected = np.argsort(-(scores + bias))[:2]
mixing = scores[selected] / scores[selected].sum()
np.testing.assert_array_equal(selected, [0, 2])
np.testing.assert_allclose(mixing, [0.6, 0.4])
print("MoE chosen (0=A, 1=B, 2=C):", selected, "mixing:", mixing)

# 選択した順（A、C）に並べたFFNの出力を混合する。
expert_outputs = np.array([[2.0, 0.0], [0.0, 3.0]])
shared_output = np.array([1.0, 1.0])
output = shared_output + mixing @ expert_outputs
np.testing.assert_allclose(output, [2.2, 2.2])
print("MoE output:", output)
