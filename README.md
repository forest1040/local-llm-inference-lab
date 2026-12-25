# Local LLM Inference Lab

MiniMax-M4、ds4、TensorFoldを題材に、ローカルLLM推論の理論・実装・性能を学ぶ日本語の解説書と実験コードです。

**[日本語の解説書を読む（PDF）](book/MiniMaxM4_Guide.pdf)**

Transformerと次トークン予測に触れた読者向けに、MoEの復習からMiniMax-M4の推論効率と学習方法までを解説する非公式ガイドです。[MiniMaxの技術報告書](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)をもとに、理論・アーキテクチャ・基本実装・応用の4部に分けています。

- **理論**　小さな行列でCausal Self-Attentionを計算し、MoEが選んだ専門家の出力を混合します。
- **アーキテクチャ**　MSA2の索引と主枝、領域別強化学習と蒸留を追い、比較対象として再帰的深さを学びます。
- **基本実装**　理論編の例をNumPyで確かめ、長文生成のKV cacheとNVMeの読み出しを扱います。
- **応用**　エージェントの完了時間と成功率を測る方法、評価表の読み方、forest1040/ds4のMetal実装、TensorFoldでのGPU・Apple Neural Engine並列prefill（省電力収支を含む）と潜在空間CoT（Soft Thinking＋Marlin RMS整合・投機的Soft Thinking Draft-Soft Batch Verifyの実装と24問実測）を取り上げます。

## 手計算をコードで確かめる

リポジトリのルートで実行します。第7章の演習では小さなCausal Self-AttentionとMoEルーティングを、第3章では索引キーを一つ変えたときの参照先と出力の変化を、第5章・第12章では重み共有ループと1ビット候補マスクを検算します。第12章のメモリ演習では32K・128Kの通常版と再帰版の確保量を比較し、第13章では40層共有専門家のFP16無誤差展開・Clamped-SwiGLU上限・凸結合のRMSノルム縮小とDSpark投機デコードに対する損益分岐率を検算します。

```sh
uv run book/examples/attention.py
uv run book/examples/msa2_selection.py
uv run book/examples/loop_and_mask.py
uv run book/examples/ds4_memory.py
uv run book/examples/ane_and_soft_thinking.py
```

## PDFを再生成する

日本語組版に対応したTeX Live、LuaLaTeX、latexmkを使います。章ごとの原稿は [book/chapters](book/chapters)、全体の構成は [MiniMaxM4.tex](book/MiniMaxM4.tex) にあります。

```sh
make -C book
```

## ライセンス

本リポジトリの解説書およびコードは [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE) の下で提供されています。
