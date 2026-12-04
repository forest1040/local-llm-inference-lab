# Local LLM Inference Lab

ds4を軸に、ローカルLLM推論の理論・実装・性能を学ぶ日本語の解説書と実験コードです。

**[日本語の解説書を読む（PDF）](book/MiniMaxM4_Guide.pdf)**

Transformerと次トークン予測に触れた読者向けに、MoEの復習からMiniMax-M4の推論効率と学習方法までを解説する非公式ガイドです。[MiniMaxの技術報告書](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)をもとに、理論・アーキテクチャ・基本実装・応用の4部に分けています。

- **理論**　小さな行列で因果的注意を計算し、MoEが選んだ専門家の出力を混合します。
- **アーキテクチャ**　MSA2の索引と主枝、領域別強化学習と蒸留を追い、比較対象として再帰的深さを学びます。
- **基本実装**　理論編の例をNumPyで確かめ、長文生成のKVキャッシュとNVMeの読み出しを扱います。
- **応用**　エージェントの完了時間と成功率を測る方法、評価表の読み方、forest1040/ds4のMetal実装を取り上げます。

## 手計算をコードで確かめる

リポジトリのルートで実行します。第3章の演習では、索引キーを一つ変えたときに注意の参照先と出力がどう変わるかを比較します。

```sh
uv run book/examples/attention.py
uv run book/examples/msa2_selection.py
```

## PDFを再生成する

日本語組版に対応したTeX Live、LuaLaTeX、latexmkを使います。章ごとの原稿は [book/chapters](book/chapters)、全体の構成は [MiniMaxM4.tex](book/MiniMaxM4.tex) にあります。

```sh
make -C book
```
