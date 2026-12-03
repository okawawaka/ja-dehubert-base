# JA-deHuBERT

日本語向け耐雑音自己教師あり音声表現モデル（[Ng et al., 2023 "de'HuBERT"](https://arxiv.org/abs/2302.14597) 準拠）。
`yky-h/japanese-hubert-base` をベースモデルとし、JVS（クリーン音声）および MUSAN（雑音）を用いて継続事前学習を行うリポジトリ。

## リポジトリ構成

- `configs/dehubert_config.yaml` — データパス・K-means・モデル・学習ハイパーパラメータ設定
- `scripts/audio_utils.py` — 16kHz リサンプリング・SNR 指定雑音重畳・正規化ユーティリティ
- `scripts/01_prepare_data.py` — JVS（話者分割）および MUSAN（ID/OOD 分割）マニフェスト生成
- `scripts/02_extract_kmeans.py` — HuBERT 第 6 層特徴量抽出および K-means ($K=500$) 教師コード生成
- `scripts/03_train_dehubert.py` — Barlow Twins 型相互相関 ($L_{CC}$)・自己相関 ($L_{SC}$) 損失を用いた継続事前学習
- `scripts/04_evaluate_and_plot.py` — 雑音不変性（コサイン類似度・L2距離）評価、学習曲線・t-SNE 可視化
- `scripts/05_eval_downstream_asr.py` — JVS 音素ラベルを用いた下流音素認識（Frame Acc・PER）評価
- `JA_deHuBERT_Colab.ipynb` — Google Colab (GPU) でのフル学習・評価用ノートブック
- `TRAINING_GUIDE.md` — 参考文献に準拠した学習手法・数式・設定の詳細手順書
- `requirements.txt` — Python 依存パッケージ一覧
- `results/` — 学習ログ（`train_log.csv`）、評価結果（`evaluation_summary.csv` / `.json`）、可視化画像（`training_curves.png`, `tsne_comparison.png`）

※ `datasets/`、`models/`、`data_cache/`、`.venv/` などの大容量ファイル・重み・キャッシュは `.gitignore` により Git 管理対象外としている。

## 実行手順

1. 仮想環境構築: `uv venv .venv` および `uv pip install -r requirements.txt`
2. マニフェスト生成: `.venv/Scripts/python.exe scripts/01_prepare_data.py`
3. K-means 教師コード抽出: `.venv/Scripts/python.exe scripts/02_extract_kmeans.py`
4. 継続事前学習: `.venv/Scripts/python.exe scripts/03_train_dehubert.py`
5. 評価・可視化: `.venv/Scripts/python.exe scripts/04_evaluate_and_plot.py`
