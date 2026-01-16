# 全層LoRA（各層 Q/K/V/O）学習の設計・実装計画（CPU / GGUFベース）

更新日: 2026-01-15

## 目的

- 量子化GGUF（例: Qwen3-14B-Q4_K_M.gguf）の **ベース重みを固定** したまま、LoRA（主に各層の attention の Q/K/V/O、必要なら FFN/LM head も）を **CPUで学習** できるようにする。
- 学習結果を「推論に確実に反映できる」形式で保存し、ロードして再現できる。

## 現状（ベースライン）

- `examples/lora-train` は、現在 **LM head だけ** を自前実装の LoRA forward/backward（`llama_lora_forward_head` / `llama_lora_backward_head`）で学習している。
- ファイル形式は独自 `LoRAFileHeader` + head(A/B)（追加で層A/Bを保存できる器は入れたが、学習はまだ head のみ）。

## 課題

- 「層LoRAに勾配を作る」には、各層内部（投影行列の入出力）に対する勾配が必要。
- 既存の `lora-train` は logits と最終 hidden しか扱っていないため、手実装で full backprop を書くのはコストが非常に高い。

## 方針（推奨）: llama.cpp 既存の training (`llama_opt`) + LoRA adapter を使って学習する

### ねらい

- llama.cpp には **最適化ループ（`llama_opt_init` / `llama_opt_epoch`）** があり、cross-entropy を損失にして **GGML計算グラフに対して自動微分/最適化** を実行する仕組みがある。
- llama.cpp には **LoRA adapter 機構**（`llama_adapter_lora_init` / `llama_set_adapter_lora`）があり、推論グラフ中で `W + ΔW` を合成できる。
- つまり「LoRAのA/Bテンソルを trainable parameter として登録できれば」、**全層LoRAの勾配生成は ggml に任せられる**。

### 成功条件

- ベースGGUFが量子化されていても、LoRA A/B（F32）だけ更新される。
- 学習で loss が下がり、`--load` 推論でも出力が変化する。

## 方式比較（結論）

### 方式A: `llama_opt` + adapter（推奨）

- 実装負荷: 中
- 正しさ: 高（自動微分）
- 速度: CPUでは遅いが現実的
- 依存: llama.cpp 内部の training / adapter 実装を活用

### 方式B: 既存 `lora-train` のまま手書きで全層 backprop

- 実装負荷: 非常に高（Transformer全体の後ろ向きを実装）
- 正しさ: バグりやすい
- 速度: 遅い/メモリ重い
- 結論: 今回の目的（全層LoRA学習の実用化）には不向き

以降、この計画書は **方式A** を前提とする。

## 技術設計（方式A）

### 1) 学習対象パラメータの選別（param_filter）

`llama_opt_init()` は内部で `ggml_set_param(tensor)` を呼んで「学習するテンソル」を登録する。
ただし現状の実装は **モデル本体のテンソルだけ** を対象にしており、adapter の A/B は含まれない可能性が高い。

#### 実装案

- `llama_context::opt_init()`（`src/llama-context.cpp`）を拡張して、
  コンテキストにセットされている LoRA adapter（`llama_context::loras`）を走査し、
  adapter 内の `ab_map` に含まれる `ggml_tensor *a, *b` を `ggml_set_param()` する。

#### param_filter の基本方針

- 「LoRAのA/Bテンソルのみ」を真にする。
- 実装上は以下のいずれか：
  - (推奨) `tensor` ポインタが adapter の `a` / `b` と一致するかどうかで判定
  - (代替) `tensor->name` の接頭辞/パターンで判定（命名依存で壊れやすい）

### 2) 学習データの組み立て

`examples/training/finetune.cpp` は以下をしている：

- prompt をトークナイズ
- `common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx)/2)` で dataset を生成
- `llama_opt_epoch()` を epoch 回呼ぶ

今回の `data.jsonl` は「複数サンプル」なので、

- 各サンプルを `llama_tokenize` で tokens 化
- 1サンプルを 1つの「学習列」として dataset に積む

が必要。

#### 実装案

- `examples/lora-train` に `--opt-train` モードを追加する（または `examples/training` に新規ツールを作る）。
- `common_opt_dataset_*` を使うなら `common` 側のdataset生成関数に寄せる。
- まずは簡単のため:
  - 全サンプルを 1本に連結して「巨大な tokens 列」として dataset にする
  - split/評価は後で

### 3) LoRA adapter の準備（初期化）

`llama_adapter_lora_init(model, path_lora)` はファイルから LoRA を読む。
「ゼロ初期化の LoRA」または「小さい乱数初期化の LoRA」を用意してロードし、学習する。

#### 実装案

- Python（`gguf-py`）で「対象テンソル名と形状」を満たす LoRA GGUF を生成するスクリプトを追加
  - 例: `scripts/make_lora_gguf.py`
  - 初期値は A を小乱数、B をゼロ（一般的なLoRA初期化）
- 生成した LoRA GGUF を `--lora` 的にロードして学習対象にする

### 4) 学習ループ

- `llama_opt_init(ctx, model, lopt_params)`
  - `lopt_params.param_filter` を「LoRA A/Bだけ true」にする
  - `optimizer_type` は AdamW を推奨
- `llama_opt_epoch(ctx, dataset, result_train, result_eval, split, cb_train, cb_eval)`

### 5) 保存（LoRAだけを保存したい）

学習後に必要なのは「更新された LoRA A/B」を保存すること。
選択肢は2つ：

1. **標準LoRA形式(GGUF)で保存**
   - このリポジトリの標準は「GGUF adapter（`general.type=adapter` / `adapter.type=lora`）」
   - テンソル命名規約: **ベース重み名 + `.lora_a` / `.lora_b`**
     - 例: `blk.0.attn_q.weight.lora_a` と `blk.0.attn_q.weight.lora_b`
     - ローダは `.lora_a/.lora_b` を外して、`blk.0.attn_q.weight` をキーにして base weight と対応付ける
   - 主要メタデータ: `adapter.lora.alpha`（LoRA alpha）
   - 既存実装/参照:
     - `convert_lora_to_gguf.py`: HF PEFT LoRA → GGUF adapter 変換（命名・KVの実例）
     - `tools/export-lora/export-lora.cpp`: base + lora を入力にして「マージ済みGGUF」を作る（GGUF入出力の実装例）
   - メリット: llama.cpp 標準の推論パイプライン（`llama_adapter_lora_init`）でそのまま使える
   - 注意:
     - `token_embd.weight` は特殊扱いがあり、tensor shape/転置ルールが他と異なる（必要なら後回しにしてもよい）

2. **独自 `.bin`（`LoRAFileHeader v2`）へ書き出し**
   - adapter の各 weight から `A_q/B_q/...` を取り出して `examples/lora-train` の writer に流し込む
   - メリット: 現在の自前ローダと互換を保てる

推奨は (1) だが、(2) は確実に実装できる。

### 6) 推論検証

- 学習前後で、同一プロンプトの出力が変わること
- `data.jsonl` のような「教示形式」では特に効果が出るはず

## 実装タスク（段取り）

### Phase 1: 下調べ（半日〜1日）

- adapter がグラフにどう混ざるか確認（`src/llama-graph.cpp`, `src/llama-adapter.*`）
- adapter A/B テンソルが `GGML_TYPE_F32` であることを確認
- `opt_init` に adapter テンソルを登録できるか検証

**完了条件**: adapter の A/B を `ggml_set_param` できる見通しが立つ。

### Phase 2: training パラメータ登録の実装（1日）

- `src/llama-context.cpp` の `llama_context::opt_init()` に、
  `ctx->loras` に含まれる adapter の `ab_map` テンソルを `llama_set_param()` する処理を追加
- `param_filter` を LoRA専用にする（必要なら）

**完了条件**: `llama_opt_init()` 実行後に、LoRA A/B だけが trainable になっている。

### Phase 3: 学習ツール（1〜2日）

- 既存 `examples/lora-train` に `--opt-train` を追加するか、新規 `examples/lora-train-opt` を作る
- `data.jsonl` を tokens 化して dataset を構築
- `llama_opt_epoch()` を回す

**完了条件**: loss が下がる（少なくとも overfit する）。

### Phase 4: 保存・再ロード（1日）

- (A) 標準LoRA GGUFとして保存、または
- (B) 現行の独自 `.bin v2` に書き出し

**完了条件**: 学習済みLoRAをロードして推論結果が再現する。

### Phase 5: 品質（必要に応じて）

- `--layers`（学習対象層の範囲）
- `--targets`（QKV/Oだけ or FFNも）
- 勾配クリップ、学習率スケジュール
- メモリ/速度チューニング（`n_batch`, `n_ubatch`, `n_ctx`）

## 追加メモ（罠）

- `finetune.cpp` は `use_mmap=false` を強制している（学習では書き込みが必要）。LoRA学習でも同様の制約がある。
- `--lora-init-without-apply` を付けると、LoRAはロードされるがコンテキストに適用されず（= グラフに入らず）学習対象にもならない。
  学習時はこのフラグを使わない（既定の「ロードして即適用」を使う）。
- V cache quantization / flash-attn など、training パスで制約が出る可能性がある。
- Qwen系はテンソル名が LLaMA と違う可能性があるため、LoRA GGUF のテンソル名生成は **モデルに合わせて**行う。

## 受け入れ基準（Definition of Done）

- CPUで全層LoRAが学習できる（少量データで loss 低下）
- 学習したLoRAを保存→ロードして推論に反映できる
- 既存 head-only 学習（現行 `lora-train`）は壊さない（オプションで切替）
