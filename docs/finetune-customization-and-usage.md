# finetune 改造ポイント＆使い方（llama_cpp_custm）

このドキュメントは、`llama.cpp` 系コードベースに対して行った **LoRA学習（CPU）** まわりの改造点と、Windows環境での安全な運用手順（途中停止→再開含む）をまとめたものです。

対象フォルダ: `C:\llama_cpp_custm`

---

## 目的

- 量子化GGUFモデルをベースに、**LoRAアダプタのみ**を学習（ベースモデル重みは更新しない）
- 学習結果を **llama.cpp標準の LoRA adapter GGUF** として保存
- 途中停止しても **`*_WK.gguf` チェックポイント**から再開できるようにする
- Windowsでの実行（リダイレクト/ログ/日本語入力）を安定化

---

## 変更点（改造ポイント）

### 1) LoRA adapter GGUF 保存の致命バグ修正

ファイル: `src/llama-adapter.cpp`

- `llama_adapter_lora_save()` 内で `gguf_set_tensor_data()` を使ってテンソルデータを登録する際、
  **一時バッファを使い回すと先に登録したテンソルの中身が上書きされる**問題がありました。
- `gguf_set_tensor_data()` は「データをコピーする」のではなく **ポインタを保持する**ため、
  書き込み完了まで各テンソルのバイト列を生存させる必要があります。

対策:
- 各テンソル（A/B）ごとに `std::vector<uint8_t>` を確保し、それを `tensor_bytes` に保持して
  `gguf_write_to_file()` 完了まで破棄されないように修正。

期待される改善:
- これまで「保存後に `output.weight.lora_a` が全ゼロになる」症状が出ていましたが、修正後は解消します。

---

### 2) `llama-finetune` を LoRA-only 学習に対応

ファイル: `examples/training/finetune.cpp`

主な変更:
- **LoRA-only param filter** を追加し、`.lora_a` / `.lora_b` のみ学習対象にする
- `ndata==0`（訓練プロンプトが短すぎる）で `GGML_ASSERT` 落ちしていた箇所を、
  明確なエラーメッセージで終了するように変更
- LoRA-only時はフルモデル保存ではなく、`llama_adapter_lora_save()` による **LoRA adapter GGUF保存**へ

---

### 3) 各epochごとのチェックポイント `_WK.gguf` を出力（途中停止→再開用）

ファイル: `examples/training/finetune.cpp`

- `-o out.gguf` を指定して LoRA-only 学習する場合、各epoch終了時点で
  `out_WK.gguf` を更新するようにしました。
- Windowsのファイル置換を安全にするため、`out_WK.gguf.tmp` に書いてから
  リネーム/コピーで **原子的に置換**します（可能な範囲で）。

再開の考え方:
- 途中停止しても `out_WK.gguf` が残るので、次回は `--lora out_WK.gguf` を指定して再開できます。
- `--epochs` は「追加で回すepoch数」です（総epoch数を自動継続表示する仕組みは現状ありません）。

---

### 4) 診断ログ（LoRA A/B 統計出力）

ファイル: `examples/training/finetune.cpp`

- `--verbosity 2` 以上のとき、`output.weight` の LoRA A/B の統計を `stderr` に出します。
  - 形状（ne）
  - nnz（非ゼロ要素数）
  - abs_mean / abs_max

目的:
- 「学習で更新されていない」のか「保存で壊れている」のかを即時に切り分ける。

---

## 使い方（Windows / CPU）

以下は一例です。モデルやデータパスは手元の環境に合わせて置き換えてください。

### 前提

- `C:\llama_cpp_custm\build-cpu\bin\Release` に `llama-finetune.exe` / `llama-cli.exe` がある
- ベースモデル（例）: `C:\llama_cpp_custm\Qwen3-14B-Q4_K_M.gguf`
- 学習データ（テキスト）: `C:\llama_cpp_custm\data\data_train_10x.txt`
- 初期LoRA（例）: `C:\llama_cpp_custm\data\init_output_lora_r4.gguf`

---

## 学習（1epoch）

ログを確実に取りたいので、PowerShellより `cmd /c` のリダイレクトを推奨します。

```bat
cd /d C:\llama_cpp_custm

cmd /c ""build-cpu\bin\Release\llama-finetune.exe" ^
  -m Qwen3-14B-Q4_K_M.gguf ^
  --lora data\init_output_lora_r4.gguf ^
  -f data\data_train_10x.txt ^
  -c 256 ^
  --epochs 1 ^
  --verbosity 2 ^
  -o data\my_train.gguf ^
  > data\my_train_log.txt 2>&1"
```

この実行で出るファイル:
- `data\my_train.gguf` … 最終出力（epoch完了後に書く）
- `data\my_train_WK.gguf` … **各epoch後に更新されるチェックポイント**
- `data\my_train_log.txt` … ログ

---

## 途中停止→再開

1) 途中停止（例: Ctrl+C）
- 途中停止しても、直近epoch終了時点の `data\my_train_WK.gguf` が残ります。

2) 再開
- `--lora` に `_WK.gguf` を指定して、追加で回したいepoch数だけ `--epochs` を指定します。

```bat
cmd /c ""build-cpu\bin\Release\llama-finetune.exe" ^
  -m Qwen3-14B-Q4_K_M.gguf ^
  --lora data\my_train_WK.gguf ^
  -f data\data_train_10x.txt ^
  -c 256 ^
  --epochs 5 ^
  --verbosity 2 ^
  -o data\my_train.gguf ^
  > data\my_train_resume_log.txt 2>&1"
```

ポイント:
- 再開時の `-o` は同じでも別名でもOK（`*_WK.gguf` は `-o` から自動導出されます）

---

## 推論で適用（llama-cli）

日本語プロンプトは `-p` 直渡しより、UTF-8テキストファイルを `-f` で渡すのが安全です。

### LoRAなし（比較用）

```bat
cmd /c ""build-cpu\bin\Release\llama-cli.exe" ^
  -m Qwen3-14B-Q4_K_M.gguf ^
  --single-turn --reasoning-budget 0 ^
  --seed 123 --temp 0 --top-k 1 --top-p 1 ^
  -n 128 ^
  -f data\prompt_keigo.txt"
```

### LoRAあり

```bat
cmd /c ""build-cpu\bin\Release\llama-cli.exe" ^
  -m Qwen3-14B-Q4_K_M.gguf ^
  --lora data\my_train.gguf ^
  --single-turn --reasoning-budget 0 ^
  --seed 123 --temp 0 --top-k 1 --top-p 1 ^
  -n 128 ^
  -f data\prompt_keigo.txt"
```

注意:
- 学習1epoch程度だと、生成テキストが目に見えて変わらないことは普通にあります。
  その場合は epoch/データを増やすか、推論側で `--lora-scale` を上げて差を増幅して確認します。

---

## よくある詰まりポイント

- `training prompt is too short ... ndata=0`
  - 学習テキストが短すぎます。テキストを増やすか `--ctx-size`（`-c`）を下げてください。

- LoRAの効きが弱い
  - epoch数とデータ量が不足しているケースが多いです。
  - まずは `--lora-scale` を一時的に上げて挙動確認するのも有効です。

---

## 参考（設計メモ）

- `docs/full-layer-lora-training-plan.md`
