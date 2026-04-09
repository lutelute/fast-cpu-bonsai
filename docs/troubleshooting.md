# トラブルシューティング

## パッチ適用

### `ERROR: Could not find stub to replace`

以前のパッチ（タグなし版）が既に適用されている。バックアップから復元してやり直す:

```bash
cp ggml/src/ggml-cpu/arch/x86/quants.c.bak ggml/src/ggml-cpu/arch/x86/quants.c
bash /path/to/fast-cpu-bonsai/patches/apply.sh
```

バックアップがない場合は `git checkout` でオリジナルに戻す:
```bash
git checkout -- ggml/src/ggml-cpu/arch/x86/quants.c
```

### `Already patched. Skipping.`

`fast-cpu-bonsai` タグ付き版が適用済み。正常。再適用したい場合はバックアップから復元。

## ビルド

### MacでAVX2テストがコンパイルできない

MacはARM (Apple Silicon) なので `immintrin.h` (x86 SIMD) が使えない。
正しさテストはx86サーバー上で実行する:

```bash
scp kernels/test_correctness.c user@x86-server:/tmp/
ssh user@x86-server "gcc -mavx2 -mfma -O2 -o /tmp/test_correctness /tmp/test_correctness.c -lm && /tmp/test_correctness"
```

### `cmake: command not found`

pip でインストール可能:
```bash
pip3 install --user --break-system-packages cmake
# パスに追加
export PATH=$HOME/.local/bin:$PATH
```

### CUDA有効ビルドで `cublas not found`

cublas-dev パッケージが必要:
```bash
sudo apt-get install -y libcublas-dev-12-3   # CUDA 12.3の場合
```

## 推論

### 出力が文字化け（ゴミ文字）

カーネルの正しさバグ。開発中に発見された主な原因:

1. **8レーン加算バグ**: `_mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_set1_ps(dot), acc)` で
   アキュムレータに加算 → `hsum_float_8` で8倍になる。
   **対策**: スカラー `float sumf` で加算する。

2. **`mul_sum_i8_pairs_float` の引数順序**: `(sign, qy)` と `(qy, sign)` で
   符号が反転する。`_mm256_sign_epi8(y, x)` は x の符号を y に適用する。

3. **int8 オーバーフロー**: `-(-128) = 128` は int8 で表現不可。
   Q8_0 の量子化は `-128` を生成しないため実用上問題なし。

v7 の `2*sw1 - sa` アプローチは上記の問題を全て回避している。

### Ollama で `model failed to load`

Ollama (v0.17-0.20) は Bonsai の Q1_0 GGUF 形式に対応していない。
PrismML フォークの llama.cpp を直接使うか、llama-server 経由で接続する。

```bash
# llama-server を起動
./build/bin/llama-server -m Bonsai-8B.gguf --host 0.0.0.0 --port 8090 -t $(nproc)

# local-cli から接続
LLAMA_SERVER_URL=http://server:8090 local-cli --provider llama-server --model bonsai-8b
```

## NUMA (マルチソケット)

### `--numa distribute` が効かない

160core での実験では NUMA 最適化の効果が限定的だった (37 → 37 t/s)。
ボトルネックが NUMA ではなくカーネル実装にある場合、NUMA チューニングは効果薄。

### 1ソケット限定で遅くなる

```bash
numactl --cpunodebind=0 --membind=0 llama-cli -t 20 ...
```
20スレッドに制限されるため全体スループットは下がる。
マルチインスタンス構成（各ソケット独立サーバー）の方が有効。

## SSH 関連

### バックグラウンドコマンドが途中で止まる

SSH セッションが切れるとプロセスも死ぬ。`nohup` を使う:

```bash
ssh server "nohup cmake --build build -j80 > /tmp/build.log 2>&1 &"
# 後で確認
ssh server "tail -5 /tmp/build.log"
```

### sudo にパスワードが必要

SSH 経由で `sudo` が使えない場合、対話的に実行:
```bash
ssh -t user@server "sudo apt-get install -y nvidia-cuda-toolkit"
```
