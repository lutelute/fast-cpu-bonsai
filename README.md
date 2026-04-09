# fast-cpu-bonsai

PrismML Bonsai (1-bit LLM) をx86 CPUで高速に動かすためのパッチ＋ツールキット。

## なぜ必要か

PrismML の llama.cpp フォークは、x86 の Q1_0 (1-bit) カーネルがスカラー実装のまま出荷されている。ARM NEON版は最適化済みだが、x86 AVX2/AVX-512版が未実装。結果として:

- **最適化前**: 160コアXeonで 0.8 tok/s、i7-9700で 0.3 tok/s
- **最適化後**: 160コアXeonで 37 tok/s、i7-9700で 8.4 tok/s（28倍高速化）

## ベンチマーク結果

| マシン | CPU | 最適化前 | 最適化後 | 倍率 |
|--------|-----|------:|------:|-----:|
| pws-160core | Xeon E7-8870 v4 ×4 (80C) | 0.8 t/s | 37 t/s | 46× |
| OptiPlex-7070 | i7-9700 (8C) | 0.3 t/s | 8.4 t/s | 28× |

参考 (GPU):

| マシン | GPU | 速度 |
|--------|-----|-----:|
| pws-gpu | RTX 4090 | 317 t/s |
| MacBook Pro | M4 Max | 122 t/s |
| pws-x1E | GTX 1650 Ti | 40 t/s |

## クイックスタート

```bash
# 1. PrismML llama.cpp をクローン
git clone https://github.com/PrismML-Eng/llama.cpp.git
cd llama.cpp

# 2. AVX2パッチ適用
bash /path/to/fast-cpu-bonsai/patches/apply.sh

# 3. ビルド
cmake -B build && cmake --build build --config Release -j$(nproc)

# 4. Bonsai 8B ダウンロード
mkdir -p models
curl -L -o models/Bonsai-8B.gguf \
  https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B.gguf

# 5. 実行
./build/bin/llama-cli -m models/Bonsai-8B.gguf -p "Hello" -n 128 -t $(nproc) -cnv -st
```

## プロジェクト構成

```
patches/          AVX2/AVX-512 カーネルパッチ
kernels/          カーネルソース（単体ファイル）+ テスト
bench/            ベンチマーク自動化スクリプト
deploy/           サーバーデプロイスクリプト
docs/             技術ドキュメント
```

## 技術概要

### AVX2 Q1_0 カーネル (v7)

1-bit量子化の内積: `dot = 2 * sum_where_bit_1(y) - sum_all(y)`

```
ビット展開:  _mm_shuffle_epi8 + _mm256_cmpeq_epi8 → バイトマスク
選択加算:    _mm256_and_si256(qy, mask) → bit=1のy値だけ抽出
高速集約:    _mm256_maddubs_epi16 → _mm256_madd_epi16 → hsum_i32_8
```

### ロードマップ

- [x] AVX2 Q1_0_g128 カーネル (v7)
- [ ] AVX-512 / VNNI カーネル
- [ ] NUMA最適化 (メモリバインド、ソケットアフィニティ)
- [ ] Generation速度改善 (現在2 t/s → 目標10+ t/s)
- [ ] マルチユーザーサービング
- [ ] PrismML upstream PR

## ライセンス

MIT
