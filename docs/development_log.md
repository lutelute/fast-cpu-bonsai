# 開発ログ

## v7 に至るまでの7回のイテレーション (2026-04-05)

### v1: sign_epi8 アプローチ
- `_mm256_sign_epi8(qy, sign)` で符号適用
- **バグ**: `_mm256_fmadd_ps` で8レーン加算 → 結果が8倍
- 速度: Prompt 29.7 t/s（速いが出力文字化け）

### v2: 二重加算修正
- g128 の `block_sum` と `acc` 両方に加算していたのを修正
- **バグ**: まだ文字化け（8レーン問題は残存）

### v3: 2*sw1-sa アプローチに変更
- `_mm256_and_si256(qy, is_set)` で bit=1 の y 値を選択
- `_mm256_cvtepi8_epi16` で int8→int16 変換して加算
- **結果**: 10万テスト全通過だが推論で文字化け
- 原因: `_mm256_fmadd_ps` の8レーン問題はこちらにも存在

### v4: スカラーアキュムレータ
- `float sumf` でスカラー加算に変更
- **結果**: 正しい日本語出力！ Prompt 25.6 t/s, Gen 2.2 t/s
- 問題: `hsum_i32_8` を毎回2回呼ぶのがボトルネック

### v5: mul_sum_i8_pairs_float 統合
- Q4_0 と同じ `mul_sum_i8_pairs_float` で zero-hsum
- **バグ1**: 引数順序 `(sign, qy)` → 符号反転
- **バグ2**: `(qy, sign)` でも微妙に壊れる
- 原因特定: Q8_0 値域 [-127,+127] では正しいが、テストで -128 を含めると失敗
- 速度: Prompt 57.6 t/s（最速だが正しさ問題）

### v6: ベクター化 2*sw1-sa
- v4 の正しさ + `_mm256_slli_epi32` + `_mm256_sub_epi32` でベクター演算
- **結果**: 正しい出力、Prompt 25.6 t/s（v4 とほぼ同じ）

### v7: maddubs fast path ★最終版★
- `_mm256_maddubs_epi16(ones_u8, val)` で高速ペア加算
- `_mm256_cvtepi8_epi16` の代替（extracti128 不要）
- **結果**: 正しい出力、Prompt 36.9 t/s, Gen 1.9 t/s
- OptiPlex: Prompt 13.4 t/s, Gen 8.4 t/s

## 主要な学び

1. **`_mm256_fmadd_ps` + `hsum_float_8` は危険**
   - `set1_ps(scalar)` で8レーンに同じ値を入れると、hsumで8倍
   - スカラー加算が安全

2. **`mul_sum_i8_pairs_float` は int8=-128 でオーバーフロー**
   - Q8_0 は -128 を生成しないので実際は安全
   - しかしテストで -128 を含めると fail → テスト設計に注意

3. **`maddubs` は `cvtepi8_epi16` より高速**
   - unsigned(1) × signed(val) のペア加算を1命令で実行
   - `_mm256_extracti128_si256` が不要になる

4. **NUMA は万能ではない**
   - 80コアXeonでも NUMA 最適化の効果は限定的
   - カーネル最適化のほうが桁違いに効く
