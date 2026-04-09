# 1-bit Q1_0 カーネルアーキテクチャ

## Bonsai の量子化形式

Bonsai は **Q1_0_g128** 形式を使用:

```
block_q1_0_g128 {
    ggml_half d;             // FP16 スケール (2 bytes)
    uint8_t qs[16];          // 128 bits = 128 weights (16 bytes)
}                            // Total: 18 bytes per 128 weights
                             // = 1.125 bits/weight
```

各重みは 1 bit で、bit=1 → +1、bit=0 → -1 を意味する。

## ドット積の計算

Q1_0_g128 × Q8_0 のドット積:

```
dot = Σ (x_i * y_i)  where x_i ∈ {-1, +1}, y_i ∈ [-127, +127]
    = Σ_where_bit=1(y_i) - Σ_where_bit=0(y_i)
    = 2 * Σ_where_bit=1(y_i) - Σ_all(y_i)
```

この変換により、乗算が完全に除去される。

## スカラー実装（元のコード）

```c
for (int j = 0; j < 32; j++) {
    int byte_index = bit_index / 8;
    int bit_offset = bit_index % 8;
    int xi = ((bits[byte_index] >> bit_offset) & 1) ? 1 : -1;  // ← 遅い
    sumi += xi * y[j];                                           // ← 1要素ずつ
}
```

**問題**: 1ビットずつ取り出して1要素ずつ演算。CPU のSIMD能力を全く使えていない。

## AVX2 実装（v7）

### ステップ 1: ビット展開

32 bits → 32 bytes のマスクを生成:

```c
// 4 bytes のビットを各バイトに複製
__m128i b128 = _mm_set1_epi32(bits);
__m256i expanded = _mm256_set_m128i(
    _mm_shuffle_epi8(b128, {2,2,...,3,3,...}),  // byte2→pos16-23, byte3→pos24-31
    _mm_shuffle_epi8(b128, {0,0,...,1,1,...})); // byte0→pos0-7,   byte1→pos8-15

// 各バイトの該当ビットをテスト
__m256i is_set = _mm256_cmpeq_epi8(
    _mm256_and_si256(expanded, bit_position_mask),
    bit_position_mask);
// is_set: 0xFF where bit=1, 0x00 where bit=0
```

### ステップ 2: 選択的加算

```c
// bit=1 の y 値だけを選択（0x00 AND y = 0、0xFF AND y = y）
__m256i y_where_1 = _mm256_and_si256(qy, is_set);
```

### ステップ 3: 高速集約

```c
// maddubs: unsigned(1) × signed(val) のペア加算 → int16
// madd:    int16 のペア加算 → int32
// hsum:    8 × int32 → 1 × int32
sw1 = hsum(madd(maddubs(1, y_where_1), 1));
sa  = hsum(madd(maddubs(1, qy),        1));
dot = 2 * sw1 - sa;
```

## 注意事項

### 8レーン加算バグ

`_mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_set1_ps(dot), acc)` で
アキュムレータに加算すると、`hsum_float_8(acc)` で8倍になる。

**対策**: スカラー float で加算する (`sumf += d * dot`)。

### maddubs のオーバーフロー

`_mm256_maddubs_epi16(unsigned_a, signed_b)` は `a*b + a*b` を int16 で返す。
Q8_0 の値域が [-127, +127] であれば `1*127 + 1*127 = 254` で int16 に収まる。
ただし `-128` が含まれると `-(-128) = 128` → int8 オーバーフロー。
Q8_0 の量子化コードは `-128` を生成しないため実際には安全。

## パフォーマンス分析

| 操作 | スカラー | AVX2 |
|------|------:|------:|
| ビット展開 | 32 shift+mask | 3 shuffle+cmpeq |
| 乗算 | 32 mul | 0 (AND で代替) |
| 加算 | 32 add | 2 maddubs + 2 madd + 1 hsum |
| **合計** | ~96 ops | ~15 ops |
