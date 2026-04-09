# PrismML Upstream PR 戦略

## 既存のPR/Issue

PrismML/llama.cpp に同じ問題に取り組むPRが複数存在 (2026-04-05時点):

| # | タイトル | 著者 | 状態 |
|---|---------|------|------|
| #10 | Optimized x86 and generic Q1_0 dot | pl752 | open |
| #7 | Q1_0_g128 x86 kernel — float truncation + AVX2 | ? | open |
| #6 | Q1_0_g128 x86 kernel - correct output + AVX2/AVX-512 VNNI | ? | open |
| #4 | Q1_0_g128 CPU dot product int truncation | ? | open |
| #3 | Q1_0_g128 CPU kernel - correct output + AVX-512 | jordankzf | open |

## 我々のアプローチの差別化

### 独自の知見
1. **maddubs fast path**: `_mm256_maddubs_epi16(ones, val)` による高速ペア加算
2. **8レーン加算バグの発見**: `_mm256_fmadd_ps` + `hsum_float_8` で8倍になる問題
3. **4ソケットNUMA環境でのベンチマーク**: 80コアXeonでの実データ
4. **Q8_0値域の保証**: `-128` が生成されないことを量子化コードで確認

### #10 との比較
- #10 はAVX-512 VNNI対応あり（我々はAVX2のみ）
- #10 はgeneric fallbackも最適化（我々はAVX2パスのみ）
- 我々はmaddubs アプローチ（#10は別のSIMD戦略の可能性）

## 推奨アクション

1. **#10 にコメント**: maddubs アプローチのベンチ結果を共有
2. **独立PRは出さない**: #10 が最も完成度が高く、AVX-512もカバー
3. **知見の共有に集中**: 8レーン加算バグ、NUMA結果、maddubs速度比較
4. **将来**: #10 がマージされたら、その上にNUMA最適化やマルチインスタンスの提案

## PR作成する場合のチェックリスト

- [ ] 正しさテスト (10万パターン) のCI統合
- [ ] Before/Afterベンチマーク表
- [ ] AVX2 + AVX-512 両方の実装
- [ ] genericフォールバックの改善
- [ ] コードスタイルをllama.cppに合わせる
