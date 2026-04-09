#!/usr/bin/env python3
"""Apply AVX2 Q1_0 kernel patch to PrismML's llama.cpp quants.c.

Usage:
    python3 patch_v7.py /path/to/ggml/src/ggml-cpu/arch/x86/quants.c
"""

import sys

if len(sys.argv) < 2:
    print("Usage: python3 patch_v7.py <path-to-quants.c>")
    sys.exit(1)

with open(sys.argv[1], "r") as f:
    content = f.read()

old = '''void ggml_vec_dot_q1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_q1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
}

void ggml_vec_dot_q1_0_g128_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_q1_0_g128_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
}'''

# V7: maddubs fast path with scalar float accumulator
# Tag for idempotency check
new = r'''/* fast-cpu-bonsai: AVX2 Q1_0 kernel v7 — maddubs fast path */
void ggml_vec_dot_q1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx,
        const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;
    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0;

#if defined(__AVX2__)
    const __m256i bit_mask = _mm256_set_epi64x(
        (long long)0x8040201008040201ULL, (long long)0x8040201008040201ULL,
        (long long)0x8040201008040201ULL, (long long)0x8040201008040201ULL);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    for (int i = 0; i < nb; i++) {
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[i].qs);
        const uint32_t bits = *(const uint32_t *)x[i].qs;

        const __m128i b128 = _mm_set1_epi32((int)bits);
        const __m256i expanded = _mm256_set_m128i(
            _mm_shuffle_epi8(b128, _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3)),
            _mm_shuffle_epi8(b128, _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1)));
        const __m256i is_set = _mm256_cmpeq_epi8(
            _mm256_and_si256(expanded, bit_mask), bit_mask);
        const __m256i yw1 = _mm256_and_si256(qy, is_set);

        const __m256i sw1_32 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ones_u8, yw1), ones_16);
        const __m256i sa_32 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ones_u8, qy), ones_16);
        const __m256i dot_32 = _mm256_sub_epi32(
            _mm256_slli_epi32(sw1_32, 1), sa_32);
        const int dot = hsum_i32_8(dot_32);

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * GGML_CPU_FP16_TO_FP32(y[i].d);
        sumf += d * (float)dot;
    }
#else
    ggml_vec_dot_q1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
    return;
#endif

    *s = sumf;
}

/* fast-cpu-bonsai: AVX2 Q1_0_g128 kernel v7 */
void ggml_vec_dot_q1_0_g128_q8_0(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx,
        const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0_g128;
    const int nb = n / qk;
    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_q1_0_g128 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0;

#if defined(__AVX2__)
    const __m256i bit_mask = _mm256_set_epi64x(
        (long long)0x8040201008040201ULL, (long long)0x8040201008040201ULL,
        (long long)0x8040201008040201ULL, (long long)0x8040201008040201ULL);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            const __m256i qy = _mm256_loadu_si256((const __m256i *)yb->qs);
            const uint32_t bits = *(const uint32_t *)&x[i].qs[k * 4];

            const __m128i b128 = _mm_set1_epi32((int)bits);
            const __m256i expanded = _mm256_set_m128i(
                _mm_shuffle_epi8(b128, _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3)),
                _mm_shuffle_epi8(b128, _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1)));
            const __m256i is_set = _mm256_cmpeq_epi8(
                _mm256_and_si256(expanded, bit_mask), bit_mask);
            const __m256i yw1 = _mm256_and_si256(qy, is_set);

            const __m256i sw1_32 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones_u8, yw1), ones_16);
            const __m256i sa_32 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones_u8, qy), ones_16);
            const __m256i dot_32 = _mm256_sub_epi32(
                _mm256_slli_epi32(sw1_32, 1), sa_32);
            const int dot = hsum_i32_8(dot_32);

            sumf += d0 * d1 * (float)dot;
        }
    }
#else
    ggml_vec_dot_q1_0_g128_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
    return;
#endif

    *s = sumf;
}'''

if old in content:
    content = content.replace(old, new)
    with open(sys.argv[1], "w") as f:
        f.write(content)
    print("SUCCESS: v7 AVX2 kernel patched")
else:
    if "fast-cpu-bonsai" in content:
        print("Already patched (fast-cpu-bonsai tag found)")
    else:
        print("ERROR: Could not find stub to replace. File may have changed upstream.")
        sys.exit(1)
