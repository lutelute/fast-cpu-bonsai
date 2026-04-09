/**
 * AVX2-optimized Q1_0 dot product kernels for 1-bit LLM inference.
 *
 * Replaces the scalar fallback in PrismML's llama.cpp fork:
 *   ggml/src/ggml-cpu/arch/x86/quants.c
 *
 * Algorithm: dot = 2 * sum_where_bit_1(y) - sum_all(y)
 *
 * For each 32-element block:
 *   1. Expand 4 bytes of bits to byte mask (0xFF where set)
 *   2. AND with y values to select bit=1 positions
 *   3. Sum selected and total via maddubs+madd pipeline
 *   4. Compute 2*selected - total
 *
 * Dependencies: requires hsum_i32_8() from the same file.
 * Assumes Q8_0 values in range [-127, +127] (no -128).
 *
 * Benchmarks (Bonsai 8B):
 *   Xeon E7-8870 v4 (80C): 0.8 → 37 t/s prompt, 0.8 → 2 t/s gen
 *   i7-9700 (8C):           0.3 → 13 t/s prompt, 0.3 → 8.4 t/s gen
 */

/* ---- Q1_0 (32-element blocks) ---- */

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

        /* Expand bits: replicate each byte to 8 positions */
        const __m128i b128 = _mm_set1_epi32((int)bits);
        const __m256i expanded = _mm256_set_m128i(
            _mm_shuffle_epi8(b128, _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3)),
            _mm_shuffle_epi8(b128, _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1)));

        /* Test each bit position → 0xFF where set, 0x00 where unset */
        const __m256i is_set = _mm256_cmpeq_epi8(
            _mm256_and_si256(expanded, bit_mask), bit_mask);

        /* Select y values where bit=1 */
        const __m256i yw1 = _mm256_and_si256(qy, is_set);

        /* Fast sum: maddubs(1, val) sums adjacent pairs as int16 */
        const __m256i sw1_32 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ones_u8, yw1), ones_16);
        const __m256i sa_32 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ones_u8, qy), ones_16);

        /* dot = 2*sw1 - sa (vectorized, single hsum at end) */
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

/* ---- Q1_0_g128 (128-element blocks, 4 Q8_0 sub-blocks) ---- */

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
}
