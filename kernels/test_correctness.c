/**
 * Correctness test for AVX2 Q1_0 kernels.
 *
 * Compares AVX2 output against scalar reference for 100,000 random inputs.
 * Uses Q8_0 value range [-127, +127] (no -128).
 *
 * Build:  gcc -mavx2 -mfma -O2 -o test_correctness test_correctness.c -lm
 * Run:    ./test_correctness
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <immintrin.h>

/* --- Scalar reference --- */

static int dot_scalar_32(const uint8_t *bits, const int8_t *y) {
    int sum = 0;
    for (int j = 0; j < 32; j++) {
        int xi = ((bits[j / 8] >> (j % 8)) & 1) ? 1 : -1;
        sum += xi * y[j];
    }
    return sum;
}

static float dot_g128_scalar(const uint8_t bits[16], float d0,
                             const int8_t y[4][32], const float d1[4]) {
    float sumf = 0.0f;
    for (int k = 0; k < 4; k++) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) {
            int bit_index = k * 32 + j;
            int xi = ((bits[bit_index / 8] >> (bit_index % 8)) & 1) ? 1 : -1;
            sumi += xi * y[k][j];
        }
        sumf += d0 * d1[k] * (float)sumi;
    }
    return sumf;
}

/* --- AVX2 helpers --- */

static inline int hsum_i32_8(const __m256i a) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a),
                               _mm256_extractf128_si256(a, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* --- AVX2 implementation --- */

static int dot_avx2_32(const uint8_t *bits, const int8_t *y) {
    const __m256i qy = _mm256_loadu_si256((const __m256i *)y);
    const uint32_t b = *(const uint32_t *)bits;

    const __m256i bit_mask = _mm256_set_epi64x(
        0x8040201008040201LL, 0x8040201008040201LL,
        0x8040201008040201LL, 0x8040201008040201LL);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    const __m128i b128 = _mm_set1_epi32((int)b);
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

    return hsum_i32_8(dot_32);
}

static float dot_g128_avx2(const uint8_t bits[16], float d0,
                            const int8_t y[4][32], const float d1[4]) {
    const __m256i bit_mask = _mm256_set_epi64x(
        0x8040201008040201LL, 0x8040201008040201LL,
        0x8040201008040201LL, 0x8040201008040201LL);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    float sumf = 0.0f;
    for (int k = 0; k < 4; k++) {
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[k]);
        const uint32_t b = *(const uint32_t *)&bits[k * 4];

        const __m128i b128 = _mm_set1_epi32((int)b);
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

        sumf += d0 * d1[k] * (float)dot;
    }
    return sumf;
}

/* --- Test runner --- */

int main(void) {
    srand(42);
    int fails_32 = 0, fails_g128 = 0;
    const int N = 100000;

    /* Test Q1_0 (32-element) */
    for (int t = 0; t < N; t++) {
        uint8_t bits[4];
        int8_t y[32];
        for (int i = 0; i < 4; i++) bits[i] = rand() & 0xFF;
        for (int j = 0; j < 32; j++) y[j] = (int8_t)((rand() % 255) - 127);

        int ref = dot_scalar_32(bits, y);
        int avx = dot_avx2_32(bits, y);
        if (ref != avx) {
            if (fails_32 < 3) printf("FAIL q1_0: ref=%d avx=%d\n", ref, avx);
            fails_32++;
        }
    }
    printf("Q1_0 (32):   %d/%d passed\n", N - fails_32, N);

    /* Test Q1_0_g128 (128-element) */
    for (int t = 0; t < N; t++) {
        uint8_t bits[16];
        int8_t y[4][32];
        float d1[4], d0 = (float)(rand() % 100) / 100.0f;
        for (int i = 0; i < 16; i++) bits[i] = rand() & 0xFF;
        for (int k = 0; k < 4; k++) {
            d1[k] = (float)(rand() % 100) / 100.0f;
            for (int j = 0; j < 32; j++) y[k][j] = (int8_t)((rand() % 255) - 127);
        }

        float ref = dot_g128_scalar(bits, d0, y, d1);
        float avx = dot_g128_avx2(bits, d0, y, d1);
        if (fabsf(ref - avx) > 0.01f) {
            if (fails_g128 < 3) printf("FAIL g128: ref=%.4f avx=%.4f\n", ref, avx);
            fails_g128++;
        }
    }
    printf("Q1_0_g128:   %d/%d passed\n", N - fails_g128, N);

    int total_fails = fails_32 + fails_g128;
    printf("\nResult: %s (%d failures)\n",
           total_fails == 0 ? "ALL PASSED" : "FAILED", total_fails);
    return total_fails > 0 ? 1 : 0;
}
