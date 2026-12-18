#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include "../include/data.h"

float get_pseudo_random(int i, int j, int seed) {
    unsigned int hash = (unsigned int)(i * 73129 + j * 95121 + seed * 15473);
    hash = (hash ^ 61) ^ (hash >> 16);
    hash += (hash << 3);
    hash ^= (hash >> 4);
    hash *= 0x27d4eb2d;
    hash ^= (hash >> 15);
    return ((float)(hash % 2000001) / 1000000.0f) - 1.0f;
}

float* getData(int seed, int M, int N) {
    float* A = (float*)malloc(sizeof(float) * M * N);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            A[i * N + j] = get_pseudo_random(i, j, seed);
        }
    }
    return A;
}

uint16_t float_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));

    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xff) - 127;
    uint32_t mant = x & 0x7FFFFF;

    if (exp <= -15) {
        if (exp < -24) {
            return sign;
        }
        mant = mant | 0x800000;
        return sign | (mant >> (-1 - exp));
    }

    if (exp >= 16) {
        return sign | 0x7C00;
    }

    return sign | ((exp + 15) << 10) | (mant >> 13);
}

float fp16_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    int32_t exp = (h >> 10) & 0x001F;
    uint32_t mant = h & 0x03FF;

    uint32_t res_bits;

    if (exp == 0) {
        if (mant == 0) {
            res_bits = sign;
        } else {
            int32_t e = -14;
            while (!(mant & 0x0400)) {
                mant <<= 1;
                e--;
            }
            mant &= ~0x0400;
            res_bits = sign | ((e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        res_bits = sign | (0xFF << 23) | (mant << 13);
    } else {
        res_bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &res_bits, sizeof(f));
    return f;
}

uint16_t* getDataFP16(int seed, int M, int N) {
    uint16_t* A = (uint16_t*)malloc(sizeof(uint16_t) * M * N);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float val = get_pseudo_random(i, j, seed);
            A[i * N + j] = float_to_fp16(val);
        }
    }
    return A;
}

float bf16_to_float(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t float_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float block_max_abs(const float* A, int i0, int i1, int N, int n) {
    float m = 0.0f;
    for (int i = i0; i < i1; i++) {
        float v = fabsf(A[(size_t)i * N + n]);
        if (v > m) m = v;
    }
    return m;
}

QuantizedData quantizeDataQ8(const float* A, int M, int N, QuantType q) {
    QuantizedData qd = {0};
    qd.M = M;
    qd.N = N;
    qd.group_size = quant_block(q);
    qd.type = q;

    int groups = (M + qd.group_size - 1) / qd.group_size;
    int blocks_count = N * groups;

    qd.data = (uint8_t*)malloc((size_t)M * N);
    qd.scale = (float*)malloc(sizeof(float) * blocks_count);

    for (int n = 0; n < N; n++) {
        for (int g = 0; g < groups; g++) {
            int i0 = g * qd.group_size;
            int i1 = i0 + qd.group_size;
            if (i1 > M) i1 = M;
            float mx = block_max_abs(A, i0, i1, N, n);
            float s = mx > 0.0f ? mx / 127.0f : 1.0f;
            qd.scale[g * N + n] = s;
            float inv = 1.0f / s;
            for (int i = i0; i < i1; i++) {
                int v = (int)lrintf(A[(size_t)i * N + n] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qd.data[(size_t)i * N + n] = (uint8_t)(int8_t)v;
            }
        }
    }

    return qd;
}

QuantizedData quantizeDataQ4(const float* A, int M, int N, QuantType q) {
    QuantizedData qd = {0};
    qd.M = M;
    qd.N = N;
    qd.group_size = quant_block(q);
    qd.type = q;

    int groups = (M + qd.group_size - 1) / qd.group_size;
    int blocks_count = N * groups;

    qd.data = (uint8_t*)calloc((size_t)M * N / 2, 1);
    qd.scale = (float*)malloc(sizeof(float) * blocks_count);

    for (int n = 0; n < N; n++) {
        for (int g = 0; g < groups; g++) {
            int i0 = g * qd.group_size;
            int i1 = i0 + qd.group_size;
            if (i1 > M) i1 = M;
            float mx = block_max_abs(A, i0, i1, N, n);
            float s = mx > 0.0f ? mx / 7.0f : 1.0f;
            qd.scale[g * N + n] = s;
            float inv = 1.0f / s;
            for (int i = i0; i < i1; i++) {
                int v = (int)lrintf(A[(size_t)i * N + n] * inv);
                if (v > 7) v = 7;
                if (v < -7) v = -7;
                int byte_i = i * (N / 2) + n / 2;
                if (n & 1) qd.data[byte_i] |= (uint8_t)((uint8_t)v & 0x0F);
                else       qd.data[byte_i] |= (uint8_t)(((uint8_t)v & 0x0F) << 4);
            }
        }
    }

    return qd;
}

typedef struct {
    const float* src;
    float* dest;
    int m;
    int n;
    int destStride;
    int destOffset;
    int j0;
    int j1;
} transpose_task;

static void transposeRange(transpose_task* t) {
    const int B = 64;
    for (int j0 = t->j0; j0 < t->j1; j0 += B) {
        int j1 = j0 + B;
        if (j1 > t->j1) j1 = t->j1;
        for (int k0 = 0; k0 < t->n; k0 += B) {
            int k1 = k0 + B;
            if (k1 > t->n) k1 = t->n;
            for (int k = k0; k < k1; k++) {
                float* d = t->dest + (size_t)k * (size_t)t->destStride + t->destOffset + j0;
                for (int j = j0; j < j1; j++) d[j - j0] = t->src[(size_t)j * (size_t)t->n + k];
            }
        }
    }
}

static DWORD WINAPI transposeThread(LPVOID p) {
    transposeRange((transpose_task*)p);
    return 0;
}

void transposeInto(const float* src, float* dest, int srcRows, int srcCols, int destStride, int destOffset) {
    if (srcRows <= 0 || srcCols <= 0) return;
    enum { MAX_THREADS = 12 };
    const int B = 64;
    int jtiles = (srcRows + B - 1) / B;
    int threads = 0;
    if ((int64_t)srcRows * srcCols >= 262144 && jtiles > 1) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        threads = (int)si.dwNumberOfProcessors;
        if (threads < 1) threads = 1;
        if (threads > MAX_THREADS) threads = MAX_THREADS;
        if (threads > jtiles) threads = jtiles;
    }
    if (threads <= 1) {
        transpose_task t = {src, dest, srcRows, srcCols, destStride, destOffset, 0, srcRows};
        transposeRange(&t);
        return;
    }
    HANDLE handles[MAX_THREADS];
    transpose_task tasks[MAX_THREADS];
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int c0 = i * jtiles / threads;
        int c1 = (i + 1) * jtiles / threads;
        if (c0 == c1) continue;
        tasks[used].src = src;
        tasks[used].dest = dest;
        tasks[used].m = srcRows;
        tasks[used].n = srcCols;
        tasks[used].destStride = destStride;
        tasks[used].destOffset = destOffset;
        tasks[used].j0 = c0 * B;
        tasks[used].j1 = c1 * B;
        if (tasks[used].j1 > srcRows) tasks[used].j1 = srcRows;
        handles[used] = CreateThread(NULL, 0, transposeThread, &tasks[used], 0, NULL);
        if (handles[used] == NULL) transposeRange(&tasks[used]);
        used++;
    }
    for (int i = 0; i < used; i++) {
        if (handles[i] != NULL) {
            WaitForSingleObject(handles[i], INFINITE);
            CloseHandle(handles[i]);
        }
    }
}

void transpose(const float* src, float* dest, int m, int n) {
    transposeInto(src, dest, m, n, m, 0);
}

void transpose_block16(const uint8_t* input, uint8_t* output, int M, int N, QuantType q) {
    int data_type = quant_bits(q);
    int out_N = N * 16;
    for (int b = 0; b < M; b += 128 / data_type) {
        int out_row = b / (128 / data_type);
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < 128 / data_type; k++) {
                if (data_type == 4) {
                    int in_idx = (b + k) * (N / 2) + j / 2;
                    int out_idx = out_row * out_N + (j * 16) + (k / 2);
                    if (k % 2 == 0) {
                        output[out_idx] = j % 2 == 0 ? ((input[in_idx] & 0xF0) >> 4) : (input[in_idx] & 0x0F);
                    } else {
                        output[out_idx] = output[out_idx] | (j % 2 == 0 ? (input[in_idx] & 0xF0) : ((input[in_idx] & 0x0F) << 4));
                    }
                } else {
                    for (int l = 0; l < data_type / 8; l++) {
                        int in_idx = (b + k) * (N * (data_type / 8)) + j * (data_type / 8) + l;
                        int out_idx = out_row * out_N + (j * 16) + (k * (data_type / 8)) + l;
                        output[out_idx] = input[in_idx];
                    }
                }
            }
        }
    }
}

void free_quantized_data(QuantizedData q) {
    if (q.data) free(q.data);
    if (q.scale) free(q.scale);
}
