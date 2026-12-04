#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "validation.h"
#include "dispatch.h"
#include "model.h"

static float dequant_weight(const QuantizedData* q, int k, int n) {
    int block = q->group_size;
    float s = q->scale[(k / block) * q->N + n];
    if (quant_is_q8(q->type)) {
        int8_t v = (int8_t)q->data[(size_t)k * q->N + n];
        return (float)v * s;
    }
    uint8_t byte = q->data[(size_t)k * (q->N / 2) + n / 2];
    int nib = (n & 1) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
    int v = (nib < 8) ? nib : nib - 16;
    return (float)v * s;
}

static void quantize_activation(const float* A, int M, int K, int block, int8_t* a8, uint16_t* asc) {
    int blocks = (K + block - 1) / block;
    for (int m = 0; m < M; m++) {
        for (int b = 0; b < blocks; b++) {
            int k0 = b * block;
            int k1 = k0 + block;
            if (k1 > K) k1 = K;
            float mx = 0.0f;
            for (int k = k0; k < k1; k++) {
                float v = fabsf(A[(size_t)m * K + k]);
                if (v > mx) mx = v;
            }
            float s = mx > 0.0f ? mx / 127.0f : 1.0f;
            asc[(size_t)m * blocks + b] = float_to_fp16(s);
            for (int k = k0; k < k1; k++) {
                int q = (int)lrintf(A[(size_t)m * K + k] / s);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                a8[(size_t)m * K + k] = (int8_t)q;
            }
        }
    }
}

static void pickShaderRoot(void) {
    FILE* f = fopen("shader/GEMM-ADD2-Q8.spv", "rb");
    if (f != NULL) {
        fclose(f);
        return;
    }
    setShaderRootDir("bin/shader");
}

static void reportMaxErr(const char* name, const float* out, const float* ref, int count) {
    float err = 0.0f;
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (int i = 0; i < count; i++) {
        float e = fabsf(out[i] - ref[i]);
        if (e > err) err = e;
        dot += (double)out[i] * ref[i];
        aa += (double)out[i] * out[i];
        bb += (double)ref[i] * ref[i];
    }
    double corr = (aa > 0.0 && bb > 0.0) ? dot / sqrt(aa * bb) : 0.0;
    printf("%-28s max_err=%.6f cosine=%.6f\n", name, err, corr);
}

static buffer makeBuffer(session s, const void* data, int64_t bytes) {
    return createBuffer(s.dev.device, s.dev.physicalDevice, (void*)data, bytes, MEMORY_RAM);
}

static void testGemmAdd(session s, QuantType q, int M, int N, int K) {
    int block = quant_block(q);
    float* A = getData(101, M, K);
    float* W = getData(202, K, N);
    float* R = getData(303, M, N);
    QuantizedData wq = quant_is_q8(q) ? quantizeDataQ8(W, K, N, q) : quantizeDataQ4(W, K, N, q);

    float* ref = (float*)malloc(sizeof(float) * M * N);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)A[(size_t)m * K + k] * dequant_weight(&wq, k, n);
            ref[(size_t)m * N + n] = (float)acc + R[(size_t)m * N + n];
        }
    }

    int dataBytes = quant_is_q8(q) ? K * N : K * N / 2;
    uint8_t* tw = (uint8_t*)malloc(dataBytes);
    transpose_block16(wq.data, tw, K, N, q);
    int scaleCount = (int)quant_scale_count(q, K, N);
    uint16_t* sc16 = (uint16_t*)malloc(sizeof(uint16_t) * scaleCount);
    for (int i = 0; i < scaleCount; i++) sc16[i] = float_to_fp16(wq.scale[i]);
    float* zeroOut = (float*)calloc((size_t)M * N, sizeof(float));

    buffer aBuf = makeBuffer(s, A, (int64_t)M * K * 4);
    buffer wBuf = makeBuffer(s, tw, dataBytes);
    buffer sBuf = makeBuffer(s, sc16, (int64_t)scaleCount * 2);
    buffer rBuf = makeBuffer(s, R, (int64_t)M * N * 4);
    buffer cBuf = makeBuffer(s, zeroOut, (int64_t)M * N * 4);

    int tn = quant_is_q4(q) ? 64 : 32;
    buffer bufs[5] = {aBuf, wBuf, cBuf, sBuf, rBuf};
    int push[4] = {M, N, K, block};
    operation op = {0};
    snprintf(op.shader, sizeof(op.shader), "GEMM-ADD2-%s.spv", quant_is_q8(q) ? "Q8" : "Q4");
    memcpy(op.buffers, bufs, sizeof(bufs));
    op.bufferCount = 5;
    memcpy(op.pushConstants, push, sizeof(push));
    op.pushConstantCount = 4;
    op.dispatchX = N / tn;
    op.dispatchY = (M + 15) / 16;
    op.dispatchZ = 1;
    execute(s, &op, 1);

    float* out = (float*)malloc(sizeof(float) * M * N);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, cBuf, out);
    char label[64];
    snprintf(label, sizeof(label), "GEMM-ADD2 %s blk=%d", quant_is_q8(q) ? "Q8" : "Q4", block);
    reportMaxErr(label, out, ref, M * N);

    free(A); free(W); free(R); free(ref); free(tw); free(sc16); free(zeroOut); free(out);
    free_quantized_data(wq);
    destroyBuffer(s.dev.device, aBuf);
    destroyBuffer(s.dev.device, wBuf);
    destroyBuffer(s.dev.device, sBuf);
    destroyBuffer(s.dev.device, rBuf);
    destroyBuffer(s.dev.device, cBuf);
}

static void testCoopMatGemmAdd(session s, QuantType q, int M, int N, int K) {
    int block = quant_block(q);
    float* A = getData(404, M, K);
    float* W = getData(505, K, N);
    float* R = getData(606, M, N);
    QuantizedData wq = quant_is_q8(q) ? quantizeDataQ8(W, K, N, q) : quantizeDataQ4(W, K, N, q);

    int blocks = (K + ACT_QUANT_BLOCK - 1) / ACT_QUANT_BLOCK;
    int8_t* a8 = (int8_t*)malloc((size_t)M * K);
    uint16_t* asc = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)M * blocks);
    quantize_activation(A, M, K, ACT_QUANT_BLOCK, a8, asc);

    float* Aq = (float*)malloc(sizeof(float) * M * K);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            float s = fp16_to_float(asc[(size_t)m * blocks + (k / ACT_QUANT_BLOCK)]);
            Aq[(size_t)m * K + k] = (float)a8[(size_t)m * K + k] * s;
        }
    }
    float* ref = (float*)malloc(sizeof(float) * M * N);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)Aq[(size_t)m * K + k] * dequant_weight(&wq, k, n);
            ref[(size_t)m * N + n] = (float)acc + R[(size_t)m * N + n];
        }
    }

    int dataBytes = quant_is_q8(q) ? K * N : K * N / 2;
    uint8_t* tw = (uint8_t*)malloc(dataBytes);
    transpose_block16(wq.data, tw, K, N, q);
    int scaleCount = (int)quant_scale_count(q, K, N);
    uint16_t* sc16 = (uint16_t*)malloc(sizeof(uint16_t) * scaleCount);
    for (int i = 0; i < scaleCount; i++) sc16[i] = float_to_fp16(wq.scale[i]);
    float* zeroOut = (float*)calloc((size_t)M * N, sizeof(float));

    buffer a8Buf = makeBuffer(s, a8, (int64_t)M * K);
    buffer ascBuf = makeBuffer(s, asc, (int64_t)sizeof(uint16_t) * M * blocks);
    buffer wBuf = makeBuffer(s, tw, dataBytes);
    buffer sBuf = makeBuffer(s, sc16, (int64_t)scaleCount * 2);
    buffer rBuf = makeBuffer(s, R, (int64_t)M * N * 4);
    buffer cBuf = makeBuffer(s, zeroOut, (int64_t)M * N * 4);

    buffer bufs[6] = {a8Buf, ascBuf, wBuf, sBuf, rBuf, cBuf};
    int push[4] = {M, N, K, block};
    operation op = {0};
    snprintf(op.shader, sizeof(op.shader), "CoopMat-GEMM-ADD2-%s.spv", quant_is_q8(q) ? "Q8" : "Q4");
    memcpy(op.buffers, bufs, sizeof(bufs));
    op.bufferCount = 6;
    memcpy(op.pushConstants, push, sizeof(push));
    op.pushConstantCount = 4;
    op.dispatchX = N / 16;
    op.dispatchY = (M + 15) / 16;
    op.dispatchZ = 1;
    execute(s, &op, 1);

    float* out = (float*)malloc(sizeof(float) * M * N);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, cBuf, out);
    char label[64];
    snprintf(label, sizeof(label), "CoopMat %s blk=%d", quant_is_q8(q) ? "Q8" : "Q4", block);
    reportMaxErr(label, out, ref, M * N);

    free(A); free(W); free(R); free(ref); free(Aq); free(a8); free(asc);
    free(tw); free(sc16); free(zeroOut); free(out);
    free_quantized_data(wq);
    destroyBuffer(s.dev.device, a8Buf);
    destroyBuffer(s.dev.device, ascBuf);
    destroyBuffer(s.dev.device, wBuf);
    destroyBuffer(s.dev.device, sBuf);
    destroyBuffer(s.dev.device, rBuf);
    destroyBuffer(s.dev.device, cBuf);
}

void validation(void) {
    pickShaderRoot();
    session s = createSession();

    int M = 16, N = 64, K = 256;
    QuantType types[8] = {QUANT_Q8_32, QUANT_Q8_64, QUANT_Q8_128, QUANT_Q8_256,
                          QUANT_Q4_32, QUANT_Q4_64, QUANT_Q4_128, QUANT_Q4_256};
    for (int i = 0; i < 8; i++) testGemmAdd(s, types[i], M, N, K);

    if (s.dev.coopMatrix) {
        for (int i = 0; i < 8; i++) testCoopMatGemmAdd(s, types[i], M, N, K);
    } else {
        printf("cooperative matrix not available; skipping coopmat tests\n");
    }

    destroySession(s);
}
