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

static void runOp(session s, const char* shader, buffer* bufs, int bc, const int* push, int pc, int dx, int dy) {
    operation op = {0};
    snprintf(op.shader, sizeof(op.shader), "%s", shader);
    memcpy(op.buffers, bufs, sizeof(buffer) * bc);
    op.bufferCount = bc;
    memcpy(op.pushConstants, push, sizeof(int) * pc);
    op.pushConstantCount = pc;
    op.dispatchX = dx;
    op.dispatchY = dy;
    op.dispatchZ = 1;
    execute(s, &op, 1);
}

static void validateQwen4(session s) {
    int K = 256, N = 512, M = 2;
    float* x = getData(11, M, K);
    float* W = getData(12, K, N);
    uint16_t* w16 = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)K * N);
    for (int i = 0; i < K * N; i++) w16[i] = float_to_fp16(W[i]);
    uint16_t* tw = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)K * N);
    transpose_block16((uint8_t*)w16, (uint8_t*)tw, K, N, QUANT_FP16);
    float* ref = (float*)malloc(sizeof(float) * M * N);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double a = 0.0;
            for (int k = 0; k < K; k++) a += (double)x[(size_t)m * K + k] * W[(size_t)k * N + n];
            ref[(size_t)m * N + n] = (float)a;
        }
    float* out = (float*)calloc((size_t)M * N, sizeof(float));
    buffer xb = makeBuffer(s, x, (int64_t)M * K * 4);
    buffer wb = makeBuffer(s, tw, (int64_t)K * N * 2);
    buffer ob = makeBuffer(s, out, (int64_t)M * N * 4);
    buffer bufs[3] = {xb, wb, ob};
    int push[2] = {K, N};
    runOp(s, "MatVec-FP16.spv", bufs, 3, push, 2, (N + 255) / 256, M);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, ob, out);
    reportMaxErr("Qwen4 MatVec-FP16", out, ref, M * N);

    int resN = 512, group = 128;
    float* h = getData(13, M, resN);
    float* gamma = getData(14, 1, resN);
    for (int i = 0; i < resN; i++) gamma[i] += 1.0f;
    float* nref = (float*)malloc(sizeof(float) * M * resN);
    for (int m = 0; m < M; m++)
        for (int g = 0; g < resN / group; g++) {
            double ss = 0.0;
            for (int i = 0; i < group; i++) ss += (double)h[(size_t)m * resN + g * group + i] * h[(size_t)m * resN + g * group + i];
            float inv = (float)(1.0 / sqrt(ss / group + 1e-6));
            for (int i = 0; i < group; i++) {
                size_t idx = (size_t)m * resN + g * group + i;
                nref[idx] = h[idx] * inv * gamma[g * group + i];
            }
        }
    float* nout = (float*)calloc((size_t)M * resN, sizeof(float));
    buffer hb = makeBuffer(s, h, (int64_t)M * resN * 4);
    buffer gb = makeBuffer(s, gamma, (int64_t)resN * 4);
    buffer nb = makeBuffer(s, nout, (int64_t)M * resN * 4);
    buffer gbufs[3] = {hb, gb, nb};
    int gpush[2] = {resN, group};
    runOp(s, "GroupNorm.spv", gbufs, 3, gpush, 2, resN / group, M);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, nb, nout);
    reportMaxErr("Qwen4 GroupNorm", nout, nref, M * resN);

    int lowrank = 64, hc = 4;
    int dn = lowrank + hc;
    float* d = getData(15, 1, dn);
    float* Wu = getData(16, lowrank, resN);
    uint16_t* wu16 = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)lowrank * resN);
    for (int i = 0; i < lowrank * resN; i++) wu16[i] = float_to_fp16(Wu[i]);
    uint16_t* twu = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)lowrank * resN);
    transpose_block16((uint8_t*)wu16, (uint8_t*)twu, lowrank, resN, QUANT_FP16);
    float* uref = (float*)malloc(sizeof(float) * resN);
    for (int n = 0; n < resN; n++) {
        double a = 0.0;
        for (int k = 0; k < lowrank; k++) {
            float t = d[k] / (float)hc;
            t = t / (1.0f + expf(-t));
            a += (double)t * Wu[(size_t)k * resN + n];
        }
        uref[n] = (float)a;
    }
    float* uout = (float*)calloc((size_t)resN, sizeof(float));
    buffer db = makeBuffer(s, d, (int64_t)dn * 4);
    buffer uwb = makeBuffer(s, twu, (int64_t)lowrank * resN * 2);
    buffer ub = makeBuffer(s, uout, (int64_t)resN * 4);
    buffer ubufs[3] = {db, uwb, ub};
    int upush[5] = {lowrank, resN, hc, 0, dn};
    runOp(s, "HcUp.spv", ubufs, 3, upush, 5, (resN + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, ub, uout);
    reportMaxErr("Qwen4 HcUp", uout, uref, resN);

    int cK = 128;
    float* cmix = getData(17, 1, hc * cK);
    float* cnorm = getData(18, 1, hc * cK);
    float* cdown = getData(19, 1, lowrank + hc);
    float* cmixref = (float*)malloc(sizeof(float) * cK);
    float* cinjref = (float*)malloc(sizeof(float) * hc);
    for (int e = 0; e < cK; e++) {
        double s = 0.0;
        for (int b = 0; b < hc; b++) s += (1.0 / (1.0 + exp(-cmix[b * cK + e]))) * cnorm[b * cK + e];
        cmixref[e] = (float)(s / hc);
    }
    for (int b = 0; b < hc; b++) cinjref[b] = 2.0f / (1.0f + expf(-cdown[lowrank + b] / (float)hc));
    float* cmixout = (float*)calloc((size_t)cK, sizeof(float));
    float* cinjout = (float*)calloc((size_t)hc, sizeof(float));
    buffer mb = makeBuffer(s, cmix, (int64_t)hc * cK * 4);
    buffer nb2 = makeBuffer(s, cnorm, (int64_t)hc * cK * 4);
    buffer db2 = makeBuffer(s, cdown, (int64_t)(lowrank + hc) * 4);
    buffer mo = makeBuffer(s, cmixout, (int64_t)cK * 4);
    buffer io = makeBuffer(s, cinjout, (int64_t)hc * 4);
    buffer cbufs[5] = {mb, nb2, db2, mo, io};
    int cpush[4] = {cK, hc, lowrank, lowrank};
    runOp(s, "HcCombine.spv", cbufs, 5, cpush, 4, (cK + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, mo, cmixout);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, io, cinjout);
    reportMaxErr("Qwen4 HcCombine mix", cmixout, cmixref, cK);
    reportMaxErr("Qwen4 HcCombine inj", cinjout, cinjref, hc);

    int wK = 128;
    int wresN = hc * wK;
    float* resid = getData(20, 1, wresN);
    float* cur = getData(21, 1, wK);
    float* inj = getData(22, 1, hc);
    float* wref = (float*)malloc(sizeof(float) * wresN);
    for (int e = 0; e < wresN; e++) wref[e] = resid[e] + cur[e % wK] * inj[e / wK];
    float* wout = (float*)malloc(sizeof(float) * wresN);
    memcpy(wout, resid, sizeof(float) * wresN);
    buffer rb = makeBuffer(s, wout, (int64_t)wresN * 4);
    buffer cb = makeBuffer(s, cur, (int64_t)wK * 4);
    buffer ib = makeBuffer(s, inj, (int64_t)hc * 4);
    buffer wbufs[3] = {rb, cb, ib};
    int wp[2] = {wK, hc};
    runOp(s, "HcWrite.spv", wbufs, 3, wp, 2, (wresN + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, rb, wout);
    reportMaxErr("Qwen4 HcWrite", wout, wref, wresN);

    int pM = 4, pres = 64, pk = 4, pdil = 3;
    int histLen = (pk - 1) * pdil;
    float* gn = getData(23, pM, pres);
    float* gated = getData(24, pM, pres);
    float* cw = getData(25, pres, pk);
    float* hist = (float*)calloc((size_t)histLen * pres, sizeof(float));
    float* pcRef = (float*)malloc(sizeof(float) * pM * pres);
    float* hh = (float*)calloc((size_t)histLen * pres, sizeof(float));
    for (int e = 0; e < pres; e++) {
        for (int m = 0; m < pM; m++) {
            float curv = gn[(size_t)m * pres + e];
            double conv = 0.0;
            for (int t = 0; t < pk; t++) {
                int lag = (pk - 1 - t) * pdil;
                float xv = (lag == 0) ? curv : hh[(size_t)(lag - 1) * pres + e];
                conv += (double)cw[(size_t)e * pk + t] * xv;
            }
            float silu = (float)(conv / (1.0 + exp(-conv)));
            pcRef[(size_t)m * pres + e] = gated[(size_t)m * pres + e] + silu;
            for (int j = histLen - 1; j > 0; j--) hh[(size_t)j * pres + e] = hh[(size_t)(j - 1) * pres + e];
            hh[(size_t)e] = curv;
        }
    }
    float* pcOut = (float*)calloc((size_t)pM * pres, sizeof(float));
    buffer gnb = makeBuffer(s, gn, (int64_t)pM * pres * 4);
    buffer gdb = makeBuffer(s, gated, (int64_t)pM * pres * 4);
    buffer cwb = makeBuffer(s, cw, (int64_t)pk * pres * 4);
    buffer hb2 = makeBuffer(s, hist, (int64_t)histLen * pres * 4);
    buffer pob = makeBuffer(s, pcOut, (int64_t)pM * pres * 4);
    buffer pbufs[5] = {gnb, gdb, cwb, hb2, pob};
    int ppush[4] = {pM, pres, pk, pdil};
    runOp(s, "PleConv.spv", pbufs, 5, ppush, 4, (pres + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, pob, pcOut);
    reportMaxErr("Qwen4 PleConv", pcOut, pcRef, pM * pres);

    free(x); free(W); free(w16); free(tw); free(ref); free(out);
    free(h); free(gamma); free(nref); free(nout);
    free(d); free(Wu); free(wu16); free(twu); free(uref); free(uout);
    free(cmix); free(cnorm); free(cdown); free(cmixref); free(cinjref); free(cmixout); free(cinjout);
    free(resid); free(cur); free(inj); free(wref); free(wout);
    free(gn); free(gated); free(cw); free(hist); free(pcRef); free(hh); free(pcOut);
    destroyBuffer(s.dev.device, xb); destroyBuffer(s.dev.device, wb); destroyBuffer(s.dev.device, ob);
    destroyBuffer(s.dev.device, hb); destroyBuffer(s.dev.device, gb); destroyBuffer(s.dev.device, nb);
    destroyBuffer(s.dev.device, db); destroyBuffer(s.dev.device, uwb); destroyBuffer(s.dev.device, ub);
    destroyBuffer(s.dev.device, mb); destroyBuffer(s.dev.device, nb2); destroyBuffer(s.dev.device, db2);
    destroyBuffer(s.dev.device, mo); destroyBuffer(s.dev.device, io);
    destroyBuffer(s.dev.device, rb); destroyBuffer(s.dev.device, cb); destroyBuffer(s.dev.device, ib);
    destroyBuffer(s.dev.device, gnb); destroyBuffer(s.dev.device, gdb); destroyBuffer(s.dev.device, cwb);
    destroyBuffer(s.dev.device, hb2); destroyBuffer(s.dev.device, pob);
}

static void validateIndexer(session s) {
    int HD = 128, NH = 4, G = 20, M = 2, basePos = 74, budget = 8, maxCtx = 128;
    int maxGroups = G;
    int words = (maxCtx + 31) / 32;
    float theta[32];
    for (int i = 0; i < 32; i++) theta[i] = (float)pow(1e7, -((double)i) / 32.0);

    float* kraw = getData(201, G * 4, HD);
    float* kcache = getData(202, G, HD);
    float* knorm = getData(203, 1, HD);
    for (int i = 0; i < HD; i++) knorm[i] = 1.0f + knorm[i] * 0.1f;
    uint32_t* pos = (uint32_t*)calloc((size_t)maxCtx, sizeof(uint32_t));
    for (int i = 0; i < maxCtx; i++) pos[i] = (uint32_t)(basePos);

    buffer kb = makeBuffer(s, kraw, (int64_t)G * 4 * HD * 4);
    buffer gb = makeBuffer(s, knorm, (int64_t)HD * 4);
    buffer tb = makeBuffer(s, theta, sizeof(theta));
    buffer kcb = makeBuffer(s, kcache, (int64_t)G * HD * 4);
    buffer pb = makeBuffer(s, pos, (int64_t)maxCtx * 4);
    buffer kbufs[5] = {kb, gb, tb, kcb, pb};
    int kpush[2] = {0, 0};
    runOp(s, "IdxGroupKey.spv", kbufs, 5, kpush, 2, G, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, kcb, kcache);

    float* kref = (float*)malloc(sizeof(float) * G * HD);
    float* nrm = (float*)malloc(sizeof(float) * HD);
    float* means = (float*)malloc(sizeof(float) * HD);
    for (int g = 0; g < G; g++) {
        for (int d = 0; d < HD; d++) {
            float s = 0.0f;
            for (int j = 0; j < 4; j++) s += kraw[((size_t)g * 4 + j) * HD + d];
            means[d] = s * 0.25f;
        }
        float sq = 0.0f;
        for (int d = 0; d < HD; d++) sq += means[d] * means[d];
        float inv = 1.0f / sqrtf(sq / (float)HD + 1e-6f);
        for (int d = 0; d < HD; d++) nrm[d] = means[d] * inv * knorm[d];
        uint32_t gpos = (uint32_t)(g * 4);
        for (int d = 0; d < HD; d++) {
            float rv = nrm[d];
            if (d < 64) {
                float ang = (float)gpos * theta[d & 31];
                float ca = cosf(ang), sa = sinf(ang);
                if (d < 32) rv = nrm[d] * ca - nrm[d + 32] * sa;
                else rv = nrm[d - 32] * sa + nrm[d] * ca;
            }
            kref[g * HD + d] = rv;
        }
    }
    reportMaxErr("Qwen4 IdxGroupKey", kcache, kref, G * HD);

    float* q = getData(204, M, NH * HD);
    buffer qb = makeBuffer(s, q, (int64_t)M * NH * HD * 4);
    float* scores = (float*)calloc((size_t)M * maxGroups, sizeof(float));
    buffer scb = makeBuffer(s, scores, (int64_t)M * maxGroups * 4);
    buffer sbufs[4] = {qb, kcb, scb, pb};
    int spush[5] = {M, basePos, 0, maxGroups, NH};
    runOp(s, "IdxScore.spv", sbufs, 4, spush, 5, M, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, scb, scores);

    float* sref = (float*)calloc((size_t)M * maxGroups, sizeof(float));
    for (int r = 0; r < M; r++) {
        int p = basePos + r;
        int complete = (p + 1) / 4;
        if (complete > maxGroups) complete = maxGroups;
        for (int g = 0; g < complete; g++) {
            double total = 0.0;
            for (int h = 0; h < NH; h++) {
                double acc = 0.0;
                for (int d = 0; d < HD; d++) acc += (double)q[(size_t)r * NH * HD + h * HD + d] * kcache[g * HD + d];
                if (acc > 0.0) total += acc;
            }
            sref[r * maxGroups + g] = (float)(total / sqrt((double)HD));
        }
    }
    reportMaxErr("Qwen4 IdxScore", scores, sref, M * maxGroups);

    uint32_t* mask = (uint32_t*)calloc((size_t)M * words, sizeof(uint32_t));
    buffer mb = makeBuffer(s, mask, (int64_t)M * words * 4);
    buffer selbufs[3] = {scb, mb, pb};
    int selpush[7] = {M, basePos, 0, maxGroups, budget, words, maxCtx};
    runOp(s, "IdxSelect.spv", selbufs, 3, selpush, 7, M, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, mb, mask);

    uint32_t* mref = (uint32_t*)calloc((size_t)M * words, sizeof(uint32_t));
    int budgetGroups = budget / 4;
    for (int r = 0; r < M; r++) {
        int p = basePos + r;
        if (p >= maxCtx) p = maxCtx - 1;
        int complete = (p + 1) / 4;
        if (complete > maxGroups) complete = maxGroups;
        for (int g = 0; g < complete; g++) {
            float sg = scores[r * maxGroups + g];
            int rank = 0;
            for (int gg = 0; gg < complete; gg++) {
                float so = scores[r * maxGroups + gg];
                if (so > sg || (so == sg && gg < g)) rank++;
            }
            if (rank < budgetGroups) {
                for (int j = 0; j < 4; j++) {
                    int tok = g * 4 + j;
                    mref[r * words + (tok >> 5)] |= 1u << (tok & 31);
                }
            }
        }
        for (int tok = complete * 4; tok <= p; tok++) mref[r * words + (tok >> 5)] |= 1u << (tok & 31);
    }
    int maskErr = 0;
    for (int i = 0; i < M * words; i++) if (mask[i] != mref[i]) maskErr++;
    printf("%-28s mismatches=%d\n", "Qwen4 IdxSelect", maskErr);

    int Kp = 64, Np = 128, Mp = 2;
    float* xp = getData(205, Mp, Kp);
    float* wp = getData(206, Kp, Np);
    uint16_t* w16 = (uint16_t*)malloc(sizeof(uint16_t) * Kp * Np);
    for (int i = 0; i < Kp * Np; i++) w16[i] = float_to_fp16(wp[i]);
    uint8_t* tw = (uint8_t*)malloc((size_t)2 * Kp * Np);
    transpose_block16((uint8_t*)w16, tw, Kp, Np, QUANT_FP16);
    float* op = (float*)calloc((size_t)Mp * Np, sizeof(float));
    buffer xpb = makeBuffer(s, xp, (int64_t)Mp * Kp * 4);
    buffer wpb = makeBuffer(s, tw, (int64_t)2 * Kp * Np);
    buffer opb = makeBuffer(s, op, (int64_t)Mp * Np * 4);
    buffer ipbufs[4] = {xpb, wpb, opb, pb};
    int ippush[6] = {Mp, Kp, Np, 0, 0, maxCtx};
    runOp(s, "IdxProj.spv", ipbufs, 4, ippush, 6, (Np + 255) / 256, Mp);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, opb, op);
    float* oref = (float*)calloc((size_t)Mp * Np, sizeof(float));
    for (int m = 0; m < Mp; m++) {
        for (int n = 0; n < Np; n++) {
            double acc = 0.0;
            for (int k = 0; k < Kp; k++) acc += (double)xp[(size_t)m * Kp + k] * wp[(size_t)k * Np + n];
            oref[m * Np + n] = (float)acc;
        }
    }
    reportMaxErr("Qwen4 IdxProj", op, oref, Mp * Np);

    float* qn = getData(207, M, NH * HD);
    float* qorig = (float*)malloc(sizeof(float) * M * NH * HD);
    memcpy(qorig, qn, sizeof(float) * M * NH * HD);
    float* gn = getData(208, 1, HD);
    for (int i = 0; i < HD; i++) gn[i] = 1.0f + gn[i] * 0.1f;
    buffer qnb = makeBuffer(s, qn, (int64_t)M * NH * HD * 4);
    buffer gnb = makeBuffer(s, gn, (int64_t)HD * 4);
    buffer nrbufs[4] = {qnb, gnb, tb, pb};
    int nrpush[4] = {M, basePos, 0, NH};
    runOp(s, "IdxNormRope.spv", nrbufs, 4, nrpush, 4, NH, M);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, qnb, qn);
    float* nref = (float*)calloc((size_t)M * NH * HD, sizeof(float));
    for (int m = 0; m < M; m++) {
        uint32_t p = (uint32_t)(basePos + m);
        for (int h = 0; h < NH; h++) {
            size_t base = (size_t)m * NH * HD + h * HD;
            float sq = 0.0f;
            for (int d = 0; d < HD; d++) sq += qorig[base + d] * qorig[base + d];
            float inv = 1.0f / sqrtf(sq / (float)HD + 1e-6f);
            float nv[HD];
            for (int d = 0; d < HD; d++) nv[d] = qorig[base + d] * inv * gn[d];
            for (int d = 0; d < HD; d++) {
                float rv = nv[d];
                if (d < 64) {
                    float ang = (float)p * theta[d & 31];
                    float ca = cosf(ang), sa = sinf(ang);
                    if (d < 32) rv = nv[d] * ca - nv[d + 32] * sa;
                    else rv = nv[d - 32] * sa + nv[d] * ca;
                }
                nref[base + d] = rv;
            }
        }
    }
    reportMaxErr("Qwen4 IdxNormRope", qn, nref, M * NH * HD);

    free(kraw); free(kcache); free(knorm); free(kref); free(nrm); free(means); free(pos); free(q); free(scores); free(sref);
    free(mask); free(mref); free(qorig); free(xp); free(wp); free(w16); free(tw); free(op); free(oref); free(qn); free(gn); free(nref);
    destroyBuffer(s.dev.device, kb); destroyBuffer(s.dev.device, gb); destroyBuffer(s.dev.device, tb);
    destroyBuffer(s.dev.device, kcb); destroyBuffer(s.dev.device, pb); destroyBuffer(s.dev.device, qb);
    destroyBuffer(s.dev.device, scb); destroyBuffer(s.dev.device, mb);
    destroyBuffer(s.dev.device, xpb); destroyBuffer(s.dev.device, wpb); destroyBuffer(s.dev.device, opb);
    destroyBuffer(s.dev.device, qnb); destroyBuffer(s.dev.device, gnb);
}

static void validateMatVec(session s, int K, int N) {
    float* x = getData(301, 1, K);
    float* W = getData(302, K, N);
    uint16_t* w16 = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)K * N);
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) w16[(size_t)k * N + n] = float_to_fp16(W[(size_t)k * N + n]);
    uint8_t* tw = (uint8_t*)malloc((size_t)2 * K * N);
    transpose_block16((uint8_t*)w16, tw, K, N, QUANT_FP16);

    float* ref = (float*)calloc((size_t)N, sizeof(float));
    for (int n = 0; n < N; n++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++) acc += (double)x[k] * fp16_to_float(w16[(size_t)k * N + n]);
        ref[n] = (float)acc;
    }

    buffer xb = makeBuffer(s, x, (int64_t)K * 4);
    buffer wb = makeBuffer(s, tw, (int64_t)2 * K * N);

    float* outBase = (float*)calloc((size_t)N, sizeof(float));
    buffer ob = makeBuffer(s, outBase, (int64_t)N * 4);
    buffer bufs[3] = {xb, wb, ob};
    int push[2] = {K, N};
    runOp(s, "MatVec-FP16.spv", bufs, 3, push, 2, (N + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, ob, outBase);
    char name[64];
    snprintf(name, sizeof(name), "Qwen4 MatVec K=%d N=%d", K, N);
    reportMaxErr(name, outBase, ref, N);

    int xg = (N + 255) / 256;
    int chunks = 64 / xg;
    if (chunks < 1) chunks = 1;
    int step = ((K + chunks - 1) / chunks + 7) / 8 * 8;
    chunks = (K + step - 1) / step;

    float* part = (float*)calloc((size_t)chunks * N, sizeof(float));
    float* outSplit = (float*)calloc((size_t)N, sizeof(float));
    buffer pb = makeBuffer(s, part, (int64_t)chunks * N * 4);
    buffer osb = makeBuffer(s, outSplit, (int64_t)N * 4);
    buffer sbufs[3] = {xb, wb, pb};
    int spush[3] = {K, N, chunks};
    runOp(s, "MatVec-FP16-SplitK.spv", sbufs, 3, spush, 3, xg, chunks);
    buffer rbufs[2] = {pb, osb};
    int rpush[2] = {N, chunks};
    runOp(s, "Reduce-Sum.spv", rbufs, 2, rpush, 2, (N + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, osb, outSplit);
    snprintf(name, sizeof(name), "Qwen4 MatVecSplit K=%d N=%d", K, N);
    reportMaxErr(name, outSplit, ref, N);

    free(x); free(W); free(w16); free(tw); free(ref); free(outBase); free(part); free(outSplit);
    destroyBuffer(s.dev.device, xb); destroyBuffer(s.dev.device, wb); destroyBuffer(s.dev.device, ob);
    destroyBuffer(s.dev.device, pb); destroyBuffer(s.dev.device, osb);
}

static void validateLmHeadQuant(session s, int K, int V, QuantType q) {
    int block = quant_block(q);
    int isQ8 = quant_is_q8(q);
    int64_t dataBytes = isQ8 ? (int64_t)K * V : (int64_t)K * V / 2;
    float* x = getData(401, 1, K);
    float* W = getData(402, K, V);
    QuantizedData qd = isQ8 ? quantizeDataQ8(W, K, V, q) : quantizeDataQ4(W, K, V, q);
    int scaleCount = (int)quant_scale_count(q, K, V);
    uint8_t* tw = (uint8_t*)malloc((size_t)dataBytes);
    transpose_block16(qd.data, tw, K, V, q);
    uint16_t* sc = (uint16_t*)malloc(sizeof(uint16_t) * scaleCount);
    for (int i = 0; i < scaleCount; i++) sc[i] = float_to_fp16(qd.scale[i]);

    float* ref = (float*)calloc((size_t)V, sizeof(float));
    for (int n = 0; n < V; n++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++) {
            int wv;
            if (isQ8) {
                wv = (int8_t)qd.data[(size_t)k * V + n];
            } else {
                uint8_t byte = qd.data[(size_t)k * (V / 2) + n / 2];
                int nib = (n & 1) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
                wv = nib < 8 ? nib : nib - 16;
            }
            acc += (double)x[k] * ((float)wv * qd.scale[(k / block) * V + n]);
        }
        ref[n] = (float)acc;
    }

    buffer xb = makeBuffer(s, x, (int64_t)K * 4);
    buffer wb = makeBuffer(s, tw, dataBytes);
    buffer sb = makeBuffer(s, sc, (int64_t)sizeof(uint16_t) * scaleCount);
    float* out = (float*)calloc((size_t)V, sizeof(float));
    buffer ob = makeBuffer(s, out, (int64_t)V * 4);
    buffer bufs[4] = {xb, wb, ob, sb};
    int push[4] = {1, V, K, block};
    runOp(s, isQ8 ? "LMHead-GEMV-Plain-Q8.spv" : "LMHead-GEMV-Plain-Q4.spv", bufs, 4, push, isQ8 ? 3 : 4, (V + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, ob, out);
    char name[64];
    snprintf(name, sizeof(name), "Qwen4 LmHead%s%s K=%d V=%d", isQ8 ? "Q8" : "Q4", isQ8 ? "" : (q == QUANT_Q4_32 ? "_32" : q == QUANT_Q4_64 ? "_64" : q == QUANT_Q4_128 ? "_128" : "_256"), K, V);
    reportMaxErr(name, out, ref, V);

    free(x); free(W); free(qd.data); free(qd.scale); free(tw); free(sc); free(ref); free(out);
    destroyBuffer(s.dev.device, xb); destroyBuffer(s.dev.device, wb); destroyBuffer(s.dev.device, sb); destroyBuffer(s.dev.device, ob);
}

static void validateGdn(session s, int VH, int QK, int DIM) {
    int stateN = VH * DIM * DIM;
    float* Q = getData(501, 1, QK * DIM);
    float* K = getData(502, 1, QK * DIM);
    float* V = getData(503, 1, VH * DIM);
    float* aRaw = getData(504, 1, VH);
    float* bRaw = getData(505, 1, VH);
    float* z = getData(506, 1, VH * DIM);
    float* wnorm = getData(507, 1, DIM);
    float* aLog = getData(508, 1, VH);
    float* dtB = getData(509, 1, VH);
    for (int i = 0; i < VH; i++) { aLog[i] = fabsf(aLog[i]) * 0.1f; dtB[i] *= 0.1f; }
    for (int i = 0; i < DIM; i++) wnorm[i] = 0.5f + fabsf(wnorm[i]);
    float* S0 = getData(510, 1, stateN);
    for (int i = 0; i < stateN; i++) S0[i] *= 0.1f;
    float* Sinit = (float*)malloc(sizeof(float) * stateN);
    memcpy(Sinit, S0, sizeof(float) * stateN);

    int rpb = 32, blocks = (DIM + rpb - 1) / rpb;
    float* y1 = (float*)calloc((size_t)VH * DIM, sizeof(float));
    float* y2 = (float*)calloc((size_t)VH * DIM, sizeof(float));
    float* S1 = (float*)malloc(sizeof(float) * stateN);
    float* S2 = (float*)malloc(sizeof(float) * stateN);
    float* ns = (float*)calloc((size_t)VH * blocks, sizeof(float));

    buffer qb = makeBuffer(s, Q, (int64_t)QK * DIM * 4);
    buffer kb = makeBuffer(s, K, (int64_t)QK * DIM * 4);
    buffer vb = makeBuffer(s, V, (int64_t)VH * DIM * 4);
    buffer ab = makeBuffer(s, aRaw, (int64_t)VH * 4);
    buffer bb = makeBuffer(s, bRaw, (int64_t)VH * 4);
    buffer zb = makeBuffer(s, z, (int64_t)VH * DIM * 4);
    buffer wb = makeBuffer(s, wnorm, (int64_t)DIM * 4);
    buffer alb = makeBuffer(s, aLog, (int64_t)VH * 4);
    buffer dtb = makeBuffer(s, dtB, (int64_t)VH * 4);
    buffer sb1 = makeBuffer(s, Sinit, (int64_t)stateN * 4);
    buffer sb2 = makeBuffer(s, Sinit, (int64_t)stateN * 4);
    buffer yb1 = makeBuffer(s, y1, (int64_t)VH * DIM * 4);
    buffer yb2 = makeBuffer(s, y2, (int64_t)VH * DIM * 4);
    buffer nsb = makeBuffer(s, ns, (int64_t)VH * blocks * 4);

    buffer b1[11] = {qb, kb, vb, ab, bb, sb1, yb1, zb, wb, alb, dtb};
    int p1[4] = {VH, QK, DIM, 1};
    runOp(s, "GatedDeltaNet.spv", b1, 11, p1, 4, VH, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, yb1, y1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, sb1, S1);

    buffer b2[12] = {qb, kb, vb, ab, bb, sb2, yb2, zb, wb, alb, dtb, nsb};
    int p2[6] = {VH, QK, DIM, 1, rpb, blocks};
    runOp(s, "GatedDeltaNet-Split2.spv", b2, 12, p2, 6, VH, blocks);
    buffer nb[4] = {yb2, zb, wb, nsb};
    int pn[4] = {VH, DIM, blocks, 1};
    runOp(s, "GatedDeltaNet-Norm.spv", nb, 4, pn, 4, (VH * DIM + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, yb2, y2);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, sb2, S2);

    reportMaxErr("Qwen4 GdnSplit2 y", y2, y1, VH * DIM);
    reportMaxErr("Qwen4 GdnSplit2 state", S2, S1, stateN);

    free(Q); free(K); free(V); free(aRaw); free(bRaw); free(z); free(wnorm); free(aLog); free(dtB);
    free(S0); free(Sinit); free(y1); free(y2); free(S1); free(S2); free(ns);
    destroyBuffer(s.dev.device, qb); destroyBuffer(s.dev.device, kb); destroyBuffer(s.dev.device, vb);
    destroyBuffer(s.dev.device, ab); destroyBuffer(s.dev.device, bb); destroyBuffer(s.dev.device, zb);
    destroyBuffer(s.dev.device, wb); destroyBuffer(s.dev.device, alb); destroyBuffer(s.dev.device, dtb);
    destroyBuffer(s.dev.device, sb1); destroyBuffer(s.dev.device, sb2); destroyBuffer(s.dev.device, yb1);
    destroyBuffer(s.dev.device, yb2); destroyBuffer(s.dev.device, nsb);
}

static void validateHcMatVec(session s, int K, int N, QuantType q) {
    int q4 = quant_is_q4(q);
    const char* tag = q4 ? "Q4" : "Q8";
    float* x = getData(601, 1, K);
    float* W = getData(602, K, N);
    QuantizedData qd = q4 ? quantizeDataQ4(W, K, N, q) : quantizeDataQ8(W, K, N, q);
    int scaleCount = (int)quant_scale_count(q, K, N);
    int dataBytes = q4 ? K * N / 2 : K * N;
    uint8_t* tw = (uint8_t*)malloc((size_t)dataBytes);
    transpose_block16(qd.data, tw, K, N, q);
    uint16_t* sc = (uint16_t*)malloc(sizeof(uint16_t) * scaleCount);
    for (int i = 0; i < scaleCount; i++) sc[i] = float_to_fp16(qd.scale[i]);

    float* ref = (float*)calloc((size_t)N, sizeof(float));
    for (int n = 0; n < N; n++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++) acc += (double)x[k] * dequant_weight(&qd, k, n);
        ref[n] = (float)acc;
    }

    buffer xb = makeBuffer(s, x, (int64_t)K * 4);
    buffer wb = makeBuffer(s, tw, (int64_t)dataBytes);
    buffer sb = makeBuffer(s, sc, (int64_t)sizeof(uint16_t) * scaleCount);

    float* out = (float*)calloc((size_t)N, sizeof(float));
    buffer ob = makeBuffer(s, out, (int64_t)N * 4);
    buffer bufs[4] = {xb, wb, ob, sb};
    int push[2] = {K, N};
    char shader[64];
    snprintf(shader, sizeof(shader), "MatVec-%s.spv", tag);
    runOp(s, shader, bufs, 4, push, 2, (N + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, ob, out);
    char name[64];
    snprintf(name, sizeof(name), "Qwen4 MatVec%s K=%d N=%d", tag, K, N);
    reportMaxErr(name, out, ref, N);

    int al = q4 ? 32 : 16;
    int xg = (N + 255) / 256;
    int maxChunks = (int)((int64_t)4 * K / N);
    int chunks = 64 / xg;
    if (chunks < 1) chunks = 1;
    if (chunks > maxChunks) chunks = maxChunks;
    int step = ((K + chunks - 1) / chunks + al - 1) / al * al;
    chunks = (K + step - 1) / step;
    float* part = (float*)calloc((size_t)chunks * N, sizeof(float));
    float* outs = (float*)calloc((size_t)N, sizeof(float));
    buffer pb = makeBuffer(s, part, (int64_t)chunks * N * 4);
    buffer osb = makeBuffer(s, outs, (int64_t)N * 4);
    buffer sbufs[4] = {xb, wb, pb, sb};
    int spush[3] = {K, N, chunks};
    snprintf(shader, sizeof(shader), "MatVec-%s-SplitK.spv", tag);
    runOp(s, shader, sbufs, 4, spush, 3, xg, chunks);
    buffer rbufs[2] = {pb, osb};
    int rpush[2] = {N, chunks};
    runOp(s, "Reduce-Sum.spv", rbufs, 2, rpush, 2, (N + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, osb, outs);
    snprintf(name, sizeof(name), "Qwen4 MatVec%sSplit K=%d N=%d", tag, K, N);
    reportMaxErr(name, outs, ref, N);

    free(x); free(W); free(qd.data); free(qd.scale); free(tw); free(sc); free(ref);
    free(out); free(part); free(outs);
    destroyBuffer(s.dev.device, xb); destroyBuffer(s.dev.device, wb); destroyBuffer(s.dev.device, sb);
    destroyBuffer(s.dev.device, ob); destroyBuffer(s.dev.device, pb); destroyBuffer(s.dev.device, osb);
}

static void validateHcUp(session s, int K, int N, int hc, QuantType q) {
    int q4 = quant_is_q4(q);
    const char* tag = q4 ? "Q4" : "Q8";
    float* d = getData(611, 1, K);
    float* W = getData(612, K, N);
    QuantizedData qd = q4 ? quantizeDataQ4(W, K, N, q) : quantizeDataQ8(W, K, N, q);
    int scaleCount = (int)quant_scale_count(q, K, N);
    int dataBytes = q4 ? K * N / 2 : K * N;
    uint8_t* tw = (uint8_t*)malloc((size_t)dataBytes);
    transpose_block16(qd.data, tw, K, N, q);
    uint16_t* sc = (uint16_t*)malloc(sizeof(uint16_t) * scaleCount);
    for (int i = 0; i < scaleCount; i++) sc[i] = float_to_fp16(qd.scale[i]);

    float* t = (float*)malloc(sizeof(float) * K);
    for (int k = 0; k < K; k++) {
        float v = d[k] / (float)hc;
        t[k] = v / (1.0f + expf(-v));
    }
    float* ref = (float*)calloc((size_t)N, sizeof(float));
    for (int n = 0; n < N; n++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++) acc += (double)t[k] * dequant_weight(&qd, k, n);
        ref[n] = (float)acc;
    }

    buffer db = makeBuffer(s, d, (int64_t)K * 4);
    buffer wb = makeBuffer(s, tw, (int64_t)dataBytes);
    buffer sb = makeBuffer(s, sc, (int64_t)sizeof(uint16_t) * scaleCount);
    float* out = (float*)calloc((size_t)N, sizeof(float));
    buffer ob = makeBuffer(s, out, (int64_t)N * 4);
    buffer bufs[4] = {db, wb, ob, sb};
    int push[5] = {K, N, hc, 0, K};
    char shader[64];
    snprintf(shader, sizeof(shader), "HcUp-%s.spv", tag);
    runOp(s, shader, bufs, 4, push, 5, (N + 255) / 256, 1);
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, ob, out);
    char name[64];
    snprintf(name, sizeof(name), "Qwen4 HcUp%s K=%d N=%d", tag, K, N);
    reportMaxErr(name, out, ref, N);

    free(d); free(W); free(qd.data); free(qd.scale); free(tw); free(sc); free(t); free(ref); free(out);
    destroyBuffer(s.dev.device, db); destroyBuffer(s.dev.device, wb); destroyBuffer(s.dev.device, sb); destroyBuffer(s.dev.device, ob);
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

    clearDescriptorCache(s.dev.device);
    validateQwen4(s);
    clearDescriptorCache(s.dev.device);
    validateIndexer(s);
    clearDescriptorCache(s.dev.device);
    validateMatVec(s, 8192, 260);
    clearDescriptorCache(s.dev.device);
    validateMatVec(s, 8192, 256);
    clearDescriptorCache(s.dev.device);
    validateMatVec(s, 2048, 260);
    clearDescriptorCache(s.dev.device);
    validateLmHeadQuant(s, 2048, 4096, QUANT_Q8_256);
    clearDescriptorCache(s.dev.device);
    validateLmHeadQuant(s, 2048, 4096, QUANT_Q4_32);
    clearDescriptorCache(s.dev.device);
    validateLmHeadQuant(s, 2048, 4096, QUANT_Q4_64);
    clearDescriptorCache(s.dev.device);
    validateLmHeadQuant(s, 2048, 4096, QUANT_Q4_128);
    clearDescriptorCache(s.dev.device);
    validateLmHeadQuant(s, 2048, 4096, QUANT_Q4_256);
    clearDescriptorCache(s.dev.device);
    validateGdn(s, 2, 1, 128);
    clearDescriptorCache(s.dev.device);
    validateGdn(s, 4, 2, 128);
    clearDescriptorCache(s.dev.device);
    validateHcMatVec(s, 8192, 260, QUANT_Q8_256);
    clearDescriptorCache(s.dev.device);
    validateHcMatVec(s, 8192, 260, QUANT_Q4_256);
    clearDescriptorCache(s.dev.device);
    validateHcMatVec(s, 256, 512, QUANT_Q4_256);
    clearDescriptorCache(s.dev.device);
    validateHcUp(s, 256, 512, 4, QUANT_Q8_256);
    clearDescriptorCache(s.dev.device);
    validateHcUp(s, 256, 512, 4, QUANT_Q4_256);

    destroySession(s);
}






