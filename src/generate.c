#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include "generate.h"

#define ATT_SPLIT_THRESHOLD 256
#define FIRST_TOKEN_DELAY_MS 25.0
#define TOPP_KEEP 512

static double g_qpcFreqMs = 0.0;

static double nowMs(void) {
    if (g_qpcFreqMs == 0.0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        g_qpcFreqMs = (double)f.QuadPart / 1000.0;
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / g_qpcFreqMs;
}

static void sleepMs(double ms) {
    if (ms <= 0.0) return;
    double target = nowMs() + ms;
    double coarse = ms - 1.0;
    if (coarse > 0.0) Sleep((DWORD)coarse);
    while (nowMs() < target) {
    }
}

static void addOp(operation* ops, int* n, const char* shader, int layer, buffer* bufs, int bc, const int* push, int pc, int dx, int dy) {
    operation* op = &ops[*n];
    memset(op, 0, sizeof(operation));
    snprintf(op->shader, sizeof(op->shader), "%s", shader);
    memcpy(op->buffers, bufs, sizeof(buffer) * bc);
    op->bufferCount = bc;
    memcpy(op->pushConstants, push, sizeof(int) * pc);
    op->pushConstantCount = pc;
    op->dispatchX = dx;
    op->dispatchY = dy;
    op->dispatchZ = 1;
    op->layer = layer;
    (*n)++;
}

static int pushBlock(int* push, int pc, QuantType q) {
    if (quant_is_block(q)) push[pc++] = quant_block(q);
    return pc;
}

static int coopEligible(generator* g, QuantType q, int gemm, int m) {
    if (g->dims->arch == ARCH_QWEN4) return 0;
    return gemm && g->s.dev.coopMatrix && quant_is_block(q) && m >= 16;
}

static int isQ4arch(generator* g) {
    return g->dims->arch == ARCH_QWEN4;
}

static void addQuantAct(generator* g, operation* ops, int* n, buffer input, buffer gamma, buffer invRms, int applyRms, int m, int reduction) {
    buffer bufs[5];
    bufs[0] = input;
    bufs[1] = applyRms ? gamma : input;
    bufs[2] = applyRms ? invRms : input;
    bufs[3] = g->st.a8;
    bufs[4] = g->st.aScale;
    int push[] = {m, reduction, ACT_QUANT_BLOCK, applyRms};
    int bx = (reduction + ACT_QUANT_BLOCK - 1) / ACT_QUANT_BLOCK;
    addOp(ops, n, "Quantize-Act.spv", -1, bufs, 5, push, 4, bx, m);
}

static void addGemvSplit(generator* g, operation* ops, int* n, int L, const tensor* wt, buffer input, buffer output, buffer residual, QuantType q) {
    const model_dims* d = g->dims;
    buffer bufs[5];
    int b = 0;
    bufs[b++] = input;
    bufs[b++] = wt->data;
    bufs[b++] = g->st.gemvPartial;
    if (quant_is_block(q)) bufs[b++] = wt->scale;
    int push[] = {1, d->K, wt->rows, 0};
    addOp(ops, n, model_shader("GEMV-SplitK", q), L, bufs, b, push, pushBlock(push, 3, q), d->K / 256, 4);

    buffer rBufs[3];
    rBufs[0] = g->st.gemvPartial;
    rBufs[1] = residual;
    rBufs[2] = output;
    int pushR[] = {d->K, 4};
    addOp(ops, n, "Reduce-GEMV-ADD.spv", L, rBufs, 3, pushR, 2, d->K / 256, 1);
}

static void addReduceGemvAdd(generator* g, operation* ops, int* n, int L, buffer partial, buffer output, buffer residual) {
    const model_dims* d = g->dims;
    buffer rBufs[3];
    rBufs[0] = partial;
    rBufs[1] = residual;
    rBufs[2] = output;
    int pushR[] = {d->K, 4};
    addOp(ops, n, "Reduce-GEMV-ADD.spv", L, rBufs, 3, pushR, 2, d->K / 256, 1);
}

static void addGemmAdd(generator* g, operation* ops, int* n, int L, const tensor* wt, buffer input, buffer output, buffer residual, QuantType q, int m) {
    const model_dims* d = g->dims;
    if (m == 1) {
        addGemvSplit(g, ops, n, L, wt, input, output, residual, q);
        return;
    }

    if (coopEligible(g, q, 1, m)) {
        addQuantAct(g, ops, n, input, input, input, 0, m, wt->rows);
        buffer cbufs[6] = {g->st.a8, g->st.aScale, wt->data, wt->scale, residual, output};
        int cpush[] = {m, wt->cols, wt->rows, quant_block(q)};
        addOp(ops, n, model_shader("CoopMat-GEMM-ADD2", q), L, cbufs, 6, cpush, 4, wt->cols / 16, (m + 15) / 16);
        return;
    }

    buffer bufs[6];
    int b = 0;
    bufs[b++] = input;
    bufs[b++] = wt->data;
    bufs[b++] = output;
    if (quant_is_block(q)) bufs[b++] = wt->scale;
    bufs[b++] = residual;
    int k = (input.buffer == g->st.act.buffer) ? d->ffnN : wt->rows;
    int tn = quant_is_q4(q) ? 64 : 32;
    int push[] = {m, d->K, k, 0};
    addOp(ops, n, model_shader("GEMM-ADD2", q), L, bufs, b, push, pushBlock(push, 3, q), d->K / tn, (m + 15) / 16);
}

static void addLinearProj(generator* g, operation* ops, int* n, int L, int gemm, int m, buffer input) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    QuantType q = g->spec->layers[L].attn.q;

    if (!gemm) {
        buffer bufs[6];
        int b = 0;
        bufs[b++] = input;
        bufs[b++] = w->gammaIn[L];
        bufs[b++] = w->proj[L].data;
        if (quant_is_block(q)) bufs[b++] = w->proj[L].scale;
        bufs[b++] = st->linprojPartial;
        int push[] = {m, d->projN, d->K, 0};
        addOp(ops, n, model_shader(isQ4arch(g) ? "Plain-LinearProj-SplitK" : "RmsNorm-LinearProj-SplitK", q), L, bufs, b, push, pushBlock(push, 3, q),
              (d->projN + 255) / 256, 4);

        buffer rBufs[7];
        rBufs[0] = st->linprojPartial;
        rBufs[1] = st->qProj;
        rBufs[2] = st->kProj;
        rBufs[3] = st->vProj;
        rBufs[4] = st->zProj;
        rBufs[5] = st->aProj;
        rBufs[6] = st->bProj;
        int pushR[] = {d->projN, d->projKOff, d->projVOff, d->projZOff, d->projAOff, d->projBOff};
        addOp(ops, n, "Reduce-LinearProj.spv", L, rBufs, 7, pushR, 6,
              (d->projN + 255) / 256, 1);
        return;
    }

    buffer bufs[14];
    int b = 0;
    bufs[b++] = input;
    bufs[b++] = w->gammaIn[L];
    bufs[b++] = w->proj[L].data;
    bufs[b++] = st->qProj;
    bufs[b++] = st->kProj;
    bufs[b++] = st->vProj;
    bufs[b++] = st->zProj;
    bufs[b++] = st->aProj;
    bufs[b++] = st->bProj;
    if (quant_is_block(q)) bufs[b++] = w->proj[L].scale;
    bufs[b++] = st->invRms;
    int push[] = {m, d->projN, d->K, d->projKOff, d->projVOff, d->projZOff, d->projAOff, d->projBOff, 0};
    int pushP[] = {d->K};
    buffer proBufs[2];
    proBufs[0] = input;
    proBufs[1] = st->invRms;
    if (!isQ4arch(g)) addOp(ops, n, "RmsNorm-Prologue.spv", L, proBufs, 2, pushP, 1, m, 1);
    if (isQ4arch(g)) {
        addOp(ops, n, model_shader("Plain-LinearProj-GEMM2", q), L, bufs, b, push, pushBlock(push, 8, q),
              d->projN / 32, (m + 15) / 16);
    } else if (coopEligible(g, q, 1, m)) {
        addQuantAct(g, ops, n, input, w->gammaIn[L], st->invRms, 1, m, d->K);
        buffer cbufs[10] = {st->a8, st->aScale, w->proj[L].data, w->proj[L].scale,
                            st->qProj, st->kProj, st->vProj, st->zProj, st->aProj, st->bProj};
        int cpush[] = {m, d->projN, d->K, quant_block(q), d->projKOff, d->projVOff, d->projZOff, d->projAOff, d->projBOff};
        addOp(ops, n, model_shader("CoopMat-RmsNorm-LinearProj-GEMM2", q), L, cbufs, 10, cpush, 9,
              d->projN / 16, (m + 15) / 16);
    } else {
        addOp(ops, n, model_shader("RmsNorm-LinearProj-GEMM2", q), L, bufs, b, push, pushBlock(push, 8, q),
              d->projN / 32, (m + 15) / 16);
    }
}

static void buildFfn(generator* g, operation* ops, int* n, int L, int gemm, int m, buffer res) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    QuantType f = g->spec->layers[L].ffn.q;

    if (!gemm) {
        buffer upBufs[9];
        int b = 0;
        upBufs[b++] = st->h;
        upBufs[b++] = w->gammaF[L];
        upBufs[b++] = w->gate[L].data;
        upBufs[b++] = w->up[L].data;
        upBufs[b++] = st->ffnPartial;
        if (quant_is_block(f)) {
            upBufs[b++] = w->gate[L].scale;
            upBufs[b++] = w->up[L].scale;
        }
        int push[] = {m, d->ffnN, d->K, d->ffnN, 0};
        addOp(ops, n, model_shader("RmsNorm-up-ffn-SplitK", f), L, upBufs, b, push, pushBlock(push, 4, f),
              2 * d->ffnN / 256, 4);

        buffer dBufs[5];
        int bd = 0;
        dBufs[bd++] = st->ffnPartial;
        dBufs[bd++] = w->down[L].data;
        dBufs[bd++] = st->gemvPartial;
        if (quant_is_block(f)) dBufs[bd++] = w->down[L].scale;
        int pushD[] = {m, d->K, d->ffnN, 0};
        addOp(ops, n, model_shader("FFN-Down-SplitK", f), L, dBufs, bd, pushD, pushBlock(pushD, 3, f),
              d->K / 256, 4);

        addReduceGemvAdd(g, ops, n, L, st->gemvPartial, st->h, res);
        return;
    }

    int pushP[] = {d->K};
    buffer proBufs[2];
    proBufs[0] = st->h;
    proBufs[1] = st->invRms;
    addOp(ops, n, "RmsNorm-Prologue.spv", L, proBufs, 2, pushP, 1, m, 1);

    if (f == QUANT_FP16) {
        buffer ffnBufs[6];
        int bf = 0;
        ffnBufs[bf++] = st->h;
        ffnBufs[bf++] = w->gammaF[L];
        ffnBufs[bf++] = w->gate[L].data;
        ffnBufs[bf++] = w->up[L].data;
        ffnBufs[bf++] = st->act;
        ffnBufs[bf++] = st->invRms;
        int push[] = {m, d->ffnN, d->K, 0};
        addOp(ops, n, model_shader("RmsNorm-swiglu-ffn-GEMM2", f), L, ffnBufs, bf, push, pushBlock(push, 3, f),
              d->ffnN / 32, (m + 15) / 16);
    } else {
        buffer flatBufs[11];
        int bf2 = 0;
        flatBufs[bf2++] = st->h;
        flatBufs[bf2++] = w->gammaF[L];
        flatBufs[bf2++] = w->gate[L].data;
        flatBufs[bf2++] = w->up[L].data;
        flatBufs[bf2++] = st->gAct;
        flatBufs[bf2++] = st->uAct;
        flatBufs[bf2++] = w->gate[L].scale;
        flatBufs[bf2++] = w->up[L].scale;
        flatBufs[bf2++] = st->invRms;
        if (coopEligible(g, f, 1, m)) {
            addQuantAct(g, ops, n, st->h, w->gammaF[L], st->invRms, 1, m, d->K);
            buffer cbufs[8] = {st->a8, st->aScale, w->gate[L].data, w->gate[L].scale,
                               w->up[L].data, w->up[L].scale, st->gAct, st->uAct};
            int cpush[] = {m, d->ffnN, d->K, quant_block(f), d->ffnN};
            addOp(ops, n, model_shader("CoopMat-RmsNorm-swiglu-flat-GEMM2", f), L, cbufs, 8, cpush, 5,
                  (d->ffnN * 2) / 16, (m + 15) / 16);
        } else {
            int pushF[] = {m, d->ffnN, d->K, d->ffnN, 0};
            addOp(ops, n, model_shader("RmsNorm-swiglu-flat-GEMM2", f), L, flatBufs, bf2, pushF, pushBlock(pushF, 4, f),
                  (d->ffnN * 2) / 32, (m + 15) / 16);
        }

        buffer cmbBufs[3];
        cmbBufs[0] = st->gAct;
        cmbBufs[1] = st->uAct;
        cmbBufs[2] = st->act;
        int pushC[] = {m * d->ffnN};
        addOp(ops, n, "Swiglu-combine.spv", L, cmbBufs, 3, pushC, 1, (m * d->ffnN + 255) / 256, 1);
    }

    addGemmAdd(g, ops, n, L, &w->down[L], st->act, st->h, res, f, m);
}

static void addIdxProj(generator* g, operation* ops, int* n, buffer x, const tensor* wt, buffer o, int m, int K, int N, int outOff, int usePos);
static void addIdxNormRope(generator* g, operation* ops, int* n, buffer q, buffer gamma, int m, int basePos, int usePos);
static void addIdxGroupKey(generator* g, operation* ops, int* n, buffer kraw, buffer gamma, buffer kcache, int baseG, int count, int usePos);
static void addIdxScore(generator* g, operation* ops, int* n, buffer q, buffer kcache, buffer scores, int m, int basePos, int usePos);
static void addIdxSelect(generator* g, operation* ops, int* n, buffer scores, buffer mask, int m, int basePos, int usePos);

static void buildIndexer(generator* g, operation* ops, int* n, int L, int gemm, int m, int offset, int realM) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    int usePos = gemm ? 0 : 1;
    int basePos = gemm ? offset : 0;
    int idxN = d->indexerHeads * d->indexerHeadDim;
    addIdxProj(g, ops, n, st->h, &w->indexerQ[L], st->idxQ, m, d->K, idxN, 0, 0);
    addIdxProj(g, ops, n, st->h, &w->indexerK[L], st->idxKRaw[L], m, d->K, d->indexerHeadDim, offset, usePos);
    addIdxNormRope(g, ops, n, st->idxQ, w->indexerQNorm[L], m, basePos, usePos);
    if (gemm) {
        int startG = offset / 4;
        int endG = (offset + realM) / 4;
        if (endG > startG) addIdxGroupKey(g, ops, n, st->idxKRaw[L], w->indexerKNorm[L], st->idxKCache[L], startG, endG - startG, 0);
    } else {
        addIdxGroupKey(g, ops, n, st->idxKRaw[L], w->indexerKNorm[L], st->idxKCache[L], 0, 1, 1);
    }
    addIdxScore(g, ops, n, st->idxQ, st->idxKCache[L], st->idxScores, m, basePos, usePos);
    addIdxSelect(g, ops, n, st->idxScores, st->idxMask, m, basePos, usePos);
}

static void buildAttention(generator* g, operation* ops, int* n, int L, int gemm, int m, int splitAttn, int ctx, int offset, int realM, buffer res) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    QuantType q = g->spec->layers[L].attn.q;
    int sparse = (g->spec->layers[L].attn.type == ATTENTION_SPARSE) && g->dims->arch == ARCH_QWEN4;
    if (sparse) buildIndexer(g, ops, n, L, gemm, m, offset, realM);

    if (gemm) {
        int pushP[] = {d->K};
        buffer proBufs[2];
        proBufs[0] = st->h;
        proBufs[1] = st->invRms;
        if (!isQ4arch(g)) addOp(ops, n, "RmsNorm-Prologue.spv", L, proBufs, 2, pushP, 1, m, 1);

        buffer qkvGBufs[7];
        int bq2 = 0;
        qkvGBufs[bq2++] = st->h;
        qkvGBufs[bq2++] = w->gammaIn[L];
        qkvGBufs[bq2++] = w->proj[L].data;
        if (quant_is_block(q)) qkvGBufs[bq2++] = w->proj[L].scale;
        qkvGBufs[bq2++] = st->qkvRaw;
        qkvGBufs[bq2++] = st->invRms;
        if (isQ4arch(g)) {
            int tnQkv4 = quant_is_q4(q) ? 64 : 32;
            int pushQ4[] = {m, d->qkvN, d->K, 0};
            addOp(ops, n, model_shader("Plain-QKV-GEMM2", q), L, qkvGBufs, bq2, pushQ4, pushBlock(pushQ4, 3, q),
                  d->qkvN / tnQkv4, (m + 15) / 16);
        } else if (coopEligible(g, q, 1, m)) {
            addQuantAct(g, ops, n, st->h, w->gammaIn[L], st->invRms, 1, m, d->K);
            buffer cbufs[5] = {st->a8, st->aScale, w->proj[L].data, w->proj[L].scale, st->qkvRaw};
            int cpush[] = {m, d->qkvN, d->K, quant_block(q)};
            addOp(ops, n, model_shader("CoopMat-RmsNorm-QKV-GEMM2", q), L, cbufs, 5, cpush, 4,
                  d->qkvN / 16, (m + 15) / 16);
        } else {
            int tnQkv = quant_is_q4(q) ? 64 : 32;
            int pushQ[] = {m, d->qkvN, d->K, 0};
            addOp(ops, n, model_shader("RmsNorm-QKV-GEMM2", q), L, qkvGBufs, bq2, pushQ, pushBlock(pushQ, 3, q),
                  d->qkvN / tnQkv, (m + 15) / 16);
        }

        buffer ropeGBufs[13];
        int brg = 0;
        ropeGBufs[brg++] = st->qkvRaw;
        ropeGBufs[brg++] = st->qOut;
        ropeGBufs[brg++] = st->kCache[L];
        ropeGBufs[brg++] = st->vCache[L];
        if (q != QUANT_FP16) {
            ropeGBufs[brg++] = st->kScale[L];
            ropeGBufs[brg++] = st->kZero[L];
            ropeGBufs[brg++] = st->vScale[L];
            ropeGBufs[brg++] = st->vZero[L];
        }
        ropeGBufs[brg++] = w->theta;
        ropeGBufs[brg++] = w->qNorm[L];
        ropeGBufs[brg++] = w->kNorm[L];
        ropeGBufs[brg++] = st->gAttn;
        int pushRG[] = {d->qkvN, d->gOff, d->kOff, d->vOff, offset, d->maxCtx, d->headDim, d->rotaryDim, d->heads, d->kvHeads};
        addOp(ops, n, model_shader("Rope-GEMM", q), L, ropeGBufs, brg, pushRG, 10,
              2 * d->heads + 2 * d->kvHeads, m);

        for (int hb = 0; hb < d->heads / d->kvHeads; hb++) {
            int pushA[] = {ctx, offset, m, hb * d->kvHeads, d->maxCtx, d->kvHeads, d->qOff, d->kvRows, d->heads / d->kvHeads};

            buffer qkBufs[5];
            int bq = 0;
            qkBufs[bq++] = st->qOut;
            qkBufs[bq++] = st->kCache[L];
            if (q != QUANT_FP16) {
                qkBufs[bq++] = st->kScale[L];
                qkBufs[bq++] = st->kZero[L];
            }
            qkBufs[bq++] = st->attScores;
            addOp(ops, n, model_shader("Att-QK2", q), L, qkBufs, bq, pushA, 9, (ctx + 63) / 64, ((m + 15) / 16) * d->kvHeads);

            buffer smBufs[3];
            int smc = 0;
            smBufs[smc++] = st->attScores;
            smBufs[smc++] = st->smSum;
            if (sparse) smBufs[smc++] = st->idxMask;
            addOp(ops, n, sparse ? "Att-Softmax-Sparse.spv" : "Att-Softmax.spv", L, smBufs, smc, pushA, 9, m, d->kvHeads);

            buffer pvBufs[6];
            int bp = 0;
            pvBufs[bp++] = st->attScores;
            pvBufs[bp++] = st->vCache[L];
            if (q != QUANT_FP16) {
                pvBufs[bp++] = st->vScale[L];
                pvBufs[bp++] = st->vZero[L];
            }
            pvBufs[bp++] = st->attnOut;
            pvBufs[bp++] = st->smSum;
            addOp(ops, n, model_shader("Att-PV2", q), L, pvBufs, bp, pushA, 9, d->headDim / 64, ((m + 15) / 16) * d->kvHeads);
        }

        buffer gateBufs[2];
        gateBufs[0] = st->gAttn;
        gateBufs[1] = st->attnOut;
        int pushGate[] = {m * d->qOff};
        addOp(ops, n, "Gate-Sigmoid.spv", L, gateBufs, 2, pushGate, 1,
              (m * d->qOff + 255) / 256, 1);
    } else {
        buffer splitBufs[6];
        int bs = 0;
        splitBufs[bs++] = st->h;
        splitBufs[bs++] = w->gammaIn[L];
        splitBufs[bs++] = w->proj[L].data;
        if (quant_is_block(q)) splitBufs[bs++] = w->proj[L].scale;
        splitBufs[bs++] = st->qkvPartial;
        int push[] = {1, d->qkvN, d->K, 0};
        addOp(ops, n, model_shader(isQ4arch(g) ? "Plain-QKV-SplitK" : "RmsNorm-QKV-SplitK", q), L, splitBufs, bs, push, pushBlock(push, 3, q),
              d->qkvN / 256, 4);

        buffer ropeBufs[13];
        int br = 0;
        ropeBufs[br++] = st->qkvPartial;
        ropeBufs[br++] = st->qOut;
        ropeBufs[br++] = st->kCache[L];
        ropeBufs[br++] = st->vCache[L];
        if (q != QUANT_FP16) {
            ropeBufs[br++] = st->kScale[L];
            ropeBufs[br++] = st->kZero[L];
            ropeBufs[br++] = st->vScale[L];
            ropeBufs[br++] = st->vZero[L];
        }
        ropeBufs[br++] = w->theta;
        ropeBufs[br++] = st->position;
        ropeBufs[br++] = w->qNorm[L];
        ropeBufs[br++] = w->kNorm[L];
        ropeBufs[br++] = st->gAttn;
        int pushRope[] = {d->qkvN, d->gOff, d->kOff, d->vOff, d->maxCtx, d->headDim, d->rotaryDim, d->heads, d->kvHeads};
        addOp(ops, n, model_shader("Reduce-Rope", q), L, ropeBufs, br, pushRope, 9,
              2 * d->heads + 2 * d->kvHeads, 1);

        buffer attBufs[10];
        int ba = 0;
        attBufs[ba++] = st->kCache[L];
        attBufs[ba++] = st->vCache[L];
        attBufs[ba++] = st->qOut;
        if (q != QUANT_FP16) {
            attBufs[ba++] = st->kScale[L];
            attBufs[ba++] = st->kZero[L];
            attBufs[ba++] = st->vScale[L];
            attBufs[ba++] = st->vZero[L];
        }
        attBufs[ba++] = st->attPartial;
        attBufs[ba++] = st->position;
        int push0[6] = {d->maxCtx, d->kvHeads, d->kvRows, d->heads / d->kvHeads, d->headDim, d->heads};
        int useSparse = sparse && q == QUANT_Q4_256;
        if (splitAttn) {
            if (useSparse) attBufs[ba++] = st->idxMask;
            int chunks = (d->maxCtx + ATT_CHUNK_TOKENS - 1) / ATT_CHUNK_TOKENS;
            if (chunks > ATT_MAX_CHUNKS) chunks = ATT_MAX_CHUNKS;
            addOp(ops, n, useSparse ? "Att-SplitK2-Q4-Sparse.spv" : model_shader("Att-SplitK2", q), L, attBufs, ba, push0, 6, d->heads, chunks);

            buffer attRedBufs[3];
            attRedBufs[0] = st->attPartial;
            attRedBufs[1] = st->attnOut;
            attRedBufs[2] = st->position;
            addOp(ops, n, "Reduce-Att2.spv", L, attRedBufs, 3, push0, 6, d->heads * d->headDim / 256, 1);
        } else {
            buffer fullBufs[10];
            int bf = 0;
            fullBufs[bf++] = st->kCache[L];
            fullBufs[bf++] = st->vCache[L];
            fullBufs[bf++] = st->qOut;
            fullBufs[bf++] = st->attnOut;
            if (q != QUANT_FP16) {
                fullBufs[bf++] = st->kScale[L];
                fullBufs[bf++] = st->kZero[L];
                fullBufs[bf++] = st->vScale[L];
                fullBufs[bf++] = st->vZero[L];
            }
            fullBufs[bf++] = st->position;
            if (useSparse) fullBufs[bf++] = st->idxMask;
            addOp(ops, n, useSparse ? "Att-full-Q4-Sparse.spv" : model_shader("Att-full", q), L, fullBufs, bf, push0, 6, d->heads, 1);
        }

        buffer gateBufs[2];
        gateBufs[0] = st->gAttn;
        gateBufs[1] = st->attnOut;
        int pushGate[] = {d->qOff};
        addOp(ops, n, "Gate-Sigmoid.spv", L, gateBufs, 2, pushGate, 1,
              (d->qOff + 255) / 256, 1);
    }

    addGemmAdd(g, ops, n, L, &w->out[L], st->attnOut, st->h, res, q, m);
}

static void buildDelta(generator* g, operation* ops, int* n, int L, int gemm, int m, int realM, buffer res) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    QuantType q = g->spec->layers[L].attn.q;

    if (L != 0 || isQ4arch(g)) {
        addLinearProj(g, ops, n, L, gemm, m, st->h);
    }

    buffer convBufs[] = {st->qProj, st->kProj, st->vProj, w->conv[L], st->convHist[L]};
    int pushConv[] = {m, d->projKOff, d->projVOff, d->zqkvN, realM};
    addOp(ops, n, "Conv-SiLU.spv", L, convBufs, 5, pushConv, 5, d->zqkvN / 256, 1);

    int act = isQ4arch(g) ? 1 : 0;
    buffer dnBufs[] = {st->qProj, st->kProj, st->vProj, st->aProj, st->bProj, st->stateS[L], st->yGated, st->zProj, w->attnNorm[L], w->aLog[L], w->dtBias[L]};
    if (gemm) {
        int pushDn[] = {m, d->nV, d->nQk, realM, act};
        addOp(ops, n, "GatedDeltaNet-GEMM.spv", L, dnBufs, 11, pushDn, 5, d->nV, 1);
    } else {
        int split2 = isQ4arch(g) && d->dim == 128 && getenv("PUMICE_GDN_OLD") == NULL;
        if (split2) {
            int rpb = 32;
            int blocks = d->dim / rpb;
            buffer sBufs[12];
            for (int b = 0; b < 11; b++) sBufs[b] = dnBufs[b];
            sBufs[11] = st->gdnNormSum;
            int pushDn[] = {d->nV, d->nQk, d->dim, act, rpb, blocks};
            addOp(ops, n, "GatedDeltaNet-Split2.spv", L, sBufs, 12, pushDn, 6, d->nV, blocks);
            buffer nBufs[4] = {st->yGated, st->zProj, w->attnNorm[L], st->gdnNormSum};
            int pushN[] = {d->nV, d->dim, blocks, act};
            addOp(ops, n, "GatedDeltaNet-Norm.spv", L, nBufs, 4, pushN, 4, (d->nV * d->dim + 255) / 256, 1);
        } else {
            int rpb = getenv("PUMICE_GDN_RPB") != NULL ? atoi(getenv("PUMICE_GDN_RPB")) : (isQ4arch(g) ? 16 : 0);
            if (rpb > 0 && rpb < d->dim) {
                int blocks = (d->dim + rpb - 1) / rpb;
                buffer sBufs[12];
                for (int b = 0; b < 11; b++) sBufs[b] = dnBufs[b];
                sBufs[11] = st->gdnNormSum;
                int pushDn[] = {d->nV, d->nQk, d->dim, act, rpb, blocks};
                addOp(ops, n, "GatedDeltaNet-Split.spv", L, sBufs, 12, pushDn, 6, d->nV, blocks);
                buffer nBufs[4] = {st->yGated, st->zProj, w->attnNorm[L], st->gdnNormSum};
                int pushN[] = {d->nV, d->dim, blocks, act};
                addOp(ops, n, "GatedDeltaNet-Norm.spv", L, nBufs, 4, pushN, 4, (d->nV * d->dim + 255) / 256, 1);
            } else {
                int pushDn[] = {d->nV, d->nQk, d->dim, act};
                addOp(ops, n, "GatedDeltaNet.spv", L, dnBufs, 11, pushDn, 4, d->nV, 1);
            }
        }
    }

    addGemmAdd(g, ops, n, L, &w->out[L], st->yGated, st->h, res, q, m);
}

static void buildMoe(generator* g, operation* ops, int* n, int L, int m, buffer res) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    int slots = d->expertsPerTok + 1;
    QuantType eq = quant_is_q4(g->spec->layers[L].ffn.q) ? g->spec->layers[L].ffn.q : QUANT_Q4_256;

    if (isQ4arch(g) && m == 1) {
        int chunks = 32;
        int step = ((d->K + chunks - 1) / chunks + 7) / 8 * 8;
        chunks = (d->K + step - 1) / step;
        buffer lBufs[3] = {st->h, w->router[L], st->gemvPartial};
        int lPush[3] = {d->experts, d->K, chunks};
        addOp(ops, n, "Router-Logits-SplitK.spv", L, lBufs, 3, lPush, 3, chunks, 1);
        buffer fBufs[7] = {st->gemvPartial, st->h, w->sharedGate[L], st->moeIds, st->moeWeights, st->moeSharedW, st->moeXn};
        int fPush[4] = {d->experts, d->K, slots, chunks};
        addOp(ops, n, "Router-Finalize-Q4.spv", L, fBufs, 7, fPush, 4, 1, 1);
    } else {
        buffer rtBufs[8];
        rtBufs[0] = st->h;
        rtBufs[1] = w->gammaF[L];
        rtBufs[2] = w->router[L];
        rtBufs[3] = w->sharedGate[L];
        rtBufs[4] = st->moeIds;
        rtBufs[5] = st->moeWeights;
        rtBufs[6] = st->moeSharedW;
        rtBufs[7] = st->moeXn;
        int pushR[] = {m, d->experts, d->K, slots, isQ4arch(g) ? 0 : 1};
        addOp(ops, n, "Router-TopK.spv", L, rtBufs, 8, pushR, 5, m, 1);
    }

    buffer guBufs[7];
    guBufs[0] = st->moeXn;
    guBufs[1] = st->moeIds;
    guBufs[2] = w->guPool[L].vramData;
    guBufs[3] = w->guPool[L].vramScale;
    guBufs[4] = st->moeH;
    guBufs[5] = w->guPool[L].ramData;
    guBufs[6] = w->guPool[L].ramScale;
    int pushG[] = {d->K, d->moeI, slots, w->guPool[L].vramExperts, w->guPool[L].expertCount, 0};
    addOp(ops, n, "Expert-Swiglu-Q4.spv", L, guBufs, 7, pushG, pushBlock(pushG, 5, eq),
          d->moeI / 256, m * slots);

    buffer dnBufs[7];
    dnBufs[0] = st->moeH;
    dnBufs[1] = st->moeIds;
    dnBufs[2] = w->dnPool[L].vramData;
    dnBufs[3] = w->dnPool[L].vramScale;
    dnBufs[4] = st->moeP;
    dnBufs[5] = w->dnPool[L].ramData;
    dnBufs[6] = w->dnPool[L].ramScale;
    int pushD[] = {d->moeI, d->K, slots, w->dnPool[L].vramExperts, w->dnPool[L].expertCount, 0};
    addOp(ops, n, "Expert-Down-Q4.spv", L, dnBufs, 7, pushD, pushBlock(pushD, 5, eq),
          d->K / 256, m * slots);

    buffer cbBufs[5];
    cbBufs[0] = st->moeP;
    cbBufs[1] = st->moeWeights;
    cbBufs[2] = st->moeSharedW;
    cbBufs[3] = res;
    cbBufs[4] = st->h;
    int pushC[] = {m, d->K, slots};
    addOp(ops, n, "Moe-Combine.spv", L, cbBufs, 5, pushC, 3,
          (m * d->K + 255) / 256, 1);
}

static void buildLayer(generator* g, operation* ops, int* n, int L, int gemm, int m, int splitAttn, int ctx, int offset, int realM) {
    model_state* st = &g->st;
    const layer* ly = &g->spec->layers[L];
    if (ly->attn.type == ATTENTION_FULL) {
        buildAttention(g, ops, n, L, gemm, m, splitAttn, ctx, offset, realM, st->h);
    } else if (ly->attn.type == ATTENTION_DELTA) {
        buildDelta(g, ops, n, L, gemm, m, realM, L == 0 ? st->embOut : st->h);
    }
    if (ly->ffn.type == FFN_SWIGLU) {
        buildFfn(g, ops, n, L, gemm, m, st->h);
    } else if (ly->ffn.type == FFN_MOE) {
        buildMoe(g, ops, n, L, m, st->h);
    }
}

static void buildLmHead(generator* g, operation* ops, int* n, buffer* input, int doIncrement, int passIdx) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    int q4 = (d->arch == ARCH_QWEN4);
    QuantType lmq = w->lmHeadQuant;
    int lmqQ8 = q4 && quant_is_q8(lmq);
    int lmqQ4 = q4 && quant_is_q4(lmq);
    buffer lmW = (lmqQ8 || lmqQ4) ? w->lmHeadT.data : w->lmHead;
    if (g->sampling) {
        if (lmqQ4) {
            buffer lmBufs[] = {*input, lmW, st->logits, w->lmHeadT.scale};
            int pushL[] = {1, g->vocab, d->K, quant_block(lmq)};
            addOp(ops, n, "LMHead-GEMV-Plain-Q4.spv", -1, lmBufs, 4, pushL, 4, (g->vocab + 255) / 256, 1);
        } else if (lmqQ8) {
            buffer lmBufs[] = {*input, lmW, st->logits, w->lmHeadT.scale};
            int pushL[] = {1, g->vocab, d->K};
            addOp(ops, n, "LMHead-GEMV-Plain-Q8.spv", -1, lmBufs, 4, pushL, 3, (g->vocab + 255) / 256, 1);
        } else if (q4) {
            buffer lmBufs[] = {*input, lmW, st->logits};
            int pushL[] = {1, g->vocab, d->K};
            addOp(ops, n, "LMHead-GEMV-Plain-Q16.spv", -1, lmBufs, 3, pushL, 3, (g->vocab + 255) / 256, 1);
        } else {
            buffer lmBufs[] = {*input, lmW, st->logits, w->gammaFinal};
            int pushL[] = {1, g->vocab, d->K};
            addOp(ops, n, "LMHead-GEMV-Q16.spv", -1, lmBufs, 4, pushL, 3, (g->vocab + 255) / 256, 1);
        }
    } else {
        if (lmqQ4) {
            buffer lmBufs[] = {*input, lmW, st->maxValue, st->maxIndex, w->lmHeadT.scale};
            int pushL[] = {1, g->vocab, d->K, quant_block(lmq)};
            addOp(ops, n, "LMHead-GEMV-ArgMax-Plain-Q4.spv", -1, lmBufs, 5, pushL, 4, (g->vocab + 255) / 256, 1);
        } else if (lmqQ8) {
            buffer lmBufs[] = {*input, lmW, st->maxValue, st->maxIndex, w->lmHeadT.scale};
            int pushL[] = {1, g->vocab, d->K};
            addOp(ops, n, "LMHead-GEMV-ArgMax-Plain-Q8.spv", -1, lmBufs, 5, pushL, 3, (g->vocab + 255) / 256, 1);
        } else if (q4) {
            buffer lmBufs[] = {*input, lmW, st->maxValue, st->maxIndex};
            int pushL[] = {1, g->vocab, d->K};
            addOp(ops, n, "LMHead-GEMV-ArgMax-Plain-Q16.spv", -1, lmBufs, 4, pushL, 3, (g->vocab + 255) / 256, 1);
        } else {
            buffer lmBufs[] = {*input, lmW, st->maxValue, st->maxIndex, w->gammaFinal};
            int pushL[] = {1, g->vocab, d->K};
            addOp(ops, n, "LMHead-GEMV-ArgMax-Q16.spv", -1, lmBufs, 5, pushL, 3, (g->vocab + 255) / 256, 1);
        }
    }

    buffer redBufs[] = {st->maxValue, st->maxIndex, st->logits, st->sampleParams, st->sampleHistory, st->sampleRng, st->result, st->position, st->tokenIds};
    int pushR[] = {g->vocab, doIncrement, passIdx, g->sampling};
    addOp(ops, n, "ArgMax-Reduce.spv", -1, redBufs, 9, pushR, 4, 1, 1);
}

static void addDecodeEmbedLinearProj(generator* g, operation* ops, int* n) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    QuantType q = g->spec->layers[0].attn.q;

    if (q == QUANT_FP16) {
        buffer embedBufs[] = {st->tokenIds, w->embed, w->gammaIn[0], w->proj[0].data, st->qProj, st->kProj, st->vProj, st->zProj, st->aProj, st->bProj, st->embOut};
        int pushE[] = {1, d->projN, d->K, d->projKOff, d->projVOff, d->projZOff, d->projAOff, d->projBOff, g->vocab};
        addOp(ops, n, "Embed-RmsNorm-LinearProj-Q16.spv", -1, embedBufs, 11, pushE, 9, (d->projN + 255) / 256, 1);
        return;
    }

    buffer gatherBufs[4];
    gatherBufs[0] = st->tokenIds;
    gatherBufs[1] = w->embed;
    gatherBufs[2] = st->embStaged;
    gatherBufs[3] = st->embOut;
    int pushG[] = {g->vocab, d->K};
    addOp(ops, n, "Embed-Gather.spv", -1, gatherBufs, 4, pushG, 2, 1, 1);

    buffer bufs[6];
    int b = 0;
    bufs[b++] = st->embStaged;
    bufs[b++] = w->gammaIn[0];
    bufs[b++] = w->proj[0].data;
    bufs[b++] = w->proj[0].scale;
    bufs[b++] = st->linprojPartial;
    int push[] = {1, d->projN, d->K, 0};
    addOp(ops, n, model_shader("RmsNorm-LinearProj-SplitK", q), 0, bufs, b, push, pushBlock(push, 3, q),
          (d->projN + 255) / 256, 4);

    buffer rBufs[7];
    rBufs[0] = st->linprojPartial;
    rBufs[1] = st->qProj;
    rBufs[2] = st->kProj;
    rBufs[3] = st->vProj;
    rBufs[4] = st->zProj;
    rBufs[5] = st->aProj;
    rBufs[6] = st->bProj;
    int pushR[] = {d->projN, d->projKOff, d->projVOff, d->projZOff, d->projAOff, d->projBOff};
    addOp(ops, n, "Reduce-LinearProj.spv", 0, rBufs, 7, pushR, 6,
          (d->projN + 255) / 256, 1);
}

static void addMatVec(generator* g, operation* ops, int* n, buffer x, buffer wt, buffer out, int K, int N, int m) {
    if (m == 1 && N <= 512) {
        int xg = (N + 255) / 256;
        int chunks = 64 / xg;
        if (chunks < 1) chunks = 1;
        int step = ((K + chunks - 1) / chunks + 7) / 8 * 8;
        chunks = (K + step - 1) / step;
        if (chunks < 2) {
            buffer bufs[3] = {x, wt, out};
            int push[2] = {K, N};
            addOp(ops, n, "MatVec-FP16.spv", -1, bufs, 3, push, 2, xg, m);
            return;
        }
        buffer sbufs[3] = {x, wt, g->st.gemvPartial};
        int spush[3] = {K, N, chunks};
        addOp(ops, n, "MatVec-FP16-SplitK.spv", -1, sbufs, 3, spush, 3, xg, chunks);
        buffer rbufs[2] = {g->st.gemvPartial, out};
        int rpush[2] = {N, chunks};
        addOp(ops, n, "Reduce-Sum.spv", -1, rbufs, 2, rpush, 2, (N + 255) / 256, 1);
        return;
    }
    buffer bufs[3] = {x, wt, out};
    int push[2] = {K, N};
    addOp(ops, n, "MatVec-FP16.spv", -1, bufs, 3, push, 2, (N + 255) / 256, m);
}

static void addGroupNorm(generator* g, operation* ops, int* n, buffer x, buffer gamma, buffer out, int resN, int group, int m) {
    (void)g;
    buffer bufs[3] = {x, gamma, out};
    int push[2] = {resN, group};
    addOp(ops, n, "GroupNorm.spv", -1, bufs, 3, push, 2, resN / group, m);
}

static void addHcUp(generator* g, operation* ops, int* n, buffer d, buffer wt, buffer out, int K, int N, int hc, int dOff, int dStride, int m) {
    (void)g;
    buffer bufs[3] = {d, wt, out};
    int push[5] = {K, N, hc, dOff, dStride};
    addOp(ops, n, "HcUp.spv", -1, bufs, 3, push, 5, (N + 255) / 256, m);
}

static void addHcDown(generator* g, operation* ops, int* n, buffer x, const tensor* wt, buffer out, int K, int N, int m) {
    if (wt->q != QUANT_FP16) {
        int q4 = quant_is_q4(wt->q);
        int al = q4 ? 32 : 16;
        if (m == 1 && N <= 512) {
            int xg = (N + 255) / 256;
            int maxChunks = (int)((int64_t)64 * 1024 / N);
            int chunks = 64 / xg;
            if (chunks < 1) chunks = 1;
            if (chunks > maxChunks) chunks = maxChunks;
            int step = ((K + chunks - 1) / chunks + al - 1) / al * al;
            chunks = (K + step - 1) / step;
            if (chunks >= 2) {
                buffer sbufs[4] = {x, wt->data, g->st.gemvPartial, wt->scale};
                int spush[3] = {K, N, chunks};
                addOp(ops, n, q4 ? "MatVec-Q4-SplitK.spv" : "MatVec-Q8-SplitK.spv", -1, sbufs, 4, spush, 3, xg, chunks);
                buffer rbufs[2] = {g->st.gemvPartial, out};
                int rpush[2] = {N, chunks};
                addOp(ops, n, "Reduce-Sum.spv", -1, rbufs, 2, rpush, 2, (N + 255) / 256, 1);
                return;
            }
        }
        buffer bufs[4] = {x, wt->data, out, wt->scale};
        int push[2] = {K, N};
        addOp(ops, n, q4 ? "MatVec-Q4.spv" : "MatVec-Q8.spv", -1, bufs, 4, push, 2, (N + 255) / 256, m);
        return;
    }
    addMatVec(g, ops, n, x, wt->data, out, K, N, m);
}

static void addHcUpAny(generator* g, operation* ops, int* n, buffer d, const tensor* wt, buffer out, int K, int N, int hc, int dOff, int dStride, int m) {
    if (wt->q != QUANT_FP16) {
        int q4 = quant_is_q4(wt->q);
        buffer bufs[4] = {d, wt->data, out, wt->scale};
        int push[5] = {K, N, hc, dOff, dStride};
        addOp(ops, n, q4 ? "HcUp-Q4.spv" : "HcUp-Q8.spv", -1, bufs, 4, push, 5, (N + 255) / 256, m);
        return;
    }
    addHcUp(g, ops, n, d, wt->data, out, K, N, hc, dOff, dStride, m);
}

static void addHcCombine(generator* g, operation* ops, int* n, buffer mix, buffer normed, buffer down, buffer mixed, buffer inj, int K, int hc, int lowrank, int injOff, int m) {
    (void)g;
    buffer bufs[5] = {mix, normed, down, mixed, inj};
    int push[4] = {K, hc, lowrank, injOff};
    addOp(ops, n, "HcCombine.spv", -1, bufs, 5, push, 4, (K + 255) / 256, m);
}

static void addHcWriteOp(generator* g, operation* ops, int* n, buffer resid, buffer cur, buffer inj, int K, int hc, int m) {
    (void)g;
    buffer bufs[3] = {resid, cur, inj};
    int push[2] = {K, hc};
    addOp(ops, n, "HcWrite.spv", -1, bufs, 3, push, 2, (K * hc + 255) / 256, m);
}

static void addHcMixOnly(generator* g, operation* ops, int* n, buffer mix, buffer normed, buffer out, int K, int hc, int m) {
    (void)g;
    buffer bufs[3] = {mix, normed, out};
    int push[2] = {K, hc};
    addOp(ops, n, "HcMixOnly.spv", -1, bufs, 3, push, 2, (K + 255) / 256, m);
}

static void addBroadcast(generator* g, operation* ops, int* n, buffer emb, buffer resid, int K, int hc, int m) {
    (void)g;
    buffer bufs[2] = {emb, resid};
    int push[2] = {K, hc};
    addOp(ops, n, "Broadcast.spv", -1, bufs, 2, push, 2, (K * hc + 255) / 256, m);
}

static void addCopy(generator* g, operation* ops, int* n, buffer src, buffer dst, int count) {
    (void)g;
    buffer bufs[2] = {src, dst};
    int push[1] = {count};
    addOp(ops, n, "Copy.spv", -1, bufs, 2, push, 1, (count + 255) / 256, 1);
}

static void addIdxProj(generator* g, operation* ops, int* n, buffer x, const tensor* wt, buffer o, int m, int K, int N, int outOff, int usePos) {
    int q8 = (wt->q != QUANT_FP16);
    if (m == 1 && N <= 1024) {
        int al = q8 ? 16 : 8;
        int xg = (N + 255) / 256;
        int maxChunks = (int)((int64_t)4 * K / N);
        int chunks = 64 / xg;
        if (chunks < 1) chunks = 1;
        if (chunks > maxChunks) chunks = maxChunks;
        int step = ((K + chunks - 1) / chunks + al - 1) / al * al;
        chunks = (K + step - 1) / step;
        if (chunks >= 2) {
            buffer sbufs[4] = {x, wt->data, g->st.gemvPartial, wt->scale};
            int spush[3] = {K, N, chunks};
            addOp(ops, n, q8 ? "MatVec-Q8-SplitK.spv" : "MatVec-FP16-SplitK.spv", -1, sbufs, q8 ? 4 : 3, spush, 3, xg, chunks);
            if (usePos) {
                buffer rbufs[3] = {g->st.gemvPartial, o, g->st.position};
                int rpush[2] = {N, chunks};
                addOp(ops, n, "Reduce-Sum-Pos.spv", -1, rbufs, 3, rpush, 2, (N + 255) / 256, 1);
            } else {
                buffer rbufs[2] = {g->st.gemvPartial, o};
                int rpush[2] = {N, chunks};
                addOp(ops, n, "Reduce-Sum.spv", -1, rbufs, 2, rpush, 2, (N + 255) / 256, 1);
            }
            return;
        }
    }
    buffer bufs[5] = {x, wt->data, o, g->st.position, wt->scale};
    int push[6] = {m, K, N, outOff, usePos, g->dims->maxCtx};
    addOp(ops, n, q8 ? "IdxProj-Q8.spv" : "IdxProj.spv", -1, bufs, q8 ? 5 : 4, push, 6, (N + 255) / 256, m);
}

static void addIdxNormRope(generator* g, operation* ops, int* n, buffer q, buffer gamma, int m, int basePos, int usePos) {
    buffer bufs[4] = {q, gamma, g->w.theta, g->st.position};
    int push[4] = {m, basePos, usePos, g->dims->indexerHeads};
    addOp(ops, n, "IdxNormRope.spv", -1, bufs, 4, push, 4, g->dims->indexerHeads, m);
}

static void addIdxGroupKey(generator* g, operation* ops, int* n, buffer kraw, buffer gamma, buffer kcache, int baseG, int count, int usePos) {
    buffer bufs[5] = {kraw, gamma, g->w.theta, kcache, g->st.position};
    int push[2] = {baseG, usePos};
    addOp(ops, n, "IdxGroupKey.spv", -1, bufs, 5, push, 2, count, 1);
}

static void addIdxScore(generator* g, operation* ops, int* n, buffer q, buffer kcache, buffer scores, int m, int basePos, int usePos) {
    buffer bufs[4] = {q, kcache, scores, g->st.position};
    int push[5] = {m, basePos, usePos, g->dims->maxCtx / 4 + 16, g->dims->indexerHeads};
    addOp(ops, n, "IdxScore.spv", -1, bufs, 4, push, 5, m, 1);
}

static void addIdxSelect(generator* g, operation* ops, int* n, buffer scores, buffer mask, int m, int basePos, int usePos) {
    buffer bufs[3] = {scores, mask, g->st.position};
    int words = (g->dims->maxCtx + 31) / 32;
    int push[7] = {m, basePos, usePos, g->dims->maxCtx / 4 + 16, g->dims->indexerBudget, words, g->dims->maxCtx};
    addOp(ops, n, "IdxSelect.spv", -1, bufs, 3, push, 7, m, 1);
}


static void addAdd2(generator* g, operation* ops, int* n, buffer a, buffer b, int count) {
    (void)g;
    buffer bufs[2] = {a, b};
    int push[1] = {count};
    addOp(ops, n, "Add2.spv", -1, bufs, 2, push, 1, (count + 255) / 256, 1);
}

static void buildHcRead(generator* g, operation* ops, int* n, hyper_conn* hc, int m) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    int injectFirst = getenv("PUMICE_HC_INJECT_FIRST") != NULL;
    int dOff = injectFirst ? d->hcCount : 0;
    int injOff = injectFirst ? 0 : d->hcLowrank;
    addGroupNorm(g, ops, n, st->resid, hc->norm, st->hcNormed, d->resN, d->K, m);
    addHcDown(g, ops, n, st->hcNormed, &hc->downInject, st->hcDown, d->resN, d->hcLowrank + d->hcCount, m);
    addHcUpAny(g, ops, n, st->hcDown, &hc->up, st->hcMix, d->hcLowrank, d->resN, d->hcCount, dOff, d->hcLowrank + d->hcCount, m);
    addHcCombine(g, ops, n, st->hcMix, st->hcNormed, st->hcDown, st->h, st->hcInj, d->K, d->hcCount, d->hcLowrank, injOff, m);
}

static void buildHcWrite(generator* g, operation* ops, int* n, int m) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    addHcWriteOp(g, ops, n, st->resid, st->h, st->hcInj, d->K, d->hcCount, m);
}

static void buildPle(generator* g, operation* ops, int* n, int L, int m) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    addMatVec(g, ops, n, st->pleEmb, w->pleKey[L].data, st->pleKey, d->pleEmbedDim, d->resN, m);
    addMatVec(g, ops, n, st->pleEmb, w->pleValue[L].data, st->pleVal, d->pleEmbedDim, d->K, m);
    addGroupNorm(g, ops, n, st->pleKey, w->pleNormKey[L], st->pleKeyNorm, d->resN, d->K, m);
    addGroupNorm(g, ops, n, st->resid, w->pleNormQuery[L], st->pleQueryNorm, d->resN, d->K, m);
    {
        buffer bufs[3] = {st->pleKeyNorm, st->pleQueryNorm, st->idxScores};
        int push[2] = {d->K, d->hcCount};
        addOp(ops, n, "PleDot.spv", -1, bufs, 3, push, 2, d->hcCount, m);
    }
    {
        buffer bufs[3] = {st->idxScores, st->pleVal, st->pleGated};
        int push[2] = {d->K, d->hcCount};
        addOp(ops, n, "PleGated.spv", -1, bufs, 3, push, 2, (d->resN + 255) / 256, m);
    }
    addGroupNorm(g, ops, n, st->pleGated, w->pleNormConv[L], st->pleKeyNorm, d->resN, d->K, m);
    {
        buffer bufs[5] = {st->pleKeyNorm, st->pleGated, w->pleConv[L], st->pleConvHist, st->pleOut};
        int push[4] = {m, d->resN, d->pleConvKernel, d->pleConvDilation};
        addOp(ops, n, "PleConv.spv", -1, bufs, 5, push, 4, (d->resN + 255) / 256, 1);
    }
    addAdd2(g, ops, n, st->resid, st->pleOut, m * d->resN);
}

static void buildFinalMix(generator* g, operation* ops, int* n, int m) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    addGroupNorm(g, ops, n, st->resid, w->hcFinal.norm, st->hcNormed, d->resN, d->K, m);
    addHcDown(g, ops, n, st->hcNormed, &w->hcFinal.downInject, st->hcDown, d->resN, d->hcLowrank, m);
    addHcUpAny(g, ops, n, st->hcDown, &w->hcFinal.up, st->hcMix, d->hcLowrank, d->resN, d->hcCount, 0, d->hcLowrank, m);
    addHcMixOnly(g, ops, n, st->hcMix, st->hcNormed, st->hcMixed, d->K, d->hcCount, m);
}

static void buildLayer4(generator* g, operation* ops, int* n, int L, int gemm, int m, int splitAttn, int ctx, int offset, int realM) {
    model_state* st = &g->st;
    const layer* ly = &g->spec->layers[L];
    int dbg = (L == 0 && gemm && getenv("PUMICE_Q4_DUMP") != NULL);
    if (ly->hasPle && getenv("PUMICE_NO_PLE") == NULL) buildPle(g, ops, n, L, m);
    buildHcRead(g, ops, n, &g->w.hcAttn[L], m);
    if (dbg) addCopy(g, ops, n, st->h, st->dbgHc, g->dims->K);
    if (ly->attn.type == ATTENTION_DELTA) {
        buildDelta(g, ops, n, L, gemm, m, realM, st->zeroK);
        if (dbg) {
            addCopy(g, ops, n, st->h, st->dbgDelta, g->dims->K);
            addCopy(g, ops, n, st->qProj, st->dbgQ, g->dims->nQk * g->dims->dim);
        }
    } else {
        buildAttention(g, ops, n, L, gemm, m, splitAttn, ctx, offset, realM, st->zeroK);
    }
    buildHcWrite(g, ops, n, m);
    if (dbg) addCopy(g, ops, n, st->resid, st->dbgResid, g->dims->resN);
    buildHcRead(g, ops, n, &g->w.hcFfn[L], m);
    buildMoe(g, ops, n, L, m, st->zeroK);
    buildHcWrite(g, ops, n, m);
}

static int compileQwen4Group(generator* g, operation* ops, int splitAttn) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    int n = 0;
    buffer gb[4] = {st->tokenIds, g->w.embed, st->embStaged, st->embOut};
    int pg[2] = {g->vocab, d->K};
    addOp(ops, &n, "Embed-Gather.spv", -1, gb, 4, pg, 2, 1, 1);
    addBroadcast(g, ops, &n, st->embOut, st->resid, d->K, d->hcCount, 1);
    for (int L = 0; L < g->layerCount; L++) buildLayer4(g, ops, &n, L, 0, 1, splitAttn, 0, 0, 1);
    buildFinalMix(g, ops, &n, 1);
    buildLmHead(g, ops, &n, &st->hcMixed, 1, 0);
    return n;
}

static int compileQwen4Prefill(generator* g, int m, int offset, int realM) {
    operation* ops = g->prefillOps;
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    int n = 0;
    buffer gb[4] = {st->tokenIds, g->w.embed, st->embStaged, st->embOut};
    int pg[2] = {g->vocab, d->K};
    addOp(ops, &n, "Embed-Gather.spv", -1, gb, 4, pg, 2, m, 1);
    addBroadcast(g, ops, &n, st->embOut, st->resid, d->K, d->hcCount, m);
    for (int L = 0; L < g->layerCount; L++) buildLayer4(g, ops, &n, L, 1, m, 0, offset + m, offset, realM);
    buildFinalMix(g, ops, &n, m);
    return n;
}

static int compileDecodeGroup(generator* g, operation* ops, int splitAttn) {
    if (g->dims->arch == ARCH_QWEN4) return compileQwen4Group(g, ops, splitAttn);
    model_state* st = &g->st;
    int n = 0;

    for (int p = 0; p < DECODE_GROUP; p++) {
        addDecodeEmbedLinearProj(g, ops, &n);

        for (int L = 0; L < g->layerCount; L++) {
            buildLayer(g, ops, &n, L, 0, 1, splitAttn, 0, 0, 1);
        }

        buildLmHead(g, ops, &n, &st->h, 1, p);
    }
    return n;
}

static int compilePrefillHead(generator* g, operation* ops, int m) {
    model_state* st = &g->st;
    model_weights* w = &g->w;
    const model_dims* d = g->dims;
    int n = 0;

    buffer gatherBufs[4];
    gatherBufs[0] = st->tokenIds;
    gatherBufs[1] = w->embed;
    gatherBufs[2] = st->embStaged;
    gatherBufs[3] = st->embOut;
    int pushG[] = {g->vocab, d->K};
    addOp(ops, &n, "Embed-Gather.spv", -1, gatherBufs, 4, pushG, 2, m, 1);

    addLinearProj(g, ops, &n, 0, 1, m, st->embStaged);

    return n;
}

static int compilePrefill(generator* g, int m, int offset, int realM) {
    if (g->dims->arch == ARCH_QWEN4) return compileQwen4Prefill(g, m, offset, realM);
    operation* ops = g->prefillOps;
    int n = compilePrefillHead(g, ops, m);
    for (int L = 0; L < g->layerCount; L++) {
        buildLayer(g, ops, &n, L, 1, m, 0, offset + m, offset, realM);
    }
    return n;
}

static int compileFinal(generator* g) {
    int n = 0;
    buildLmHead(g, g->finalOps, &n, &g->st.lastRow, 0, 0);
    return n;
}

generator* createGenerator(session s, const model_config* spec, const char* weightDir, int verboseWeights) {
    static generator g;
    memset(&g, 0, sizeof(generator));
    g.s = s;
    g.spec = spec;
    g.dims = &spec->dims;
    g.layerCount = spec->dims.layerCount;
    g.eos = spec->dims.eos;
    g.maxCtx = spec->dims.maxCtx;
    g.maxM = spec->dims.prefillChunk;
    setShaderRootDir(spec->shaderDir);
    pipelineSetSpecInt(0, spec->dims.K);
    {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(s.dev.physicalDevice, &mp);
        int64_t deviceLocal = 0;
        for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
            if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) deviceLocal += (int64_t)mp.memoryHeaps[i].size;
        }
        const char* hm = getenv("PUMICE_HOST_MEMORY");
        int forceHost = hm != NULL ? (atoi(hm) != 0) : (deviceLocal < (int64_t)3 * 1024 * 1024 * 1024);
        bufferSetForceHost(forceHost);
        fprintf(stderr, "device: device_local_heaps=%.0f MB -> weights in %s\n",
                (double)deviceLocal / (1024.0 * 1024.0), forceHost ? "host RAM" : "VRAM");
    }
    g.w = createWeights(s, spec, weightDir, verboseWeights);
    if (bufferAllocFailed()) {
        fprintf(stderr, "generator: %s\n", bufferAllocError());
        return NULL;
    }
    g.vocab = g.w.vocab;
    g.st = createState(s, spec, g.maxM, g.vocab, verboseWeights);
    if (bufferAllocFailed()) {
        fprintf(stderr, "generator: %s\n", bufferAllocError());
        return NULL;
    }
    if (spec->dims.arch == ARCH_QWEN4) {
        g.hostTokCap = spec->dims.maxCtx + 8;
        g.hostTok = (uint32_t*)calloc((size_t)g.hostTokCap, sizeof(uint32_t));
    }
    g.groupOpCount = compileDecodeGroup(&g, g.groupOps, 1);
    g.groupOpCountShort = compileDecodeGroup(&g, g.groupOpsShort, 0);
    g.prefillOpCount = compilePrefill(&g, g.maxM, 0, g.maxM);
    g.finalOpCount = compileFinal(&g);
    return &g;
}

void destroyGenerator(generator* g) {
    destroyState(g->s, &g->st);
    destroyWeights(g->s, &g->w);
    if (g->hostTok != NULL) {
        free(g->hostTok);
        g->hostTok = NULL;
    }
}

static void dumpBuffer(generator* g, buffer buf, const char* name, int64_t floats) {
    if (g->dumpDir[0] == '\0') return;
    char path[320];
    snprintf(path, sizeof(path), "%s/%s.bin", g->dumpDir, name);
    float* host = (float*)malloc((size_t)buf.size);
    if (host == NULL) return;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, buf, host);
    FILE* f = fopen(path, "wb");
    if (f != NULL) {
        int64_t avail = (int64_t)buf.size / (int64_t)sizeof(float);
        int64_t n = floats < avail ? floats : avail;
        fwrite(host, sizeof(float), (size_t)n, f);
        fclose(f);
    }
    free(host);
}

static void dumpBufferFp16(generator* g, buffer buf, const char* name, int64_t halves) {
    if (g->dumpDir[0] == '\0') return;
    char path[320];
    snprintf(path, sizeof(path), "%s/%s.bin", g->dumpDir, name);
    uint16_t* host = (uint16_t*)malloc((size_t)buf.size);
    if (host == NULL) return;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, buf, host);
    FILE* f = fopen(path, "wb");
    if (f != NULL) {
        int64_t avail = (int64_t)buf.size / (int64_t)sizeof(uint16_t);
        int64_t n = halves < avail ? halves : avail;
        fwrite(host, sizeof(uint16_t), (size_t)n, f);
        fclose(f);
    }
    free(host);
}

static void dumpBufferU8(generator* g, buffer buf, const char* name, int64_t bytes) {
    if (g->dumpDir[0] == '\0') return;
    char path[320];
    snprintf(path, sizeof(path), "%s/%s.bin", g->dumpDir, name);
    uint8_t* host = (uint8_t*)malloc((size_t)buf.size);
    if (host == NULL) return;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, buf, host);
    FILE* f = fopen(path, "wb");
    if (f != NULL) {
        int64_t avail = (int64_t)buf.size;
        int64_t n = bytes < avail ? bytes : avail;
        fwrite(host, 1, (size_t)n, f);
        fclose(f);
    }
    free(host);
}

typedef struct {
    float logit;
    uint32_t id;
} topp_entry;

static void heapPush(topp_entry* heap, int* n, float logit, uint32_t id) {
    int i = (*n)++;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (heap[p].logit <= logit) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i].logit = logit;
    heap[i].id = id;
}

static void heapReplaceRoot(topp_entry* heap, int n, float logit, uint32_t id) {
    int i = 0;
    for (;;) {
        int l = 2 * i + 1;
        int r = l + 1;
        int m = i;
        float mv = logit;
        if (l < n && heap[l].logit < mv) { m = l; mv = heap[l].logit; }
        if (r < n && heap[r].logit < mv) { m = r; mv = heap[r].logit; }
        if (m == i) break;
        heap[i] = heap[m];
        i = m;
    }
    heap[i].logit = logit;
    heap[i].id = id;
}

static int toppCmp(const void* a, const void* b) {
    const topp_entry* x = (const topp_entry*)a;
    const topp_entry* y = (const topp_entry*)b;
    if (x->logit > y->logit) return -1;
    if (x->logit < y->logit) return 1;
    if (x->id < y->id) return -1;
    if (x->id > y->id) return 1;
    return 0;
}

static int toppFinite(float v) {
    return v > -1e29f && v < 1e29f;
}

static void dumpTopPStep(generator* g) {
    if (g->dumpTopPFile == NULL) return;
    model_state* st = &g->st;
    int vocab = g->vocab;
    float* logits = (float*)malloc(sizeof(float) * (size_t)vocab);
    if (logits == NULL) return;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, st->logits, logits);
    double sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        if (toppFinite(logits[i])) sum += (double)expf(logits[i]);
    }
    topp_entry* heap = (topp_entry*)malloc(sizeof(topp_entry) * TOPP_KEEP);
    if (heap == NULL) {
        free(logits);
        return;
    }
    int n = 0;
    for (uint32_t i = 0; i < (uint32_t)vocab; i++) {
        float lg = logits[i];
        if (!toppFinite(lg)) continue;
        if (n < TOPP_KEEP) {
            heapPush(heap, &n, lg, i);
        } else if (lg > heap[0].logit) {
            heapReplaceRoot(heap, TOPP_KEEP, lg, i);
        }
    }
    qsort(heap, (size_t)n, sizeof(topp_entry), toppCmp);
    uint32_t count = (uint32_t)n;
    double s = sum;
    fwrite(&g->dumpTopPStep, sizeof(uint32_t), 1, g->dumpTopPFile);
    fwrite(&count, sizeof(uint32_t), 1, g->dumpTopPFile);
    for (int i = 0; i < n; i++) {
        fwrite(&heap[i].id, sizeof(uint32_t), 1, g->dumpTopPFile);
        fwrite(&heap[i].logit, sizeof(float), 1, g->dumpTopPFile);
    }
    fwrite(&s, sizeof(double), 1, g->dumpTopPFile);
    fflush(g->dumpTopPFile);
    g->dumpTopPStep++;
    free(heap);
    free(logits);
}

static void executeChunked(session s, operation* ops, int opCount, const char* phase, int token) {
    int done = 0;
    while (done < opCount) {
        int cnt = opCount - done;
        if (cnt > 8) cnt = 8;
        executeRecord(&s, ops + done, cnt);
        executeSubmitNow(&s);
        executeWaitLast(&s);
        logLastFrame(&s, ops + done, cnt, phase, token);
        done += cnt;
    }
}

static void dumpHiddenStates(generator* g, int cur, int done) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    char path[320];
    snprintf(path, sizeof(path), "%s/hidden_%d_%d_%d.f32", g->dumpHiddenDir, g->dumpHiddenReq, done, cur);
    FILE* f = fopen(path, "wb");
    if (f == NULL) return;
    float* host = (float*)malloc(sizeof(float) * (size_t)g->maxM * d->K);
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, st->h, host);
    fwrite(host, sizeof(float) * d->K, cur, f);
    free(host);
    fclose(f);
}

static void q4Stats(generator* g, buffer b, const char* label, int64_t count) {
    if (getenv("PUMICE_Q4_STATS") == NULL) return;
    float* h = (float*)malloc((size_t)b.size);
    if (h == NULL) return;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, b, h);
    double mn = 1e30, mx = -1e30, sum = 0.0;
    int64_t nan = 0;
    for (int64_t i = 0; i < count; i++) {
        float v = h[i];
        if (v != v) { nan++; continue; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
    }
    fprintf(stderr, "[q4stats] %-16s n=%lld min=%.4f max=%.4f mean=%.4f nan=%lld\n",
            label, (long long)count, mn, mx, sum / (double)(count - nan + 1), (long long)nan);
    free(h);
}

static void q4Write(generator* g, buffer b, const char* path, int64_t count) {
    if (getenv("PUMICE_Q4_DUMP") == NULL) return;
    float* h = (float*)malloc((size_t)b.size);
    if (h == NULL) return;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, b, h);
    FILE* f = fopen(path, "wb");
    if (f != NULL) {
        fwrite(h, sizeof(float), (size_t)count, f);
        fclose(f);
    }
    free(h);
}

static void qwen4PleEmb(generator* g, int startPos, int count) {
    const model_dims* d = g->dims;
    if (!d->hasEngram || g->w.engram.f == NULL || g->hostTok == NULL) return;
    if (startPos + count > g->hostTokCap) count = g->hostTokCap - startPos;
    if (count <= 0) return;
    int heads = d->pleHeads;
    int hd = d->pleHeadDim;
    int64_t* rows = (int64_t*)malloc(sizeof(int64_t) * (size_t)heads);
    float* emb = (float*)malloc(sizeof(float) * (size_t)heads * hd);
    float* dst = (float*)g->st.pleEmb.mappedMemory;
    if (rows == NULL || emb == NULL || dst == NULL) {
        free(rows);
        free(emb);
        return;
    }
    uint32_t eos = (uint32_t)(d->pleEos > 0 ? d->pleEos : g->eos);
    for (int mi = 0; mi < count; mi++) {
        int pos = startPos + mi;
        int lastEos = -1;
        for (int q = pos; q >= 0 && q >= pos - 8; q--) {
            if (g->hostTok[q] == eos) { lastEos = q; break; }
        }
        int hidx = 0;
        for (int ng = 2; ng <= d->pleNgram; ng++) {
            for (int j = 0; j < d->pleHeadsPerNgram; j++) {
                uint64_t mixed = 0;
                for (int s = 0; s < ng; s++) {
                    int src = pos - s;
                    uint32_t tok = (src >= 0 && src > lastEos) ? g->hostTok[src] : eos;
                    uint64_t term = (uint64_t)tok * (uint64_t)d->pleLayerMul[s];
                    mixed = (s == 0) ? term : (mixed ^ term);
                }
                int64_t id = (int64_t)(mixed % (uint64_t)d->pleHeadVocabSize[hidx]) + d->pleHeadOffset[hidx];
                rows[hidx] = id;
                hidx++;
            }
        }
        engramReadRowsParallel(&g->w.engram, rows, heads, emb, 4);
        for (int k = 0; k < d->pleEmbedDim; k++) dst[(size_t)mi * d->pleEmbedDim + k] = emb[k];
    }
    free(rows);
    free(emb);
}

uint32_t runPrefill(generator* g, const uint32_t* tokens, int nTokens) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    int m = g->maxM;

    if (nTokens <= 0) return 0;
    int start = (int)g->nextPos;
    int end = start + nTokens;
    int finalAligned = end - (end % KV_BLOCK_TOKENS);
    int priorAligned = (finalAligned == end && end >= 2 * KV_BLOCK_TOKENS)
                           ? end - KV_BLOCK_TOKENS
                           : finalAligned;
    int done = start;
    int lastCur = 0;
    while (done < end) {
        int cur = end - done;
        if (cur > m) cur = m;
        if (g->boundaryHook != NULL && g->boundaryInterval > 0) {
            int stop = end;
            int next = ((done / g->boundaryInterval) + 1) * g->boundaryInterval;
            if (next < stop) stop = next;
            if (priorAligned > done && priorAligned < stop) stop = priorAligned;
            if (finalAligned > done && finalAligned < stop) stop = finalAligned;
            if (done + cur > stop) cur = stop - done;
        }
        int padded = (cur + 15) & ~15;
        memcpy(st->tokenIds.mappedMemory, tokens + (done - start), sizeof(uint32_t) * cur);
        for (int i = cur; i < padded; i++) ((uint32_t*)st->tokenIds.mappedMemory)[i] = 0;
        if (d->arch == ARCH_QWEN4 && d->hasEngram && g->hostTok != NULL) {
            memcpy(g->hostTok + done, tokens + (done - start), sizeof(uint32_t) * cur);
            qwen4PleEmb(g, done, cur);
            float* ple = (float*)st->pleEmb.mappedMemory;
            if (ple != NULL) {
                for (int i = cur; i < padded; i++) {
                    memset(ple + (size_t)i * d->pleEmbedDim, 0, sizeof(float) * d->pleEmbedDim);
                }
            }
        }

        if (g->dumpLayers > 0) {
            int headCount = compilePrefillHead(g, g->prefillOps, padded);
            executeChunked(g->s, g->prefillOps, headCount, "prefill", (int)(g->nextPos + done));
            dumpBuffer(g, st->embOut, "layer_00_embed", (int64_t)padded * d->K);
            for (int L = 0; L < g->layerCount && L < g->dumpLayers; L++) {
                const layer* ly = &g->spec->layers[L];
                int n = 0;
                if (ly->attn.type == ATTENTION_FULL || ly->attn.type == ATTENTION_SPARSE) {
                    buildAttention(g, g->prefillOps, &n, L, 1, padded, 0, done + padded, done, cur, st->h);
                } else if (ly->attn.type == ATTENTION_DELTA) {
                    buildDelta(g, g->prefillOps, &n, L, 1, padded, cur, st->h);
                }
                executeChunked(g->s, g->prefillOps, n, "prefill", (int)(g->nextPos + done));
                char name[64];
                snprintf(name, sizeof(name), "layer_%02d_hattn", L + 1);
                dumpBuffer(g, st->h, name, (int64_t)padded * d->K);

                int nf = 0;
                if (ly->ffn.type == FFN_SWIGLU) {
                    buildFfn(g, g->prefillOps, &nf, L, 1, padded, st->h);
                } else if (ly->ffn.type == FFN_MOE) {
                    buildMoe(g, g->prefillOps, &nf, L, padded, st->h);
                }
                executeChunked(g->s, g->prefillOps, nf, "prefill", (int)(g->nextPos + done));
                if (ly->ffn.type == FFN_MOE && st->moeIds.buffer != VK_NULL_HANDLE) {
                    int moeSlots = d->expertsPerTok + 1;
                    snprintf(name, sizeof(name), "layer_%02d_moeXn", L + 1);
                    dumpBuffer(g, st->moeXn, name, (int64_t)padded * d->K);
                    snprintf(name, sizeof(name), "layer_%02d_moeIds", L + 1);
                    dumpBuffer(g, st->moeIds, name, (int64_t)padded * moeSlots);
                    snprintf(name, sizeof(name), "layer_%02d_moeW", L + 1);
                    dumpBuffer(g, st->moeWeights, name, (int64_t)padded * moeSlots);
                    snprintf(name, sizeof(name), "layer_%02d_moeSw", L + 1);
                    dumpBuffer(g, st->moeSharedW, name, padded);
                    snprintf(name, sizeof(name), "layer_%02d_moeH", L + 1);
                    dumpBuffer(g, st->moeH, name, (int64_t)padded * moeSlots * d->moeI);
                    snprintf(name, sizeof(name), "layer_%02d_moeP", L + 1);
                    dumpBuffer(g, st->moeP, name, (int64_t)padded * moeSlots * d->K);
                }
                snprintf(name, sizeof(name), "layer_%02d_h", L + 1);
                dumpBuffer(g, st->h, name, (int64_t)padded * d->K);
                if (g->spec->layers[L].attn.type == ATTENTION_FULL) {
                    snprintf(name, sizeof(name), "layer_%02d_qkvRaw", L + 1);
                    dumpBuffer(g, st->qkvRaw, name, (int64_t)padded * d->qkvN);
                    snprintf(name, sizeof(name), "layer_%02d_qOut", L + 1);
                    dumpBuffer(g, st->qOut, name, (int64_t)padded * d->qOff);
                    snprintf(name, sizeof(name), "layer_%02d_attnOut", L + 1);
                    dumpBuffer(g, st->attnOut, name, (int64_t)padded * d->qOff);
                    snprintf(name, sizeof(name), "layer_%02d_gAttn", L + 1);
                    dumpBuffer(g, st->gAttn, name, (int64_t)padded * d->qOff);
                    snprintf(name, sizeof(name), "layer_%02d_scores", L + 1);
                    dumpBufferFp16(g, st->attScores, name, (int64_t)d->kvHeads * padded * d->maxCtx);
                    snprintf(name, sizeof(name), "layer_%02d_smSum", L + 1);
                    dumpBuffer(g, st->smSum, name, (int64_t)d->kvHeads * padded);
                    QuantType aq = g->spec->layers[L].attn.q;
                    if (aq == QUANT_FP16) {
                        snprintf(name, sizeof(name), "layer_%02d_kCache", L + 1);
                        dumpBufferFp16(g, st->kCache[L], name, (int64_t)(done + padded) * d->kvRows);
                        snprintf(name, sizeof(name), "layer_%02d_vCache", L + 1);
                        dumpBufferFp16(g, st->vCache[L], name, (int64_t)(done + padded) * d->kvRows);
                    } else {
                        int64_t nt = (int64_t)(done + padded);
                        snprintf(name, sizeof(name), "layer_%02d_kCacheU8", L + 1);
                        dumpBufferU8(g, st->kCache[L], name, nt * d->kvRows);
                        snprintf(name, sizeof(name), "layer_%02d_vCacheU8", L + 1);
                        dumpBufferU8(g, st->vCache[L], name, nt * d->kvRows);
                        snprintf(name, sizeof(name), "layer_%02d_kScale", L + 1);
                        dumpBuffer(g, st->kScale[L], name, (int64_t)d->kvHeads * d->maxCtx);
                        snprintf(name, sizeof(name), "layer_%02d_kZero", L + 1);
                        dumpBuffer(g, st->kZero[L], name, (int64_t)d->kvHeads * d->maxCtx);
                        snprintf(name, sizeof(name), "layer_%02d_vScale", L + 1);
                        dumpBuffer(g, st->vScale[L], name, (int64_t)d->kvHeads * d->maxCtx);
                        snprintf(name, sizeof(name), "layer_%02d_vZero", L + 1);
                        dumpBuffer(g, st->vZero[L], name, (int64_t)d->kvHeads * d->maxCtx);
                    }
                }
                snprintf(name, sizeof(name), "layer_%02d_act", L + 1);
                dumpBuffer(g, st->act, name, (int64_t)padded * d->ffnN);
                snprintf(name, sizeof(name), "layer_%02d_gAct", L + 1);
                dumpBuffer(g, st->gAct, name, (int64_t)padded * d->ffnN);
                snprintf(name, sizeof(name), "layer_%02d_uAct", L + 1);
                dumpBuffer(g, st->uAct, name, (int64_t)padded * d->ffnN);
                snprintf(name, sizeof(name), "layer_%02d_invRms", L + 1);
                dumpBuffer(g, st->invRms, name, (int64_t)padded);
                if (g->spec->layers[L].attn.type == ATTENTION_DELTA) {
                    snprintf(name, sizeof(name), "layer_%02d_yGated", L + 1);
                    dumpBuffer(g, st->yGated, name, (int64_t)padded * d->K);
                }
            }
            for (int L = g->dumpLayers; L < g->layerCount; L++) {
                int n = 0;
                buildLayer(g, g->prefillOps, &n, L, 1, padded, 0, done + padded, done, cur);
                executeChunked(g->s, g->prefillOps, n, "prefill", (int)(g->nextPos + done));
            }
        } else {
            g->prefillOpCount = compilePrefill(g, padded, done, cur);
            executeChunked(g->s, g->prefillOps, g->prefillOpCount, "prefill", (int)(g->nextPos + done));
        }
        if (g->dumpHiddenDir[0] != '\0') {
            dumpHiddenStates(g, cur, done);
        }
        done += cur;
        lastCur = cur;
        if (g->boundaryHook != NULL && g->boundaryInterval > 0 &&
            ((done % g->boundaryInterval) == 0 || done == priorAligned || done == finalAligned)) {
            g->boundaryHook(g->boundaryHookCtx, done);
        }
    }

    float* hCpu = (float*)malloc(sizeof(float) * m * d->K);
    buffer lastSrc = (d->arch == ARCH_QWEN4) ? st->hcMixed : st->h;
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, lastSrc, hCpu);
    memcpy(st->lastRow.mappedMemory, hCpu + (lastCur - 1) * d->K, sizeof(float) * d->K);
    free(hCpu);

    stateSetPosition(g->s, &g->st, g->nextPos + (uint32_t)nTokens);

    if (g->skipFinal) {
        g->nextPos += (uint32_t)nTokens;
        return 0;
    }

    if (g->dumpTopPFile != NULL && g->finalOpCount >= 2) {
        executeRecord(&g->s, g->finalOps, g->finalOpCount - 1);
        executeSubmitNow(&g->s);
        executeWaitLast(&g->s);
        dumpTopPStep(g);
        executeRecord(&g->s, g->finalOps + g->finalOpCount - 1, 1);
        executeSubmitNow(&g->s);
        executeWaitLast(&g->s);
    } else {
        executeLogged(g->s, g->finalOps, g->finalOpCount, "prefill", (int)g->nextPos);
    }

    g->nextPos += (uint32_t)nTokens;

    uint32_t results[4] = {0};
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, st->result, results);
    return results[0];
}

void generatorRequestStop(generator* g) {
    if (g != NULL) g->stop = 1;
}

int generatorFinishReason(const generator* g) {
    return g != NULL ? g->finishReason : 0;
}

static void qwen4GenerateTokens(generator* g, const uint32_t* prompt, int nPrompt, int maxNewTokens, void (*emit)(uint32_t token, void* ctx), void* ctx) {
    g->stop = 0;
    g->skipFinal = 0;
    g->finishReason = 1;
    int used = (int)g->nextPos + nPrompt;
    if (used >= g->maxCtx) {
        fprintf(stderr, "prompt length %d exceeds max ctx %d\n", used, g->maxCtx);
        return;
    }
    uint32_t token = runPrefill(g, prompt, nPrompt);
    q4Write(g, g->st.embOut, "C:/Users/hazel/AppData/Local/Temp/opencode/q4_emb.bin", g->dims->K);
    q4Write(g, g->st.dbgHc, "C:/Users/hazel/AppData/Local/Temp/opencode/q4_hc.bin", g->dims->K);
    q4Write(g, g->st.dbgDelta, "C:/Users/hazel/AppData/Local/Temp/opencode/q4_delta.bin", g->dims->K);
    q4Write(g, g->st.dbgQ, "C:/Users/hazel/AppData/Local/Temp/opencode/q4_q.bin", g->dims->nQk * g->dims->dim);
    q4Write(g, g->st.dbgResid, "C:/Users/hazel/AppData/Local/Temp/opencode/q4_resid.bin", g->dims->resN);

    q4Stats(g, g->st.embOut, "embOut", g->dims->K);
    q4Stats(g, g->st.resid, "resid", g->dims->resN);
    q4Stats(g, g->st.hcMixed, "hcMixed", g->dims->K);
    q4Stats(g, g->st.lastRow, "lastRow", g->dims->K);
    emit(token, ctx);
    if (token == (uint32_t)g->eos) {
        g->finishReason = 0;
        return;
    }
    int count = 1;
    while (count < maxNewTokens && !g->stop) {
        int pos = (int)g->nextPos;
        if (pos >= g->maxCtx) break;
        if (g->hostTok != NULL) g->hostTok[pos] = token;
        qwen4PleEmb(g, pos, 1);
        ((uint32_t*)g->st.tokenIds.mappedMemory)[0] = token;
        executeRecord(&g->s, g->groupOps, g->groupOpCount);
        executeSubmitNow(&g->s);
        executeWaitLast(&g->s);
        logLastFrame(&g->s, g->groupOps, g->groupOpCount, "decode", pos);
        uint32_t picks[DECODE_GROUP] = {0};
        readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.result, picks);
        token = picks[0];
        emit(token, ctx);
        count++;
        g->nextPos++;
        if (token == (uint32_t)g->eos) {
            g->finishReason = 0;
            break;
        }
    }
}

void generateTokens(generator* g, const uint32_t* prompt, int nPrompt, int maxNewTokens, void (*emit)(uint32_t token, void* ctx), void* ctx) {
    if (g->dims->arch == ARCH_QWEN4) {
        qwen4GenerateTokens(g, prompt, nPrompt, maxNewTokens, emit, ctx);
        return;
    }
    g->stop = 0;
    g->skipFinal = 0;
    g->finishReason = 1;
    int used = (int)g->nextPos + nPrompt;
    if (used >= g->maxCtx) {
        fprintf(stderr, "prompt length %d exceeds max ctx %d\n", used, g->maxCtx);
        return;
    }
    int limit = g->maxCtx - used;
    if (limit < 1) limit = 1;
    if (maxNewTokens > limit) maxNewTokens = limit;

    uint32_t token = runPrefill(g, prompt, nPrompt);
    int count = 1;
    emit(token, ctx);
    if (token == (uint32_t)g->eos) {
        g->finishReason = 0;
        return;
    }
    if (maxNewTokens <= 1) {
        return;
    }

    if (g->dumpTopPFile != NULL) {
        ((uint32_t*)g->st.tokenIds.mappedMemory)[0] = token;
        for (int i = 1; i < maxNewTokens; i++) {
            int split = (int)(g->nextPos >= ATT_SPLIT_THRESHOLD);
            operation* ops = split ? g->groupOps : g->groupOpsShort;
            int pt = (split ? g->groupOpCount : g->groupOpCountShort) / DECODE_GROUP;
            executeRecord(&g->s, ops, pt - 1);
            executeSubmitNow(&g->s);
            executeWaitLast(&g->s);
            dumpTopPStep(g);
            executeRecord(&g->s, ops + pt - 1, 1);
            executeSubmitNow(&g->s);
            executeWaitLast(&g->s);
            uint32_t picks[DECODE_GROUP];
            readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.result, picks);
            token = picks[0];
            emit(token, ctx);
            count++;
            g->nextPos++;
            if (token == (uint32_t)g->eos) {
                g->finishReason = 0;
                break;
            }
        }
        return;
    }

    int decodeTokens = maxNewTokens - 1;
    int fullGroups = decodeTokens / DECODE_GROUP;
    int rem = decodeTokens % DECODE_GROUP;

    int curSplit = (int)(g->nextPos >= ATT_SPLIT_THRESHOLD);
    operation* curOps = curSplit ? g->groupOps : g->groupOpsShort;
    int curCount = curSplit ? g->groupOpCount : g->groupOpCountShort;

    ((uint32_t*)g->st.tokenIds.mappedMemory)[0] = token;
    int dumpFirst = (g->dumpDir[0] != '\0');
    executeRecord(&g->s, curOps, dumpFirst ? curCount / DECODE_GROUP : curCount);
    executeSubmitNow(&g->s);
    if (dumpFirst) {
        executeWaitLast(&g->s);
        int passOps = curCount / DECODE_GROUP;
        int done = 0;
        int lastLayer = -2;
        while (done < passOps) {
            int seg = 1;
            while (done + seg < passOps && curOps[done + seg].layer == curOps[done].layer) seg++;
            executeRecord(&g->s, curOps + done, seg);
            executeSubmitNow(&g->s);
            executeWaitLast(&g->s);
            int layer = curOps[done].layer;
            if (layer != lastLayer) {
                char name[64];
                snprintf(name, sizeof(name), "decL%03d_h", layer + 1);
                dumpBuffer(g, g->st.h, name, g->dims->K);
                lastLayer = layer;
            }
            done += seg;
        }
        dumpBuffer(g, g->st.embOut, "decode_emb", g->dims->K);
        executeRecord(&g->s, curOps + passOps, curCount - passOps);
        executeSubmitNow(&g->s);
    }

    int eos = 0;
    int units = fullGroups + (rem > 0 ? 1 : 0);
    double prevDelay = FIRST_TOKEN_DELAY_MS;
    for (int u = 0; u < units && !eos && !g->stop; u++) {
        int cur = (u == fullGroups) ? rem : DECODE_GROUP;
        int next = ((rem > 0) && (u + 1 == fullGroups)) ? rem : DECODE_GROUP;

        int nextSplit = (int)((g->nextPos + cur) >= ATT_SPLIT_THRESHOLD);
        operation* nextOps = nextSplit ? g->groupOps : g->groupOpsShort;
        int nextCount = nextSplit ? g->groupOpCount : g->groupOpCountShort;

        uint32_t tokens[DECODE_GROUP];
        double t0 = nowMs();
        executeRecord(&g->s, nextOps, next * (nextCount / DECODE_GROUP));
        executeWaitLast(&g->s);
        logLastFrame(&g->s, curOps, cur * (curCount / DECODE_GROUP), "decode", (int)g->nextPos);
        readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.result, tokens);
        double t1 = nowMs();
        if (isTimingEnabled()) {
            fprintf(stderr, "[decode][tok=%5d] group=%d  %7.3f ms/tok\n", (int)g->nextPos, cur, (t1 - t0) / (double)cur);
        }
        ((uint32_t*)g->st.tokenIds.mappedMemory)[0] = tokens[cur - 1];
        executeSubmitNow(&g->s);
        g->nextPos += cur;

        for (int j = 0; j < cur && count < maxNewTokens; j++) {
            emit(tokens[j], ctx);
            count++;
            if (tokens[j] == (uint32_t)g->eos) {
                eos = 1;
                break;
            }
            if (g->stop) break;
            sleepMs(prevDelay);
        }

        prevDelay = (t1 - t0) / (double)cur;

        curSplit = nextSplit;
        curOps = nextOps;
        curCount = nextCount;
    }
    if (eos || g->stop) g->finishReason = 0;
    executeWaitLast(&g->s);
}

void generateScore(generator* g, const uint32_t* ids, size_t idCount, int prefillN, int decodeN, int chunks,
                   void (*progress)(void* ctx, int done, int total, int chunkTokens, int chunkTotal,
                                    double lossSum, long long count),
                   void* ctx, double* outLoss, long long* outCount) {
    g->stop = 0;
    g->skipFinal = 1;
    double lossSum = 0.0;
    long long count = 0;
    int scored = 0;
    int limit = g->maxCtx - prefillN;
    if (limit > decodeN) limit = decodeN;
    if (prefillN > 0 && limit > 0 && idCount > (size_t)(limit + 1)) {
        int maxChunks = (int)((idCount - (size_t)limit - 1) / (size_t)prefillN);
        if (chunks > maxChunks) chunks = maxChunks;
    } else {
        chunks = 0;
    }

    for (int k = 0; k < chunks && !g->stop && prefillN > 0 && limit > 0; k++) {
        int s = k * prefillN;
        int chunkTotal = limit + (k == 0 ? 1 : 0);
        if (progress != NULL) progress(ctx, scored, chunks, 0, chunkTotal, lossSum, count);
        resetGenerator(g);
        runPrefill(g, ids + s, prefillN);

        uint32_t* tokenIds = (uint32_t*)g->st.tokenIds.mappedMemory;
        tokenIds[1] = ids[s + prefillN];

        if (k == 0) {
            executeLogged(g->s, g->finalOps, g->finalOpCount, "score", 0);
            uint32_t bits[DECODE_GROUP] = {0};
            readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.result, bits);
            float loss = 0.0f;
            memcpy(&loss, &bits[0], sizeof(float));
            lossSum += (double)loss;
            count++;
            if (progress != NULL) progress(ctx, scored, chunks, 1, chunkTotal, lossSum, count);
        }
        tokenIds[0] = ids[s + prefillN];

        int j = 0;
        while (j < limit && !g->stop) {
            int cur = limit - j;
            if (cur > DECODE_GROUP) cur = DECODE_GROUP;
            for (int p = 0; p < cur; p++) tokenIds[1 + p] = ids[s + prefillN + j + 1 + p];

            int split = (int)(g->nextPos >= ATT_SPLIT_THRESHOLD);
            operation* ops = split ? g->groupOps : g->groupOpsShort;
            int opsPerPass = (split ? g->groupOpCount : g->groupOpCountShort) / DECODE_GROUP;
            executeRecord(&g->s, ops, cur * opsPerPass);
            executeSubmitNow(&g->s);
            executeWaitLast(&g->s);

            uint32_t bits[DECODE_GROUP] = {0};
            readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.result, bits);
            for (int p = 0; p < cur; p++) {
                float loss = 0.0f;
                memcpy(&loss, &bits[p], sizeof(float));
                lossSum += (double)loss;
                count++;
            }

            g->nextPos += (uint32_t)cur;
            j += cur;
            if (progress != NULL && (j & 31) == 0)
                progress(ctx, scored, chunks, j + (k == 0 ? 1 : 0), chunkTotal, lossSum, count);
        }

        scored++;
        if (progress != NULL) progress(ctx, scored, chunks, chunkTotal, chunkTotal, lossSum, count);
    }

    g->skipFinal = 0;
    if (outLoss != NULL) *outLoss = lossSum;
    if (outCount != NULL) *outCount = count;
}

void resetGenerator(generator* g) {
    int count = 0;
    buffer* states = (buffer*)malloc(sizeof(buffer) * (g->layerCount * 2 + 1));
    for (int L = 0; L < g->layerCount; L++) {
        if (g->spec->layers[L].attn.type == ATTENTION_DELTA) {
            states[count++] = g->st.stateS[L];
            states[count++] = g->st.convHist[L];
        }
    }
    states[count++] = g->st.sampleHistory;
    for (int i = 0; i < count; i++) clearStaging(g->s.dev.device, &states[i]);
    createTransferAndCopy(g->s.dev.device, g->s.dev.queue, states, count);
    free(states);
    g->nextPos = 0;
}

static int kvDispatch(int elements) {
    return (elements + 255) / 256;
}

void generatorKvUnstripe(generator* g, kvcache* kv, buffer src, const int* blockIndices, const int* slots, int count) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    int n = 0;
    for (int i = 0; i < count; ) {
        int run = 1;
        while (i + run < count && slots[i + run] == slots[i] + run &&
               blockIndices[i + run] == blockIndices[i] + run) run++;
        int64_t slot0 = slots[i];
        int tokBase = blockIndices[i] * KV_BLOCK_TOKENS;
        for (int f = 0; f < kv->fullCount; f++) {
            kv_layer_layout* ly = &kv->layout[f];
            int L = ly->layer;
            int elem = ly->quantized ? 1 : 2;
            buffer kBufs[2] = {src, st->kCache[L]};
            int pushK[8] = {(int)(slot0 * kv->slotBytes + ly->kOff), (int)kv->slotBytes,
                            tokBase, d->kvRows, run, d->maxCtx, elem, 0};
            addOp(g->prefillOps, &n, "KV-Unstripe.spv", L, kBufs, 2, pushK, 8,
                  kvDispatch(run * d->kvRows * KV_BLOCK_TOKENS), 1);
            buffer vBufs[2] = {src, st->vCache[L]};
            int pushV[8] = {(int)(slot0 * kv->slotBytes + ly->vOff), (int)kv->slotBytes,
                            tokBase, d->kvRows, run, d->kvRows, elem, 1};
            addOp(g->prefillOps, &n, "KV-Unstripe.spv", L, vBufs, 2, pushV, 8,
                  kvDispatch(run * d->kvRows * KV_BLOCK_TOKENS), 1);
            if (ly->quantized) {
                int64_t offs[4] = {ly->kScaleOff, ly->kZeroOff, ly->vScaleOff, ly->vZeroOff};
                buffer* dsts[4] = {&st->kScale[L], &st->kZero[L], &st->vScale[L], &st->vZero[L]};
                for (int r = 0; r < 4; r++) {
                    buffer b[2] = {src, *dsts[r]};
                    int push[8] = {(int)(slot0 * kv->slotBytes + offs[r]), (int)kv->slotBytes,
                                   tokBase, d->kvHeads, run, d->maxCtx, 4, 0};
                    addOp(g->prefillOps, &n, "KV-Unstripe.spv", L, b, 2, push, 8,
                          kvDispatch(run * d->kvHeads * KV_BLOCK_TOKENS), 1);
                }
            }
        }
        i += run;
    }
    executeLogged(g->s, g->prefillOps, n, "restore", 0);
}

int generatorKvRestoreCold(generator* g, kvcache* kv, const kv_restore_block* blocks, int count) {
    int cap = kv->stageSlots;
    int* bi = (int*)malloc(sizeof(int) * (size_t)cap);
    int* si = (int*)malloc(sizeof(int) * (size_t)cap);
    int n = 0;
    for (int i = 0; i < count; i++) {
        if (blocks[i].source != 1) continue;
        if (!kvColdLoad(kv, blocks[i].key, n)) {
            free(bi);
            free(si);
            return 0;
        }
        bi[n] = i;
        si[n] = n;
        n++;
        if (n == cap) {
            generatorKvUnstripe(g, kv, kv->stage, bi, si, n);
            for (int k = 0; k < n; k++) kvAdmit(kv, blocks[bi[k]].key, k);
            n = 0;
        }
    }
    if (n > 0) {
        generatorKvUnstripe(g, kv, kv->stage, bi, si, n);
        for (int k = 0; k < n; k++) kvAdmit(kv, blocks[bi[k]].key, k);
    }
    free(bi);
    free(si);
    return 1;
}

void generatorKvRestripe(generator* g, kvcache* kv, const int* blockIndices, const int* slots, int count) {
    model_state* st = &g->st;
    const model_dims* d = g->dims;
    int n = 0;
    for (int i = 0; i < count; ) {
        int run = 1;
        while (i + run < count && slots[i + run] == slots[i] + run &&
               blockIndices[i + run] == blockIndices[i] + run) run++;
        int64_t slot0 = slots[i];
        int tokBase = blockIndices[i] * KV_BLOCK_TOKENS;
        for (int f = 0; f < kv->fullCount; f++) {
            kv_layer_layout* ly = &kv->layout[f];
            int L = ly->layer;
            int elem = ly->quantized ? 1 : 2;
            buffer kBufs[2] = {st->kCache[L], kv->pool};
            int pushK[8] = {d->maxCtx, tokBase, d->kvRows, run,
                            (int)(slot0 * kv->slotBytes + ly->kOff), (int)kv->slotBytes, elem, 0};
            addOp(g->prefillOps, &n, "KV-Restripe.spv", L, kBufs, 2, pushK, 8,
                  kvDispatch(run * d->kvRows * KV_BLOCK_TOKENS), 1);
            buffer vBufs[2] = {st->vCache[L], kv->pool};
            int pushV[8] = {d->kvRows, tokBase, d->kvRows, run,
                            (int)(slot0 * kv->slotBytes + ly->vOff), (int)kv->slotBytes, elem, 1};
            addOp(g->prefillOps, &n, "KV-Restripe.spv", L, vBufs, 2, pushV, 8,
                  kvDispatch(run * d->kvRows * KV_BLOCK_TOKENS), 1);
            if (ly->quantized) {
                int64_t offs[4] = {ly->kScaleOff, ly->kZeroOff, ly->vScaleOff, ly->vZeroOff};
                buffer* srcs[4] = {&st->kScale[L], &st->kZero[L], &st->vScale[L], &st->vZero[L]};
                for (int r = 0; r < 4; r++) {
                    buffer b[2] = {*srcs[r], kv->pool};
                    int push[8] = {d->maxCtx, tokBase, d->kvHeads, run,
                                   (int)(slot0 * kv->slotBytes + offs[r]), (int)kv->slotBytes, 4, 0};
                    addOp(g->prefillOps, &n, "KV-Restripe.spv", L, b, 2, push, 8,
                          kvDispatch(run * d->kvHeads * KV_BLOCK_TOKENS), 1);
                }
            }
        }
        i += run;
    }
    executeLogged(g->s, g->prefillOps, n, "flush", 0);
}

void generatorReadGdn(generator* g, kvcache* kv, void* out) {
    const model_dims* d = g->dims;
    int64_t stateSFloats = (int64_t)d->nV * d->dim * d->dim;
    int64_t convFloats = (int64_t)d->convHist * d->zqkvN;
    float* tmp = (float*)malloc(sizeof(float) * (size_t)stateSFloats);
    uint8_t* p = (uint8_t*)out;
    for (int k = 0; k < kv->deltaCount; k++) {
        int L = kv->deltaLayers[k];
        readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.stateS[L], tmp);
        uint16_t* dst = (uint16_t*)p;
        for (int64_t i = 0; i < stateSFloats; i++) dst[i] = float_to_fp16(tmp[i]);
        p += stateSFloats * 2;
        readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.convHist[L], p);
        p += convFloats * 4;
    }
    free(tmp);
}

void generatorWriteGdn(generator* g, kvcache* kv, const void* in) {
    const model_dims* d = g->dims;
    int64_t stateSFloats = (int64_t)d->nV * d->dim * d->dim;
    int64_t convFloats = (int64_t)d->convHist * d->zqkvN;
    float* tmp = (float*)malloc(sizeof(float) * (size_t)stateSFloats);
    const uint8_t* p = (const uint8_t*)in;
    buffer bufs[2 * MODEL_MAX_LAYERS];
    int count = 0;
    for (int k = 0; k < kv->deltaCount; k++) {
        int L = kv->deltaLayers[k];
        const uint16_t* src = (const uint16_t*)p;
        for (int64_t i = 0; i < stateSFloats; i++) tmp[i] = fp16_to_float(src[i]);
        writeStaging(g->s.dev.device, &g->st.stateS[L], tmp, stateSFloats * 4);
        p += stateSFloats * 2;
        writeStaging(g->s.dev.device, &g->st.convHist[L], p, convFloats * 4);
        p += convFloats * 4;
        bufs[count++] = g->st.stateS[L];
        bufs[count++] = g->st.convHist[L];
    }
    createTransferAndCopy(g->s.dev.device, g->s.dev.queue, bufs, count);
    free(tmp);
}

void generatorSetSampling(generator* g, const sample_params* p, uint32_t seed) {
    if (g->st.sampleParams.mappedMemory != NULL) {
        memcpy(g->st.sampleParams.mappedMemory, p, sizeof(sample_params));
    }
    if (g->st.sampleRng.mappedMemory != NULL) {
        *(uint32_t*)g->st.sampleRng.mappedMemory = seed;
    }
    int sampling = (p->temperature > 0.0f) ? 1 : 0;
    if (g->dumpTopPFile != NULL && !sampling) {
        sample_params sp = *p;
        sp.temperature = 1e-9f;
        memcpy(g->st.sampleParams.mappedMemory, &sp, sizeof(sample_params));
        sampling = 1;
    }
    if (g->sampling == sampling) return;
    g->sampling = sampling;
    g->groupOpCount = compileDecodeGroup(g, g->groupOps, 1);
    g->groupOpCountShort = compileDecodeGroup(g, g->groupOpsShort, 0);
    g->finalOpCount = compileFinal(g);
}

void generatorSetScoring(generator* g, int enabled) {
    int mode = enabled ? 2 : 0;
    if (g->sampling == mode) return;
    g->sampling = mode;
    g->groupOpCount = compileDecodeGroup(g, g->groupOps, 1);
    g->groupOpCountShort = compileDecodeGroup(g, g->groupOpsShort, 0);
    g->finalOpCount = compileFinal(g);
}

void generatorSetDumpDir(generator* g, const char* dir) {
    if (dir == NULL) {
        g->dumpDir[0] = '\0';
        return;
    }
    snprintf(g->dumpDir, sizeof(g->dumpDir), "%s", dir);
}

void generatorSetDumpHidden(generator* g, const char* dir, int reqIdx) {
    if (dir == NULL) {
        g->dumpHiddenDir[0] = '\0';
        return;
    }
    snprintf(g->dumpHiddenDir, sizeof(g->dumpHiddenDir), "%s", dir);
    g->dumpHiddenReq = reqIdx;
}

void generatorSetDumpTopP(generator* g, const char* path) {
    if (g->dumpTopPFile != NULL) {
        fclose(g->dumpTopPFile);
        g->dumpTopPFile = NULL;
    }
    if (path == NULL || path[0] == '\0') {
        g->dumpTopPPath[0] = '\0';
        return;
    }
    snprintf(g->dumpTopPPath, sizeof(g->dumpTopPPath), "%s", path);
    g->dumpTopPFile = fopen(g->dumpTopPPath, "ab");
    if (g->dumpTopPFile == NULL) {
        fprintf(stderr, "[dump-topp] failed to open %s\n", g->dumpTopPPath);
        return;
    }
    g->dumpTopPStep = 0;
}

void generatorCloseDumpTopP(generator* g) {
    if (g->dumpTopPFile != NULL) {
        fclose(g->dumpTopPFile);
        g->dumpTopPFile = NULL;
    }
}

void generatorDumpPrefill(generator* g, int rows) {
    if (g->dumpDir[0] == '\0') return;
    model_state* st = &g->st;
    dumpBuffer(g, st->embOut, "embOut", (int64_t)rows * g->dims->K);
    dumpBuffer(g, st->h, "h", (int64_t)rows * g->dims->K);
    dumpBuffer(g, st->lastRow, "lastRow", g->dims->K);
}

void generatorSetDumpLayers(generator* g, int layers) {
    g->dumpLayers = layers;
}

void generatorDumpDecodeStep(generator* g, int step) {
    if (g->dumpDir[0] == '\0') return;
    model_state* st = &g->st;
    char name[64];
    snprintf(name, sizeof(name), "decode_%02d_h", step);
    dumpBuffer(g, st->h, name, g->dims->K);
    snprintf(name, sizeof(name), "decode_%02d_q", step);
    dumpBuffer(g, st->qOut, name, g->dims->K);
}

void generatorDumpSamplingDebug(generator* g, const uint32_t* generated, int nGen, int nPrompt) {
    uint32_t* hist = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)MAX_PENALTY_LEN);
    readBuffer(g->s.dev.device, g->s.dev.physicalDevice, g->s.dev.queue, g->st.sampleHistory, hist);
    uint32_t gpuPos = stateReadPosition(g->s, &g->st);

    fprintf(stderr, "[dbg-sampling] nPrompt=%d nGen=%d hostNextPos=%u gpuPosition=%u\n",
            nPrompt, nGen, (unsigned)g->nextPos, (unsigned)gpuPos);

    int sentinel = 0;
    for (int i = 0; i < MAX_PENALTY_LEN; i++) {
        if (hist[i] == 0xFFFFFFFFu) sentinel++;
    }
    fprintf(stderr, "[dbg-sampling] history %d/%d sentinel slots\n", sentinel, MAX_PENALTY_LEN);
    for (int i = 0; i < MAX_PENALTY_LEN; i++) {
        if (hist[i] != 0xFFFFFFFFu) {
            fprintf(stderr, "[dbg-sampling]   slot[%d]=%u\n", i, (unsigned)hist[i]);
        }
    }

    fprintf(stderr, "[dbg-sampling] generated tokens:\n");
    for (int i = 0; i < nGen; i++) {
        fprintf(stderr, "[dbg-sampling]   tok[%d]=%u\n", i, (unsigned)generated[i]);
    }
    free(hist);
}



