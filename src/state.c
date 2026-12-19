#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "state.h"

static buffer createZeroed(session s, int64_t size, const char* name) {
    uint8_t* zeros = (uint8_t*)calloc(1, (size_t)size);
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, zeros, size, MEMORY_VRAM, name);
    free(zeros);
    return b;
}

model_state createState(session s, const model_config* spec, int maxM, int vocab, int verbose) {
    model_state st = {0};
    const model_dims* d = &spec->dims;
    int totalLayers = d->layerCount + (spec->mtpEnabled ? d->mtpLayerCount : 0);
    int maxExperts = d->experts;
    st.maxM = maxM;
    st.layerCount = totalLayers;
    int maxCtx = d->maxCtx;
    int mn = maxM * d->K;

    st.layerBufs = (buffer*)calloc((size_t)totalLayers * 10, sizeof(buffer));
    if (st.layerBufs == NULL) {
        bufferAllocFail("out of host memory: state buffer table");
        return st;
    }
    st.kCache = st.layerBufs + 0 * totalLayers;
    st.vCache = st.layerBufs + 1 * totalLayers;
    st.kScale = st.layerBufs + 2 * totalLayers;
    st.kZero = st.layerBufs + 3 * totalLayers;
    st.vScale = st.layerBufs + 4 * totalLayers;
    st.vZero = st.layerBufs + 5 * totalLayers;
    st.stateS = st.layerBufs + 6 * totalLayers;
    st.convHist = st.layerBufs + 7 * totalLayers;
    st.idxKRaw = st.layerBufs + 8 * totalLayers;
    st.idxKCache = st.layerBufs + 9 * totalLayers;

    st.h = createZeroed(s, (int64_t)sizeof(float) * mn, "h");
    st.act = createZeroed(s, (int64_t)sizeof(float) * maxM * d->ffnN, "act");
    st.embOut = createZeroed(s, (int64_t)sizeof(float) * mn, "embOut");
    st.embStaged = createZeroed(s, (int64_t)sizeof(float) * mn, "embStaged");
    st.yGated = createZeroed(s, (int64_t)sizeof(float) * maxM * (d->nV * d->dim), "yGated");
    st.gdnNormSum = createZeroed(s, (int64_t)sizeof(float) * (d->nV > 0 ? d->nV * d->dim : 64), "gdnNormSum");
    st.attnOut = createZeroed(s, (int64_t)sizeof(float) * maxM * d->qOff, "attnOut");
    st.gAttn = createZeroed(s, (int64_t)sizeof(float) * maxM * d->qOff, "gAttn");
    st.qOut = createZeroed(s, (int64_t)sizeof(float) * mn, "qOut");
    st.qProj = createZeroed(s, (int64_t)sizeof(float) * maxM * (d->nQk * d->dim), "qProj");
    st.kProj = createZeroed(s, (int64_t)sizeof(float) * maxM * (d->nQk * d->dim), "kProj");
    st.vProj = createZeroed(s, (int64_t)sizeof(float) * maxM * (d->nV * d->dim), "vProj");
    st.zProj = createZeroed(s, (int64_t)sizeof(float) * maxM * (d->nV * d->dim), "zProj");
    st.aProj = createZeroed(s, (int64_t)sizeof(float) * maxM * d->nV, "aProj");
    st.bProj = createZeroed(s, (int64_t)sizeof(float) * maxM * d->nV, "bProj");

    for (int L = 0; L < totalLayers; L++) {
        const layer* ly = &spec->layers[L];
        if (ly->attn.type == ATTENTION_FULL || ly->attn.type == ATTENTION_SPARSE) {
            int64_t cacheBytes = (int64_t)d->kvRows * maxCtx;
            char nk[64], nv[64], nks[64], nkz[64], nvs[64], nvz[64];
            snprintf(nk, sizeof(nk), "kCache_%d", L);
            snprintf(nv, sizeof(nv), "vCache_%d", L);
            snprintf(nks, sizeof(nks), "kScale_%d", L);
            snprintf(nkz, sizeof(nkz), "kZero_%d", L);
            snprintf(nvs, sizeof(nvs), "vScale_%d", L);
            snprintf(nvz, sizeof(nvz), "vZero_%d", L);
            if (ly->attn.q != QUANT_FP16) {
                st.kCache[L] = createZeroed(s, cacheBytes, nk);
                st.vCache[L] = createZeroed(s, cacheBytes, nv);
                st.kScale[L] = createZeroed(s, (int64_t)sizeof(float) * d->kvHeads * maxCtx, nks);
                st.kZero[L] = createZeroed(s, (int64_t)sizeof(float) * d->kvHeads * maxCtx, nkz);
                st.vScale[L] = createZeroed(s, (int64_t)sizeof(float) * d->kvHeads * maxCtx, nvs);
                st.vZero[L] = createZeroed(s, (int64_t)sizeof(float) * d->kvHeads * maxCtx, nvz);
                if (verbose) fprintf(stderr, "Allocating %lld MB for layer %d KV cache\n", (long long)cacheBytes * 2 / (1024 * 1024), L);
            } else {
                if (verbose) fprintf(stderr, "Allocating %lld MB for layer %d KV cache\n", (long long)cacheBytes * 4 / (1024 * 1024), L);
                st.kCache[L] = createZeroed(s, cacheBytes * 2, nk);
                st.vCache[L] = createZeroed(s, cacheBytes * 2, nv);
            }
        } else if (ly->attn.type == ATTENTION_DELTA) {
            char ns[64];
            snprintf(ns, sizeof(ns), "stateS_%d", L);
            st.stateS[L] = createZeroed(s, (int64_t)sizeof(float) * d->nV * d->dim * d->dim, ns);
            char nh[64];
            snprintf(nh, sizeof(nh), "convHist_%d", L);
            st.convHist[L] = createZeroed(s, (int64_t)sizeof(float) * d->convHist * d->zqkvN, nh);
        }
        if (ly->attn.type == ATTENTION_SPARSE) {
            char nkr[64], nkc[64];
            snprintf(nkr, sizeof(nkr), "idxKRaw_%d", L);
            snprintf(nkc, sizeof(nkc), "idxKCache_%d", L);
            int64_t rawRows = (int64_t)maxCtx + 64;
            int64_t grpRows = (int64_t)(maxCtx / 4 + 16);
            st.idxKRaw[L] = createZeroed(s, (int64_t)sizeof(float) * rawRows * d->indexerHeadDim, nkr);
            st.idxKCache[L] = createZeroed(s, (int64_t)sizeof(float) * grpRows * d->indexerHeadDim, nkc);
        }
    }

    uint32_t zero = 0;
    st.position = createBufferNamed(s.dev.device, s.dev.physicalDevice, &zero, sizeof(uint32_t), MEMORY_RAM, "position");
    uint32_t* tokenInit = (uint32_t*)calloc(maxM, sizeof(uint32_t));
    st.tokenIds = createBufferNamed(s.dev.device, s.dev.physicalDevice, tokenInit, (int64_t)sizeof(uint32_t) * maxM, MEMORY_RAM, "tokenIds");
    free(tokenInit);
    float* lastInit = (float*)calloc(d->K, sizeof(float));
    st.lastRow = createBufferNamed(s.dev.device, s.dev.physicalDevice, lastInit, (int64_t)sizeof(float) * d->K, MEMORY_RAM, "lastRow");
    free(lastInit);
    int numGroups = (vocab + 255) / 256;
    st.maxValue = createZeroed(s, (int64_t)sizeof(float) * numGroups, "maxValue");
    st.maxIndex = createZeroed(s, (int64_t)sizeof(uint32_t) * numGroups, "maxIndex");
    uint32_t resultInit[4] = {0, 0, 0, 0};
    st.result = createBufferNamed(s.dev.device, s.dev.physicalDevice, resultInit, sizeof(uint32_t) * 4, MEMORY_RAM, "result");
    st.logits = createZeroed(s, (int64_t)sizeof(float) * vocab, "logits");
    sample_params spInit = {0};
    st.sampleParams = createBufferNamed(s.dev.device, s.dev.physicalDevice, &spInit, sizeof(sample_params), MEMORY_RAM, "sampleParams");
    uint32_t seedInit = 0;
    st.sampleRng = createBufferNamed(s.dev.device, s.dev.physicalDevice, &seedInit, sizeof(uint32_t), MEMORY_RAM, "sampleRng");
    uint32_t* hist = (uint32_t*)malloc(sizeof(uint32_t) * MAX_PENALTY_LEN);
    for (int i = 0; i < MAX_PENALTY_LEN; i++) hist[i] = 0xFFFFFFFFu;
    st.sampleHistory = createBufferNamed(s.dev.device, s.dev.physicalDevice, hist, (int64_t)sizeof(uint32_t) * MAX_PENALTY_LEN, MEMORY_VRAM, "sampleHistory");
    free(hist);
    int64_t gemvPartialN = (int64_t)4 * d->K;
    if (gemvPartialN < (int64_t)64 * 1024) gemvPartialN = (int64_t)64 * 1024;
    st.gemvPartial = createZeroed(s, (int64_t)sizeof(float) * gemvPartialN, "gemvPartial");
    st.qkvPartial = createZeroed(s, (int64_t)sizeof(float) * 4 * d->qkvN, "qkvPartial");
    st.ffnPartial = createZeroed(s, (int64_t)sizeof(float) * 8 * d->ffnN, "ffnPartial");
    st.linprojPartial = createZeroed(s, (int64_t)sizeof(float) * 4 * d->projN, "linprojPartial");
    st.attPartial = createZeroed(s, (int64_t)sizeof(float) * ATT_MAX_CHUNKS * d->heads * (2 + d->headDim), "attPartial");
    st.invRms = createZeroed(s, (int64_t)sizeof(float) * maxM, "invRms");
    st.attScores = createZeroed(s, (int64_t)maxM * maxCtx * d->kvHeads * 2, "attScores");
    st.smSum = createZeroed(s, (int64_t)sizeof(float) * maxM * d->kvHeads, "smSum");
    st.qkvRaw = createZeroed(s, (int64_t)sizeof(float) * maxM * d->qkvN, "qkvRaw");
    st.gAct = createZeroed(s, (int64_t)sizeof(float) * maxM * d->ffnN, "gAct");
    st.uAct = createZeroed(s, (int64_t)sizeof(float) * maxM * d->ffnN, "uAct");
    int maxRed = d->K;
    if (d->ffnN > maxRed) maxRed = d->ffnN;
    if (d->qOff > maxRed) maxRed = d->qOff;
    if (d->nV * d->dim > maxRed) maxRed = d->nV * d->dim;
    int aBlocks = (maxRed + ACT_QUANT_BLOCK - 1) / ACT_QUANT_BLOCK;
    st.a8 = createZeroed(s, (int64_t)maxM * maxRed, "a8");
    st.aScale = createZeroed(s, (int64_t)sizeof(uint16_t) * maxM * aBlocks, "aScale");

    if (d->arch == ARCH_QWEN4) {
        int resN = d->resN;
        int hc = d->hcCount;
        st.zeroK = createZeroed(s, (int64_t)sizeof(float) * maxM * d->K, "zeroK");
        st.resid = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "hyper");
        st.hcNormed = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "hcNormed");
        st.hcDown = createZeroed(s, (int64_t)sizeof(float) * maxM * (d->hcLowrank + hc), "hcDown");
        st.hcMix = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "hcMix");
        st.hcMixed = createZeroed(s, (int64_t)sizeof(float) * maxM * d->K, "hcMixed");
        st.hcInj = createZeroed(s, (int64_t)sizeof(float) * maxM * hc, "hcInj");
        st.cur = createZeroed(s, (int64_t)sizeof(float) * maxM * d->K, "cur");
        if (d->hasEngram) {
            float* pleInit = (float*)calloc((size_t)maxM * d->pleEmbedDim, sizeof(float));
            st.pleEmb = createBufferNamed(s.dev.device, s.dev.physicalDevice, pleInit,
                                          (int64_t)sizeof(float) * maxM * d->pleEmbedDim, MEMORY_RAM, "pleEmb");
            free(pleInit);
            st.pleVal = createZeroed(s, (int64_t)sizeof(float) * maxM * d->K, "pleVal");
            st.pleKey = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "pleKey");
            st.pleKeyNorm = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "pleKeyNorm");
            st.pleQueryNorm = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "pleQueryNorm");
            st.pleGated = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "pleGated");
            st.pleOut = createZeroed(s, (int64_t)sizeof(float) * maxM * resN, "pleOut");
            int convHist = (d->pleConvKernel - 1) * d->pleConvDilation;
            st.pleConvHist = createZeroed(s, (int64_t)sizeof(float) * convHist * resN, "pleConvHist");
        }
        st.idxQ = createZeroed(s, (int64_t)sizeof(float) * maxM * d->indexerHeads * d->indexerHeadDim, "idxQ");
        int maxGroups = maxCtx / 4 + 16;
        int words = (maxCtx + 31) / 32;
        st.idxScores = createZeroed(s, (int64_t)sizeof(float) * maxM * maxGroups, "idxScores");
        st.idxMask = createZeroed(s, (int64_t)sizeof(uint32_t) * maxM * words, "idxMask");
        st.dbgHc = createZeroed(s, (int64_t)sizeof(float) * d->K, "dbgHc");
        st.dbgDelta = createZeroed(s, (int64_t)sizeof(float) * d->K, "dbgDelta");
        st.dbgQ = createZeroed(s, (int64_t)sizeof(float) * d->nQk * d->dim, "dbgQ");
        st.dbgResid = createZeroed(s, (int64_t)sizeof(float) * d->resN, "dbgResid");
    }

    if (d->experts > 0) {
        int slots = d->expertsPerTok + 1;
        int totalExpLayers = totalLayers;
        int stride = maxExperts + 1;
        uint32_t* idsInit = (uint32_t*)calloc((size_t)maxM * slots, sizeof(uint32_t));
        for (int m = 0; m < maxM; m++) {
            idsInit[m * slots + slots - 1] = (uint32_t)d->experts;
        }
        st.moeIds = createBufferNamed(s.dev.device, s.dev.physicalDevice, idsInit, (int64_t)sizeof(uint32_t) * maxM * slots, MEMORY_VRAM, "moeIds");
        free(idsInit);
        st.moeWeights = createZeroed(s, (int64_t)sizeof(float) * maxM * slots, "moeWeights");
        st.moeSharedW = createZeroed(s, (int64_t)sizeof(float) * maxM, "moeSharedW");
        st.moeXn = createZeroed(s, (int64_t)sizeof(float) * maxM * d->K, "moeXn");
        st.moeH = createZeroed(s, (int64_t)sizeof(float) * maxM * slots * d->moeI, "moeH");
        st.moeP = createZeroed(s, (int64_t)sizeof(float) * maxM * slots * d->K, "moeP");
        int maxGroups = 512;
        uint32_t groupInit[4] = {0, 0, 0, 0};
        st.moeGroupExpert = createZeroed(s, (int64_t)sizeof(uint32_t) * maxGroups, "moeGroupExpert");
        st.moeGroupOffsets = createZeroed(s, (int64_t)sizeof(uint32_t) * (maxGroups + 1), "moeGroupOffsets");
        st.moeGroupOrder = createZeroed(s, (int64_t)sizeof(uint32_t) * maxM * slots, "moeGroupOrder");
        st.moeGroupCount = createBufferNamed(s.dev.device, s.dev.physicalDevice, groupInit, sizeof(uint32_t) * 4, MEMORY_RAM, "moeGroupCount");

        uint32_t* mapInit = (uint32_t*)calloc((size_t)totalExpLayers * stride, sizeof(uint32_t));
        uint32_t* hitsInit = (uint32_t*)calloc((size_t)totalExpLayers * stride, sizeof(uint32_t));
        int vramRouted = spec->expertsVram;
        if (vramRouted > d->experts - 1) vramRouted = d->experts - 1;
        if (vramRouted < 1) vramRouted = 1;
        for (int L = 0; L < totalExpLayers; L++) {
            uint32_t* row = mapInit + (size_t)L * stride;
            for (int e = 0; e < d->experts; e++) {
                if (e < vramRouted) row[e] = (uint32_t)e;
                else row[e] = 0x80000000u | (uint32_t)(e - vramRouted);
            }
            row[d->experts] = (uint32_t)vramRouted;
        }
        st.expertMap = createBufferNamed(s.dev.device, s.dev.physicalDevice, mapInit, (int64_t)sizeof(uint32_t) * totalExpLayers * stride, MEMORY_RAM, "expertMap");
        st.expertHits = createBufferNamed(s.dev.device, s.dev.physicalDevice, hitsInit, (int64_t)sizeof(uint32_t) * totalExpLayers * stride, MEMORY_RAM, "expertHits");
        free(mapInit);
        free(hitsInit);
    }

    if (spec->mtpEnabled) {
        st.mtpResid = createZeroed(s, (int64_t)sizeof(float) * maxM * d->resN, "mtpResid");
        st.mtpH = createZeroed(s, (int64_t)sizeof(float) * maxM * d->resN, "mtpH");
        st.mtpDraftProbs = createZeroed(s, (int64_t)sizeof(float) * MTP_MAX_DRAFTS * vocab, "mtpDraftProbs");
        st.mtpTargetProbs = createZeroed(s, (int64_t)sizeof(float) * (MTP_MAX_DRAFTS + 1) * vocab, "mtpTargetProbs");
        st.mtpLogits = createZeroed(s, (int64_t)sizeof(float) * (MTP_MAX_DRAFTS + 1) * vocab, "mtpLogits");
        st.mtpArgMax = createZeroed(s, (int64_t)sizeof(uint32_t) * (MTP_MAX_DRAFTS + 1), "mtpArgMax");
        uint32_t specInit[8] = {0};
        st.mtpSpec = createBufferNamed(s.dev.device, s.dev.physicalDevice, specInit, sizeof(uint32_t) * 8, MEMORY_RAM, "mtpSpec");
        uint32_t rngInit = 1;
        st.mtpRng = createBufferNamed(s.dev.device, s.dev.physicalDevice, &rngInit, sizeof(uint32_t), MEMORY_RAM, "mtpRng");
        st.stateBakS = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        st.convBak = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        st.stateSnap = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        st.convSnap = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        for (int L = 0; L < totalLayers; L++) {
            if (spec->layers[L].attn.type == ATTENTION_DELTA) {
                int64_t stateFloats = (int64_t)d->nV * d->dim * d->dim;
                int64_t convFloats = (int64_t)d->convHist * d->zqkvN;
                st.stateBakS[L] = createZeroed(s, (int64_t)sizeof(float) * stateFloats, "stateBakS");
                st.convBak[L] = createZeroed(s, (int64_t)sizeof(float) * convFloats, "convBak");
                st.stateSnap[L] = createZeroed(s, (int64_t)sizeof(float) * MTP_SNAP_ROWS * stateFloats, "stateSnap");
                st.convSnap[L] = createZeroed(s, (int64_t)sizeof(float) * MTP_SNAP_ROWS * convFloats, "convSnap");
                releaseStaging(s.dev.device, &st.stateBakS[L]);
                releaseStaging(s.dev.device, &st.convBak[L]);
                releaseStaging(s.dev.device, &st.stateSnap[L]);
                releaseStaging(s.dev.device, &st.convSnap[L]);
            }
        }
        if (d->hasEngram) {
            int convHistLen = (d->pleConvKernel - 1) * d->pleConvDilation;
            st.mtpPleBak = createZeroed(s, (int64_t)sizeof(float) * convHistLen * d->resN, "pleConvBak");
            st.mtpPleSnap = createZeroed(s, (int64_t)sizeof(float) * MTP_SNAP_ROWS * convHistLen * d->resN, "pleSnap");
            releaseStaging(s.dev.device, &st.mtpPleBak);
            releaseStaging(s.dev.device, &st.mtpPleSnap);
        }
    }

    buffer* bufs[100 + 8 * MODEL_MAX_LAYERS] = {
        &st.h, &st.act, &st.embStaged, &st.embOut, &st.yGated, &st.gdnNormSum, &st.attnOut, &st.gAttn, &st.qOut,
        &st.qProj, &st.kProj, &st.vProj, &st.zProj, &st.aProj, &st.bProj,
        &st.maxValue, &st.maxIndex, &st.result,
        &st.gAct, &st.uAct, &st.invRms, &st.qkvRaw, &st.gemvPartial, &st.qkvPartial,
        &st.ffnPartial, &st.linprojPartial, &st.attPartial, &st.smSum, &st.logits, &st.attScores,
        &st.a8, &st.aScale, &st.zeroK,
        &st.resid, &st.hcNormed, &st.hcDown, &st.hcMix, &st.hcMixed, &st.hcInj, &st.cur,
        &st.pleEmb, &st.pleVal, &st.pleKey, &st.pleKeyNorm, &st.pleQueryNorm, &st.pleGated, &st.pleOut,
        &st.idxQ, &st.idxScores, &st.idxMask, &st.dbgHc, &st.dbgDelta, &st.dbgQ, &st.dbgResid,
        &st.moeIds, &st.moeWeights, &st.moeSharedW, &st.moeXn, &st.moeH, &st.moeP,
        &st.moeGroupExpert, &st.moeGroupOffsets, &st.moeGroupOrder,
        &st.mtpResid, &st.mtpH, &st.mtpDraftProbs, &st.mtpTargetProbs, &st.mtpLogits, &st.mtpArgMax
    };
    int nb = 69;
    for (int L = 0; L < totalLayers; L++) {
        if (spec->layers[L].attn.type == ATTENTION_FULL || spec->layers[L].attn.type == ATTENTION_SPARSE) {
            bufs[nb++] = &st.kCache[L];
            bufs[nb++] = &st.vCache[L];
            bufs[nb++] = &st.kScale[L];
            bufs[nb++] = &st.kZero[L];
            bufs[nb++] = &st.vScale[L];
            bufs[nb++] = &st.vZero[L];
        }
        if (spec->layers[L].attn.type == ATTENTION_SPARSE) {
            bufs[nb++] = &st.idxKRaw[L];
            bufs[nb++] = &st.idxKCache[L];
        }
    }
    buffer transfer[100 + 8 * MODEL_MAX_LAYERS];
    for (int i = 0; i < nb; i++) transfer[i] = *bufs[i];
    createTransferAndCopy(s.dev.device, s.dev.queue, transfer, nb);
    for (int i = 0; i < nb; i++) releaseStaging(s.dev.device, bufs[i]);

    buffer* persist[4 * MODEL_MAX_LAYERS + 4];
    int np = 0;
    for (int L = 0; L < totalLayers; L++) {
        if (spec->layers[L].attn.type == ATTENTION_DELTA) {
            persist[np++] = &st.stateS[L];
            persist[np++] = &st.convHist[L];
            if (st.stateBakS != NULL && st.stateBakS[L].buffer != VK_NULL_HANDLE) {
                persist[np++] = &st.stateBakS[L];
                persist[np++] = &st.convBak[L];
            }
        }
    }
    if (d->arch == ARCH_QWEN4 && d->hasEngram && st.pleConvHist.buffer != VK_NULL_HANDLE) {
        persist[np++] = &st.pleConvHist;
    }
    persist[np++] = &st.sampleHistory;
    buffer persistTransfer[4 * MODEL_MAX_LAYERS + 4];
    for (int i = 0; i < np; i++) persistTransfer[i] = *persist[i];
    createTransferAndCopy(s.dev.device, s.dev.queue, persistTransfer, np);

    return st;
}

void destroyState(session s, model_state* st) {
    destroyBuffer(s.dev.device, st->h);
    destroyBuffer(s.dev.device, st->act);
    destroyBuffer(s.dev.device, st->embOut);
    destroyBuffer(s.dev.device, st->embStaged);
    destroyBuffer(s.dev.device, st->yGated);
    destroyBuffer(s.dev.device, st->gdnNormSum);
    destroyBuffer(s.dev.device, st->attnOut);
    destroyBuffer(s.dev.device, st->gAttn);
    destroyBuffer(s.dev.device, st->qOut);
    destroyBuffer(s.dev.device, st->qProj);
    destroyBuffer(s.dev.device, st->kProj);
    destroyBuffer(s.dev.device, st->vProj);
    destroyBuffer(s.dev.device, st->zProj);
    destroyBuffer(s.dev.device, st->aProj);
    destroyBuffer(s.dev.device, st->bProj);
    for (int L = 0; L < st->layerCount && st->layerBufs != NULL; L++) {
        if (st->kCache[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->kCache[L]);
        if (st->vCache[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->vCache[L]);
        if (st->kScale[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->kScale[L]);
        if (st->kZero[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->kZero[L]);
        if (st->vScale[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->vScale[L]);
        if (st->vZero[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->vZero[L]);
        if (st->stateS[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->stateS[L]);
        if (st->convHist[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->convHist[L]);
        if (st->idxKRaw != NULL && st->idxKRaw[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->idxKRaw[L]);
        if (st->idxKCache != NULL && st->idxKCache[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->idxKCache[L]);
    }
    if (st->stateBakS != NULL) {
        for (int L = 0; L < st->layerCount; L++) {
            if (st->stateBakS[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->stateBakS[L]);
            if (st->convBak[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->convBak[L]);
        }
        free(st->stateBakS);
        free(st->convBak);
    }
    if (st->stateSnap != NULL) {
        for (int L = 0; L < st->layerCount; L++) {
            if (st->stateSnap[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->stateSnap[L]);
        }
        free(st->stateSnap);
    }
    if (st->convSnap != NULL) {
        for (int L = 0; L < st->layerCount; L++) {
            if (st->convSnap[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->convSnap[L]);
        }
        free(st->convSnap);
    }
    destroyBuffer(s.dev.device, st->mtpPleBak);
    destroyBuffer(s.dev.device, st->mtpPleSnap);
    free(st->layerBufs);
    destroyBuffer(s.dev.device, st->position);
    destroyBuffer(s.dev.device, st->tokenIds);
    destroyBuffer(s.dev.device, st->maxValue);
    destroyBuffer(s.dev.device, st->maxIndex);
    destroyBuffer(s.dev.device, st->result);
    destroyBuffer(s.dev.device, st->lastRow);
    destroyBuffer(s.dev.device, st->gemvPartial);
    destroyBuffer(s.dev.device, st->qkvPartial);
    destroyBuffer(s.dev.device, st->ffnPartial);
    destroyBuffer(s.dev.device, st->linprojPartial);
    destroyBuffer(s.dev.device, st->attPartial);
    destroyBuffer(s.dev.device, st->invRms);
    destroyBuffer(s.dev.device, st->attScores);
    destroyBuffer(s.dev.device, st->smSum);
    destroyBuffer(s.dev.device, st->qkvRaw);
    destroyBuffer(s.dev.device, st->gAct);
    destroyBuffer(s.dev.device, st->uAct);
    destroyBuffer(s.dev.device, st->a8);
    destroyBuffer(s.dev.device, st->aScale);
    if (st->zeroK.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, st->zeroK);
    if (st->resid.buffer != VK_NULL_HANDLE) {
        destroyBuffer(s.dev.device, st->resid);
        destroyBuffer(s.dev.device, st->hcNormed);
        destroyBuffer(s.dev.device, st->hcDown);
        destroyBuffer(s.dev.device, st->hcMix);
        destroyBuffer(s.dev.device, st->hcMixed);
        destroyBuffer(s.dev.device, st->hcInj);
        destroyBuffer(s.dev.device, st->cur);
        if (st->pleEmb.buffer != VK_NULL_HANDLE) {
            destroyBuffer(s.dev.device, st->pleEmb);
            destroyBuffer(s.dev.device, st->pleVal);
            destroyBuffer(s.dev.device, st->pleKey);
            destroyBuffer(s.dev.device, st->pleKeyNorm);
            destroyBuffer(s.dev.device, st->pleQueryNorm);
            destroyBuffer(s.dev.device, st->pleGated);
            destroyBuffer(s.dev.device, st->pleOut);
            destroyBuffer(s.dev.device, st->pleConvHist);
        }
        destroyBuffer(s.dev.device, st->idxQ);
        destroyBuffer(s.dev.device, st->idxScores);
        destroyBuffer(s.dev.device, st->idxMask);
        destroyBuffer(s.dev.device, st->dbgHc);
        destroyBuffer(s.dev.device, st->dbgDelta);
        destroyBuffer(s.dev.device, st->dbgQ);
        destroyBuffer(s.dev.device, st->dbgResid);
    }
    if (st->moeIds.buffer != VK_NULL_HANDLE) {
        destroyBuffer(s.dev.device, st->moeIds);
        destroyBuffer(s.dev.device, st->moeWeights);
        destroyBuffer(s.dev.device, st->moeSharedW);
        destroyBuffer(s.dev.device, st->moeXn);
        destroyBuffer(s.dev.device, st->moeH);
        destroyBuffer(s.dev.device, st->moeP);
        destroyBuffer(s.dev.device, st->moeGroupExpert);
        destroyBuffer(s.dev.device, st->moeGroupOffsets);
        destroyBuffer(s.dev.device, st->moeGroupOrder);
        destroyBuffer(s.dev.device, st->moeGroupCount);
        destroyBuffer(s.dev.device, st->expertMap);
        destroyBuffer(s.dev.device, st->expertHits);
    }
    if (st->mtpResid.buffer != VK_NULL_HANDLE) {
        destroyBuffer(s.dev.device, st->mtpResid);
        destroyBuffer(s.dev.device, st->mtpH);
        destroyBuffer(s.dev.device, st->mtpDraftProbs);
        destroyBuffer(s.dev.device, st->mtpTargetProbs);
        destroyBuffer(s.dev.device, st->mtpLogits);
        destroyBuffer(s.dev.device, st->mtpArgMax);
        destroyBuffer(s.dev.device, st->mtpSpec);
        destroyBuffer(s.dev.device, st->mtpRng);
    }
    destroyBuffer(s.dev.device, st->logits);
    destroyBuffer(s.dev.device, st->sampleParams);
    destroyBuffer(s.dev.device, st->sampleHistory);
    destroyBuffer(s.dev.device, st->sampleRng);
}

void stateSetPosition(session s, model_state* st, uint32_t pos) {
    (void)s;
    if (st->position.mappedMemory != NULL) {
        *(uint32_t*)st->position.mappedMemory = pos;
    }
}

uint32_t stateReadPosition(session s, model_state* st) {
    uint32_t pos = 0;
    readBuffer(s.dev.device, s.dev.physicalDevice, s.dev.queue, st->position, &pos);
    return pos;
}

int stateLayerCount(const model_state* st) {
    return st->layerCount;
}



