#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <direct.h>
#include <windows.h>
#include "weights.h"
#include "safetensors.h"
#include "gguf.h"
#include "pumice.h"

static int64_t weightBytes = 0;
static int verboseWeights = 0;

static const char* SPINNER = "-\\|/";
static int spinnerIdx = 0;

static void printProgress(void) {
    if (verboseWeights) return;
    fprintf(stderr, "\r[%c] loading weights: %.2f MB      ",
            SPINNER[spinnerIdx++ % 4],
            (double)weightBytes / (1024.0 * 1024.0));
}

#define TENSOR_CACHE_MAX 512

typedef struct {
    char name[64];
    QuantType q;
    int rows;
    int cols;
    uint8_t* data;
    int dataBytes;
    void* scale;
    int scaleCount;
} cachedTensor;

static cachedTensor tensorCache[TENSOR_CACHE_MAX];
static int tensorCacheCount = 0;

static pumice g_pumice;
static int g_pumiceOpen = 0;
static pumice_writer* g_pumiceWriter = NULL;
static int g_export = 1;

void weightsSetExport(int enabled) {
    g_export = enabled;
}

static void fatal(const char* msg) {
    fprintf(stderr, "weight load: %s\n", msg);
    exit(1);
}

static void permuteValueHeads(float* data, int64_t headStride, int nQk, int group) {
    if (group <= 1) return;
    int nHeads = nQk * group;
    size_t bytes = sizeof(float) * (size_t)headStride;
    float* tmp = (float*)malloc(bytes * (size_t)nHeads);
    if (tmp == NULL) return;
    memcpy(tmp, data, bytes * (size_t)nHeads);
    for (int k = 0; k < nQk; k++) {
        for (int g = 0; g < group; g++) {
            memcpy(data + (size_t)(k * group + g) * (size_t)headStride,
                   tmp + (size_t)(g * nQk + k) * (size_t)headStride, bytes);
        }
    }
    free(tmp);
}

static void permuteValueHeadColumns(float* mat, int rows, int cols, int colStart, int headDim, int nQk, int group) {
    if (group <= 1) return;
    int nHeads = nQk * group;
    size_t span = (size_t)nHeads * (size_t)headDim;
    float* tmp = (float*)malloc(sizeof(float) * span);
    if (tmp == NULL) return;
    for (int r = 0; r < rows; r++) {
        float* row = mat + (size_t)r * (size_t)cols + (size_t)colStart;
        memcpy(tmp, row, sizeof(float) * span);
        for (int k = 0; k < nQk; k++) {
            for (int g = 0; g < group; g++) {
                memcpy(row + (size_t)(k * group + g) * (size_t)headDim,
                       tmp + (size_t)(g * nQk + k) * (size_t)headDim,
                       sizeof(float) * (size_t)headDim);
            }
        }
    }
    free(tmp);
}

#define MAX_WEIGHT_BUFS 2560
#define WEIGHT_FLUSH_BATCH 12

static session g_wbufSession;
static buffer* g_wbufs[MAX_WEIGHT_BUFS];
static int g_wbufsCount = 0;
static buffer* g_wbufSmall[MAX_WEIGHT_BUFS];
static int g_wbufSmallCount = 0;
static int64_t g_wbufStagingBytes = 0;

static void weightFlush(void) {
    if (g_wbufsCount + g_wbufSmallCount == 0) return;
    buffer tmp[WEIGHT_FLUSH_BATCH * 2];
    int n = 0;
    for (int i = 0; i < g_wbufsCount; i++) tmp[n++] = *g_wbufs[i];
    for (int i = 0; i < g_wbufSmallCount; i++) tmp[n++] = *g_wbufSmall[i];
    createTransferAndCopy(g_wbufSession.dev.device, g_wbufSession.dev.queue, tmp, n);
    for (int i = 0; i < g_wbufsCount; i++) releaseStaging(g_wbufSession.dev.device, g_wbufs[i]);
    for (int i = 0; i < g_wbufSmallCount; i++) releaseStaging(g_wbufSession.dev.device, g_wbufSmall[i]);
    g_wbufsCount = 0;
    g_wbufSmallCount = 0;
    g_wbufStagingBytes = 0;
}

static void registerWeightBuffer(buffer* b) {
    if (g_wbufsCount < MAX_WEIGHT_BUFS) {
        g_wbufs[g_wbufsCount++] = b;
        if (b->stagingBuffer != VK_NULL_HANDLE) g_wbufStagingBytes += b->size;
    }
    if (g_wbufsCount + g_wbufSmallCount >= WEIGHT_FLUSH_BATCH || g_wbufStagingBytes >= (int64_t)768 * 1024 * 1024) weightFlush();
}

static void registerWeightBufferSmall(buffer* b) {
    if (g_wbufSmallCount < MAX_WEIGHT_BUFS) {
        g_wbufSmall[g_wbufSmallCount++] = b;
        if (b->stagingBuffer != VK_NULL_HANDLE) g_wbufStagingBytes += b->size;
    }
    if (g_wbufsCount + g_wbufSmallCount >= WEIGHT_FLUSH_BATCH || g_wbufStagingBytes >= (int64_t)768 * 1024 * 1024) weightFlush();
}

static cachedTensor* cacheFind(const char* name, QuantType q) {
    for (int i = 0; i < tensorCacheCount; i++) {
        if (tensorCache[i].q == q && strcmp(tensorCache[i].name, name) == 0) {
            return &tensorCache[i];
        }
    }
    return NULL;
}

static cachedTensor* cacheStore(const char* name, QuantType q, int rows, int cols, uint8_t* data, int dataBytes, void* scale, int scaleCount) {
    if (tensorCacheCount >= TENSOR_CACHE_MAX) fatal("tensor cache overflow");
    cachedTensor* ct = &tensorCache[tensorCacheCount++];
    memset(ct, 0, sizeof(cachedTensor));
    snprintf(ct->name, sizeof(ct->name), "%s", name);
    ct->q = q;
    ct->rows = rows;
    ct->cols = cols;
    ct->data = data;
    ct->dataBytes = dataBytes;
    ct->scale = scale;
    ct->scaleCount = scaleCount;
    return ct;
}

static void cacheClear(void) {
    for (int i = 0; i < tensorCacheCount; i++) {
        free(tensorCache[i].data);
        free(tensorCache[i].scale);
    }
    tensorCacheCount = 0;
}

static void cacheRelease(cachedTensor* ct) {
    if (ct == NULL) return;
    free(ct->data);
    free(ct->scale);
    ct->data = NULL;
    ct->scale = NULL;
}

static int tensorHave(const char* name, QuantType q, int rows, int cols) {
    (void)rows;
    (void)cols;
    if (cacheFind(name, q) != NULL) return 1;
    return g_pumiceOpen;
}

static cachedTensor* pumiceReadQuant(const char* name, QuantType q, int rows, int cols, int experts) {
    const pumice_tensor* t = pumice_tensor_find(&g_pumice, name);
    if (t == NULL) fatal("pumice missing tensor");
    int64_t dataBytes = (q == QUANT_FP16 ? (int64_t)rows * cols * 2 :
                         quant_is_q8(q) ? (int64_t)rows * cols :
                         (int64_t)rows * cols / 2) * experts;
    int scaleCount = (int)(quant_scale_count(q, rows, cols) * experts);
    uint8_t* data = (uint8_t*)pumice_tensor_read(&g_pumice, t, NULL);
    if (data == NULL) fatal("pumice tensor read error");
    void* scale = NULL;
    if (q != QUANT_FP16) {
        int64_t scaleBytes = (int64_t)quant_scale_bytes(q) * scaleCount;
        char sub[96];
        int64_t got = 0;
        snprintf(sub, sizeof(sub), "%s.scale", name);
        const pumice_tensor* ts = pumice_tensor_find(&g_pumice, sub);
        if (ts == NULL) fatal("pumice missing scale");
        scale = pumice_tensor_read(&g_pumice, ts, &got);
        if (scale == NULL || got != scaleBytes) fatal("pumice scale size mismatch, re-export model");
    }
    return cacheStore(name, q, rows, cols, data, (int)dataBytes, scale, scaleCount);
}

static void pumiceExportTensor(const cachedTensor* ct) {
    if (g_pumiceWriter == NULL) return;
    int type = ct->q == QUANT_FP16 ? PUMICE_T_FP16 : quant_is_q8(ct->q) ? PUMICE_T_INT8 : PUMICE_T_INT4;
    int64_t dims[2] = {ct->rows, ct->cols};
    pumice_writer_tensor(g_pumiceWriter, ct->name, type, ct->data, ct->dataBytes, dims, 2);
    if (ct->q != QUANT_FP16) {
        char sub[96];
        int64_t sd[1] = {ct->scaleCount};
        int64_t total = (int64_t)quant_scale_bytes(ct->q) * ct->scaleCount;
        snprintf(sub, sizeof(sub), "%s.scale", ct->name);
        pumice_writer_tensor(g_pumiceWriter, sub, PUMICE_T_FP16, ct->scale, total, sd, 1);
    }
}

static void pumiceExportPool(const cachedTensor* ct, int experts) {
    if (g_pumiceWriter == NULL) return;
    int64_t dims[3] = {experts, ct->rows, ct->cols};
    pumice_writer_tensor(g_pumiceWriter, ct->name, PUMICE_T_INT4, ct->data, ct->dataBytes, dims, 3);
    char sub[96];
    int64_t sd[1] = {ct->scaleCount};
    int64_t total = (int64_t)quant_scale_bytes(ct->q) * ct->scaleCount;
    snprintf(sub, sizeof(sub), "%s.scale", ct->name);
    pumice_writer_tensor(g_pumiceWriter, sub, PUMICE_T_FP16, ct->scale, total, sd, 1);
}

static uint16_t* scaleToFp16(const float* src, int count) {
    uint16_t* dst = (uint16_t*)malloc(sizeof(uint16_t) * count);
    for (int i = 0; i < count; i++) dst[i] = float_to_fp16(src[i]);
    return dst;
}

static int conversionThreads(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    if (n < 1) n = 1;
    if (n > 12) n = 12;
    return n;
}

typedef struct {
    const float* mat;
    uint8_t* data;
    uint16_t* scale;
    int rows;
    int cols;
    int block;
    int groups;
    int unit;
    int isQ8;
    float wscale;
    float div;
    int tileBegin;
    int tileEnd;
} quant_block_task;

static void quantizeBlocksRange(quant_block_task* t) {
    const int tile = 128;
    float vals[32 * 128];
    float mx[128];
    float inv[128];
    for (int ti = t->tileBegin; ti < t->tileEnd; ti++) {
        int n0 = ti * tile;
        int tn = t->cols - n0;
        if (tn > tile) tn = tile;
        for (int g = 0; g < t->groups; g++) {
            int k0 = g * t->block;
            int k1 = k0 + t->block;
            if (k1 > t->rows) k1 = t->rows;
            for (int j = 0; j < tn; j++) mx[j] = 0.0f;
            for (int k = k0; k < k1; k++) {
                const float* row = t->mat + (size_t)k * t->cols + n0;
                for (int j = 0; j < tn; j++) {
                    float av = fabsf(row[j]);
                    if (av > mx[j]) mx[j] = av;
                }
            }
            for (int j = 0; j < tn; j++) {
                float s = mx[j] > 0.0f ? mx[j] / t->div : 1.0f;
                inv[j] = 1.0f / s;
                t->scale[(size_t)g * t->cols + n0 + j] = float_to_fp16(s * t->wscale);
            }
            for (int kb = k0; kb < k1; kb += t->unit) {
                int nr = k1 - kb;
                if (nr > t->unit) nr = t->unit;
                for (int r = 0; r < nr; r++) {
                    const float* row = t->mat + (size_t)(kb + r) * t->cols + n0;
                    float* dst = vals + (size_t)r * tile;
                    for (int j = 0; j < tn; j++) dst[j] = row[j];
                }
                size_t blockRow = (size_t)(kb / t->unit);
                for (int j = 0; j < tn; j++) {
                    uint8_t out[16];
                    float iv = inv[j];
                    if (t->isQ8) {
                        for (int r = 0; r < 16; r++) {
                            int q = 0;
                            if (r < nr) {
                                q = (int)lrintf(vals[(size_t)r * tile + j] * iv);
                                if (q > 127) q = 127;
                                if (q < -127) q = -127;
                            }
                            out[r] = (uint8_t)(int8_t)q;
                        }
                    } else {
                        for (int i = 0; i < 16; i++) {
                            int r0 = i * 2;
                            int r1 = r0 + 1;
                            int q0 = 0;
                            int q1 = 0;
                            if (r0 < nr) {
                                q0 = (int)lrintf(vals[(size_t)r0 * tile + j] * iv);
                                if (q0 > 7) q0 = 7;
                                if (q0 < -7) q0 = -7;
                            }
                            if (r1 < nr) {
                                q1 = (int)lrintf(vals[(size_t)r1 * tile + j] * iv);
                                if (q1 > 7) q1 = 7;
                                if (q1 < -7) q1 = -7;
                            }
                            out[i] = (uint8_t)(((uint8_t)q0 & 0x0F) | (((uint8_t)q1 & 0x0F) << 4));
                        }
                    }
                    memcpy(t->data + ((blockRow * (size_t)t->cols + (size_t)(n0 + j)) * 16), out, 16);
                }
            }
        }
    }
}

static DWORD WINAPI quantBlocksThread(LPVOID p) {
    quantizeBlocksRange((quant_block_task*)p);
    return 0;
}

static void quantizeFloatsToBlocks(const float* mat, int rows, int cols, QuantType q, float wscale, uint8_t* data, uint16_t* scale) {
    int isQ8 = quant_is_q8(q);
    int block = quant_block(q);
    quant_block_task base;
    base.mat = mat;
    base.data = data;
    base.scale = scale;
    base.rows = rows;
    base.cols = cols;
    base.block = block;
    base.groups = (rows + block - 1) / block;
    base.unit = isQ8 ? 16 : 32;
    base.isQ8 = isQ8;
    base.wscale = wscale;
    base.div = isQ8 ? 127.0f : 7.0f;
    int tiles = (cols + 127) / 128;
    int threads = conversionThreads();
    if (threads > tiles) threads = tiles;
    if ((int64_t)rows * cols < 262144) threads = 1;
    if (threads <= 1) {
        base.tileBegin = 0;
        base.tileEnd = tiles;
        quantizeBlocksRange(&base);
        return;
    }
    HANDLE handles[12];
    quant_block_task tasks[12];
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int begin = i * tiles / threads;
        int end = (i + 1) * tiles / threads;
        if (begin == end) continue;
        tasks[used] = base;
        tasks[used].tileBegin = begin;
        tasks[used].tileEnd = end;
        handles[used] = CreateThread(NULL, 0, quantBlocksThread, &tasks[used], 0, NULL);
        if (handles[used] == NULL) quantizeBlocksRange(&tasks[used]);
        used++;
    }
    for (int i = 0; i < used; i++) {
        if (handles[i] != NULL) {
            WaitForSingleObject(handles[i], INFINITE);
            CloseHandle(handles[i]);
        }
    }
}

static cachedTensor* tensorBuild(const char* name, QuantType q, int rows, int cols, float wscale, const float* mat) {
    int scaleCount = (int)quant_scale_count(q, rows, cols);
    int64_t total = (int64_t)rows * cols;
    cachedTensor* ct;

    if (q == QUANT_FP16) {
        uint16_t* w = (uint16_t*)malloc(sizeof(uint16_t) * total);
        for (int64_t i = 0; i < total; i++) w[i] = float_to_fp16(mat[i] * wscale);
        uint16_t* tw = (uint16_t*)malloc(sizeof(uint16_t) * total);
        transpose_block16((uint8_t*)w, (uint8_t*)tw, rows, cols, QUANT_FP16);
        free(w);
        ct = cacheStore(name, q, rows, cols, (uint8_t*)tw, (int)(total * 2), NULL, 0);
    } else {
        int unit = quant_is_q8(q) ? 16 : 32;
        int dataBytes = quant_is_q8(q) ? rows * cols : rows * cols / 2;
        uint8_t* tw = (uint8_t*)malloc(dataBytes);
        if (rows % unit == 0) {
            uint16_t* scale = (uint16_t*)malloc(sizeof(uint16_t) * scaleCount);
            quantizeFloatsToBlocks(mat, rows, cols, q, wscale, tw, scale);
            ct = cacheStore(name, q, rows, cols, tw, dataBytes, scale, scaleCount);
        } else {
            QuantizedData qd = quant_is_q8(q) ? quantizeDataQ8(mat, rows, cols, q) : quantizeDataQ4(mat, rows, cols, q);
            if (wscale != 1.0f) {
                for (int i = 0; i < scaleCount; i++) qd.scale[i] *= wscale;
            }
            transpose_block16(qd.data, tw, rows, cols, q);
            free(qd.data);
            void* scale = scaleToFp16(qd.scale, scaleCount);
            free(qd.scale);
            ct = cacheStore(name, q, rows, cols, tw, dataBytes, scale, scaleCount);
        }
    }
    pumiceExportTensor(ct);
    return ct;
}

static void quantizeBf16ColumnToBlocks(const uint16_t* src, float* vals, int rows, int cols, int n, int block, int isQ8, uint8_t* data, uint16_t* scale) {
    int groups = (rows + block - 1) / block;
    int unit = isQ8 ? 16 : 32;
    float div = isQ8 ? 127.0f : 7.0f;
    for (int k = 0; k < rows; k++) vals[k] = bf16_to_float(src[k]);
    for (int g = 0; g < groups; g++) {
        int k0 = g * block;
        int k1 = k0 + block;
        if (k1 > rows) k1 = rows;
        float mx = 0.0f;
        for (int k = k0; k < k1; k++) {
            float av = fabsf(vals[k]);
            if (av > mx) mx = av;
        }
        float s = mx > 0.0f ? mx / div : 1.0f;
        float inv = 1.0f / s;
        scale[(size_t)g * cols + n] = float_to_fp16(s);
        for (int kb = k0; kb < k1; kb += unit) {
            int nr = k1 - kb;
            if (nr > unit) nr = unit;
            uint8_t out[16];
            if (isQ8) {
                for (int r = 0; r < 16; r++) {
                    int q = 0;
                    if (r < nr) {
                        q = (int)lrintf(vals[kb + r] * inv);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                    }
                    out[r] = (uint8_t)(int8_t)q;
                }
            } else {
                for (int i = 0; i < 16; i++) {
                    int r0 = i * 2;
                    int r1 = r0 + 1;
                    int q0 = 0;
                    int q1 = 0;
                    if (r0 < nr) {
                        q0 = (int)lrintf(vals[kb + r0] * inv);
                        if (q0 > 7) q0 = 7;
                        if (q0 < -7) q0 = -7;
                    }
                    if (r1 < nr) {
                        q1 = (int)lrintf(vals[kb + r1] * inv);
                        if (q1 > 7) q1 = 7;
                        if (q1 < -7) q1 = -7;
                    }
                    out[i] = (uint8_t)(((uint8_t)q0 & 0x0F) | (((uint8_t)q1 & 0x0F) << 4));
                }
            }
            memcpy(data + (((size_t)(kb / unit) * (size_t)cols + (size_t)n) * 16), out, 16);
        }
    }
}

typedef struct {
    const uint16_t* src;
    uint8_t* data;
    uint16_t* scale;
    int rows;
    int cols;
    int block;
    int isQ8;
    int startCol;
    int endCol;
    int failed;
} bf16_col_task;

static void quantizeBf16ColsRange(bf16_col_task* t) {
    float* vals = (float*)malloc(sizeof(float) * (size_t)t->rows);
    if (vals == NULL) {
        t->failed = 1;
        return;
    }
    for (int n = t->startCol; n < t->endCol; n++) {
        quantizeBf16ColumnToBlocks(t->src + (size_t)n * (size_t)t->rows, vals, t->rows, t->cols, n, t->block, t->isQ8,
                                   t->data, t->scale);
    }
    free(vals);
}

static DWORD WINAPI quantizeBf16ColsThread(LPVOID p) {
    quantizeBf16ColsRange((bf16_col_task*)p);
    return 0;
}

static int quantizeBf16ColumnsToBlocks(const uint16_t* src, int rows, int cols, QuantType q, uint8_t* data, uint16_t* scale) {
    bf16_col_task base;
    base.src = src;
    base.data = data;
    base.scale = scale;
    base.rows = rows;
    base.cols = cols;
    base.block = quant_block(q);
    base.isQ8 = quant_is_q8(q);
    base.startCol = 0;
    base.endCol = cols;
    base.failed = 0;
    int chunks = (cols + 3) / 4;
    int threads = conversionThreads();
    if (threads > chunks) threads = chunks;
    if ((int64_t)rows * cols < 262144) threads = 1;
    if (threads <= 1) {
        quantizeBf16ColsRange(&base);
        return !base.failed;
    }
    HANDLE handles[12];
    bf16_col_task tasks[12];
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int c0 = i * chunks / threads;
        int c1 = (i + 1) * chunks / threads;
        if (c0 == c1) continue;
        tasks[used] = base;
        tasks[used].startCol = c0 * 4;
        tasks[used].endCol = c1 * 4;
        if (tasks[used].endCol > cols) tasks[used].endCol = cols;
        handles[used] = CreateThread(NULL, 0, quantizeBf16ColsThread, &tasks[used], 0, NULL);
        if (handles[used] == NULL) quantizeBf16ColsRange(&tasks[used]);
        used++;
    }
    int ok = 1;
    for (int i = 0; i < used; i++) {
        if (handles[i] != NULL) {
            WaitForSingleObject(handles[i], INFINITE);
            CloseHandle(handles[i]);
        }
        if (tasks[i].failed) ok = 0;
    }
    return ok;
}

static void countBuffer(const char* name, int layer, buffer b) {
    weightBytes += b.size;
    if (verboseWeights) {
        fprintf(stderr, "%s[%d]: %lld bytes (%.2f MB) | Total: %lld bytes (%.2f MB)\n",
                name, layer, (long long)b.size, (double)b.size / (1024.0 * 1024.0),
                (long long)weightBytes, (double)weightBytes / (1024.0 * 1024.0));
    } else {
        printProgress();
    }
}

static void loadTensorInto(session s, tensor* t, const char* name, int layer, int rows, int cols, QuantType q, float wscale, const float* mat) {
    t->q = q;
    t->rows = rows;
    t->cols = cols;

    cachedTensor* ct = cacheFind(name, q);
    if (ct == NULL && g_pumiceOpen) ct = pumiceReadQuant(name, q, rows, cols, 1);
    if (ct == NULL) ct = tensorBuild(name, q, rows, cols, wscale, mat);

    t->data = createBufferNamed(s.dev.device, s.dev.physicalDevice, ct->data, ct->dataBytes, MEMORY_VRAM, name);
    countBuffer(name, layer, t->data);
    registerWeightBuffer(&t->data);
    if (q != QUANT_FP16) {
        int scaleBytes = quant_scale_bytes(q);
        char label[80];
        snprintf(label, sizeof(label), "%s-scale", name);
        t->scale = createBufferNamed(s.dev.device, s.dev.physicalDevice, ct->scale, scaleBytes * ct->scaleCount, MEMORY_VRAM, label);
        countBuffer(label, layer, t->scale);
        registerWeightBuffer(&t->scale);
    }
    cacheRelease(ct);
}

static void destroyTensor(session s, tensor* t) {
    if (t->data.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, t->data);
    if (t->scale.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, t->scale);
}

static void lname(char* buf, size_t cap, int L, const char* sub) {
    snprintf(buf, cap, "model.language_model.layers.%d.%s", L, sub);
}

static const sa_tensor* require(const safetensors* sf, const char* name) {
    const sa_tensor* t = sf ? safetensors_find(sf, name) : NULL;
    if (!t) {
        char msg[320];
        if (sf == NULL) {
            snprintf(msg, sizeof(msg), "cache miss for %s and safetensors not available", name);
        } else {
            snprintf(msg, sizeof(msg), "missing tensor %s", name);
        }
        fatal(msg);
    }
    return t;
}

static int findShards(const char* dir, char out[][512], int max);

static char g_weightDir[512];
static char g_ggufPath[512];
static safetensors g_shards;
static int g_shardState = 0;
static int g_gguf = 0;

static const safetensors* shardSource(void) {
    if (g_shardState != 0) return g_shardState == 1 ? &g_shards : NULL;
    const char* ggufPath = g_ggufPath[0] ? g_ggufPath : (gguf_path_is_file(g_weightDir) ? g_weightDir : NULL);
    if (ggufPath != NULL) {
        gguf g;
        if (gguf_open(&g, ggufPath, NULL, 0) != 0) {
            g_shardState = -1;
            return NULL;
        }
        int rc = gguf_as_safetensors(&g, &g_shards);
        gguf_close(&g);
        if (rc != 0) {
            g_shardState = -1;
            return NULL;
        }
        g_shardState = 1;
        return &g_shards;
    }
    char shardPaths[SA_MAX_FILES][512];
    const char* shardPtrs[SA_MAX_FILES];
    int shardCount = findShards(g_weightDir, shardPaths, SA_MAX_FILES);
    if (shardCount == 0) {
        g_shardState = -1;
        return NULL;
    }
    for (int i = 0; i < shardCount; i++) shardPtrs[i] = shardPaths[i];
    if (safetensors_open(&g_shards, shardPtrs, shardCount) != 0) {
        g_shardState = -1;
        return NULL;
    }
    g_shardState = 1;
    return &g_shards;
}

static void shardSourceClose(void) {
    if (g_shardState == 1) safetensors_close(&g_shards);
    g_shardState = 0;
}

static gguf g_q4;
static int g_q4open = 0;

static const gguf_tensor* q4req(const char* name) {
    const gguf_tensor* t = gguf_find(&g_q4, name);
    if (t == NULL) {
        char msg[320];
        snprintf(msg, sizeof(msg), "qwen4 missing tensor %s", name);
        fatal(msg);
    }
    return t;
}

static float* q4mat(const char* name, int inDim, int outDim) {
    const gguf_tensor* t = q4req(name);
    int64_t n = 0;
    float* src = gguf_tensor_load_f32(&g_q4, t, &n);
    if (src == NULL || n != (int64_t)inDim * outDim) {
        free(src);
        char msg[320];
        snprintf(msg, sizeof(msg), "qwen4 matrix size mismatch %s", name);
        fatal(msg);
    }
    float* eng = (float*)malloc(sizeof(float) * (size_t)inDim * outDim);
    transpose(src, eng, outDim, inDim);
    free(src);
    return eng;
}

static float* q4vec(const char* name, int len) {
    const gguf_tensor* t = q4req(name);
    int64_t n = 0;
    float* v = gguf_tensor_load_f32(&g_q4, t, &n);
    if (v == NULL || n != len) {
        free(v);
        char msg[320];
        snprintf(msg, sizeof(msg), "qwen4 vector size mismatch %s", name);
        fatal(msg);
    }
    return v;
}

static float* q4DeltaProj(int L, const model_dims* d) {
    char gate[128], ba[128];
    snprintf(gate, sizeof(gate), "blk.%d.attn_qkv_gate.weight", L);
    snprintf(ba, sizeof(ba), "blk.%d.ssm_beta_alpha.weight", L);
    int qkvGate = 2 * d->nQk * d->dim + 2 * d->nV * d->dim;
    float* g = q4mat(gate, d->K, qkvGate);
    float* b = q4mat(ba, d->K, 2 * d->nV);
    float* eng = (float*)malloc(sizeof(float) * (size_t)d->K * d->projN);
    for (int k = 0; k < d->K; k++) {
        float* row = eng + (size_t)k * d->projN;
        memcpy(row, g + (size_t)k * qkvGate, sizeof(float) * (size_t)qkvGate);
        for (int v = 0; v < d->nV; v++) row[d->projAOff + v] = b[(size_t)k * 2 * d->nV + d->nV + v];
        for (int v = 0; v < d->nV; v++) row[d->projBOff + v] = b[(size_t)k * 2 * d->nV + v];
    }
    free(g);
    free(b);
    if (getenv("PUMICE_Q4_NOPERM") == NULL) {
        int vGroup = d->nQk > 0 ? d->nV / d->nQk : 1;
        permuteValueHeadColumns(eng, d->K, d->projN, d->projVOff, d->dim, d->nQk, vGroup);
        permuteValueHeadColumns(eng, d->K, d->projN, d->projZOff, d->dim, d->nQk, vGroup);
        permuteValueHeadColumns(eng, d->K, d->projN, d->projAOff, 1, d->nQk, vGroup);
        permuteValueHeadColumns(eng, d->K, d->projN, d->projBOff, 1, d->nQk, vGroup);
    }
    return eng;
}

static float* pumiceReadVec(const char* name, int64_t* outLen) {
    const pumice_tensor* t = pumice_tensor_find(&g_pumice, name);
    if (t == NULL) fatal("pumice missing vector");
    int64_t bytes = 0;
    float* v = (float*)pumice_tensor_read(&g_pumice, t, &bytes);
    if (v == NULL) fatal("pumice vector read error");
    *outLen = bytes / 4;
    return v;
}

static buffer loadVecBuffer(session s, const char* hfName, int len, const char* label, int layer, int addOne, int nQk, int group) {
    char cacheName[80];
    snprintf(cacheName, sizeof(cacheName), "vec_%s_%d", label, layer);
    float* v = NULL;
    if (g_pumiceOpen) {
        int64_t n = 0;
        v = pumiceReadVec(cacheName, &n);
        if (n != len) fatal("pumice vector length mismatch");
    } else {
        const safetensors* sf = shardSource();
        const sa_tensor* t = require(sf, hfName);
        int64_t n = 0;
        v = safetensors_load_f32(sf, t, &n);
        if (!v || n != len) fatal("vector length mismatch");
        if (addOne && !g_gguf) {
            for (int i = 0; i < len; i++) v[i] += 1.0f;
        }
        if (g_gguf && strcmp(label, "aLog") == 0) {
            for (int i = 0; i < len; i++) v[i] = logf(-v[i]);
        }
        if (g_gguf) permuteValueHeads(v, 1, nQk, group);
        if (g_pumiceWriter != NULL) {
            int64_t dims[1] = {len};
            pumice_writer_tensor(g_pumiceWriter, cacheName, PUMICE_T_F32, v, (int64_t)sizeof(float) * len, dims, 1);
        }
    }
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, v, sizeof(float) * len, MEMORY_VRAM, label);
    countBuffer(label, layer, b);
    free(v);
    return b;
}

static buffer loadQ4VecEx(session s, const char* ggufName, int len, const char* label, int layer, int addOne, int logNeg, int permGroup, int nQk) {
    char cacheName[80];
    snprintf(cacheName, sizeof(cacheName), "vec_%s_%d", label, layer);
    float* v = NULL;
    if (g_pumiceOpen) {
        int64_t n = 0;
        v = pumiceReadVec(cacheName, &n);
        if (n != len) fatal("pumice vector length mismatch");
    } else {
        v = q4vec(ggufName, len);
        if (addOne) {
            for (int i = 0; i < len; i++) v[i] += 1.0f;
        }
        if (logNeg) {
            for (int i = 0; i < len; i++) v[i] = logf(-v[i]);
        }
        if (permGroup > 1) permuteValueHeads(v, 1, nQk, permGroup);
        if (g_pumiceWriter != NULL) {
            int64_t dims[1] = {len};
            pumice_writer_tensor(g_pumiceWriter, cacheName, PUMICE_T_F32, v, (int64_t)sizeof(float) * len, dims, 1);
        }
    }
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, v, sizeof(float) * len, MEMORY_VRAM, label);
    countBuffer(label, layer, b);
    free(v);
    return b;
}

static buffer loadQ4Vec(session s, const char* ggufName, int len, const char* label, int layer, int addOne) {
    return loadQ4VecEx(s, ggufName, len, label, layer, addOne, 0, 0, 1);
}

static buffer loadQ4Conv(session s, const char* ggufName, int layer, const model_dims* d) {
    int taps = d->convHist + 1;
    int len = taps * d->zqkvN;
    char cacheName[80];
    snprintf(cacheName, sizeof(cacheName), "conv_%d", layer);
    float* v = NULL;
    if (g_pumiceOpen) {
        int64_t n = 0;
        v = pumiceReadVec(cacheName, &n);
        if (n != len) fatal("pumice conv length mismatch");
    } else {
        v = q4vec(ggufName, len);
        if (getenv("PUMICE_Q4_NOPERM") == NULL) {
            int vGroup = d->nQk > 0 ? d->nV / d->nQk : 1;
            permuteValueHeads(v + (size_t)(2 * d->nQk) * (size_t)d->dim * (size_t)taps,
                              (int64_t)d->dim * taps, d->nQk, vGroup);
        }
        if (g_pumiceWriter != NULL) {
            int64_t dims[1] = {len};
            pumice_writer_tensor(g_pumiceWriter, cacheName, PUMICE_T_F32, v, (int64_t)sizeof(float) * len, dims, 1);
        }
    }
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, v, sizeof(float) * len, MEMORY_VRAM, "conv");
    countBuffer("conv", layer, b);
    free(v);
    return b;
}

static float* q4AttnProj(int L, const model_dims* d) {
    char qn[128], kn[128], vn[128];
    snprintf(qn, sizeof(qn), "blk.%d.attn_q.weight", L);
    snprintf(kn, sizeof(kn), "blk.%d.attn_k.weight", L);
    snprintf(vn, sizeof(vn), "blk.%d.attn_v.weight", L);
    int hd = d->headDim;
    int qCols = 2 * d->heads * hd;
    int kvCols = d->kvHeads * hd;
    float* qg = q4mat(qn, d->K, qCols);
    float* k = q4mat(kn, d->K, kvCols);
    float* v = q4mat(vn, d->K, kvCols);
    float* eng = (float*)malloc(sizeof(float) * (size_t)d->K * d->qkvN);
    for (int r = 0; r < d->K; r++) {
        float* dst = eng + (size_t)r * d->qkvN;
        const float* qrow = qg + (size_t)r * qCols;
        for (int c = 0; c < d->qOff; c++) {
            int head = c / hd, dim = c % hd;
            dst[c] = qrow[head * (2 * hd) + dim];
        }
        for (int c = 0; c < d->qOff; c++) {
            int head = c / hd, dim = c % hd;
            dst[d->gOff + c] = qrow[head * (2 * hd) + hd + dim];
        }
        memcpy(dst + d->kOff, k + (size_t)r * kvCols, sizeof(float) * kvCols);
        memcpy(dst + d->vOff, v + (size_t)r * kvCols, sizeof(float) * kvCols);
    }
    free(qg);
    free(k);
    free(v);
    return eng;
}

static float* buildEngineMatrix(const safetensors* sf, const char** hfNames, int hfCount, int engineRows, int* outCols) {
    int total = 0;
    int sizes[32];
    if (hfCount > 32) fatal("too many concat sources");
    for (int i = 0; i < hfCount; i++) {
        const sa_tensor* t = require(sf, hfNames[i]);
        if (t->ndim < 2) fatal("matrix tensor expected");
        sizes[i] = (int)t->shape[0];
        total += sizes[i];
    }
    float* eng = (float*)malloc(sizeof(float) * (size_t)total * engineRows);
    int off = 0;
    for (int i = 0; i < hfCount; i++) {
        const sa_tensor* t = safetensors_find(sf, hfNames[i]);
        if (t->ndim == 2 && t->shape[0] == sizes[i] && t->shape[1] == engineRows &&
            (t->dtype == SA_DTYPE_BF16 || t->dtype == SA_DTYPE_F16)) {
            if (!safetensors_transpose_into_f32(sf, t, sizes[i], engineRows, eng, total, off)) fatal("matrix read error");
            off += sizes[i];
            continue;
        }
        int64_t n = 0;
        float* src = safetensors_load_f32(sf, t, &n);
        if (!src || n != (int64_t)sizes[i] * engineRows) {
            char buf[256];
            snprintf(buf, sizeof(buf), "matrix length mismatch: %s got=%lld want=%lld", hfNames[i], (long long)n, (long long)sizes[i] * engineRows);
            fatal(buf);
        }
        transposeInto(src, eng, sizes[i], engineRows, total, off);
        free(src);
        off += sizes[i];
    }
    *outCols = total;
    return eng;
}

static float* buildQkvMatrix(const safetensors* sf, const char* qn, const char* kn, const char* vn, int engineRows, int headDim, int heads, int* outCols) {
    const sa_tensor* tq = require(sf, qn);
    const sa_tensor* tk = require(sf, kn);
    const sa_tensor* tv = require(sf, vn);
    int qRows = (int)tq->shape[0];
    int kRows = (int)tk->shape[0];
    int vRows = (int)tv->shape[0];
    int total = qRows + kRows + vRows;
    int hd = headDim;
    int qPart = heads * hd;

    float* hf = (float*)malloc(sizeof(float) * (size_t)total * engineRows);

    int64_t n = 0;
    float* src = safetensors_load_f32(sf, tq, &n);
    if (!src || n != (int64_t)qRows * engineRows) fatal("q proj length mismatch");
    for (int c = 0; c < qRows; c++) {
        int head, dim, srcRow;
        if (c < qPart) {
            head = c / hd;
            dim = c % hd;
            srcRow = head * (2 * hd) + dim;
        } else {
            head = (c - qPart) / hd;
            dim = (c - qPart) % hd;
            srcRow = head * (2 * hd) + hd + dim;
        }
        memcpy(hf + (size_t)c * engineRows, src + (size_t)srcRow * engineRows, sizeof(float) * engineRows);
    }
    free(src);

    float* sk = safetensors_load_f32(sf, tk, &n);
    if (!sk || n != (int64_t)kRows * engineRows) fatal("k proj length mismatch");
    memcpy(hf + (size_t)qRows * engineRows, sk, sizeof(float) * n);
    free(sk);

    float* sv = safetensors_load_f32(sf, tv, &n);
    if (!sv || n != (int64_t)vRows * engineRows) fatal("v proj length mismatch");
    memcpy(hf + (size_t)(qRows + kRows) * engineRows, sv, sizeof(float) * n);
    free(sv);

    float* eng = (float*)malloc(sizeof(float) * (size_t)total * engineRows);
    transpose(hf, eng, total, engineRows);
    free(hf);
    *outCols = total;
    return eng;
}

typedef struct {
    const char* path;
    int64_t offset;
    int V;
    int K;
    uint16_t* tw;
    int startToken;
    int endToken;
    int failed;
} embed_bf16_task;

static void loadEmbedBf16Range(embed_bf16_task* t) {
    const int chunk = 64;
    FILE* f = fopen(t->path, "rb");
    if (f == NULL) {
        t->failed = 1;
        return;
    }
    size_t cap = (size_t)chunk * (size_t)t->K;
    uint16_t* raw = (uint16_t*)malloc(sizeof(uint16_t) * cap);
    uint16_t* conv = (uint16_t*)malloc(sizeof(uint16_t) * cap);
    if (raw == NULL || conv == NULL) {
        free(raw);
        free(conv);
        fclose(f);
        t->failed = 1;
        return;
    }
    for (int n0 = t->startToken; n0 < t->endToken; n0 += chunk) {
        int n = t->endToken - n0;
        if (n > chunk) n = chunk;
        int64_t pos = t->offset + (int64_t)n0 * (int64_t)t->K * 2;
        size_t count = (size_t)n * (size_t)t->K;
        if (_fseeki64(f, pos, SEEK_SET) != 0 || fread(raw, sizeof(uint16_t), count, f) != count) {
            t->failed = 1;
            break;
        }
        for (size_t i = 0; i < count; i++) conv[i] = float_to_fp16(bf16_to_float(raw[i]));
        for (int kb = 0; kb < t->K / 8; kb++) {
            for (int r = 0; r < n; r++) {
                memcpy(t->tw + (((size_t)kb * (size_t)t->V + (size_t)(n0 + r)) * 8),
                       conv + ((size_t)r * (size_t)t->K + (size_t)kb * 8), 8 * sizeof(uint16_t));
            }
        }
    }
    free(raw);
    free(conv);
    fclose(f);
}

static DWORD WINAPI loadEmbedBf16Thread(LPVOID p) {
    loadEmbedBf16Range((embed_bf16_task*)p);
    return 0;
}

static int loadEmbedBf16Fast(const char* path, int64_t offset, int V, int K, uint16_t* tw) {
    embed_bf16_task base;
    base.path = path;
    base.offset = offset;
    base.V = V;
    base.K = K;
    base.tw = tw;
    base.startToken = 0;
    base.endToken = V;
    base.failed = 0;
    int chunks = (V + 3) / 4;
    int threads = conversionThreads();
    if (threads > chunks) threads = chunks;
    if ((int64_t)V * K < 262144) threads = 1;
    if (threads <= 1) {
        loadEmbedBf16Range(&base);
        return !base.failed;
    }
    HANDLE handles[12];
    embed_bf16_task tasks[12];
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int c0 = i * chunks / threads;
        int c1 = (i + 1) * chunks / threads;
        if (c0 == c1) continue;
        tasks[used] = base;
        tasks[used].startToken = c0 * 4;
        tasks[used].endToken = c1 * 4;
        if (tasks[used].endToken > V) tasks[used].endToken = V;
        handles[used] = CreateThread(NULL, 0, loadEmbedBf16Thread, &tasks[used], 0, NULL);
        if (handles[used] == NULL) loadEmbedBf16Range(&tasks[used]);
        used++;
    }
    int ok = 1;
    for (int i = 0; i < used; i++) {
        if (handles[i] != NULL) {
            WaitForSingleObject(handles[i], INFINITE);
            CloseHandle(handles[i]);
        }
        if (tasks[i].failed) ok = 0;
    }
    return ok;
}

static void loadEmbedLike(session s, const char* const* candPaths, int candCount, const char* hfName, const char* name, int V, int K, buffer* out) {
    cachedTensor* ct = cacheFind(name, QUANT_FP16);
    if (ct == NULL && g_pumiceOpen) ct = pumiceReadQuant(name, QUANT_FP16, K, V, 1);
    if (ct == NULL) {
        const sa_tensor* t = NULL;
        safetensors sfCand;
        int opened = 0;
        for (int i = 0; i < candCount && t == NULL; i++) {
            if (candPaths[i] == NULL) continue;
            const char* p = candPaths[i];
            if (safetensors_open(&sfCand, &p, 1) == 0) {
                t = safetensors_find(&sfCand, hfName);
                if (t != NULL) {
                    opened = 1;
                } else {
                    safetensors_close(&sfCand);
                }
            }
        }
        const safetensors* sfUse = opened ? &sfCand : shardSource();
        if (t == NULL && sfUse != NULL) t = safetensors_find(sfUse, hfName);
        if (t == NULL) t = require(sfUse, hfName);
        if (t->ndim < 2 || t->shape[0] != V || t->shape[1] != K) fatal("embedding shape mismatch");
        if (t->dtype == SA_DTYPE_BF16 && K % 8 == 0) {
            uint16_t* tw = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)K * V);
            if (tw == NULL) fatal("out of host memory: embedding");
            if (!loadEmbedBf16Fast(sfUse->paths[t->fileIndex], t->offset, V, K, tw)) {
                free(tw);
                fatal("embedding read error");
            }
            ct = cacheStore(name, QUANT_FP16, K, V, (uint8_t*)tw, K * V * 2, NULL, 0);
            pumiceExportTensor(ct);
            if (opened) safetensors_close(&sfCand);
        } else {
            uint16_t* eng = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)K * V);
            if (t->dtype == SA_DTYPE_BF16) {
                uint16_t* raw = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)V * K);
                FILE* f = sfUse->files[t->fileIndex];
                _fseeki64(f, t->offset, SEEK_SET);
                if (fread(raw, sizeof(uint16_t), (size_t)V * K, f) != (size_t)V * K) fatal("embedding read error");
                for (int v = 0; v < V; v++) {
                    for (int k = 0; k < K; k++) {
                        eng[(size_t)k * V + v] = float_to_fp16(bf16_to_float(raw[(size_t)v * K + k]));
                    }
                }
                free(raw);
            } else {
                int64_t n = 0;
                float* src = safetensors_load_f32(sfUse, t, &n);
                if (!src || n != (int64_t)V * K) fatal("embedding read error");
                for (int v = 0; v < V; v++) {
                    for (int k = 0; k < K; k++) {
                        eng[(size_t)k * V + v] = float_to_fp16(src[(size_t)v * K + k]);
                    }
                }
                free(src);
            }
            uint16_t* tw = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)K * V);
            transpose_block16((uint8_t*)eng, (uint8_t*)tw, K, V, QUANT_FP16);
            free(eng);
            ct = cacheStore(name, QUANT_FP16, K, V, (uint8_t*)tw, K * V * 2, NULL, 0);
            pumiceExportTensor(ct);
            if (opened) safetensors_close(&sfCand);
        }
    }
    *out = createBufferNamed(s.dev.device, s.dev.physicalDevice, ct->data, ct->dataBytes, MEMORY_VRAM, name);
    countBuffer(name, -1, *out);
    registerWeightBuffer(out);
    cacheRelease(ct);
}

static const sa_tensor* resolveEmbedSource(const char* const* candPaths, int candCount, const char* hfName, safetensors* sfCand, int* openedOut) {
    const sa_tensor* t = NULL;
    int opened = 0;
    for (int i = 0; i < candCount && t == NULL; i++) {
        if (candPaths[i] == NULL) continue;
        const char* p = candPaths[i];
        if (safetensors_open(sfCand, &p, 1) == 0) {
            t = safetensors_find(sfCand, hfName);
            if (t != NULL) opened = 1;
            else safetensors_close(sfCand);
        }
    }
    *openedOut = opened;
    return t;
}

static uint16_t* readEmbedBf16(const safetensors* sfUse, const sa_tensor* t, int V, int K) {
    uint16_t* bf = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)V * K);
    if (bf == NULL) fatal("out of host memory: lm_head source");
    if (t->dtype == SA_DTYPE_BF16) {
        FILE* f = sfUse->files[t->fileIndex];
        _fseeki64(f, t->offset, SEEK_SET);
        if (fread(bf, sizeof(uint16_t), (size_t)V * K, f) != (size_t)V * K) fatal("lm_head read error");
    } else {
        int64_t n = 0;
        float* src = safetensors_load_f32(sfUse, t, &n);
        if (!src || n != (int64_t)V * K) fatal("lm_head read error");
        for (int64_t i = 0; i < (int64_t)V * K; i++) bf[i] = float_to_bf16(src[i]);
        free(src);
    }
    return bf;
}

static void loadLmHead(session s, const char* const* candPaths, int candCount, const char* hfName, int V, int K, QuantType q, model_weights* w) {
    w->lmHeadQuant = QUANT_FP16;
    if (q != QUANT_FP16 && !quant_is_block(q)) q = QUANT_Q8_256;
    if (q == QUANT_FP16) {
        loadEmbedLike(s, candPaths, candCount, hfName, "lmHead", V, K, &w->lmHead);
        return;
    }
    cachedTensor* ct = cacheFind("lmHead", q);
    if (ct == NULL && g_pumiceOpen) ct = pumiceReadQuant("lmHead", q, K, V, 1);
    if (ct == NULL) {
        safetensors sfCand;
        int opened = 0;
        const sa_tensor* t = resolveEmbedSource(candPaths, candCount, hfName, &sfCand, &opened);
        const safetensors* sfUse = opened ? &sfCand : shardSource();
        if (t == NULL && sfUse != NULL) t = safetensors_find(sfUse, hfName);
        if (t == NULL) t = require(sfUse, hfName);
        if (t->ndim < 2 || t->shape[0] != V || t->shape[1] != K) fatal("lm_head shape mismatch");
        int isQ8 = quant_is_q8(q);
        int64_t dataBytes = isQ8 ? (int64_t)K * V : (int64_t)K * V / 2;
        int scaleCount = (int)quant_scale_count(q, K, V);
        uint16_t* bf = readEmbedBf16(sfUse, t, V, K);
        uint8_t* tw = (uint8_t*)malloc((size_t)dataBytes);
        uint16_t* scale = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)scaleCount);
        if (!quantizeBf16ColumnsToBlocks(bf, K, V, q, tw, scale)) fatal("out of host memory: lm_head conversion");
        free(bf);
        ct = cacheStore("lmHead", q, K, V, tw, (int)dataBytes, scale, scaleCount);
        pumiceExportTensor(ct);
        if (opened) safetensors_close(&sfCand);
    }
    w->lmHeadT.q = q;
    w->lmHeadT.rows = K;
    w->lmHeadT.cols = V;
    w->lmHeadT.data = createBufferNamed(s.dev.device, s.dev.physicalDevice, ct->data, ct->dataBytes, MEMORY_VRAM, "lmHead");
    countBuffer("lmHead", -1, w->lmHeadT.data);
    registerWeightBuffer(&w->lmHeadT.data);
    int scaleBytes = quant_scale_bytes(q);
    w->lmHeadT.scale = createBufferNamed(s.dev.device, s.dev.physicalDevice, ct->scale, scaleBytes * ct->scaleCount, MEMORY_VRAM, "lmHead-scale");
    countBuffer("lmHead-scale", -1, w->lmHeadT.scale);
    registerWeightBuffer(&w->lmHeadT.scale);
    cacheRelease(ct);
    w->lmHeadQuant = q;
}

static buffer loadConv(session s, const char* name, int layer, const model_dims* d) {
    char cacheName[80];
    snprintf(cacheName, sizeof(cacheName), "conv_%d", layer);
    float* v = NULL;
    int64_t n = 0;
    if (g_pumiceOpen) {
        v = pumiceReadVec(cacheName, &n);
    } else {
        const safetensors* sf = shardSource();
        const sa_tensor* t = require(sf, name);
        v = safetensors_load_f32(sf, t, &n);
        if (!v) fatal("conv read error");
        if (g_gguf) {
            int taps = d->convHist + 1;
            permuteValueHeads(v + (size_t)(2 * d->nQk) * (size_t)d->dim * (size_t)taps,
                              (int64_t)d->dim * taps, d->nQk, d->nV / d->nQk);
        }
        if (g_pumiceWriter != NULL) {
            int64_t dims[1] = {n};
            pumice_writer_tensor(g_pumiceWriter, cacheName, PUMICE_T_F32, v, n * 4, dims, 1);
        }
    }
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, v, sizeof(float) * n, MEMORY_VRAM, cacheName);
    countBuffer("conv", layer, b);
    free(v);
    return b;
}

static buffer loadRouterFp16(session s, const char* hfName, int K, int N, const char* cacheName, int layer) {
    int64_t bytes = (int64_t)K * N * 2;
    cachedTensor* ct = cacheFind(cacheName, QUANT_FP16);
    if (ct == NULL && g_pumiceOpen) ct = pumiceReadQuant(cacheName, QUANT_FP16, K, N, 1);
    if (ct == NULL) {
        const safetensors* sf = shardSource();
        const sa_tensor* t = require(sf, hfName);
        if (t->ndim != 2 || t->shape[0] != N || t->shape[1] != K) fatal("router shape mismatch");
        int64_t n = 0;
        float* src = safetensors_load_f32(sf, t, &n);
        if (!src || n != (int64_t)N * K) fatal("router length mismatch");
        uint16_t* eng = (uint16_t*)malloc((size_t)bytes);
        for (int e = 0; e < N; e++) {
            for (int k = 0; k < K; k++) {
                eng[(size_t)k * N + e] = float_to_fp16(src[(size_t)e * K + k]);
            }
        }
        free(src);
        uint16_t* tw = (uint16_t*)malloc((size_t)bytes);
        transpose_block16((uint8_t*)eng, (uint8_t*)tw, K, N, QUANT_FP16);
        free(eng);
        ct = cacheStore(cacheName, QUANT_FP16, K, N, (uint8_t*)tw, (int)bytes, NULL, 0);
        pumiceExportTensor(ct);
    }
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, ct->data, ct->dataBytes, MEMORY_VRAM, cacheName);
    countBuffer(cacheName, layer, b);
    cacheRelease(ct);
    return b;
}

typedef struct expert_pool_build {
    cachedTensor* ct;
    char name[64];
    int rows;
    int cols;
    int experts;
} expert_pool_build;

static void expertPoolSplit(session s, expert_pool* p, const expert_pool_build* b, int vramExperts, int layer, const char* label) {
    int rows = b->rows;
    int cols = b->cols;
    int experts = b->experts;
    if (vramExperts > experts - 1) vramExperts = experts - 1;
    if (vramExperts < 1) vramExperts = 1;
    int vramCount = vramExperts + 1;
    int ramCount = experts - 1 - vramExperts;
    int64_t dataStride = (int64_t)rows * cols / 2;
    int64_t scaleStride = (int64_t)quant_scale_bytes(b->ct->q) * quant_scale_count(b->ct->q, rows, cols);

    uint8_t* vramData;
    uint16_t* vramScale;
    if (ramCount == 0) {
        vramData = b->ct->data;
        vramScale = (uint16_t*)b->ct->scale;
    } else {
        vramData = (uint8_t*)malloc((size_t)(dataStride * vramCount));
        vramScale = (uint16_t*)malloc((size_t)(scaleStride * vramCount));
        memcpy(vramData, b->ct->data, (size_t)(dataStride * vramExperts));
        memcpy(vramData + dataStride * vramExperts, (uint8_t*)b->ct->data + dataStride * (experts - 1), (size_t)dataStride);
        memcpy(vramScale, b->ct->scale, (size_t)(scaleStride * vramExperts));
        memcpy((uint8_t*)vramScale + scaleStride * vramExperts, (uint8_t*)b->ct->scale + scaleStride * (experts - 1), (size_t)scaleStride);
    }

    char name[80];
    snprintf(name, sizeof(name), "%s%d-vram", label, layer);
    p->vramData = createBufferNamed(s.dev.device, s.dev.physicalDevice, vramData, dataStride * vramCount, MEMORY_VRAM, name);
    snprintf(name, sizeof(name), "%s%d-vram-scale", label, layer);
    p->vramScale = createBufferNamed(s.dev.device, s.dev.physicalDevice, vramScale, scaleStride * vramCount, MEMORY_VRAM, name);
    registerWeightBuffer(&p->vramData);
    registerWeightBuffer(&p->vramScale);

    if (ramCount > 0) {
        snprintf(name, sizeof(name), "%s%d-ram", label, layer);
        p->ramData = createBufferNamed(s.dev.device, s.dev.physicalDevice,
                                       (uint8_t*)b->ct->data + dataStride * vramExperts,
                                       dataStride * ramCount, MEMORY_RAM, name);
        snprintf(name, sizeof(name), "%s%d-ram-scale", label, layer);
        p->ramScale = createBufferNamed(s.dev.device, s.dev.physicalDevice,
                                        (uint8_t*)b->ct->scale + scaleStride * vramExperts,
                                        scaleStride * ramCount, MEMORY_RAM, name);
    }

    if (vramData != b->ct->data) {
        free(vramData);
        free(vramScale);
    }

    p->vramExperts = vramCount;
    p->ramBase = vramCount;
    p->expertCount = experts;
    p->rows = rows;
    p->cols = cols;
    p->q = b->ct->q;
    p->dataStride = dataStride;
    p->scaleStride = scaleStride;
    p->ramExperts = ramCount;
    countBuffer(label, layer, p->vramData);
}

static void destroyExpertPool(session s, expert_pool* p) {
    destroyBuffer(s.dev.device, p->vramData);
    destroyBuffer(s.dev.device, p->vramScale);
    if (p->ramData.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, p->ramData);
    if (p->ramScale.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, p->ramScale);
}

static cachedTensor* expertPoolAcquire(const char* cacheName, QuantType q, int rows, int cols, int experts) {
    cachedTensor* ct = cacheFind(cacheName, q);
    if (ct != NULL) return ct;
    if (g_pumiceOpen) return pumiceReadQuant(cacheName, q, rows, cols, experts);
    return NULL;
}

static void readBf16Row(const safetensors* sf, const sa_tensor* t, int64_t row, int64_t count, float* dst) {
    FILE* f = fopen(sf->paths[t->fileIndex], "rb");
    if (f == NULL) fatal("expert shard open error");
    int64_t pos = t->offset + row * count * 2;
    uint16_t* raw = (uint16_t*)malloc((size_t)count * 2);
    if (raw == NULL || _fseeki64(f, pos, SEEK_SET) != 0 ||
        fread(raw, 2, (size_t)count, f) != (size_t)count) {
        fclose(f);
        free(raw);
        fatal("expert read error");
    }
    fclose(f);
    for (int64_t i = 0; i < count; i++) dst[i] = bf16_to_float(raw[i]);
    free(raw);
}

typedef struct {
    const safetensors* sf;
    const sa_tensor* t1;
    const sa_tensor* t2;
    const int* hfSrcRows;
    int rows;
    int cols;
    int block;
    int64_t dataBytes;
    int scaleCount;
    uint8_t* poolData;
    uint16_t* poolScale;
    int startE;
    int endE;
    int failed;
} expert_q4_task;

static void expertQ4Range(expert_q4_task* t) {
    int isGu = t->t2 != NULL;
    int halfCols = isGu ? t->cols / 2 : t->cols;
    int64_t elemCount = (int64_t)halfCols * t->rows;
    int64_t byteCount = elemCount * 2;
    FILE* f1 = fopen(t->sf->paths[t->t1->fileIndex], "rb");
    FILE* f2 = isGu ? fopen(t->sf->paths[t->t2->fileIndex], "rb") : NULL;
    uint16_t* raw = (uint16_t*)malloc((size_t)byteCount);
    float* vals = (float*)malloc(sizeof(float) * (size_t)t->rows);
    if (f1 == NULL || (isGu && f2 == NULL) || raw == NULL || vals == NULL) {
        free(vals);
        free(raw);
        if (f2 != NULL) fclose(f2);
        if (f1 != NULL) fclose(f1);
        t->failed = 1;
        return;
    }
    for (int e = t->startE; e < t->endE; e++) {
        uint8_t* dst = t->poolData + (size_t)e * (size_t)t->dataBytes;
        uint16_t* dstScale = t->poolScale + (size_t)e * (size_t)t->scaleCount;
        int64_t row = t->hfSrcRows[e];
        if (isGu) {
            int64_t pos = t->t1->offset + row * byteCount;
            if (_fseeki64(f1, pos, SEEK_SET) != 0 || fread(raw, sizeof(uint16_t), (size_t)elemCount, f1) != (size_t)elemCount) {
                t->failed = 1;
                break;
            }
            for (int c = 0; c < halfCols; c++) {
                quantizeBf16ColumnToBlocks(raw + (size_t)c * (size_t)t->rows, vals, t->rows, t->cols, c, t->block, 0, dst, dstScale);
            }
            pos = t->t2->offset + row * byteCount;
            if (_fseeki64(f2, pos, SEEK_SET) != 0 || fread(raw, sizeof(uint16_t), (size_t)elemCount, f2) != (size_t)elemCount) {
                t->failed = 1;
                break;
            }
            for (int c = 0; c < halfCols; c++) {
                quantizeBf16ColumnToBlocks(raw + (size_t)c * (size_t)t->rows, vals, t->rows, t->cols, halfCols + c, t->block, 0, dst, dstScale);
            }
        } else {
            int64_t pos = t->t1->offset + row * byteCount;
            if (_fseeki64(f1, pos, SEEK_SET) != 0 || fread(raw, sizeof(uint16_t), (size_t)elemCount, f1) != (size_t)elemCount) {
                t->failed = 1;
                break;
            }
            for (int c = 0; c < t->cols; c++) {
                quantizeBf16ColumnToBlocks(raw + (size_t)c * (size_t)t->rows, vals, t->rows, t->cols, c, t->block, 0, dst, dstScale);
            }
        }
    }
    free(vals);
    free(raw);
    if (f2 != NULL) fclose(f2);
    fclose(f1);
}

static DWORD WINAPI expertQ4Thread(LPVOID p) {
    expertQ4Range((expert_q4_task*)p);
    return 0;
}

static int expertQ4Parallel(const safetensors* sf, const sa_tensor* t1, const sa_tensor* t2, const int* hfSrcRows,
                            int rows, int cols, int block, int64_t dataBytes, int scaleCount,
                            uint8_t* poolData, uint16_t* poolScale, int count) {
    expert_q4_task base;
    base.sf = sf;
    base.t1 = t1;
    base.t2 = t2;
    base.hfSrcRows = hfSrcRows;
    base.rows = rows;
    base.cols = cols;
    base.block = block;
    base.dataBytes = dataBytes;
    base.scaleCount = scaleCount;
    base.poolData = poolData;
    base.poolScale = poolScale;
    base.startE = 0;
    base.endE = count;
    base.failed = 0;
    int threads = conversionThreads();
    if (threads > count) threads = count;
    if (threads <= 1) {
        expertQ4Range(&base);
        return !base.failed;
    }
    HANDLE handles[12];
    expert_q4_task tasks[12];
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int begin = i * count / threads;
        int end = (i + 1) * count / threads;
        if (begin == end) continue;
        tasks[used] = base;
        tasks[used].startE = begin;
        tasks[used].endE = end;
        handles[used] = CreateThread(NULL, 0, expertQ4Thread, &tasks[used], 0, NULL);
        if (handles[used] == NULL) expertQ4Range(&tasks[used]);
        used++;
    }
    int ok = 1;
    for (int i = 0; i < used; i++) {
        if (handles[i] != NULL) {
            WaitForSingleObject(handles[i], INFINITE);
            CloseHandle(handles[i]);
        }
        if (tasks[i].failed) ok = 0;
    }
    return ok;
}

static void expertPoolBuildLayer(const safetensors* sf, const char* hfName, const char* hfUpName, int rows, int cols, int experts, QuantType q,
                                 const int* hfSrcRows, int hfSrcCount, const char* sharedName, const char* sharedUpName,
                                 const char* cacheName, expert_pool_build* out) {
    int scaleCount = (int)quant_scale_count(q, rows, cols);
    int64_t dataBytes = (int64_t)rows * cols / 2;
    uint8_t* poolData = (uint8_t*)malloc((size_t)(dataBytes * experts));
    uint16_t* poolScale = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)scaleCount * experts);

    int fast = 0;
    const sa_tensor* ft1 = NULL;
    const sa_tensor* ft2 = NULL;
    if (quant_is_q4(q) && rows % 32 == 0 && hfSrcCount > 0) {
        if (hfUpName != NULL) {
            const sa_tensor* tg = safetensors_find(sf, hfName);
            const sa_tensor* tu = safetensors_find(sf, hfUpName);
            int halfCols = cols / 2;
            if (tg != NULL && tu != NULL && tg->dtype == SA_DTYPE_BF16 && tu->dtype == SA_DTYPE_BF16 &&
                tg->ndim == 3 && tu->ndim == 3 &&
                tg->shape[0] == hfSrcCount && tu->shape[0] == hfSrcCount &&
                tg->shape[1] == halfCols && tu->shape[1] == halfCols &&
                tg->shape[2] == rows && tu->shape[2] == rows) {
                fast = 1;
                ft1 = tg;
                ft2 = tu;
            }
        } else {
            const sa_tensor* t = safetensors_find(sf, hfName);
            if (t != NULL && t->dtype == SA_DTYPE_BF16 && t->ndim == 3 &&
                t->shape[0] == hfSrcCount && t->shape[1] == cols && t->shape[2] == rows) {
                fast = 1;
                ft1 = t;
            }
        }
    }
    if (fast) {
        if (!expertQ4Parallel(sf, ft1, ft2, hfSrcRows, rows, cols, quant_block(q), dataBytes, scaleCount,
                              poolData, poolScale, hfSrcCount)) {
            fatal("expert read error");
        }
    }

    int startE = fast ? hfSrcCount : 0;
    for (int e = startE; e < experts; e++) {
        float* eng = NULL;
        if (e < hfSrcCount) {
            if (hfUpName != NULL) {
                const sa_tensor* tg = require(sf, hfName);
                const sa_tensor* tu = require(sf, hfUpName);
                int halfCols = cols / 2;
                if (tg->ndim != 3 || tg->shape[0] != hfSrcCount || tg->shape[1] != halfCols || tg->shape[2] != rows) fatal("expert gate shape mismatch");
                if (tu->ndim != 3 || tu->shape[0] != hfSrcCount || tu->shape[1] != halfCols || tu->shape[2] != rows) fatal("expert up shape mismatch");
                int64_t half = (int64_t)halfCols * rows;
                eng = (float*)malloc(sizeof(float) * (size_t)cols * rows);
                readBf16Row(sf, tg, hfSrcRows[e], half, eng);
                readBf16Row(sf, tu, hfSrcRows[e], half, eng + half);
            } else {
                const sa_tensor* t = require(sf, hfName);
                if (t->ndim != 3 || t->shape[0] != hfSrcCount || t->shape[1] != cols || t->shape[2] != rows) fatal("expert tensor shape mismatch");
                eng = (float*)malloc(sizeof(float) * (size_t)cols * rows);
                readBf16Row(sf, t, hfSrcRows[e], (int64_t)cols * rows, eng);
            }
        } else if (sharedUpName != NULL) {
            const sa_tensor* tg = require(sf, sharedName);
            const sa_tensor* tu = require(sf, sharedUpName);
            if (tg->ndim != 2 || tg->shape[0] != cols / 2 || tg->shape[1] != rows) fatal("shared expert gate shape mismatch");
            if (tu->ndim != 2 || tu->shape[0] != cols / 2 || tu->shape[1] != rows) fatal("shared expert up shape mismatch");
            int64_t half = (int64_t)(cols / 2) * rows;
            int64_t got = 0;
            float* gate = safetensors_load_f32(sf, tg, &got);
            if (!gate || got != half) fatal("shared expert gate length mismatch");
            float* up = safetensors_load_f32(sf, tu, &got);
            if (!up || got != half) fatal("shared expert up length mismatch");
            eng = (float*)malloc(sizeof(float) * (size_t)cols * rows);
            memcpy(eng, gate, sizeof(float) * (size_t)half);
            memcpy(eng + half, up, sizeof(float) * (size_t)half);
            free(gate);
            free(up);
        } else {
            const sa_tensor* t = require(sf, sharedName);
            if (t->ndim != 2 || t->shape[0] != cols || t->shape[1] != rows) fatal("shared expert shape mismatch");
            int64_t got = 0;
            eng = safetensors_load_f32(sf, t, &got);
            if (!eng || got != (int64_t)cols * rows) fatal("shared expert length mismatch");
        }
        float* hf = eng;
        eng = (float*)malloc(sizeof(float) * (size_t)rows * cols);
        transpose(hf, eng, cols, rows);
        free(hf);
        QuantizedData qd = quantizeDataQ4(eng, rows, cols, q);
        free(eng);
        transpose_block16(qd.data, poolData + (size_t)e * dataBytes, rows, cols, q);
        free(qd.data);
        for (int i = 0; i < scaleCount; i++) poolScale[(size_t)e * scaleCount + i] = float_to_fp16(qd.scale[i]);
        free(qd.scale);
    }

    out->ct = cacheStore(cacheName, q, rows, cols, poolData, (int)(dataBytes * experts), poolScale, scaleCount * experts);
    pumiceExportPool(out->ct, experts);
    snprintf(out->name, sizeof(out->name), "%s", cacheName);
    out->rows = rows;
    out->cols = cols;
    out->experts = experts;
}

static int findShards(const char* dir, char out[][512], int max) {
    char pattern[512];
    snprintf(pattern, sizeof(pattern), "%s/model*.safetensors", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    int count = 0;
    do {
        if (count >= max) break;
        snprintf(out[count], 512, "%s/%s", dir, fd.cFileName);
        count++;
    } while (FindNextFileA(h, &fd));
    FindClose(h);

    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (strcmp(out[i], out[j]) > 0) {
                char tmp[512];
                strcpy(tmp, out[i]);
                strcpy(out[i], out[j]);
                strcpy(out[j], tmp);
            }
        }
    }
    return count;
}

static int findVocabFile(const char* dir, const char* prefix, int V, char* out, size_t cap) {
    char pattern[512];
    snprintf(pattern, sizeof(pattern), "%s/vocab/%s.%d.safetensors", dir, prefix, V);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    snprintf(out, cap, "%s/vocab/%s", dir, fd.cFileName);
    FindClose(h);
    return 1;
}

static int readWholeFile(const char* path, uint8_t** out, int64_t* outLen) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return 0;
    _fseeki64(f, 0, SEEK_END);
    int64_t n = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc((size_t)n + 1);
    if (buf == NULL || (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n)) {
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);
    *out = buf;
    *outLen = n;
    return 1;
}

static void exportBytes(pumice_writer* w, const char* dir, const char* name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    uint8_t* buf = NULL;
    int64_t n = 0;
    if (!readWholeFile(path, &buf, &n)) return;
    int64_t dims[1] = {n};
    pumice_writer_tensor(w, name, PUMICE_T_BYTES, buf, n, dims, 1);
    free(buf);
}

static void exportTokenizer(pumice_writer* w, const model_config* spec, const char* modelDir, const char* weightDir) {
    char dir[512];
    if (spec->pruned) snprintf(dir, sizeof(dir), "%s/vocab", modelDir);
    else snprintf(dir, sizeof(dir), "%s", modelDir);

    char probe[512];
    snprintf(probe, sizeof(probe), "%s/tokenizer.json", dir);
    if (fopen(probe, "rb") != NULL) {
        exportBytes(w, dir, "tokenizer.json");
        exportBytes(w, dir, "tokenizer_config.json");
        exportBytes(w, dir, "vocab.json");
        if (spec->pruned) exportBytes(w, dir, "mapping.npy");
        return;
    }

    const char* ggufPath = g_ggufPath[0] ? g_ggufPath : (gguf_path_is_file(weightDir) ? weightDir : NULL);
    if (ggufPath == NULL) return;
    gguf g;
    if (gguf_open(&g, ggufPath, NULL, 0) != 0) return;
    char** toks = NULL;
    char** merges = NULL;
    int32_t* ttypes = NULL;
    int64_t nTok = 0, nMerge = 0, nType = 0;
    if (gguf_meta_str_array(&g, "tokenizer.ggml.tokens", &toks, &nTok)) {
        pumice_writer_str_array(w, "tokenizer.tokens", (const char* const*)toks, nTok);
    }
    if (gguf_meta_str_array(&g, "tokenizer.ggml.merges", &merges, &nMerge)) {
        pumice_writer_str_array(w, "tokenizer.merges", (const char* const*)merges, nMerge);
    }
    if (gguf_meta_i32_array(&g, "tokenizer.ggml.token_type", &ttypes, &nType)) {
        pumice_writer_i32(w, "tokenizer.token_type", ttypes, nType);
    }
    gguf_str_array_free(toks, nTok);
    gguf_str_array_free(merges, nMerge);
    free(ttypes);
    gguf_close(&g);
}

typedef struct {
    FILE* src;
    int64_t srcOffset;
    int64_t rows;
    int dim;
    int block;
    int blocksPerRow;
    int rowBytes;
    int isQ8;
    int64_t totalBytes;
    int64_t reportedPct;
    uint16_t* scales;
    uint16_t* raw;
    int64_t rawRows;
    const char* error;
} engram_export;

typedef struct {
    engram_export* e;
    const uint16_t* raw;
    uint8_t* dst;
    int64_t firstRow;
    int64_t rowCount;
    int failed;
} engram_quant_task;

static void engramQuantizeRow(const float* vals, const engram_export* e, uint8_t* out, uint16_t* scaleOut) {
    memset(out, 0, (size_t)e->rowBytes);
    float div = e->isQ8 ? 127.0f : 7.0f;
    for (int b = 0; b < e->blocksPerRow; b++) {
        int k0 = b * e->block;
        int k1 = k0 + e->block;
        if (k1 > e->dim) k1 = e->dim;
        float mx = 0.0f;
        for (int k = k0; k < k1; k++) {
            float av = fabsf(vals[k]);
            if (av > mx) mx = av;
        }
        float sc = mx > 0.0f ? mx / div : 1.0f;
        scaleOut[b] = float_to_fp16(sc);
        float inv = 1.0f / sc;
        for (int k = k0; k < k1; k++) {
            int v = (int)lrintf(vals[k] * inv);
            if (e->isQ8) {
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                out[k] = (uint8_t)(int8_t)v;
            } else {
                if (v > 7) v = 7;
                if (v < -7) v = -7;
                int bi = k / 2;
                if (k & 1) out[bi] |= (uint8_t)((uint8_t)v & 0x0F);
                else out[bi] |= (uint8_t)(((uint8_t)v & 0x0F) << 4);
            }
        }
    }
}

static void engramQuantRange(engram_quant_task* task) {
    const engram_export* e = task->e;
    float* vals = (float*)malloc(sizeof(float) * (size_t)e->dim);
    if (vals == NULL) {
        task->failed = 1;
        return;
    }
    for (int64_t i = 0; i < task->rowCount; i++) {
        const uint16_t* raw = task->raw + (size_t)i * (size_t)e->dim;
        for (int k = 0; k < e->dim; k++) vals[k] = bf16_to_float(raw[k]);
        int64_t r = task->firstRow + i;
        engramQuantizeRow(vals, e, task->dst + (size_t)i * (size_t)e->rowBytes,
                          e->scales + (size_t)r * (size_t)e->blocksPerRow);
    }
    free(vals);
}

static DWORD WINAPI engramQuantThread(LPVOID p) {
    engramQuantRange((engram_quant_task*)p);
    return 0;
}

static int engramQuantizeRange(engram_export* e, const uint16_t* raw, uint8_t* dst, int64_t firstRow, int64_t count) {
    enum { MAX_THREADS = 8 };
    if (count <= 0) return 1;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int threads = (int)si.dwNumberOfProcessors;
    if (threads < 1) threads = 1;
    if (threads > MAX_THREADS) threads = MAX_THREADS;
    if (count < 64) threads = 1;

    if (threads == 1) {
        engram_quant_task task = {e, raw, dst, firstRow, count, 0};
        engramQuantRange(&task);
        return !task.failed;
    }

    engram_quant_task tasks[MAX_THREADS];
    HANDLE handles[MAX_THREADS];
    int64_t per = (count + threads - 1) / threads;
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int64_t first = (int64_t)i * per;
        if (first >= count) break;
        int64_t n = count - first;
        if (n > per) n = per;
        tasks[used].e = e;
        tasks[used].raw = raw + (size_t)first * (size_t)e->dim;
        tasks[used].dst = dst + (size_t)first * (size_t)e->rowBytes;
        tasks[used].firstRow = firstRow + first;
        tasks[used].rowCount = n;
        tasks[used].failed = 0;
        handles[used] = CreateThread(NULL, 0, engramQuantThread, &tasks[used], 0, NULL);
        if (handles[used] == NULL) engramQuantRange(&tasks[used]);
        used++;
    }
    int ok = 1;
    for (int i = 0; i < used; i++) {
        if (handles[i] != NULL) {
            WaitForSingleObject(handles[i], INFINITE);
            CloseHandle(handles[i]);
        }
        if (tasks[i].failed) ok = 0;
    }
    return ok;
}

static int engramEnsureRaw(engram_export* e, int64_t rows) {
    if (rows <= e->rawRows) return 1;
    uint16_t* grown = (uint16_t*)realloc(e->raw, (size_t)rows * (size_t)e->dim * sizeof(uint16_t));
    if (grown == NULL) {
        e->error = "out of host memory: engram buffer";
        return 0;
    }
    e->raw = grown;
    e->rawRows = rows;
    return 1;
}

static int engramReadRaw(engram_export* e, int64_t firstRow, int64_t rows) {
    if (!engramEnsureRaw(e, rows)) return 0;
    int64_t pos = e->srcOffset + firstRow * (int64_t)e->dim * 2;
    size_t count = (size_t)rows * (size_t)e->dim;
    if (_fseeki64(e->src, pos, SEEK_SET) != 0 || fread(e->raw, sizeof(uint16_t), count, e->src) != count) {
        e->error = "engram read error";
        return 0;
    }
    return 1;
}

static void engramReport(engram_export* e, int64_t done) {
    if (e->totalBytes <= 0) return;
    int pct = (int)((done * 100) / e->totalBytes);
    if (done < e->totalBytes && pct < e->reportedPct + 2) return;
    e->reportedPct = pct;
    const double gb = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr, "\rengram export: %3d%% (%.2f / %.2f GB)", pct, (double)done / gb, (double)e->totalBytes / gb);
    if (done >= e->totalBytes) fprintf(stderr, "\n");
}

static int engramFill(void* vctx, uint8_t* dst, int64_t offset, int64_t len) {
    engram_export* e = (engram_export*)vctx;
    const int64_t rowBytes = e->rowBytes;
    const int64_t end = offset + len;
    const int64_t firstRow = offset / rowBytes;
    const int64_t lastRowRaw = (end + rowBytes - 1) / rowBytes;
    const int64_t lastRow = lastRowRaw > e->rows ? e->rows : lastRowRaw;
    const int64_t nr = lastRow - firstRow;
    if (nr <= 0) return 1;
    if (!engramReadRaw(e, firstRow, nr)) return 0;

    if (offset % rowBytes == 0 && len % rowBytes == 0 && end <= e->totalBytes) {
        if (!engramQuantizeRange(e, e->raw, dst, firstRow, nr)) {
            e->error = e->error != NULL ? e->error : "out of host memory: engram buffer";
            return 0;
        }
    } else {
        float* vals = (float*)malloc(sizeof(float) * (size_t)e->dim);
        uint8_t* packed = (uint8_t*)malloc((size_t)rowBytes);
        if (vals == NULL || packed == NULL) {
            free(vals);
            free(packed);
            e->error = "out of host memory: engram buffer";
            return 0;
        }
        for (int64_t i = 0; i < nr; i++) {
            int64_t r = firstRow + i;
            const uint16_t* raw = e->raw + (size_t)i * (size_t)e->dim;
            for (int k = 0; k < e->dim; k++) vals[k] = bf16_to_float(raw[k]);
            engramQuantizeRow(vals, e, packed, e->scales + (size_t)r * (size_t)e->blocksPerRow);
            int64_t rowStart = r * rowBytes;
            int64_t copyStart = offset > rowStart ? offset : rowStart;
            int64_t copyEnd = end < rowStart + rowBytes ? end : rowStart + rowBytes;
            if (copyEnd > copyStart) {
                memcpy(dst + (copyStart - offset), packed + (copyStart - rowStart), (size_t)(copyEnd - copyStart));
            }
        }
        free(vals);
        free(packed);
    }
    engramReport(e, end);
    return 1;
}

static int exportEngramTable(pumice_writer* w, gguf* g, const model_dims* d, QuantType q) {
    const gguf_tensor* t = gguf_find(g, "per_layer_token_embd.weight");
    if (t == NULL || t->nDims != 2) {
        bufferAllocFail("qwen4 missing engram table");
        return 0;
    }
    int dim = (int)t->dims[0];
    int64_t rows = t->dims[1];
    if (dim != d->pleHeadDim || rows != d->ngramRows) {
        bufferAllocFail("qwen4 engram shape mismatch");
        return 0;
    }
    if (!quant_is_q8(q) && !quant_is_q4(q)) q = QUANT_Q8_256;
    int block = quant_block(q);
    int blocksPerRow = (dim + block - 1) / block;
    int isQ8 = quant_is_q8(q);
    int rowBytes = isQ8 ? dim : dim / 2;
    int64_t idx = t - g->tensors;
    int shard = g->shardOf[idx];
    FILE* src = fopen(g->shards[shard], "rb");
    if (src == NULL) {
        bufferAllocFail("cannot open engram shard");
        return 0;
    }
    uint16_t* scales = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)rows * (size_t)blocksPerRow);
    if (scales == NULL) {
        fclose(src);
        bufferAllocFail("out of host memory: engram scales");
        return 0;
    }

    engram_export e;
    memset(&e, 0, sizeof(e));
    e.src = src;
    e.srcOffset = g->shardDataStart[shard] + t->offset;
    e.rows = rows;
    e.dim = dim;
    e.block = block;
    e.blocksPerRow = blocksPerRow;
    e.rowBytes = rowBytes;
    e.isQ8 = isQ8;
    e.totalBytes = rows * (int64_t)rowBytes;
    e.reportedPct = -1;
    e.scales = scales;

    int64_t dataDims[2] = {rows, dim};
    int dataType = isQ8 ? PUMICE_T_INT8 : PUMICE_T_INT4;
    int ok = pumice_writer_tensor_stream(w, "engram", dataType, dataDims, 2, e.totalBytes, engramFill, &e);
    if (ok) {
        int64_t scaleCount = rows * blocksPerRow;
        int64_t scaleDims[1] = {scaleCount};
        ok = pumice_writer_tensor(w, "engram.scale", PUMICE_T_FP16, scales, scaleCount * 2, scaleDims, 1);
    }
    if (!ok) bufferAllocFail(e.error != NULL ? e.error : "cannot write pumice export");
    free(e.raw);
    free(scales);
    fclose(src);
    return ok;
}

static int engramDecodeRow(engram_table* t, FILE* f, int64_t r, float* out) {
    int dim = t->dim;
    int block = t->block;
    int blocksPerRow = (dim + block - 1) / block;
    uint8_t rowBuf[1024];
    uint16_t scaleBuf[64];
    if (t->rowBytes > (int64_t)sizeof(rowBuf) || blocksPerRow > (int)sizeof(scaleBuf) / 2) return 0;
    _fseeki64(f, t->dataOffset + r * t->rowBytes, SEEK_SET);
    if (fread(rowBuf, 1, (size_t)t->rowBytes, f) != (size_t)t->rowBytes) return 0;
    _fseeki64(f, t->scaleOffset + r * t->scaleBytes, SEEK_SET);
    if (fread(scaleBuf, 2, (size_t)blocksPerRow, f) != (size_t)blocksPerRow) return 0;
    for (int k = 0; k < dim; k++) {
        float s = fp16_to_float(scaleBuf[k / block]);
        float v;
        if (quant_is_q8(t->q)) {
            v = (float)(int8_t)rowBuf[k];
        } else {
            uint8_t b = rowBuf[k / 2];
            int nib = (k & 1) ? (b & 0x0F) : ((b >> 4) & 0x0F);
            int qv = nib < 8 ? nib : nib - 16;
            v = (float)qv;
        }
        out[k] = v * s;
    }
    return 1;
}

int engramReadRows(engram_table* t, const int64_t* rows, int count, float* out) {
    if (t->f == NULL) return 0;
    int dim = t->dim;
    for (int c = 0; c < count; c++) {
        if (!engramDecodeRow(t, t->f, rows[c], out + (size_t)c * dim)) return 0;
    }
    return 1;
}

typedef struct {
    engram_table* t;
    const int64_t* rows;
    float* out;
    int first;
    int last;
    int ok;
} engramTask;

typedef struct { void* p; int id; } engramWorkerArg;

typedef struct {
    engramTask tasks[8];
    HANDLE start[8];
    HANDLE done[8];
    HANDLE threads[8];
    FILE* files[8];
    engramWorkerArg args[8];
    int count;
    int stop;
} engramPool;

static DWORD WINAPI engramPoolWorker(LPVOID argp) {
    engramWorkerArg* arg = (engramWorkerArg*)argp;
    engramPool* pool = (engramPool*)arg->p;
    int id = arg->id;
    for (;;) {
        WaitForSingleObject(pool->start[id], INFINITE);
        if (pool->stop) break;
        engramTask* j = &pool->tasks[id];
        if (pool->files[id] == NULL) pool->files[id] = fopen(j->t->path, "rb");
        FILE* f = pool->files[id];
        int ok = f != NULL;
        if (ok) {
            for (int c = j->first; c < j->last; c++) {
                if (!engramDecodeRow(j->t, f, j->rows[c], j->out + (size_t)c * j->t->dim)) {
                    ok = 0;
                    break;
                }
            }
        }
        j->ok = ok;
        SetEvent(pool->done[id]);
    }
    return 0;
}

static void engramPoolClose(engramPool* pool, int threads, int events) {
    pool->stop = 1;
    for (int i = 0; i < threads; i++) {
        if (pool->start[i] != NULL) SetEvent(pool->start[i]);
    }
    for (int i = 0; i < threads; i++) {
        if (pool->threads[i] != NULL) {
            WaitForSingleObject(pool->threads[i], INFINITE);
            CloseHandle(pool->threads[i]);
        }
        if (pool->files[i] != NULL) fclose(pool->files[i]);
    }
    for (int i = 0; i < events; i++) {
        if (pool->start[i] != NULL) CloseHandle(pool->start[i]);
        if (pool->done[i] != NULL) CloseHandle(pool->done[i]);
    }
}

static engramPool* engramPoolGet(engram_table* t) {
    if (t->pool != NULL) return (engramPool*)t->pool;
    engramPool* pool = (engramPool*)calloc(1, sizeof(engramPool));
    if (pool == NULL) return NULL;
    for (int i = 0; i < 8; i++) {
        pool->start[i] = CreateEventA(NULL, FALSE, FALSE, NULL);
        pool->done[i] = CreateEventA(NULL, FALSE, FALSE, NULL);
        if (pool->start[i] == NULL || pool->done[i] == NULL) {
            engramPoolClose(pool, 0, i + 1);
            free(pool);
            return NULL;
        }
    }
    for (int i = 0; i < 8; i++) {
        pool->args[i].p = pool;
        pool->args[i].id = i;
        pool->threads[i] = CreateThread(NULL, 0, engramPoolWorker, &pool->args[i], 0, NULL);
        if (pool->threads[i] == NULL) {
            engramPoolClose(pool, i, 8);
            free(pool);
            return NULL;
        }
        pool->count = i + 1;
    }
    t->pool = pool;
    return pool;
}

static void engramPoolDestroy(engram_table* t) {
    engramPool* pool = (engramPool*)t->pool;
    if (pool == NULL) return;
    engramPoolClose(pool, pool->count, 8);
    free(pool);
    t->pool = NULL;
}

int engramReadRowsParallel(engram_table* t, const int64_t* rows, int count, float* out, int threads) {
    if (t->f == NULL) return 0;
    if (t->path[0] == '\0' || threads < 2 || count < 4) return engramReadRows(t, rows, count, out);
    if (threads > 8) threads = 8;
    engramPool* pool = engramPoolGet(t);
    if (pool == NULL || pool->count < 2) return engramReadRows(t, rows, count, out);
    if (threads > pool->count) threads = pool->count;
    int per = (count + threads - 1) / threads;
    int used = 0;
    for (int i = 0; i < threads; i++) {
        int first = i * per;
        if (first >= count) break;
        int last = first + per;
        if (last > count) last = count;
        engramTask* j = &pool->tasks[i];
        j->t = t;
        j->rows = rows;
        j->out = out;
        j->first = first;
        j->last = last;
        j->ok = 0;
        used++;
    }
    for (int i = 0; i < used; i++) SetEvent(pool->start[i]);
    int ok = 1;
    for (int i = 0; i < used; i++) {
        WaitForSingleObject(pool->done[i], INFINITE);
        if (!pool->tasks[i].ok) ok = 0;
    }
    return ok;
}

static void mtpExportTensorGguf(pumice_writer* w, const char* name, const void* data, int64_t bytes, int type, const int64_t* dims, int ndim, const void* scale, int scaleCount) {
    if (w == NULL) return;
    pumice_writer_tensor(w, name, type, data, bytes, dims, ndim);
    if (scale != NULL) {
        char sub[160];
        snprintf(sub, sizeof(sub), "%s.scale", name);
        int64_t sd[1] = {scaleCount};
        pumice_writer_tensor(w, sub, PUMICE_T_FP16, scale, (int64_t)scaleCount * 2, sd, 1);
    }
}

static buffer mtpUploadF32Vec(session s, const float* v, int len, const char* label, int layer, pumice_writer* w) {
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, (void*)v, (int64_t)sizeof(float) * len, MEMORY_VRAM, label);
    countBuffer(label, layer, b);
    if (w != NULL) {
        int64_t dims[1] = {len};
        pumice_writer_tensor(w, label, PUMICE_T_F32, v, (int64_t)sizeof(float) * len, dims, 1);
    }
    return b;
}

static void mtpBuildPacked(const float* mat, int rows, int cols, QuantType q, uint8_t** outData, int64_t* outBytes, uint16_t** outScale, int* outScaleCount) {
    int scaleCount = (int)quant_scale_count(q, rows, cols);
    if (q == QUANT_FP16) {
        int64_t elems = (int64_t)rows * cols;
        uint16_t* fp = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)elems);
        for (int64_t i = 0; i < elems; i++) fp[i] = float_to_fp16(mat[i]);
        uint8_t* tr = (uint8_t*)malloc((size_t)elems * 2);
        transpose_block16((uint8_t*)fp, tr, rows, cols, q);
        free(fp);
        *outData = tr;
        *outBytes = elems * 2;
        *outScale = NULL;
        *outScaleCount = 0;
        return;
    }
    int isQ8 = quant_is_q8(q);
    int64_t bytes = (int64_t)rows * cols / (isQ8 ? 1 : 2);
    uint8_t* raw = (uint8_t*)malloc((size_t)bytes);
    uint16_t* scale = scaleCount > 0 ? (uint16_t*)malloc(sizeof(uint16_t) * (size_t)scaleCount) : NULL;
    quantizeFloatsToBlocks(mat, rows, cols, q, 1.0f, raw, scale);
    *outData = raw;
    *outBytes = bytes;
    *outScale = scale;
    *outScaleCount = scaleCount;
}

static void mtpUploadMatrix(session s, tensor* t, const float* mat, int rows, int cols, QuantType q, const char* label, int layer, pumice_writer* w) {
    uint8_t* data = NULL;
    int64_t bytes = 0;
    uint16_t* scale = NULL;
    int scaleCount = 0;
    mtpBuildPacked(mat, rows, cols, q, &data, &bytes, &scale, &scaleCount);
    char dname[96], sname[96];
    snprintf(dname, sizeof(dname), "%s_data", label);
    t->data = createBufferNamed(s.dev.device, s.dev.physicalDevice, data, bytes, MEMORY_VRAM, dname);
    countBuffer(label, layer, t->data);
    registerWeightBuffer(&t->data);
    if (scale != NULL) {
        snprintf(sname, sizeof(sname), "%s_scale", label);
        t->scale = createBufferNamed(s.dev.device, s.dev.physicalDevice, scale, (int64_t)sizeof(uint16_t) * scaleCount, MEMORY_VRAM, sname);
        countBuffer(label, layer, t->scale);
        registerWeightBuffer(&t->scale);
    }
    t->q = q;
    t->rows = rows;
    t->cols = cols;
    if (w != NULL) {
        int64_t dims[2] = {rows, cols};
        int type = q == QUANT_FP16 ? PUMICE_T_FP16 : quant_is_q8(q) ? PUMICE_T_INT8 : PUMICE_T_INT4;
        mtpExportTensorGguf(w, label, data, bytes, type, dims, 2, scale, scaleCount);
    }
    free(data);
    free(scale);
}

static void mtpUploadFp16Matrix(session s, tensor* t, const float* mat, int rows, int cols, const char* label, int layer, pumice_writer* w) {
    mtpUploadMatrix(s, t, mat, rows, cols, QUANT_FP16, label, layer, w);
}

static float* mtpReadGgufMat(gguf* g, const char* name, int inDim, int outDim) {
    const gguf_tensor* t = gguf_find(g, name);
    if (t == NULL) {
        char msg[320];
        snprintf(msg, sizeof(msg), "mtp missing tensor %s", name);
        fatal(msg);
    }
    int64_t n = 0;
    float* src = gguf_tensor_load_f32(g, t, &n);
    if (src == NULL || n != (int64_t)inDim * outDim) {
        free(src);
        char msg[320];
        snprintf(msg, sizeof(msg), "mtp matrix mismatch %s", name);
        fatal(msg);
    }
    float* eng = (float*)malloc(sizeof(float) * (size_t)inDim * outDim);
    transpose(src, eng, outDim, inDim);
    free(src);
    return eng;
}

static float* mtpReadGgufVec(gguf* g, const char* name, int len) {
    const gguf_tensor* t = gguf_find(g, name);
    if (t == NULL) {
        char msg[320];
        snprintf(msg, sizeof(msg), "mtp missing tensor %s", name);
        fatal(msg);
    }
    int64_t n = 0;
    float* v = gguf_tensor_load_f32(g, t, &n);
    if (v == NULL || n != len) {
        free(v);
        char msg[320];
        snprintf(msg, sizeof(msg), "mtp vector mismatch %s", name);
        fatal(msg);
    }
    return v;
}

static float* mtpAttnProj(gguf* g, int L, const model_dims* d) {
    char qn[128], kn[128], vn[128];
    snprintf(qn, sizeof(qn), "blk.%d.attn_q.weight", L);
    snprintf(kn, sizeof(kn), "blk.%d.attn_k.weight", L);
    snprintf(vn, sizeof(vn), "blk.%d.attn_v.weight", L);
    int hd = d->headDim;
    int qCols = 2 * d->heads * hd;
    int kvCols = d->kvHeads * hd;
    float* qg = mtpReadGgufMat(g, qn, d->K, qCols);
    float* k = mtpReadGgufMat(g, kn, d->K, kvCols);
    float* v = mtpReadGgufMat(g, vn, d->K, kvCols);
    float* eng = (float*)malloc(sizeof(float) * (size_t)d->K * d->qkvN);
    for (int r = 0; r < d->K; r++) {
        float* dst = eng + (size_t)r * d->qkvN;
        const float* qrow = qg + (size_t)r * qCols;
        for (int c = 0; c < d->qOff; c++) {
            int head = c / hd, dim = c % hd;
            dst[c] = qrow[head * (2 * hd) + dim];
        }
        for (int c = 0; c < d->qOff; c++) {
            int head = c / hd, dim = c % hd;
            dst[d->gOff + c] = qrow[head * (2 * hd) + hd + dim];
        }
        memcpy(dst + d->kOff, k + (size_t)r * kvCols, sizeof(float) * kvCols);
        memcpy(dst + d->vOff, v + (size_t)r * kvCols, sizeof(float) * kvCols);
    }
    free(qg);
    free(k);
    free(v);
    return eng;
}

static void mtpBuildPoolData(const float* gateRaw, const float* upRaw, int64_t expertIdx, int rows, int colsHalf, int block, QuantType q, uint8_t* dst, uint16_t* dstScale, int scaleCount) {
    int cols = 2 * colsHalf;
    float* eng = (float*)malloc(sizeof(float) * (size_t)rows * cols);
    const float* g = gateRaw + expertIdx * (int64_t)colsHalf * rows;
    const float* u = upRaw + expertIdx * (int64_t)colsHalf * rows;
    for (int c = 0; c < colsHalf; c++) {
        for (int r = 0; r < rows; r++) {
            eng[(size_t)r * cols + c] = g[(size_t)c * rows + r];
            eng[(size_t)r * cols + colsHalf + c] = u[(size_t)c * rows + r];
        }
    }
    quantizeFloatsToBlocks(eng, rows, cols, q, 1.0f, dst, dstScale);
    free(eng);
    (void)block;
    (void)scaleCount;
}

static void mtpBuildDownData(const float* downRaw, int64_t expertIdx, int rows, int cols, QuantType q, uint8_t* dst, uint16_t* dstScale) {
    float* eng = (float*)malloc(sizeof(float) * (size_t)rows * cols);
    const float* d = downRaw + expertIdx * (int64_t)cols * rows;
    for (int c = 0; c < cols; c++) {
        for (int r = 0; r < rows; r++) {
            eng[(size_t)r * cols + c] = d[(size_t)c * rows + r];
        }
    }
    quantizeFloatsToBlocks(eng, rows, cols, q, 1.0f, dst, dstScale);
    free(eng);
}

static void mtpLoadFromGguf(session s, model_config* spec, model_weights* w, pumice_writer* mw) {
    const model_dims* d = &spec->dims;
    int L = d->layerCount;
    gguf g;
    if (gguf_open(&g, spec->mtpPath, NULL, 0) != 0) fatal("cannot open MTP gguf");
    QuantType q = spec->mtpQ;
    QuantType eq = quant_is_q4(q) ? q : QUANT_Q4_256;
    char label[96];

    snprintf(label, sizeof(label), "mtp_enorm_%d", L);
    float* v = mtpReadGgufVec(&g, "blk.40.nextn.enorm.weight", d->K);
    w->mtpEnorm = mtpUploadF32Vec(s, v, d->K, label, L, mw);
    registerWeightBufferSmall(&w->mtpEnorm);
    free(v);
    snprintf(label, sizeof(label), "mtp_hnorm_%d", L);
    v = mtpReadGgufVec(&g, "blk.40.nextn.hnorm.weight", d->resN);
    w->mtpHnorm = mtpUploadF32Vec(s, v, d->resN, label, L, mw);
    registerWeightBufferSmall(&w->mtpHnorm);
    free(v);
    float* eh = mtpReadGgufMat(&g, "blk.40.nextn.eh_proj.weight", 2 * d->K, d->K);
    mtpUploadFp16Matrix(s, &w->mtpEhProj, eh, 2 * d->K, d->K, "mtpEhProj", L, mw);
    free(eh);

    float* proj = mtpAttnProj(&g, L, d);
    mtpUploadMatrix(s, &w->proj[L], proj, d->K, d->qkvN, q, "proj_40", L, mw);
    free(proj);
    float* out = mtpReadGgufMat(&g, "blk.40.attn_output.weight", d->qOff, d->K);
    mtpUploadMatrix(s, &w->out[L], out, d->qOff, d->K, q, "out_40", L, mw);
    free(out);

    v = mtpReadGgufVec(&g, "blk.40.attn_q_norm.weight", d->headDim);
    w->qNorm[L] = mtpUploadF32Vec(s, v, d->headDim, "qNorm_40", L, mw);
    registerWeightBufferSmall(&w->qNorm[L]);
    free(v);
    v = mtpReadGgufVec(&g, "blk.40.attn_k_norm.weight", d->headDim);
    w->kNorm[L] = mtpUploadF32Vec(s, v, d->headDim, "kNorm_40", L, mw);
    registerWeightBufferSmall(&w->kNorm[L]);
    free(v);
    v = mtpReadGgufVec(&g, "blk.40.hc_attn_norm.weight", d->resN);
    w->hcAttn[L].norm = mtpUploadF32Vec(s, v, d->resN, "hcAttnNorm_40", L, mw);
    registerWeightBufferSmall(&w->hcAttn[L].norm);
    free(v);
    v = mtpReadGgufVec(&g, "blk.40.hc_ffn_norm.weight", d->resN);
    w->hcFfn[L].norm = mtpUploadF32Vec(s, v, d->resN, "hcFfnNorm_40", L, mw);
    registerWeightBufferSmall(&w->hcFfn[L].norm);
    free(v);

    float* hcAd = mtpReadGgufMat(&g, "blk.40.hc_attn_down_inject.weight", d->resN, d->hcLowrank + d->hcCount);
    mtpUploadFp16Matrix(s, &w->hcAttn[L].downInject, hcAd, d->resN, d->hcLowrank + d->hcCount, "hcAttnDown_40", L, mw);
    free(hcAd);
    float* hcAu = mtpReadGgufMat(&g, "blk.40.hc_attn_up.weight", d->hcLowrank, d->resN);
    mtpUploadFp16Matrix(s, &w->hcAttn[L].up, hcAu, d->hcLowrank, d->resN, "hcAttnUp_40", L, mw);
    free(hcAu);
    float* hcFd = mtpReadGgufMat(&g, "blk.40.hc_ffn_down_inject.weight", d->resN, d->hcLowrank + d->hcCount);
    mtpUploadFp16Matrix(s, &w->hcFfn[L].downInject, hcFd, d->resN, d->hcLowrank + d->hcCount, "hcFfnDown_40", L, mw);
    free(hcFd);
    float* hcFu = mtpReadGgufMat(&g, "blk.40.hc_ffn_up.weight", d->hcLowrank, d->resN);
    mtpUploadFp16Matrix(s, &w->hcFfn[L].up, hcFu, d->hcLowrank, d->resN, "hcFfnUp_40", L, mw);
    free(hcFu);

    int idxCols = d->indexerHeads * d->indexerHeadDim;
    float* iq = mtpReadGgufMat(&g, "blk.40.indexer.q_proj.weight", d->K, idxCols);
    mtpUploadMatrix(s, &w->indexerQ[L], iq, d->K, idxCols, q, "idxQ_40", L, mw);
    free(iq);
    float* ik = mtpReadGgufMat(&g, "blk.40.indexer.k_proj.weight", d->K, d->indexerHeadDim);
    mtpUploadMatrix(s, &w->indexerK[L], ik, d->K, d->indexerHeadDim, q, "idxK_40", L, mw);
    free(ik);
    v = mtpReadGgufVec(&g, "blk.40.indexer.q_norm.weight", d->indexerHeadDim);
    w->indexerQNorm[L] = mtpUploadF32Vec(s, v, d->indexerHeadDim, "idxQNorm_40", L, mw);
    registerWeightBufferSmall(&w->indexerQNorm[L]);
    free(v);
    v = mtpReadGgufVec(&g, "blk.40.indexer.k_norm.weight", d->indexerHeadDim);
    w->indexerKNorm[L] = mtpUploadF32Vec(s, v, d->indexerHeadDim, "idxKNorm_40", L, mw);
    registerWeightBufferSmall(&w->indexerKNorm[L]);
    free(v);

    float* hn = mtpReadGgufVec(&g, "blk.40.nextn.hc_head_norm.weight", d->resN);
    w->mtpHead.norm = mtpUploadF32Vec(s, hn, d->resN, "mtpHeadNorm", L, mw);
    registerWeightBufferSmall(&w->mtpHead.norm);
    free(hn);
    float* hd = mtpReadGgufMat(&g, "blk.40.nextn.hc_head_down.weight", d->resN, d->hcLowrank);
    mtpUploadFp16Matrix(s, &w->mtpHead.downInject, hd, d->resN, d->hcLowrank, "mtpHeadDown", L, mw);
    free(hd);
    float* hu = mtpReadGgufMat(&g, "blk.40.nextn.hc_head_up.weight", d->hcLowrank, d->resN);
    mtpUploadFp16Matrix(s, &w->mtpHead.up, hu, d->hcLowrank, d->resN, "mtpHeadUp", L, mw);
    free(hu);

    float* routerSrc = mtpReadGgufVec(&g, "blk.40.ffn_gate_inp.weight", d->K * d->experts);
    uint16_t* routerFp16 = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)d->K * d->experts);
    for (int e = 0; e < d->experts; e++) {
        for (int k = 0; k < d->K; k++) {
            routerFp16[(size_t)k * d->experts + e] = float_to_fp16(routerSrc[(size_t)e * d->K + k]);
        }
    }
    uint16_t* routerEng = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)d->K * d->experts);
    transpose_block16((uint8_t*)routerFp16, (uint8_t*)routerEng, d->K, d->experts, QUANT_FP16);
    w->router[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, routerEng, (int64_t)sizeof(uint16_t) * d->K * d->experts, MEMORY_VRAM, "router_40");
    countBuffer("router_40", L, w->router[L]);
    registerWeightBufferSmall(&w->router[L]);
    if (mw != NULL) {
        int64_t dims[2] = {d->K, d->experts};
        pumice_writer_tensor(mw, "router_40", PUMICE_T_FP16, routerEng, (int64_t)sizeof(uint16_t) * d->K * d->experts, dims, 2);
    }
    free(routerSrc);
    free(routerFp16);
    free(routerEng);

    float* sgSrc = mtpReadGgufVec(&g, "blk.40.ffn_gate_inp_shexp.weight", d->K);
    uint16_t* sgEng = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)d->K);
    for (int k = 0; k < d->K; k++) sgEng[k] = float_to_fp16(sgSrc[k]);
    uint16_t* sgTr = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)d->K);
    transpose_block16((uint8_t*)sgEng, (uint8_t*)sgTr, d->K, 1, QUANT_FP16);
    w->sharedGate[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, sgTr, (int64_t)sizeof(uint16_t) * d->K, MEMORY_VRAM, "sgGate_40");
    countBuffer("sgGate_40", L, w->sharedGate[L]);
    registerWeightBufferSmall(&w->sharedGate[L]);
    if (mw != NULL) {
        int64_t dims[2] = {d->K, 1};
        pumice_writer_tensor(mw, "sgGate_40", PUMICE_T_FP16, sgTr, (int64_t)sizeof(uint16_t) * d->K, dims, 2);
    }
    free(sgSrc);
    free(sgEng);
    free(sgTr);

    int experts = d->experts + 1;
    int64_t guRows = d->K;
    int guCols = 2 * d->moeI;
    int64_t dnRows = d->moeI;
    int dnCols = d->K;
    int64_t guDataBytes = guRows * guCols / (quant_is_q8(eq) ? 1 : 2);
    int64_t dnDataBytes = dnRows * dnCols / (quant_is_q8(eq) ? 1 : 2);
    int guScaleCount = (int)quant_scale_count(eq, (int)guRows, guCols);
    int dnScaleCount = (int)quant_scale_count(eq, (int)dnRows, dnCols);
    uint8_t* guPool = (uint8_t*)malloc((size_t)guDataBytes * (size_t)experts);
    uint16_t* guScale = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)guScaleCount * (size_t)experts);
    uint8_t* dnPool = (uint8_t*)malloc((size_t)dnDataBytes * (size_t)experts);
    uint16_t* dnScale = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)dnScaleCount * (size_t)experts);
    float* gateRaw = mtpReadGgufVec(&g, "blk.40.ffn_gate_exps.weight", (int64_t)d->experts * d->moeI * d->K);
    float* upRaw = mtpReadGgufVec(&g, "blk.40.ffn_up_exps.weight", (int64_t)d->experts * d->moeI * d->K);
    for (int e = 0; e < d->experts; e++) {
        mtpBuildPoolData(gateRaw, upRaw, e, (int)guRows, d->moeI, quant_block(eq), eq,
                         guPool + (size_t)e * (size_t)guDataBytes,
                         guScale + (size_t)e * (size_t)guScaleCount, guScaleCount);
    }
    free(gateRaw);
    free(upRaw);
    float* sgGate = mtpReadGgufVec(&g, "blk.40.ffn_gate_shexp.weight", (int64_t)d->moeI * d->K);
    float* sgUp = mtpReadGgufVec(&g, "blk.40.ffn_up_shexp.weight", (int64_t)d->moeI * d->K);
    {
        float* eng = (float*)malloc(sizeof(float) * (size_t)guRows * guCols);
        for (int c = 0; c < d->moeI; c++) {
            for (int r = 0; r < d->K; r++) {
                eng[(size_t)r * guCols + c] = sgGate[(size_t)c * d->K + r];
                eng[(size_t)r * guCols + d->moeI + c] = sgUp[(size_t)c * d->K + r];
            }
        }
        uint8_t* raw = (uint8_t*)malloc((size_t)guDataBytes);
        quantizeFloatsToBlocks(eng, (int)guRows, guCols, eq, 1.0f, raw, guScale + (size_t)d->experts * (size_t)guScaleCount);
        memcpy(guPool + (size_t)d->experts * (size_t)guDataBytes, raw, (size_t)guDataBytes);
        free(raw);
        free(eng);
    }
    free(sgGate);
    free(sgUp);
    float* downRaw = mtpReadGgufVec(&g, "blk.40.ffn_down_exps.weight", (int64_t)d->experts * d->moeI * d->K);
    for (int e = 0; e < d->experts; e++) {
        mtpBuildDownData(downRaw, e, (int)dnRows, dnCols, eq,
                         dnPool + (size_t)e * (size_t)dnDataBytes,
                         dnScale + (size_t)e * (size_t)dnScaleCount);
    }
    free(downRaw);
    float* sgDown = mtpReadGgufVec(&g, "blk.40.ffn_down_shexp.weight", (int64_t)d->moeI * d->K);
    {
        float* eng = (float*)malloc(sizeof(float) * (size_t)dnRows * dnCols);
        for (int c = 0; c < d->K; c++) {
            for (int r = 0; r < d->moeI; r++) {
                eng[(size_t)r * dnCols + c] = sgDown[(size_t)c * d->moeI + r];
            }
        }
        uint8_t* raw = (uint8_t*)malloc((size_t)dnDataBytes);
        quantizeFloatsToBlocks(eng, (int)dnRows, dnCols, eq, 1.0f, raw, dnScale + (size_t)d->experts * (size_t)dnScaleCount);
        memcpy(dnPool + (size_t)d->experts * (size_t)dnDataBytes, raw, (size_t)dnDataBytes);
        free(raw);
        free(eng);
    }
    free(sgDown);

    expert_pool_build gu = {0};
    expert_pool_build dn = {0};
    cachedTensor guCt = {0};
    cachedTensor dnCt = {0};
    guCt.q = eq;
    guCt.rows = (int)guRows;
    guCt.cols = guCols;
    guCt.data = guPool;
    guCt.dataBytes = (int)(guDataBytes * experts);
    guCt.scale = guScale;
    guCt.scaleCount = guScaleCount * experts;
    dnCt.q = eq;
    dnCt.rows = (int)dnRows;
    dnCt.cols = dnCols;
    dnCt.data = dnPool;
    dnCt.dataBytes = (int)(dnDataBytes * experts);
    dnCt.scale = dnScale;
    dnCt.scaleCount = dnScaleCount * experts;
    gu.ct = &guCt;
    gu.rows = (int)guRows;
    gu.cols = guCols;
    gu.experts = experts;
    dn.ct = &dnCt;
    dn.rows = (int)dnRows;
    dn.cols = dnCols;
    dn.experts = experts;
    expertPoolSplit(s, &w->guPool[L], &gu, spec->expertsVram, L, "guPool_");
    expertPoolSplit(s, &w->dnPool[L], &dn, spec->expertsVram, L, "dnPool_");

    if (mw != NULL) {
        int64_t gd[3] = {experts, guRows, guCols};
        mtpExportTensorGguf(mw, "guPool_40", guPool, guDataBytes * experts, quant_is_q8(eq) ? PUMICE_T_INT8 : PUMICE_T_INT4, gd, 3, guScale, guScaleCount * experts);
        int64_t dd[3] = {experts, dnRows, dnCols};
        mtpExportTensorGguf(mw, "dnPool_40", dnPool, dnDataBytes * experts, quant_is_q8(eq) ? PUMICE_T_INT8 : PUMICE_T_INT4, dd, 3, dnScale, dnScaleCount * experts);
    }
    free(guPool);
    free(guScale);
    free(dnPool);
    free(dnScale);

    float* ones = (float*)malloc(sizeof(float) * (size_t)d->K);
    for (int i = 0; i < d->K; i++) ones[i] = 1.0f;
    w->gammaIn[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaIn_40");
    w->gammaF[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaF_40");
    registerWeightBufferSmall(&w->gammaIn[L]);
    registerWeightBufferSmall(&w->gammaF[L]);
    free(ones);
    gguf_close(&g);
}

static void* mtpPumiceTensor(pumice* h, const char* name, int64_t* outBytes) {
    const pumice_tensor* t = pumice_tensor_find(h, name);
    if (t == NULL) {
        char msg[160];
        snprintf(msg, sizeof(msg), "mtp pumice missing %s", name);
        fatal(msg);
    }
    void* p = pumice_tensor_read(h, t, outBytes);
    if (p == NULL) fatal("mtp pumice read failed");
    return p;
}

static buffer mtpPumiceF32Vec(session s, pumice* h, const char* name, int len, int layer) {
    int64_t bytes = 0;
    float* v = (float*)mtpPumiceTensor(h, name, &bytes);
    if (bytes != (int64_t)sizeof(float) * len) fatal("mtp pumice vector size mismatch");
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, v, bytes, MEMORY_VRAM, name);
    countBuffer(name, layer, b);
    free(v);
    return b;
}

static void mtpPumiceMatrix(session s, pumice* h, tensor* t, const char* name, int rows, int cols, QuantType q, int layer) {
    int64_t bytes = 0;
    void* data = mtpPumiceTensor(h, name, &bytes);
    int64_t expect = q == QUANT_FP16 ? (int64_t)rows * cols * 2 : quant_is_q8(q) ? (int64_t)rows * cols : (int64_t)rows * cols / 2;
    if (bytes != expect) fatal("mtp pumice matrix size mismatch");
    char dn[128];
    snprintf(dn, sizeof(dn), "%s_data", name);
    t->data = createBufferNamed(s.dev.device, s.dev.physicalDevice, data, bytes, MEMORY_VRAM, dn);
    countBuffer(name, layer, t->data);
    registerWeightBuffer(&t->data);
    free(data);
    if (q != QUANT_FP16) {
        char sn[160];
        snprintf(sn, sizeof(sn), "%s.scale", name);
        int64_t sb = 0;
        void* sc = mtpPumiceTensor(h, sn, &sb);
        int scCount = (int)quant_scale_count(q, rows, cols);
        if (sb != (int64_t)scCount * 2) fatal("mtp pumice scale size mismatch");
        char sbn[128];
        snprintf(sbn, sizeof(sbn), "%s_scale", name);
        t->scale = createBufferNamed(s.dev.device, s.dev.physicalDevice, sc, sb, MEMORY_VRAM, sbn);
        countBuffer(name, layer, t->scale);
        registerWeightBuffer(&t->scale);
        free(sc);
    }
    t->q = q;
    t->rows = rows;
    t->cols = cols;
}

static void mtpPumiceFp16Matrix(session s, pumice* h, tensor* t, const char* name, int rows, int cols, int layer) {
    mtpPumiceMatrix(s, h, t, name, rows, cols, QUANT_FP16, layer);
}

static buffer mtpPumiceFp16Vec(session s, pumice* h, const char* name, int len, int layer) {
    int64_t bytes = 0;
    void* v = mtpPumiceTensor(h, name, &bytes);
    if (bytes != (int64_t)len * 2) fatal("mtp pumice fp16 vector size mismatch");
    buffer b = createBufferNamed(s.dev.device, s.dev.physicalDevice, v, bytes, MEMORY_VRAM, name);
    countBuffer(name, layer, b);
    free(v);
    return b;
}

static void mtpPumicePool(session s, pumice* h, model_config* spec, model_weights* w, int L, const char* name, int rows, int cols, QuantType eq) {
    int experts = spec->dims.experts + 1;
    int blue = quant_is_q8(eq) ? 1 : 2;
    int64_t dataBytes = (int64_t)rows * cols / blue;
    int64_t bytes = 0;
    uint8_t* data = (uint8_t*)mtpPumiceTensor(h, name, &bytes);
    if (bytes != dataBytes * experts) fatal("mtp pumice pool size mismatch");
    char sn[160];
    snprintf(sn, sizeof(sn), "%s.scale", name);
    int64_t sb = 0;
    void* scale = mtpPumiceTensor(h, sn, &sb);
    int scCount = (int)quant_scale_count(eq, rows, cols) * experts;
    if (sb != (int64_t)scCount * 2) fatal("mtp pumice pool scale mismatch");
    cachedTensor ct = {0};
    ct.q = eq;
    ct.rows = rows;
    ct.cols = cols;
    ct.data = data;
    ct.dataBytes = (int)bytes;
    ct.scale = scale;
    ct.scaleCount = scCount;
    expert_pool_build b = {0};
    b.ct = &ct;
    b.rows = rows;
    b.cols = cols;
    b.experts = experts;
    if (strcmp(name, "guPool_40") == 0) expertPoolSplit(s, &w->guPool[L], &b, spec->expertsVram, L, "guPool_");
    else expertPoolSplit(s, &w->dnPool[L], &b, spec->expertsVram, L, "dnPool_");
    free(data);
    free(scale);
}

static void mtpLoadFromPumice(session s, model_config* spec, model_weights* w) {
    const model_dims* d = &spec->dims;
    int L = d->layerCount;
    pumice h;
    if (pumice_open(&h, spec->mtpPath) != 0) fatal("cannot open MTP pumice");
    QuantType q = spec->mtpQ;
    QuantType eq = quant_is_q4(q) ? q : QUANT_Q4_256;
    w->mtpEnorm = mtpPumiceF32Vec(s, &h, "mtp_enorm_40", d->K, L);
    registerWeightBufferSmall(&w->mtpEnorm);
    w->mtpHnorm = mtpPumiceF32Vec(s, &h, "mtp_hnorm_40", d->resN, L);
    registerWeightBufferSmall(&w->mtpHnorm);
    mtpPumiceFp16Matrix(s, &h, &w->mtpEhProj, "mtpEhProj", 2 * d->K, d->K, L);
    mtpPumiceMatrix(s, &h, &w->proj[L], "proj_40", d->K, d->qkvN, q, L);
    mtpPumiceMatrix(s, &h, &w->out[L], "out_40", d->qOff, d->K, q, L);
    w->qNorm[L] = mtpPumiceF32Vec(s, &h, "qNorm_40", d->headDim, L);
    registerWeightBufferSmall(&w->qNorm[L]);
    w->kNorm[L] = mtpPumiceF32Vec(s, &h, "kNorm_40", d->headDim, L);
    registerWeightBufferSmall(&w->kNorm[L]);
    w->hcAttn[L].norm = mtpPumiceF32Vec(s, &h, "hcAttnNorm_40", d->resN, L);
    registerWeightBufferSmall(&w->hcAttn[L].norm);
    w->hcFfn[L].norm = mtpPumiceF32Vec(s, &h, "hcFfnNorm_40", d->resN, L);
    registerWeightBufferSmall(&w->hcFfn[L].norm);
    mtpPumiceFp16Matrix(s, &h, &w->hcAttn[L].downInject, "hcAttnDown_40", d->resN, d->hcLowrank + d->hcCount, L);
    mtpPumiceFp16Matrix(s, &h, &w->hcAttn[L].up, "hcAttnUp_40", d->hcLowrank, d->resN, L);
    mtpPumiceFp16Matrix(s, &h, &w->hcFfn[L].downInject, "hcFfnDown_40", d->resN, d->hcLowrank + d->hcCount, L);
    mtpPumiceFp16Matrix(s, &h, &w->hcFfn[L].up, "hcFfnUp_40", d->hcLowrank, d->resN, L);
    int idxCols = d->indexerHeads * d->indexerHeadDim;
    mtpPumiceMatrix(s, &h, &w->indexerQ[L], "idxQ_40", d->K, idxCols, q, L);
    mtpPumiceMatrix(s, &h, &w->indexerK[L], "idxK_40", d->K, d->indexerHeadDim, q, L);
    w->indexerQNorm[L] = mtpPumiceF32Vec(s, &h, "idxQNorm_40", d->indexerHeadDim, L);
    registerWeightBufferSmall(&w->indexerQNorm[L]);
    w->indexerKNorm[L] = mtpPumiceF32Vec(s, &h, "idxKNorm_40", d->indexerHeadDim, L);
    registerWeightBufferSmall(&w->indexerKNorm[L]);
    w->mtpHead.norm = mtpPumiceF32Vec(s, &h, "mtpHeadNorm", d->resN, L);
    registerWeightBufferSmall(&w->mtpHead.norm);
    mtpPumiceFp16Matrix(s, &h, &w->mtpHead.downInject, "mtpHeadDown", d->resN, d->hcLowrank, L);
    mtpPumiceFp16Matrix(s, &h, &w->mtpHead.up, "mtpHeadUp", d->hcLowrank, d->resN, L);
    w->router[L] = mtpPumiceFp16Vec(s, &h, "router_40", d->K * d->experts, L);
    registerWeightBufferSmall(&w->router[L]);
    w->sharedGate[L] = mtpPumiceFp16Vec(s, &h, "sgGate_40", d->K, L);
    registerWeightBufferSmall(&w->sharedGate[L]);
    mtpPumicePool(s, &h, spec, w, L, "guPool_40", d->K, 2 * d->moeI, eq);
    mtpPumicePool(s, &h, spec, w, L, "dnPool_40", d->moeI, d->K, eq);
    float* ones = (float*)malloc(sizeof(float) * (size_t)d->K);
    for (int i = 0; i < d->K; i++) ones[i] = 1.0f;
    w->gammaIn[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaIn_40");
    w->gammaF[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaF_40");
    registerWeightBufferSmall(&w->gammaIn[L]);
    registerWeightBufferSmall(&w->gammaF[L]);
    free(ones);
    pumice_close(&h);
}

static void loadMtpLayer(session s, model_config* spec, model_weights* w) {
    pumice_writer* mw = NULL;
    if (pumice_path_is_file(spec->mtpPath)) {
        mtpLoadFromPumice(s, spec, w);
        return;
    }
    if (spec->mtpExport) {
        mw = pumice_writer_open(spec->mtpExportPath);
        if (mw == NULL) fatal("cannot create MTP pumice export");
        pumice_writer_u32(mw, "pumice.has_mtp", 1);
        pumice_writer_u32(mw, "pumice.mtp_quant", (uint32_t)spec->mtpQ);
        pumice_writer_u64(mw, "pumice.target_fingerprint", pumice_fingerprint(spec));
        pumice_writer_u32(mw, "pumice.mtp_layer", (uint32_t)spec->dims.layerCount);
    }
    mtpLoadFromGguf(s, spec, w, mw);
    if (mw != NULL) {
        if (!pumice_writer_finish(mw)) fatal("cannot write MTP pumice export");
        fprintf(stderr, "MTP export: %s\n", spec->mtpExportPath);
    }
}

model_weights createWeights(session s, const model_config* spec, const char* weightDir, int verbose) {
    model_weights w = {0};
    const model_dims* d = &spec->dims;
    weightBytes = 0;
    verboseWeights = verbose;
    g_wbufsCount = 0;
    g_wbufSession = s;
    cacheClear();
    snprintf(g_weightDir, sizeof(g_weightDir), "%s", weightDir);
    snprintf(g_ggufPath, sizeof(g_ggufPath), "%s", spec->ggufPath);
    g_gguf = (spec->ggufPath[0] != '\0') || gguf_path_is_file(weightDir);
    char modelDir[512];
    snprintf(modelDir, sizeof(modelDir), "%s", weightDir);
    if (gguf_path_is_file(weightDir)) gguf_dir_of(weightDir, modelDir, sizeof(modelDir));

    char pumicePath[512];
    g_pumiceOpen = 0;
    g_pumiceWriter = NULL;
    if (pumice_resolve(spec, weightDir, pumicePath, sizeof(pumicePath))) {
        if (pumice_open(&g_pumice, pumicePath) != 0) fatal("cannot open pumice");
        g_pumiceOpen = 1;
        fprintf(stderr, "weights: loading from %s\n", pumicePath);
        if (d->arch == ARCH_QWEN4 && d->hasEngram) {
            const pumice_tensor* te = pumice_tensor_find(&g_pumice, "engram");
            const pumice_tensor* ts = pumice_tensor_find(&g_pumice, "engram.scale");
            if (te != NULL && ts != NULL) {
                w.engram.f = fopen(pumicePath, "rb");
                snprintf(w.engram.path, sizeof(w.engram.path), "%s", pumicePath);
                w.engram.dataOffset = g_pumice.dataOffset + te->offset;
                w.engram.dim = d->pleHeadDim;
                w.engram.q = spec->engramQ;
                w.engram.block = quant_block(spec->engramQ);
                if (w.engram.block < 1) w.engram.block = 256;
                w.engram.rowBytes = quant_is_q8(spec->engramQ) ? d->pleHeadDim : d->pleHeadDim / 2;
                int blocksPerRow = (d->pleHeadDim + w.engram.block - 1) / w.engram.block;
                w.engram.scaleBytes = 2 * blocksPerRow;
                w.engram.scaleOffset = g_pumice.dataOffset + ts->offset;
            }
        }
    } else if (g_export) {
        pumice_model_path(spec, weightDir, pumicePath, sizeof(pumicePath));
        g_pumiceWriter = pumice_writer_open(pumicePath);
        if (g_pumiceWriter != NULL) {
            pumice_write_config(g_pumiceWriter, spec);
        } else {
            bufferAllocFail("cannot create pumice export file");
            return w;
        }
    }

    if (!g_pumiceOpen) {
        char shardProbe[SA_MAX_FILES][512];
        int shardCount = findShards(weightDir, shardProbe, SA_MAX_FILES);
        if (!g_gguf && shardCount == 0) {
            fatal("no model source found");
        }
    }

    g_q4open = 0;
    if (d->arch == ARCH_QWEN4 && !g_pumiceOpen) {
        const char* gp = spec->ggufPath[0] ? spec->ggufPath : weightDir;
        if (gguf_open(&g_q4, gp, NULL, 0) != 0) fatal("cannot open qwen4 gguf");
        g_q4open = 1;
    }

    char headPath[512];
    char embedPath[512];
    int hasHead = 0;
    int hasEmbed = 0;
    headPath[0] = '\0';
    embedPath[0] = '\0';

    int rotaryHalf = d->rotaryDim / 2;
    float* theta = (float*)malloc(sizeof(float) * rotaryHalf);
    for (int i = 0; i < rotaryHalf; i++) {
        theta[i] = (float)pow(d->ropeTheta, -((double)i) / rotaryHalf);
    }
    w.theta = createBufferNamed(s.dev.device, s.dev.physicalDevice, theta, sizeof(float) * rotaryHalf, MEMORY_VRAM, "theta");
    countBuffer("theta", -1, w.theta);
    registerWeightBuffer(&w.theta);
    free(theta);

    if (d->arch == ARCH_QWEN4) {
        float* ones = (float*)malloc(sizeof(float) * d->K);
        for (int i = 0; i < d->K; i++) ones[i] = 1.0f;
        w.gammaFinal = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaFinal");
        countBuffer("gammaFinal", -1, w.gammaFinal);
        registerWeightBufferSmall(&w.gammaFinal);
        free(ones);
    } else {
        w.gammaFinal = loadVecBuffer(s, "model.language_model.norm.weight", d->K, "gammaFinal", -1, 1, 0, 1);
        registerWeightBufferSmall(&w.gammaFinal);
    }

    int V = d->vocab;
    int totalLayers = d->layerCount + (spec->mtpEnabled ? d->mtpLayerCount : 0);
    w.vocab = V;
    w.layerCount = totalLayers;

    hasHead = findVocabFile(modelDir, "lm_head", V, headPath, sizeof(headPath));
    hasEmbed = findVocabFile(modelDir, "embed_tokens", V, embedPath, sizeof(embedPath));
    if (d->tied) hasHead = 0;
    if (d->tied && !hasEmbed) {
        hasEmbed = findVocabFile(modelDir, "lm_head", V, embedPath, sizeof(embedPath));
    }

    w.layerBufs = (buffer*)calloc((size_t)totalLayers * 13, sizeof(buffer));
    if (w.layerBufs == NULL) {
        bufferAllocFail("out of host memory: weight layer table");
        return w;
    }
    w.gammaIn = w.layerBufs + 0 * totalLayers;
    w.gammaF = w.layerBufs + 1 * totalLayers;
    w.qNorm = w.layerBufs + 2 * totalLayers;
    w.kNorm = w.layerBufs + 3 * totalLayers;
    w.conv = w.layerBufs + 4 * totalLayers;
    w.aLog = w.layerBufs + 5 * totalLayers;
    w.dtBias = w.layerBufs + 6 * totalLayers;
    w.attnNorm = w.layerBufs + 7 * totalLayers;
    w.tensorBufs = (tensor*)calloc((size_t)totalLayers * 5, sizeof(tensor));
    if (w.tensorBufs == NULL) {
        bufferAllocFail("out of host memory: weight tensor table");
        return w;
    }
    w.proj = w.tensorBufs + 0 * totalLayers;
    w.out = w.tensorBufs + 1 * totalLayers;
    w.gate = w.tensorBufs + 2 * totalLayers;
    w.up = w.tensorBufs + 3 * totalLayers;
    w.down = w.tensorBufs + 4 * totalLayers;

    if (d->arch == ARCH_QWEN4) {
        w.hcAttn = (hyper_conn*)calloc((size_t)totalLayers, sizeof(hyper_conn));
        w.hcFfn = (hyper_conn*)calloc((size_t)totalLayers, sizeof(hyper_conn));
        w.indexerQ = (tensor*)calloc((size_t)totalLayers, sizeof(tensor));
        w.indexerK = (tensor*)calloc((size_t)totalLayers, sizeof(tensor));
        w.indexerQNorm = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        w.indexerKNorm = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        w.pleKey = (tensor*)calloc((size_t)totalLayers, sizeof(tensor));
        w.pleValue = (tensor*)calloc((size_t)totalLayers, sizeof(tensor));
        w.pleConv = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        w.pleNormKey = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        w.pleNormQuery = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        w.pleNormConv = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        if (w.hcAttn == NULL || w.hcFfn == NULL || w.indexerQ == NULL || w.indexerK == NULL ||
            w.indexerQNorm == NULL || w.indexerKNorm == NULL || w.pleKey == NULL || w.pleValue == NULL ||
            w.pleConv == NULL || w.pleNormKey == NULL || w.pleNormQuery == NULL || w.pleNormConv == NULL) {
            bufferAllocFail("out of host memory: qwen4 weight table");
            return w;
        }
    }

    int isMoe = 0;
    for (int L = 0; L < totalLayers; L++) {
        if (L >= d->layerCount && !spec->mtpEnabled) break;
        if (spec->layers[L].ffn.type == FFN_MOE) {
            isMoe = 1;
            break;
        }
    }
    if (isMoe) {
        w.poolBufs = (expert_pool*)calloc((size_t)totalLayers * 2, sizeof(expert_pool));
        w.router = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        w.sharedGate = (buffer*)calloc((size_t)totalLayers, sizeof(buffer));
        if (w.poolBufs == NULL || w.router == NULL || w.sharedGate == NULL) {
            bufferAllocFail("out of host memory: expert pool table");
            return w;
        }
        w.guPool = w.poolBufs + 0 * totalLayers;
        w.dnPool = w.poolBufs + 1 * totalLayers;
    }

    const char* embedCands[2];
    int embedCandCount = 0;
    if (hasEmbed) embedCands[embedCandCount++] = embedPath;

    const char* headCands[2];
    int headCandCount = 0;
    if (hasHead) headCands[headCandCount++] = headPath;
    if (hasEmbed) headCands[headCandCount++] = embedPath;

    loadEmbedLike(s, embedCands, embedCandCount, "model.language_model.embed_tokens.weight", "embed", V, d->K, &w.embed);
    if (d->tied) {
        w.lmHead = w.embed;
        w.lmHeadQuant = QUANT_FP16;
    } else {
        QuantType lmq = spec->lmHeadQ;
        if (getenv("PUMICE_LMHEAD_FP16") != NULL) lmq = QUANT_FP16;
        else if (d->arch == ARCH_QWEN4 && lmq == QUANT_FP16) lmq = QUANT_Q8_256;
        loadLmHead(s, headCands, headCandCount, "lm_head.weight", V, d->K, lmq, &w);
    }

    char n1[256], n2[256], n3[256], n4[256];
    int vGroup = d->nQk > 0 ? d->nV / d->nQk : 1;
    QuantType hcq = QUANT_FP16;
    if (d->arch == ARCH_QWEN4 && getenv("PUMICE_HC_FP16") == NULL) {
        hcq = getenv("PUMICE_HC_Q4") != NULL ? QUANT_Q4_256 : QUANT_Q8_256;
    }

    for (int L = 0; L < spec->dims.layerCount; L++) {
        const layer* ly = &spec->layers[L];
        QuantType q = ly->attn.q;
        QuantType f = ly->ffn.q;

        if (d->arch == ARCH_QWEN35) {
            lname(n1, sizeof(n1), L, "input_layernorm.weight");
            w.gammaIn[L] = loadVecBuffer(s, n1, d->K, "gammaIn", L, 1, 0, 1);
            registerWeightBufferSmall(&w.gammaIn[L]);
            lname(n1, sizeof(n1), L, "post_attention_layernorm.weight");
            w.gammaF[L] = loadVecBuffer(s, n1, d->K, "gammaF", L, 1, 0, 1);
            registerWeightBufferSmall(&w.gammaF[L]);
        } else {
            float* ones = (float*)malloc(sizeof(float) * d->K);
            for (int i = 0; i < d->K; i++) ones[i] = 1.0f;
            w.gammaIn[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaIn");
            registerWeightBufferSmall(&w.gammaIn[L]);
            w.gammaF[L] = createBufferNamed(s.dev.device, s.dev.physicalDevice, ones, sizeof(float) * d->K, MEMORY_VRAM, "gammaF");
            registerWeightBufferSmall(&w.gammaF[L]);
            free(ones);
        }

        char projName[64], outName[64];
        snprintf(projName, sizeof(projName), "proj_%d", L);
        snprintf(outName, sizeof(outName), "out_%d", L);

        if (ly->attn.type == ATTENTION_FULL || ly->attn.type == ATTENTION_SPARSE) {
            if (d->arch == ARCH_QWEN4) {
                snprintf(n1, sizeof(n1), "blk.%d.attn_q_norm.weight", L);
                w.qNorm[L] = loadQ4Vec(s, n1, d->headDim, "qNorm", L, 0);
                registerWeightBufferSmall(&w.qNorm[L]);
                snprintf(n1, sizeof(n1), "blk.%d.attn_k_norm.weight", L);
                w.kNorm[L] = loadQ4Vec(s, n1, d->headDim, "kNorm", L, 0);
                registerWeightBufferSmall(&w.kNorm[L]);
                float* mat = NULL;
                if (!tensorHave(projName, q, d->K, d->qkvN)) mat = q4AttnProj(L, d);
                loadTensorInto(s, &w.proj[L], projName, L, d->K, d->qkvN, q, 1.0f, mat);
                free(mat);
                char on[128];
                snprintf(on, sizeof(on), "blk.%d.attn_output.weight", L);
                mat = NULL;
                if (!tensorHave(outName, q, d->qOff, d->K)) mat = q4mat(on, d->qOff, d->K);
                loadTensorInto(s, &w.out[L], outName, L, d->qOff, d->K, q, 1.0f, mat);
                free(mat);
            } else {
                lname(n1, sizeof(n1), L, "self_attn.q_norm.weight");
                w.qNorm[L] = loadVecBuffer(s, n1, d->headDim, "qNorm", L, 1, 0, 1);
                registerWeightBufferSmall(&w.qNorm[L]);
                lname(n1, sizeof(n1), L, "self_attn.k_norm.weight");
                w.kNorm[L] = loadVecBuffer(s, n1, d->headDim, "kNorm", L, 1, 0, 1);
                registerWeightBufferSmall(&w.kNorm[L]);

                lname(n1, sizeof(n1), L, "self_attn.q_proj.weight");
                lname(n2, sizeof(n2), L, "self_attn.k_proj.weight");
                lname(n3, sizeof(n3), L, "self_attn.v_proj.weight");
                int cols = 0;
                float* mat = NULL;
                if (!tensorHave(projName, q, d->K, d->qkvN)) {
                    mat = buildQkvMatrix(shardSource(), n1, n2, n3, d->K, d->headDim, d->heads, &cols);
                    if (cols != d->qkvN) fatal("qkv projection width mismatch");
                }
                loadTensorInto(s, &w.proj[L], projName, L, d->K, d->qkvN, q, 1.0f, mat);
                free(mat);

                lname(n1, sizeof(n1), L, "self_attn.o_proj.weight");
                const char* on[1] = {n1};
                mat = NULL;
                if (!tensorHave(outName, q, d->qOff, d->K)) {
                    mat = buildEngineMatrix(shardSource(), on, 1, d->qOff, &cols);
                    if (cols != d->K) fatal("o_proj width mismatch");
                }
                loadTensorInto(s, &w.out[L], outName, L, d->qOff, d->K, q, 1.0f, mat);
                free(mat);
            }
        } else {
            if (d->arch == ARCH_QWEN4) {
                snprintf(n1, sizeof(n1), "blk.%d.ssm_conv1d.weight", L);
                w.conv[L] = loadQ4Conv(s, n1, L, d);
                registerWeightBufferSmall(&w.conv[L]);
                int vGroup4 = d->nQk > 0 ? d->nV / d->nQk : 1;
                snprintf(n1, sizeof(n1), "blk.%d.ssm_a", L);
                w.aLog[L] = loadQ4VecEx(s, n1, d->nV, "aLog", L, 0, 1, vGroup4, d->nQk);
                registerWeightBufferSmall(&w.aLog[L]);
                snprintf(n1, sizeof(n1), "blk.%d.ssm_dt.bias", L);
                w.dtBias[L] = loadQ4VecEx(s, n1, d->nV, "dtBias", L, 0, 0, vGroup4, d->nQk);
                registerWeightBufferSmall(&w.dtBias[L]);
                snprintf(n1, sizeof(n1), "blk.%d.ssm_norm.weight", L);
                w.attnNorm[L] = loadQ4Vec(s, n1, d->dim, "attnNorm", L, 0);
                registerWeightBufferSmall(&w.attnNorm[L]);
                float* mat = NULL;
                if (!tensorHave(projName, q, d->K, d->projN)) mat = q4DeltaProj(L, d);
                loadTensorInto(s, &w.proj[L], projName, L, d->K, d->projN, q, 1.0f, mat);
                free(mat);
                char on[128];
                snprintf(on, sizeof(on), "blk.%d.ssm_out.weight", L);
                mat = NULL;
                int deltaOutRows = d->nV * d->dim;
                if (!tensorHave(outName, q, deltaOutRows, d->K)) {
                    mat = q4mat(on, deltaOutRows, d->K);
                    if (getenv("PUMICE_Q4_NOPERM") == NULL) {
                        int vGroup = d->nQk > 0 ? d->nV / d->nQk : 1;
                        permuteValueHeads(mat, (int64_t)d->dim * d->K, d->nQk, vGroup);
                    }
                }
                loadTensorInto(s, &w.out[L], outName, L, deltaOutRows, d->K, q, 1.0f, mat);
                free(mat);
            } else {
                lname(n1, sizeof(n1), L, "linear_attn.conv1d.weight");
                w.conv[L] = loadConv(s, n1, L, d);
                registerWeightBufferSmall(&w.conv[L]);
                lname(n1, sizeof(n1), L, "linear_attn.A_log");
                w.aLog[L] = loadVecBuffer(s, n1, d->nV, "aLog", L, 0, d->nQk, vGroup);
                registerWeightBufferSmall(&w.aLog[L]);
                lname(n1, sizeof(n1), L, "linear_attn.dt_bias");
                w.dtBias[L] = loadVecBuffer(s, n1, d->nV, "dtBias", L, 0, d->nQk, vGroup);
                registerWeightBufferSmall(&w.dtBias[L]);
                lname(n1, sizeof(n1), L, "linear_attn.norm.weight");
                w.attnNorm[L] = loadVecBuffer(s, n1, d->dim, "attnNorm", L, 0, 0, 1);
                registerWeightBufferSmall(&w.attnNorm[L]);

                lname(n1, sizeof(n1), L, "linear_attn.in_proj_qkv.weight");
                lname(n2, sizeof(n2), L, "linear_attn.in_proj_z.weight");
                lname(n3, sizeof(n3), L, "linear_attn.in_proj_a.weight");
                lname(n4, sizeof(n4), L, "linear_attn.in_proj_b.weight");
                const char* pn[4] = {n1, n2, n3, n4};
                int cols = 0;
                float* mat = NULL;
                if (!tensorHave(projName, q, d->K, d->projN)) {
                    mat = buildEngineMatrix(shardSource(), pn, 4, d->K, &cols);
                    if (cols != d->projN) fatal("delta projection width mismatch");
                    if (g_gguf) {
                        permuteValueHeadColumns(mat, d->K, d->projN, d->projVOff, d->dim, d->nQk, vGroup);
                        permuteValueHeadColumns(mat, d->K, d->projN, d->projZOff, d->dim, d->nQk, vGroup);
                        permuteValueHeadColumns(mat, d->K, d->projN, d->projAOff, 1, d->nQk, vGroup);
                        permuteValueHeadColumns(mat, d->K, d->projN, d->projBOff, 1, d->nQk, vGroup);
                    }
                }
                loadTensorInto(s, &w.proj[L], projName, L, d->K, d->projN, q, 1.0f, mat);
                free(mat);

                lname(n1, sizeof(n1), L, "linear_attn.out_proj.weight");
                const char* on[1] = {n1};
                mat = NULL;
                int deltaOutRows = d->nV * d->dim;
                if (!tensorHave(outName, q, deltaOutRows, d->K)) {
                    mat = buildEngineMatrix(shardSource(), on, 1, deltaOutRows, &cols);
                    if (cols != d->K) fatal("out_proj width mismatch");
                    if (g_gguf) permuteValueHeads(mat, (int64_t)d->dim * d->K, d->nQk, vGroup);
                }
                loadTensorInto(s, &w.out[L], outName, L, deltaOutRows, d->K, q, 1.0f, mat);
                free(mat);
            }
        }

        if (d->arch == ARCH_QWEN4) {
            char hn[128], dn[128], un[128];
            snprintf(hn, sizeof(hn), "blk.%d.hc_attn_norm.weight", L);
            w.hcAttn[L].norm = loadQ4Vec(s, hn, d->resN, "hcAttnNorm", L, 0);
            registerWeightBufferSmall(&w.hcAttn[L].norm);
            snprintf(dn, sizeof(dn), "blk.%d.hc_attn_down_inject.weight", L);
            snprintf(un, sizeof(un), "blk.%d.hc_attn_up.weight", L);
            float* dmat = NULL;
            if (!tensorHave("hcAttnDown", q, d->resN, d->hcLowrank + d->hcCount)) dmat = q4mat(dn, d->resN, d->hcLowrank + d->hcCount);
            char dname[64];
            snprintf(dname, sizeof(dname), "hcAttnDown_%d", L);
            loadTensorInto(s, &w.hcAttn[L].downInject, dname, L, d->resN, d->hcLowrank + d->hcCount, hcq, 1.0f, dmat);
            free(dmat);
            float* umat = NULL;
            if (!tensorHave("hcAttnUp", q, d->hcLowrank, d->resN)) umat = q4mat(un, d->hcLowrank, d->resN);
            char uname[64];
            snprintf(uname, sizeof(uname), "hcAttnUp_%d", L);
            loadTensorInto(s, &w.hcAttn[L].up, uname, L, d->hcLowrank, d->resN, hcq, 1.0f, umat);
            free(umat);

            snprintf(hn, sizeof(hn), "blk.%d.hc_ffn_norm.weight", L);
            w.hcFfn[L].norm = loadQ4Vec(s, hn, d->resN, "hcFfnNorm", L, 0);
            registerWeightBufferSmall(&w.hcFfn[L].norm);
            snprintf(dn, sizeof(dn), "blk.%d.hc_ffn_down_inject.weight", L);
            snprintf(un, sizeof(un), "blk.%d.hc_ffn_up.weight", L);
            dmat = NULL;
            if (!tensorHave("hcFfnDown", q, d->resN, d->hcLowrank + d->hcCount)) dmat = q4mat(dn, d->resN, d->hcLowrank + d->hcCount);
            snprintf(dname, sizeof(dname), "hcFfnDown_%d", L);
            loadTensorInto(s, &w.hcFfn[L].downInject, dname, L, d->resN, d->hcLowrank + d->hcCount, hcq, 1.0f, dmat);
            free(dmat);
            umat = NULL;
            if (!tensorHave("hcFfnUp", q, d->hcLowrank, d->resN)) umat = q4mat(un, d->hcLowrank, d->resN);
            snprintf(uname, sizeof(uname), "hcFfnUp_%d", L);
            loadTensorInto(s, &w.hcFfn[L].up, uname, L, d->hcLowrank, d->resN, hcq, 1.0f, umat);
            free(umat);

            if (ly->attn.type == ATTENTION_SPARSE) {
                char iq[128], ik[128], iqn[128], ikn[128];
                snprintf(iq, sizeof(iq), "blk.%d.indexer.q_proj.weight", L);
                snprintf(ik, sizeof(ik), "blk.%d.indexer.k_proj.weight", L);
                snprintf(iqn, sizeof(iqn), "blk.%d.indexer.q_norm.weight", L);
                snprintf(ikn, sizeof(ikn), "blk.%d.indexer.k_norm.weight", L);
                int idxQCols = d->indexerHeads * d->indexerHeadDim;
                QuantType iq8 = getenv("PUMICE_IDX_FP16") != NULL ? QUANT_FP16 : QUANT_Q8_256;
                float* qmat = NULL;
                if (!tensorHave("idxQ", iq8, d->K, idxQCols)) qmat = q4mat(iq, d->K, idxQCols);
                char qname[64];
                snprintf(qname, sizeof(qname), "idxQ_%d", L);
                loadTensorInto(s, &w.indexerQ[L], qname, L, d->K, idxQCols, iq8, 1.0f, qmat);
                free(qmat);
                float* kmat = NULL;
                if (!tensorHave("idxK", iq8, d->K, d->indexerHeadDim)) kmat = q4mat(ik, d->K, d->indexerHeadDim);
                char kname[64];
                snprintf(kname, sizeof(kname), "idxK_%d", L);
                loadTensorInto(s, &w.indexerK[L], kname, L, d->K, d->indexerHeadDim, iq8, 1.0f, kmat);
                free(kmat);
                w.indexerQNorm[L] = loadQ4Vec(s, iqn, d->indexerHeadDim, "idxQNorm", L, 0);
                registerWeightBufferSmall(&w.indexerQNorm[L]);
                w.indexerKNorm[L] = loadQ4Vec(s, ikn, d->indexerHeadDim, "idxKNorm", L, 0);
                registerWeightBufferSmall(&w.indexerKNorm[L]);
            }

            if (ly->hasPle) {
                char pk[128], pv[128], pc[128], pnk[128], pnq[128], pnc[128];
                snprintf(pk, sizeof(pk), "blk.%d.ple_key.weight", L);
                snprintf(pv, sizeof(pv), "blk.%d.ple_value.weight", L);
                snprintf(pc, sizeof(pc), "blk.%d.ple_conv1d.weight", L);
                snprintf(pnk, sizeof(pnk), "blk.%d.ple_norm_key.weight", L);
                snprintf(pnq, sizeof(pnq), "blk.%d.ple_norm_query.weight", L);
                snprintf(pnc, sizeof(pnc), "blk.%d.ple_norm_conv.weight", L);
                float* kmat = NULL;
                if (!tensorHave("pleKey", q, d->pleEmbedDim, d->resN)) kmat = q4mat(pk, d->pleEmbedDim, d->resN);
                loadTensorInto(s, &w.pleKey[L], "pleKey", L, d->pleEmbedDim, d->resN, QUANT_FP16, 1.0f, kmat);
                free(kmat);
                float* vmat = NULL;
                if (!tensorHave("pleValue", q, d->pleEmbedDim, d->K)) vmat = q4mat(pv, d->pleEmbedDim, d->K);
                loadTensorInto(s, &w.pleValue[L], "pleValue", L, d->pleEmbedDim, d->K, QUANT_FP16, 1.0f, vmat);
                free(vmat);
                w.pleConv[L] = loadQ4Vec(s, pc, d->pleConvKernel * d->resN, "pleConv", L, 0);
                registerWeightBufferSmall(&w.pleConv[L]);
                w.pleNormKey[L] = loadQ4Vec(s, pnk, d->resN, "pleNormKey", L, 0);
                registerWeightBufferSmall(&w.pleNormKey[L]);
                w.pleNormQuery[L] = loadQ4Vec(s, pnq, d->resN, "pleNormQuery", L, 0);
                registerWeightBufferSmall(&w.pleNormQuery[L]);
                w.pleNormConv[L] = loadQ4Vec(s, pnc, d->resN, "pleNormConv", L, 0);
                registerWeightBufferSmall(&w.pleNormConv[L]);
            }
        }

        if (ly->ffn.type == FFN_SWIGLU) {
            char gateName[64], upName[64], downName[64];
            snprintf(gateName, sizeof(gateName), "gate_%d", L);
            snprintf(upName, sizeof(upName), "up_%d", L);
            snprintf(downName, sizeof(downName), "down_%d", L);

            const char* gn[1] = {n1};
            int cols = 0;
            lname(n1, sizeof(n1), L, "mlp.gate_proj.weight");
            float* mat = NULL;
            if (!tensorHave(gateName, f, d->K, d->ffnN)) {
                mat = buildEngineMatrix(shardSource(), gn, 1, d->K, &cols);
                if (cols != d->ffnN) fatal("gate width mismatch");
            }
            loadTensorInto(s, &w.gate[L], gateName, L, d->K, d->ffnN, f, 1.0f, mat);
            free(mat);

            lname(n1, sizeof(n1), L, "mlp.up_proj.weight");
            mat = NULL;
            if (!tensorHave(upName, f, d->K, d->ffnN)) {
                mat = buildEngineMatrix(shardSource(), gn, 1, d->K, &cols);
            }
            loadTensorInto(s, &w.up[L], upName, L, d->K, d->ffnN, f, 1.0f, mat);
            free(mat);

            lname(n1, sizeof(n1), L, "mlp.down_proj.weight");
            mat = NULL;
            if (!tensorHave(downName, f, d->ffnN, d->K)) {
                mat = buildEngineMatrix(shardSource(), gn, 1, d->ffnN, &cols);
                if (cols != d->K) fatal("down projection width mismatch");
            }
            loadTensorInto(s, &w.down[L], downName, L, d->ffnN, d->K, f, 1.0f, mat);
            free(mat);
        } else if (ly->ffn.type == FFN_MOE) {
            char guName[64], dnName[64], rtName[64], sgName[64];
            snprintf(guName, sizeof(guName), "guPool_%d", L);
            snprintf(dnName, sizeof(dnName), "dnPool_%d", L);
            snprintf(rtName, sizeof(rtName), "router_%d", L);
            snprintf(sgName, sizeof(sgName), "sgGate_%d", L);

            int poolExperts = d->experts + 1;
            int* srcRows = (int*)malloc(sizeof(int) * d->experts);
            for (int e = 0; e < d->experts; e++) srcRows[e] = e;
            QuantType eq = quant_is_q4(f) ? f : QUANT_Q4_256;

            expert_pool_build gu, dn;
            gu.ct = expertPoolAcquire(guName, eq, d->K, 2 * d->moeI, poolExperts);
            if (gu.ct == NULL) {
                char guGate[128], guUp[128];
                lname(n1, sizeof(n1), L, "mlp.experts.gate_up_proj");
                lname(n2, sizeof(n2), L, "mlp.shared_expert.gate_proj.weight");
                lname(n3, sizeof(n3), L, "mlp.shared_expert.up_proj.weight");
                lname(guGate, sizeof(guGate), L, "mlp.experts.gate_proj.weight");
                lname(guUp, sizeof(guUp), L, "mlp.experts.up_proj.weight");
                const safetensors* sf = shardSource();
                int split = safetensors_find(sf, n1) == NULL;
                expertPoolBuildLayer(sf, split ? guGate : n1, split ? guUp : NULL, d->K, 2 * d->moeI, poolExperts, eq, srcRows,
                                     d->experts, n2, n3, guName, &gu);
            } else {
                gu.rows = d->K;
                gu.cols = 2 * d->moeI;
                gu.experts = poolExperts;
            }

            dn.ct = expertPoolAcquire(dnName, eq, d->moeI, d->K, poolExperts);
            if (dn.ct == NULL) {
                lname(n1, sizeof(n1), L, "mlp.experts.down_proj");
                lname(n2, sizeof(n2), L, "mlp.shared_expert.down_proj.weight");
                expertPoolBuildLayer(shardSource(), n1, NULL, d->moeI, d->K, poolExperts, eq, srcRows, d->experts, n2, NULL, dnName, &dn);
            } else {
                dn.rows = d->moeI;
                dn.cols = d->K;
                dn.experts = poolExperts;
            }
            free(srcRows);

            expertPoolSplit(s, &w.guPool[L], &gu, spec->expertsVram, L, "guPool_");
            expertPoolSplit(s, &w.dnPool[L], &dn, spec->expertsVram, L, "dnPool_");
            cacheRelease(gu.ct);
            cacheRelease(dn.ct);

            lname(n1, sizeof(n1), L, "mlp.gate.weight");
            w.router[L] = loadRouterFp16(s, n1, d->K, d->experts, rtName, L);
            registerWeightBufferSmall(&w.router[L]);
            lname(n1, sizeof(n1), L, "mlp.shared_expert_gate.weight");
            w.sharedGate[L] = loadRouterFp16(s, n1, d->K, 1, sgName, L);
            registerWeightBufferSmall(&w.sharedGate[L]);
        }
    }

    if (bufferAllocFailed()) {
        shardSourceClose();
        cacheClear();
        if (g_pumiceWriter != NULL) {
            pumice_writer_abort(g_pumiceWriter);
            g_pumiceWriter = NULL;
        }
        if (g_q4open) { gguf_close(&g_q4); g_q4open = 0; }
        return w;
    }

    if (d->arch == ARCH_QWEN4) {
        QuantType q0 = QUANT_Q8_256;
        w.hcFinal.norm = loadQ4Vec(s, "output_hc_norm.weight", d->resN, "hcFinalNorm", -1, 0);
        registerWeightBufferSmall(&w.hcFinal.norm);
        float* dmat = NULL;
        if (!tensorHave("hcFinalDown", q0, d->resN, d->hcLowrank)) dmat = q4mat("output_hc_down.weight", d->resN, d->hcLowrank);
        loadTensorInto(s, &w.hcFinal.downInject, "hcFinalDown", -1, d->resN, d->hcLowrank, hcq, 1.0f, dmat);
        free(dmat);
        float* umat = NULL;
        if (!tensorHave("hcFinalUp", q0, d->hcLowrank, d->resN)) umat = q4mat("output_hc_up.weight", d->hcLowrank, d->resN);
        loadTensorInto(s, &w.hcFinal.up, "hcFinalUp", -1, d->hcLowrank, d->resN, hcq, 1.0f, umat);
        free(umat);
    }

    if (spec->mtpEnabled) loadMtpLayer(s, (model_config*)spec, &w);

    shardSourceClose();
    cacheClear();

    int exportOk = 1;
    if (g_pumiceWriter != NULL) {
        if (d->arch == ARCH_QWEN4 && d->hasEngram && g_q4open) {
            exportOk = exportEngramTable(g_pumiceWriter, &g_q4, d, spec->engramQ);
        }
        if (exportOk) exportTokenizer(g_pumiceWriter, spec, modelDir, weightDir);
        if (exportOk) {
            exportOk = pumice_writer_finish(g_pumiceWriter);
            if (!exportOk) bufferAllocFail("cannot write pumice export");
        } else {
            pumice_writer_abort(g_pumiceWriter);
        }
        g_pumiceWriter = NULL;
    }
    if (g_pumiceOpen) {
        pumice_close(&g_pumice);
        g_pumiceOpen = 0;
    }
    if (g_q4open) {
        gguf_close(&g_q4);
        g_q4open = 0;
    }

    weightFlush();
    if (d->tied) w.lmHead = w.embed;

    if (!verboseWeights) {
        fprintf(stderr, "\r[OK] loaded weights: %.2f MB             \n",
                (double)weightBytes / (1024.0 * 1024.0));
    }
    fprintf(stderr, "total weights: %lld bytes (%.2f MB, %.2f GB)\n",
            (long long)weightBytes,
            (double)weightBytes / (1024.0 * 1024.0),
            (double)weightBytes / (1024.0 * 1024.0 * 1024.0));

    return w;
}

void destroyWeights(session s, model_weights* w) {
    if (w->layerBufs != NULL && w->tensorBufs != NULL) {
        for (int L = 0; L < w->layerCount; L++) {
            destroyTensor(s, &w->proj[L]);
            destroyTensor(s, &w->out[L]);
            destroyTensor(s, &w->gate[L]);
            destroyTensor(s, &w->up[L]);
            destroyTensor(s, &w->down[L]);
            destroyBuffer(s.dev.device, w->gammaIn[L]);
            destroyBuffer(s.dev.device, w->gammaF[L]);
            if (w->qNorm[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->qNorm[L]);
            if (w->kNorm[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->kNorm[L]);
            if (w->conv[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->conv[L]);
            if (w->aLog[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->aLog[L]);
            if (w->dtBias[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->dtBias[L]);
            if (w->attnNorm[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->attnNorm[L]);
        }
    }
    if (w->poolBufs != NULL && w->router != NULL && w->sharedGate != NULL) {
        for (int L = 0; L < w->layerCount; L++) {
            destroyExpertPool(s, &w->guPool[L]);
            destroyExpertPool(s, &w->dnPool[L]);
            destroyBuffer(s.dev.device, w->router[L]);
            destroyBuffer(s.dev.device, w->sharedGate[L]);
        }
        free(w->poolBufs);
        free(w->router);
        free(w->sharedGate);
    }
    if (w->mtpEhProj.data.buffer != VK_NULL_HANDLE) {
        destroyTensor(s, &w->mtpEhProj);
        destroyBuffer(s.dev.device, w->mtpEnorm);
        destroyBuffer(s.dev.device, w->mtpHnorm);
        destroyBuffer(s.dev.device, w->mtpHead.norm);
        destroyTensor(s, &w->mtpHead.downInject);
        destroyTensor(s, &w->mtpHead.up);
    }
    if (w->hcAttn != NULL) {
        for (int L = 0; L < w->layerCount; L++) {
            if (w->hcAttn[L].norm.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->hcAttn[L].norm);
            destroyTensor(s, &w->hcAttn[L].downInject);
            destroyTensor(s, &w->hcAttn[L].up);
            if (w->hcFfn[L].norm.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->hcFfn[L].norm);
            destroyTensor(s, &w->hcFfn[L].downInject);
            destroyTensor(s, &w->hcFfn[L].up);
            destroyTensor(s, &w->indexerQ[L]);
            destroyTensor(s, &w->indexerK[L]);
            if (w->indexerQNorm[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->indexerQNorm[L]);
            if (w->indexerKNorm[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->indexerKNorm[L]);
            destroyTensor(s, &w->pleKey[L]);
            destroyTensor(s, &w->pleValue[L]);
            if (w->pleConv[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->pleConv[L]);
            if (w->pleNormKey[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->pleNormKey[L]);
            if (w->pleNormQuery[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->pleNormQuery[L]);
            if (w->pleNormConv[L].buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->pleNormConv[L]);
        }
        if (w->hcFinal.norm.buffer != VK_NULL_HANDLE) destroyBuffer(s.dev.device, w->hcFinal.norm);
        destroyTensor(s, &w->hcFinal.downInject);
        destroyTensor(s, &w->hcFinal.up);
        free(w->hcAttn);
        free(w->hcFfn);
        free(w->indexerQ);
        free(w->indexerK);
        free(w->indexerQNorm);
        free(w->indexerKNorm);
        free(w->pleKey);
        free(w->pleValue);
        free(w->pleConv);
        free(w->pleNormKey);
        free(w->pleNormQuery);
        free(w->pleNormConv);
    }
    if (w->engram.pool != NULL) engramPoolDestroy(&w->engram);
    if (w->engram.f != NULL) fclose(w->engram.f);
    free(w->layerBufs);
    free(w->tensorBufs);
    destroyBuffer(s.dev.device, w->theta);
    destroyBuffer(s.dev.device, w->gammaFinal);
    if (w->lmHeadQuant != QUANT_FP16) {
        destroyTensor(s, &w->lmHeadT);
    } else {
        destroyBuffer(s.dev.device, w->lmHead);
    }
    if (w->lmHead.buffer != w->embed.buffer) {
        destroyBuffer(s.dev.device, w->embed);
    }
}



