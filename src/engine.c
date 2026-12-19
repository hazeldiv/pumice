#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <windows.h>
#include "engine.h"
#include "generate.h"
#include "weights.h"
#include "prune.h"
#include "pumice.h"
#include "gguf.h"
#include "kvcache.h"
#include "tokenizers_c.h"

struct engine {
    model_config spec;
    session s;
    generator* g;
    TokenizerHandle tok;
    uint32_t* ids;
    size_t idCount;
    size_t idCap;
    char* decoded;
    size_t decodedCap;
    kvcache kv;
    int kvEnabled;
    uint32_t* sessionIds;
    size_t sessionLen;
    size_t sessionCap;
    uint64_t* hashes;
    size_t hashCap;
    uint8_t* gdnScratch;
    int64_t gdnScratchBytes;
    int lastResume;
    int mtpEnabled;
    int mtpReady;
    int draftK;
    uint64_t mtpStats[8];
};

typedef struct {
    char* p;
    size_t len;
    size_t cap;
} strbuf;

static void sbReserve(strbuf* b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) cap *= 2;
    b->p = (char*)realloc(b->p, cap);
    b->cap = cap;
}

static void sbPutc(strbuf* b, char c) {
    sbReserve(b, 1);
    b->p[b->len++] = c;
    b->p[b->len] = '\0';
}

static void sbPuts(strbuf* b, const char* s) {
    size_t n = strlen(s);
    sbReserve(b, n);
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void sbPrintf(strbuf* b, const char* fmt, ...) {
    char tmp[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    sbPuts(b, tmp);
}

static void sbEscape(strbuf* b, const char* s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': sbPuts(b, "\\\""); break;
            case '\\': sbPuts(b, "\\\\"); break;
            case '\n': sbPuts(b, "\\n"); break;
            case '\r': sbPuts(b, "\\r"); break;
            case '\t': sbPuts(b, "\\t"); break;
            case '\b': sbPuts(b, "\\b"); break;
            case '\f': sbPuts(b, "\\f"); break;
            default:
                if (c < 0x20) sbPrintf(b, "\\u%04x", c);
                else sbPutc(b, (char)c);
        }
    }
}

static int readWhole(const char* path, char** out, size_t* outLen) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return 0;
    _fseeki64(f, 0, SEEK_END);
    int64_t n = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    char* buf = (char*)malloc((size_t)n + 1);
    if (buf == NULL || (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n)) {
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);
    buf[n] = '\0';
    *out = buf;
    *outLen = (size_t)n;
    return 1;
}

static int parseStrArray(const void* raw, int64_t bytes, char*** out, int64_t* count) {
    if (bytes < 4) return 0;
    const uint8_t* p = (const uint8_t*)raw;
    uint32_t n;
    memcpy(&n, p, 4);
    size_t pos = 4;
    char** arr = (char**)calloc(n ? n : 1, sizeof(char*));
    for (uint32_t i = 0; i < n; i++) {
        if (pos + 4 > (size_t)bytes) { free(arr); return 0; }
        uint32_t len;
        memcpy(&len, p + pos, 4);
        pos += 4;
        if (pos + len > (size_t)bytes) { free(arr); return 0; }
        arr[i] = (char*)malloc((size_t)len + 1);
        memcpy(arr[i], p + pos, len);
        arr[i][len] = '\0';
        pos += len;
    }
    *out = arr;
    *count = (int64_t)n;
    return 1;
}

static void freeStrArray(char** arr, int64_t count) {
    if (arr == NULL) return;
    for (int64_t i = 0; i < count; i++) free(arr[i]);
    free(arr);
}

#define BPE_SPLIT_REGEX                                                                                        \
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"                               \
    " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

static char* bpeTokenizerJson(char** toks, int64_t nTok, char** merges, int64_t nMerge,
                              const int32_t* types, int64_t nType) {
    int hasTypes = (types != NULL && nType > 0);
    strbuf b = {0};
    sbPuts(&b, "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[");
    int first = 1;
    for (int64_t i = 0; hasTypes && i < nTok && i < nType; i++) {
        if (types[i] != 3 && types[i] != 4) continue;
        if (!first) sbPutc(&b, ',');
        first = 0;
        sbPrintf(&b, "{\"id\":%lld,\"content\":\"", (long long)i);
        sbEscape(&b, toks[i], strlen(toks[i]));
        sbPuts(&b, "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}");
    }
    sbPuts(&b, "],\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
               "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"");
    sbEscape(&b, BPE_SPLIT_REGEX, strlen(BPE_SPLIT_REGEX));
    sbPuts(&b, "\"},\"behavior\":\"Isolated\",\"invert\":false},"
               "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}]},"
               "\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},"
               "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},"
               "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\","
               "\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{");
    first = 1;
    for (int64_t i = 0; i < nTok; i++) {
        if (hasTypes && types[i] != 1) continue;
        if (!first) sbPutc(&b, ',');
        first = 0;
        sbPutc(&b, '"');
        sbEscape(&b, toks[i], strlen(toks[i]));
        sbPrintf(&b, "\":%lld", (long long)i);
    }
    sbPuts(&b, "},\"merges\":[");
    for (int64_t i = 0; i < nMerge; i++) {
        if (i > 0) sbPutc(&b, ',');
        sbPutc(&b, '"');
        sbEscape(&b, merges[i], strlen(merges[i]));
        sbPutc(&b, '"');
    }
    sbPuts(&b, "]}}");
    return b.p;
}

static TokenizerHandle bpeFromParts(char** toks, int64_t nTok, char** merges, int64_t nMerge,
                                    const int32_t* types, int64_t nType) {
    if (toks == NULL || nTok <= 0) return NULL;
    char* json = bpeTokenizerJson(toks, nTok, merges, nMerge, types, nType);
    TokenizerHandle h = tokenizers_new_from_str(json, strlen(json));
    free(json);
    return h;
}

static TokenizerHandle tokenizerFromGguf(const char* path) {
    gguf g;
    if (gguf_open(&g, path, NULL, 0) != 0) return NULL;
    char** toks = NULL;
    char** merges = NULL;
    int32_t* types = NULL;
    int64_t nTok = 0, nMerge = 0, nType = 0;
    gguf_meta_str_array(&g, "tokenizer.ggml.tokens", &toks, &nTok);
    gguf_meta_str_array(&g, "tokenizer.ggml.merges", &merges, &nMerge);
    gguf_meta_i32_array(&g, "tokenizer.ggml.token_type", &types, &nType);
    TokenizerHandle h = bpeFromParts(toks, nTok, merges, nMerge, types, nType);
    gguf_str_array_free(toks, nTok);
    gguf_str_array_free(merges, nMerge);
    free(types);
    gguf_close(&g);
    return h;
}

static TokenizerHandle tokenizerFromPumice(const char* path) {
    pumice h;
    if (pumice_open(&h, path) != 0) return NULL;
    TokenizerHandle handle = NULL;
    const pumice_tensor* tj = pumice_tensor_find(&h, "tokenizer.json");
    if (tj != NULL) {
        int64_t n = 0;
        void* raw = pumice_tensor_read(&h, tj, &n);
        if (raw != NULL) {
            handle = tokenizers_new_from_str((const char*)raw, (size_t)n);
            free(raw);
        }
    } else {
        const pumice_tensor* tt = pumice_tensor_find(&h, "tokenizer.tokens");
        if (tt != NULL) {
            int64_t n = 0;
            void* raw = pumice_tensor_read(&h, tt, &n);
            char** toks = NULL;
            int64_t nTok = 0;
            if (raw != NULL && parseStrArray(raw, n, &toks, &nTok)) {
                char** merges = NULL;
                int32_t* types = NULL;
                int64_t nMerge = 0, nType = 0;
                const pumice_tensor* mt = pumice_tensor_find(&h, "tokenizer.merges");
                if (mt != NULL) {
                    int64_t mn = 0;
                    void* mraw = pumice_tensor_read(&h, mt, &mn);
                    if (mraw != NULL) {
                        parseStrArray(mraw, mn, &merges, &nMerge);
                        free(mraw);
                    }
                }
                const pumice_tensor* yt = pumice_tensor_find(&h, "tokenizer.token_type");
                if (yt != NULL) {
                    int64_t yn = 0;
                    void* yraw = pumice_tensor_read(&h, yt, &yn);
                    if (yraw != NULL) {
                        types = (int32_t*)yraw;
                        nType = yn / 4;
                    }
                }
                handle = bpeFromParts(toks, nTok, merges, nMerge, types, nType);
                free(types);
                freeStrArray(merges, nMerge);
            }
            free(raw);
            freeStrArray(toks, nTok);
        }
    }
    pumice_close(&h);
    return handle;
}

static TokenizerHandle loadTokenizer(const char* weights, int pruned) {
    if (pumice_path_is_file(weights)) return tokenizerFromPumice(weights);
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", weights);
    if (gguf_path_is_file(weights)) gguf_dir_of(weights, dir, sizeof(dir));
    char path[512];
    if (pruned) {
        snprintf(path, sizeof(path), "%s/vocab/tokenizer.json", dir);
    } else if (gguf_path_is_file(weights)) {
        return tokenizerFromGguf(weights);
    } else {
        snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
    }
    char* buf = NULL;
    size_t n = 0;
    if (!readWhole(path, &buf, &n)) return NULL;
    TokenizerHandle h = tokenizers_new_from_str(buf, n);
    free(buf);
    return h;
}

static void setError(char* err, size_t cap, const char* msg) {
    if (err != NULL && cap > 0) snprintf(err, cap, "%s", msg);
}

static double nowMs(void) {
    static double freq = 0.0;
    if (freq == 0.0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = (double)f.QuadPart / 1000.0;
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / freq;
}

engine* engineOpen(const engine_options* opts, char* err, size_t errCap) {
    engine* e = (engine*)calloc(1, sizeof(engine));
    if (e == NULL) {
        setError(err, errCap, "out of memory");
        return NULL;
    }

    pumice_set_export_dir(opts->exportDir);
    char cfgErr[256] = {0};
    if (loadModelConfig(&e->spec, opts->weights, opts->quantConfig, opts->maxCtx, opts->prune, cfgErr,
                        sizeof(cfgErr)) != 0) {
        free(e);
        setError(err, errCap, cfgErr[0] ? cfgErr : "cannot load model config");
        return NULL;
    }
    if (opts->expertsVram > 0) e->spec.expertsVram = opts->expertsVram;
    if (opts->mtpPath != NULL && opts->mtpPath[0] != '\0') {
        char mtpErr[256] = {0};
        if (loadMtpConfig(&e->spec, opts->mtpPath, opts->mtpQuant > 0 ? opts->mtpQuant : QUANT_Q4_32,
                          opts->mtpExport, opts->mtpExportDir, mtpErr, sizeof(mtpErr)) != 0) {
            free(e);
            setError(err, errCap, mtpErr[0] ? mtpErr : "cannot configure MTP");
            return NULL;
        }
        e->mtpEnabled = 1;
        e->mtpReady = 1;
        e->draftK = 3;
    }

    const char* weights = e->spec.ggufPath[0] ? e->spec.ggufPath : opts->weights;

    char pumicePath[512];
    int pumiceSource = pumice_resolve(&e->spec, weights, pumicePath, sizeof(pumicePath));
    if (opts->prune && !pumiceSource) pruneVocab(weights, &e->spec);
    parseEos(&e->spec.dims, pumiceSource ? pumicePath : weights, opts->prune);

    weightsSetExport(opts->exportModel ? 1 : 0);

    bufferAllocClear();
    e->s = createSession();
    e->g = createGenerator(e->s, &e->spec, weights, 0);
    if (e->g == NULL) {
        char msg[256];
        snprintf(msg, sizeof(msg), "%s", bufferAllocError());
        destroySession(e->s);
        free(e);
        setError(err, errCap, msg[0] ? msg : "failed to allocate model memory");
        return NULL;
    }
    e->tok = loadTokenizer(weights, opts->prune);
    if (e->tok == NULL) {
        destroyGenerator(e->g);
        destroySession(e->s);
        free(e);
        setError(err, errCap, "cannot load tokenizer");
        return NULL;
    }

    int64_t kvBudget = opts->kvRamBudget > 0 ? opts->kvRamBudget : (int64_t)512 * 1024 * 1024;
    int64_t kvDisk = opts->kvDiskBudget > 0 ? opts->kvDiskBudget : (int64_t)1024 * 1024 * 1024;
    if (kvOpen(&e->kv, e->s, &e->spec, opts->kvStoreDir, kvBudget, kvDisk, 1)) {
        e->kvEnabled = 1;
        e->gdnScratchBytes = e->kv.gdnBytes;
        if (e->gdnScratchBytes > 0) e->gdnScratch = (uint8_t*)malloc((size_t)e->gdnScratchBytes);
    }
    bufferAllocClear();
    return e;
}

void engineClose(engine* e) {
    if (e == NULL) return;
    if (e->kvEnabled) kvClose(&e->kv);
    if (e->g != NULL) destroyGenerator(e->g);
    destroySession(e->s);
    if (e->tok != NULL) tokenizers_free(e->tok);
    free(e->ids);
    free(e->decoded);
    free(e->sessionIds);
    free(e->hashes);
    free(e->gdnScratch);
    free(e);
}

int engineTokenize(engine* e, const char* text, int addSpecial, uint32_t** out, size_t* outCount) {
    if (e == NULL || e->tok == NULL) return -1;
    TokenizerEncodeResult r;
    tokenizers_encode(e->tok, text, strlen(text), addSpecial, &r);
    uint32_t* ids = (uint32_t*)malloc(sizeof(uint32_t) * (r.len ? r.len : 1));
    if (ids == NULL) return -1;
    for (size_t i = 0; i < r.len; i++) ids[i] = (uint32_t)r.token_ids[i];
    tokenizers_free_encode_results(&r, 1);
    *out = ids;
    *outCount = r.len;
    return 0;
}

char* engineDecode(engine* e, const uint32_t* ids, size_t count) {
    if (e == NULL || e->tok == NULL) return NULL;
    tokenizers_decode(e->tok, ids, count, 1);
    const char* data = NULL;
    size_t len = 0;
    tokenizers_get_decode_str(e->tok, &data, &len);
    char* out = (char*)malloc(len + 1);
    if (out == NULL) return NULL;
    memcpy(out, data, len);
    out[len] = '\0';
    return out;
}

static void appendId(engine* e, uint32_t token) {
    if (e->idCount + 1 > e->idCap) {
        e->idCap = e->idCap ? e->idCap * 2 : 256;
        e->ids = (uint32_t*)realloc(e->ids, e->idCap * sizeof(uint32_t));
    }
    e->ids[e->idCount++] = token;
}

static void storeDecoded(engine* e, const char* data, size_t len) {
    if (len + 1 > e->decodedCap) {
        e->decodedCap = len + 64;
        e->decoded = (char*)realloc(e->decoded, e->decodedCap);
    }
    memcpy(e->decoded, data, len);
    e->decoded[len] = '\0';
}

typedef struct {
    engine* e;
    engine_emit emit;
    void* ctx;
} emitContext;

static const char* specialTokenTag(TokenizerHandle tok, uint32_t token, size_t* outLen) {
    const char* s = NULL;
    size_t n = 0;
    tokenizers_id_to_token(tok, token, &s, &n);
    if (s == NULL) return NULL;
    if (n == 7 && memcmp(s, "<think>", 7) == 0) {
        *outLen = 7;
        return "<think>";
    }
    if (n == 8 && memcmp(s, "</think>", 8) == 0) {
        *outLen = 8;
        return "</think>";
    }
    return NULL;
}

static void onToken(uint32_t token, void* ctx) {
    emitContext* ec = (emitContext*)ctx;
    engine* e = ec->e;
    if (e->sessionLen + 1 > e->sessionCap) {
        e->sessionCap = e->sessionCap ? e->sessionCap * 2 : 4096;
        e->sessionIds = (uint32_t*)realloc(e->sessionIds, e->sessionCap * sizeof(uint32_t));
    }
    e->sessionIds[e->sessionLen++] = token;
    appendId(e, token);
    size_t tagLen = 0;
    const char* tag = specialTokenTag(e->tok, token, &tagLen);
    if (tag != NULL) ec->emit(ec->ctx, token, tag, tagLen);
    tokenizers_decode(e->tok, e->ids, e->idCount, 1);
    const char* data = NULL;
    size_t len = 0;
    tokenizers_get_decode_str(e->tok, &data, &len);
    size_t prev = e->decoded != NULL ? strlen(e->decoded) : 0;
    if (len > prev) ec->emit(ec->ctx, token, data + prev, len - prev);
    storeDecoded(e, data, len);
}

static void onBoundary(void* ctx, int pos) {
    engine* e = (engine*)ctx;
    if (!e->kvEnabled || e->gdnScratch == NULL || e->hashes == NULL) return;
    if (pos <= 0 || (pos % KV_BLOCK_TOKENS) != 0) return;
    generatorReadGdn(e->g, &e->kv, e->gdnScratch);
    kvStoreSnapshot(&e->kv, e->hashes, pos, e->gdnScratch);
}

static void ensureSession(engine* e, size_t count) {
    if (e->sessionCap >= count) return;
    e->sessionCap = e->sessionCap ? e->sessionCap : 4096;
    while (e->sessionCap < count) e->sessionCap *= 2;
    e->sessionIds = (uint32_t*)realloc(e->sessionIds, e->sessionCap * sizeof(uint32_t));
}

static void ensureHashes(engine* e, size_t count) {
    if (e->hashCap >= count) return;
    e->hashCap = e->hashCap ? e->hashCap : 4096;
    while (e->hashCap < count) e->hashCap *= 2;
    e->hashes = (uint64_t*)realloc(e->hashes, e->hashCap * sizeof(uint64_t));
}

static void engineFlush(engine* e, int count) {
    int nb = count / KV_BLOCK_TOKENS;
    if (nb <= 0) return;
    ensureHashes(e, (size_t)nb);
    kvChainHashes(&e->kv, e->sessionIds, count, e->hashes);
    int* blockIndices = (int*)malloc(sizeof(int) * (size_t)nb);
    int* slots = (int*)malloc(sizeof(int) * (size_t)nb);
    const int chunk = 32;
    for (int b = 0; b < nb; ) {
        int end = b + chunk;
        if (end > nb) end = nb;
        int n = 0;
        int full = 0;
        for (int i = b; i < end; i++) {
            if (kvBlockResident(&e->kv, e->hashes[i])) continue;
            int slot = kvAllocSlot(&e->kv);
            if (slot < 0) {
                full = 1;
                break;
            }
            blockIndices[n] = i;
            slots[n] = slot;
            n++;
        }
        if (n > 0) {
            generatorKvRestripe(e->g, &e->kv, blockIndices, slots, n);
            for (int i = 0; i < n; i++) {
                int bi = blockIndices[i];
                uint64_t parent = bi > 0 ? e->hashes[bi - 1] : 0;
                uint64_t child = (bi + 1 < nb) ? e->hashes[bi + 1] : 0;
                kvCommitBlock(&e->kv, e->hashes[bi], parent, child, slots[i], bi);
            }
        }
        if (full) {
            fprintf(stderr, "kvcache: pool full, %d blocks not cached\n", nb - b);
            break;
        }
        b = end;
    }
    free(blockIndices);
    free(slots);
}

void engineGenerate(engine* e, const uint32_t* prompt, size_t count, const sample_params* params,
                    uint32_t seed, int maxNew, engine_emit emit, void* ctx) {
    if (e == NULL || e->g == NULL) return;
    e->idCount = 0;
    if (e->decoded != NULL) e->decoded[0] = '\0';
    generatorSetMtp(e->g, e->mtpEnabled, e->draftK);
    generatorSetSampling(e->g, params, seed);

    ensureSession(e, count + 1);
    if (count > 0) memcpy(e->sessionIds, prompt, sizeof(uint32_t) * count);
    e->sessionLen = count;

    int resume = 0;
    e->lastResume = 0;
    kv_plan plan;
    memset(&plan, 0, sizeof(plan));
    if (e->kvEnabled && count > 0) {
        ensureHashes(e, count / KV_BLOCK_TOKENS + 1);
        kvChainHashes(&e->kv, prompt, (int)count, e->hashes);
        kvPlan(&e->kv, e->hashes, (int)count, &plan);
        resume = plan.resume;
    }

    resetGenerator(e->g);
    if (resume > 0) {
        int bc = plan.blockCount;
        int* blockIndices = (int*)malloc(sizeof(int) * (size_t)(bc > 0 ? bc : 1));
        int* slots = (int*)malloc(sizeof(int) * (size_t)(bc > 0 ? bc : 1));
        int rn = 0;
        for (int i = 0; i < bc; i++) {
            if (plan.blocks[i].source != 0) continue;
            blockIndices[rn] = i;
            slots[rn] = plan.blocks[i].slot;
            rn++;
        }
        double t0 = nowMs();
        int ok = 1;
        if (rn > 0) generatorKvUnstripe(e->g, &e->kv, e->kv.pool, blockIndices, slots, rn);
        if (!generatorKvRestoreCold(e->g, &e->kv, plan.blocks, bc)) ok = 0;
        free(blockIndices);
        free(slots);
        if (ok) {
            kvAddRestoreTime(&e->kv, nowMs() - t0);
            if (plan.snapData != NULL) {
                generatorWriteGdn(e->g, &e->kv, plan.snapData);
                kvStoreSnapshot(&e->kv, e->hashes, resume, plan.snapData);
            }
            stateSetPosition(e->s, &e->g->st, (uint32_t)resume);
            e->g->nextPos = (uint32_t)resume;
            e->kv.statRestores++;
            e->kv.statRestoreBytes += (int64_t)bc * e->kv.slotBytes;
            e->lastResume = resume;
            if (getenv("PUMICE_LOG_CACHE") != NULL) {
                fprintf(stderr, "kvcache: restored %d tokens (%d blocks, %.1f ms)\n", resume, bc,
                        nowMs() - t0);
            }
        } else {
            resume = 0;
        }
    }
    kvUnpin(&e->kv, &plan);

    e->g->boundaryHook = onBoundary;
    e->g->boundaryHookCtx = e;
    e->g->boundaryInterval = KV_SNAP_INTERVAL;
    emitContext ec = {e, emit, ctx};
    generateTokens(e->g, prompt + resume, (int)count - resume, maxNew, onToken, &ec);
    e->g->boundaryHook = NULL;
    e->g->boundaryHookCtx = NULL;

    if (e->kvEnabled) {
        engineFlush(e, (int)count);
        kvPersist(&e->kv);
    }
    kvPlanFree(&plan);
}

void engineScore(engine* e, const uint32_t* ids, size_t count, int prefillN, int decodeN, int chunks,
                 engine_progress progress, void* ctx, double* outLoss, long long* outCount) {
    if (e == NULL || e->g == NULL) return;
    e->g->boundaryHook = NULL;
    e->g->boundaryHookCtx = NULL;
    generatorSetScoring(e->g, 1);
    generateScore(e->g, ids, count, prefillN, decodeN, chunks, progress, ctx, outLoss, outCount);
}

int engineVocab(const engine* e) {
    return e->spec.dims.vocab;
}

int engineEos(const engine* e) {
    return e->spec.dims.eos;
}

int engineMaxCtx(const engine* e) {
    return e->spec.dims.maxCtx;
}

void engineRequestStop(engine* e) {
    if (e != NULL && e->g != NULL) generatorRequestStop(e->g);
}

int engineFinishReason(const engine* e) {
    if (e == NULL || e->g == NULL) return 0;
    return generatorFinishReason(e->g);
}

int engineLastResume(const engine* e) {
    return e != NULL ? e->lastResume : 0;
}

void engineMemoryStats(int64_t* hostVisible, int64_t* deviceLocal) {
    bufferMemoryTotals(deviceLocal, hostVisible);
}

void engineKvStats(const engine* e, engine_kv_stats* out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    if (e == NULL) return;
    out->enabled = e->kvEnabled;
    out->blocks = e->kv.statBlocks;
    out->entries = (uint64_t)e->kv.entryCount;
    out->snapshots = (uint64_t)e->kv.snapUsed;
    out->hits = e->kv.statHits;
    out->coldHits = e->kv.statColdHits;
    out->restores = e->kv.statRestores;
    out->evictions = e->kv.statEvictions;
    out->coldDeletes = e->kv.statColdDeletes;
    out->usedBytes = (int64_t)e->kv.usedSlots * e->kv.slotBytes;
    out->ramBudget = e->kv.ramBudget;
    out->diskBudget = e->kv.diskBudget;
    out->coldBytes = e->kv.coldBytes;
    out->restoreMs = e->kv.statRestoreMs;
}

int engineMtpEnabled(const engine* e) {
    return (e != NULL && e->mtpReady) ? 1 : 0;
}

void engineSetMtp(engine* e, int enabled, int draftK) {
    if (e == NULL) return;
    if (!e->mtpReady) {
        e->mtpEnabled = 0;
        return;
    }
    e->mtpEnabled = enabled ? 1 : 0;
    if (draftK < 0) draftK = 0;
    if (draftK > MTP_MAX_DRAFTS) draftK = MTP_MAX_DRAFTS;
    e->draftK = draftK;
    if (e->g != NULL) generatorSetMtp(e->g, e->mtpEnabled, e->draftK);
}

uint64_t engineMtpStats(const engine* e, int index) {
    if (e == NULL || e->g == NULL || index < 0 || index >= 8) return 0;
    return e->g->mtpStats[index];
}
