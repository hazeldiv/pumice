#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <windows.h>
#include "pumice.h"
#include "gguf.h"

enum {
    PUMICE_V_U32 = 4,
    PUMICE_V_BOOL = 7,
    PUMICE_V_STR = 8,
    PUMICE_V_U64 = 10,
    PUMICE_V_F64 = 12
};

struct pumice_writer {
    FILE* f;
    char path[512];
    char tmp[520];
    int64_t running;
    int64_t dataOffset;
    uint8_t* hdr;
    int64_t hdrLen;
    int64_t hdrCap;
    uint64_t kvCount;
    uint64_t tensorCount;
    int failed;
};

static int pumice_rd(FILE* f, void* buf, size_t n) {
    return fread(buf, 1, n, f) == n;
}

static int pumice_rd_u32(FILE* f, uint32_t* v) {
    return pumice_rd(f, v, 4);
}

static int pumice_rd_u64(FILE* f, uint64_t* v) {
    return pumice_rd(f, v, 8);
}

static int pumice_rd_str(FILE* f, char* out, int cap) {
    uint64_t n;
    if (!pumice_rd_u64(f, &n)) return 0;
    if (n >= (uint64_t)cap) return 0;
    if (n > 0 && !pumice_rd(f, out, (size_t)n)) return 0;
    out[n] = '\0';
    return 1;
}

int pumice_path_is_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return 0;
    char magic[3];
    int ok = (fread(magic, 1, 3, f) == 3 && memcmp(magic, PUMICE_MAGIC, 3) == 0);
    fclose(f);
    return ok;
}

void pumice_dir_of(const char* path, char* out, size_t cap) {
    snprintf(out, cap, "%s", path);
    char* slash = strrchr(out, '/');
    char* bslash = strrchr(out, '\\');
    char* sep = slash > bslash ? slash : bslash;
    if (sep != NULL) *sep = '\0';
}

static char g_exportDir[512] = "";

void pumice_set_export_dir(const char* dir) {
    snprintf(g_exportDir, sizeof(g_exportDir), "%s", dir != NULL ? dir : "");
}

static int64_t pumice_type_bytes(int type, const int64_t* dims, int ndim) {
    int64_t elems = 1;
    for (int i = 0; i < ndim; i++) elems *= dims[i];
    switch (type) {
        case PUMICE_T_F32: return elems * 4;
        case PUMICE_T_FP16: return elems * 2;
        case PUMICE_T_INT8: return elems;
        case PUMICE_T_INT4: return elems / 2;
        case PUMICE_T_BYTES: return elems;
        case PUMICE_T_I32: return elems * 4;
        case PUMICE_T_I64: return elems * 8;
        default: return -1;
    }
}

int pumice_open(pumice* h, const char* path) {
    memset(h, 0, sizeof(*h));
    snprintf(h->path, sizeof(h->path), "%s", path);
    h->f = fopen(path, "rb");
    if (h->f == NULL) return -1;

    char magic[4];
    uint32_t version;
    uint64_t tensorCount, kvCount;
    if (!pumice_rd(h->f, magic, 4) || memcmp(magic, PUMICE_MAGIC, 3) != 0 ||
        !pumice_rd_u32(h->f, &version) || version != PUMICE_VERSION ||
        !pumice_rd_u64(h->f, &tensorCount) || !pumice_rd_u64(h->f, &kvCount) ||
        tensorCount > (1u << 24) || kvCount > (1u << 20)) {
        pumice_close(h);
        return -1;
    }

    h->kvs = (pumice_kv*)calloc((size_t)kvCount, sizeof(pumice_kv));
    h->tensors = (pumice_tensor*)calloc((size_t)tensorCount, sizeof(pumice_tensor));
    if (h->kvs == NULL || h->tensors == NULL) {
        pumice_close(h);
        return -1;
    }
    h->kvCount = (int)kvCount;
    h->tensorCount = (int)tensorCount;

    for (uint64_t i = 0; i < kvCount; i++) {
        pumice_kv* kv = &h->kvs[i];
        uint32_t type;
        if (!pumice_rd_str(h->f, kv->key, (int)sizeof(kv->key)) || !pumice_rd_u32(h->f, &type)) {
            pumice_close(h);
            return -1;
        }
        kv->type = (int)type;
        if (type == PUMICE_V_U32 || type == PUMICE_V_BOOL) {
            uint32_t v;
            if (!pumice_rd_u32(h->f, &v)) { pumice_close(h); return -1; }
            kv->ival = v;
        } else if (type == PUMICE_V_U64) {
            uint64_t v;
            if (!pumice_rd_u64(h->f, &v)) { pumice_close(h); return -1; }
            kv->ival = (int64_t)v;
        } else if (type == PUMICE_V_F64) {
            if (!pumice_rd(h->f, &kv->fval, 8)) { pumice_close(h); return -1; }
            kv->ival = (int64_t)kv->fval;
        } else if (type == PUMICE_V_STR) {
            uint64_t n;
            if (!pumice_rd_u64(h->f, &n) || n > (1u << 24)) { pumice_close(h); return -1; }
            kv->str = (char*)malloc((size_t)n + 1);
            if (kv->str == NULL) { pumice_close(h); return -1; }
            if (n > 0 && !pumice_rd(h->f, kv->str, (size_t)n)) { pumice_close(h); return -1; }
            kv->str[n] = '\0';
        } else {
            pumice_close(h);
            return -1;
        }
    }

    for (int i = 0; i < (int)tensorCount; i++) {
        pumice_tensor* t = &h->tensors[i];
        uint32_t ndim, type;
        uint64_t offset;
        if (!pumice_rd_str(h->f, t->name, (int)sizeof(t->name)) || !pumice_rd_u32(h->f, &ndim) ||
            ndim > PUMICE_MAX_DIMS) {
            pumice_close(h);
            return -1;
        }
        t->ndim = (int)ndim;
        for (uint32_t j = 0; j < ndim; j++) {
            uint64_t d;
            if (!pumice_rd_u64(h->f, &d)) { pumice_close(h); return -1; }
            t->dims[j] = (int64_t)d;
        }
        if (!pumice_rd_u32(h->f, &type) || !pumice_rd_u64(h->f, &offset)) {
            pumice_close(h);
            return -1;
        }
        t->type = (int)type;
        t->offset = (int64_t)offset;
    }

    h->dataOffset = pumice_meta_int(h, "pumice.data_offset", -1);
    if (h->dataOffset < 0) {
        pumice_close(h);
        return -1;
    }
    return 0;
}

void pumice_close(pumice* h) {
    if (h->f != NULL) fclose(h->f);
    for (int i = 0; i < h->kvCount; i++) free(h->kvs[i].str);
    free(h->kvs);
    free(h->tensors);
    memset(h, 0, sizeof(*h));
}

int64_t pumice_meta_int(const pumice* h, const char* key, int64_t def) {
    for (int i = 0; i < h->kvCount; i++) {
        if (strcmp(h->kvs[i].key, key) == 0) return h->kvs[i].ival;
    }
    return def;
}

double pumice_meta_num(const pumice* h, const char* key, double def) {
    for (int i = 0; i < h->kvCount; i++) {
        if (strcmp(h->kvs[i].key, key) == 0) {
            return h->kvs[i].type == PUMICE_V_F64 ? h->kvs[i].fval : (double)h->kvs[i].ival;
        }
    }
    return def;
}

const char* pumice_meta_str(const pumice* h, const char* key, const char* def) {
    for (int i = 0; i < h->kvCount; i++) {
        if (strcmp(h->kvs[i].key, key) == 0 && h->kvs[i].type == PUMICE_V_STR) return h->kvs[i].str;
    }
    return def;
}

const pumice_tensor* pumice_tensor_find(const pumice* h, const char* name) {
    for (int i = 0; i < h->tensorCount; i++) {
        if (strcmp(h->tensors[i].name, name) == 0) return &h->tensors[i];
    }
    return NULL;
}

void* pumice_tensor_read(const pumice* h, const pumice_tensor* t, int64_t* outBytes) {
    int64_t bytes = pumice_type_bytes(t->type, t->dims, t->ndim);
    if (bytes <= 0) return NULL;
    void* buf = malloc((size_t)bytes);
    if (buf == NULL) return NULL;
    _fseeki64(h->f, h->dataOffset + t->offset, SEEK_SET);
    if (fread(buf, 1, (size_t)bytes, h->f) != (size_t)bytes) {
        free(buf);
        return NULL;
    }
    if (outBytes != NULL) *outBytes = bytes;
    return buf;
}

static int64_t quant_bytes(QuantType q, int rows, int cols) {
    if (q == QUANT_FP16) return (int64_t)rows * cols * 2;
    int64_t scaleBytes = (int64_t)quant_scale_bytes(q) * quant_scale_count(q, rows, cols);
    if (quant_is_q8(q)) return (int64_t)rows * cols + scaleBytes;
    return (int64_t)rows * cols / 2 + scaleBytes;
}

static int64_t pumice_vram_bytes(const model_config* spec) {
    const model_dims* d = &spec->dims;
    int64_t total = 0;
    total += (int64_t)(d->rotaryDim / 2) * 4;
    total += (int64_t)d->K * 4;
    total += (int64_t)d->K * d->vocab * 2;
    if (!d->tied) total += (int64_t)d->K * d->vocab * 2;
    for (int L = 0; L < d->layerCount; L++) {
        const layer* ly = &spec->layers[L];
        total += (int64_t)d->K * 4 * 2;
        if (ly->attn.type == ATTENTION_FULL) {
            total += (int64_t)d->headDim * 4 * 2;
            total += quant_bytes(ly->attn.q, d->K, d->qkvN);
            total += quant_bytes(ly->attn.q, d->qOff, d->K);
        } else {
            total += (int64_t)d->zqkvN * 4 * 4;
            total += (int64_t)d->nV * 4 * 2;
            total += (int64_t)d->dim * 4;
            total += quant_bytes(ly->attn.q, d->K, d->projN);
            total += quant_bytes(ly->attn.q, d->nV * d->dim, d->K);
        }
        if (ly->ffn.type == FFN_SWIGLU) {
            total += quant_bytes(ly->ffn.q, d->K, d->ffnN);
            total += quant_bytes(ly->ffn.q, d->K, d->ffnN);
            total += quant_bytes(ly->ffn.q, d->ffnN, d->K);
        } else if (ly->ffn.type == FFN_MOE) {
            int vramExperts = spec->expertsVram;
            if (vramExperts > d->experts - 1) vramExperts = d->experts - 1;
            if (vramExperts < 1) vramExperts = 1;
            int vramCount = vramExperts + 1;
            QuantType eq = quant_is_q4(ly->ffn.q) ? ly->ffn.q : QUANT_Q4_256;
            total += vramCount * (quant_bytes(eq, d->K, 2 * d->moeI) + quant_bytes(eq, d->moeI, d->K));
            total += (int64_t)d->K * d->experts * 2;
            total += (int64_t)d->K * 2;
        }
    }
    return total;
}

uint64_t pumice_fingerprint(const model_config* spec) {
    const model_dims* d = &spec->dims;
    uint64_t h = 1469598103934665603ull;
    uint64_t vals[40];
    int n = 0;
    vals[n++] = (uint64_t)d->K;
    vals[n++] = (uint64_t)d->layerCount;
    vals[n++] = (uint64_t)d->ffnN;
    vals[n++] = (uint64_t)d->heads;
    vals[n++] = (uint64_t)d->kvHeads;
    vals[n++] = (uint64_t)d->headDim;
    vals[n++] = (uint64_t)d->rotaryDim;
    vals[n++] = (uint64_t)d->nQk;
    vals[n++] = (uint64_t)d->nV;
    vals[n++] = (uint64_t)d->dim;
    vals[n++] = (uint64_t)d->convHist;
    vals[n++] = (uint64_t)d->experts;
    vals[n++] = (uint64_t)d->expertsPerTok;
    vals[n++] = (uint64_t)d->moeI;
    vals[n++] = (uint64_t)d->vocab;
    vals[n++] = (uint64_t)d->tied;
    vals[n++] = (uint64_t)spec->pruned;
    vals[n++] = (uint64_t)spec->embedQ;
    vals[n++] = (uint64_t)spec->lmHeadQ;
    vals[n++] = (uint64_t)d->arch;
    vals[n++] = (uint64_t)d->hcCount;
    vals[n++] = (uint64_t)d->hcLowrank;
    vals[n++] = (uint64_t)d->hasEngram;
    vals[n++] = (uint64_t)d->pleEmbedDim;
    vals[n++] = (uint64_t)d->indexerHeads;
    vals[n++] = (uint64_t)spec->engramQ;
    for (int i = 0; i < n; i++) {
        uint64_t x = vals[i];
        for (int b = 0; b < 8; b++) {
            h ^= (x & 0xff);
            h *= 1099511628211ull;
            x >>= 8;
        }
    }
    uint64_t bits;
    memcpy(&bits, &d->ropeTheta, sizeof(bits));
    h ^= bits;
    h *= 1099511628211ull;
    for (int i = 0; i < d->layerCount; i++) {
        uint64_t lv = ((uint64_t)spec->layers[i].attn.type << 24) |
                      ((uint64_t)spec->layers[i].attn.q << 16) |
                      ((uint64_t)spec->layers[i].ffn.type << 8) |
                      (uint64_t)spec->layers[i].ffn.q;
        h ^= lv;
        h *= 1099511628211ull;
    }
    return h;
}

void pumice_model_path(const model_config* spec, const char* weightDir, char* out, size_t cap) {
    char dir[512];
    if (g_exportDir[0] != '\0') {
        snprintf(dir, sizeof(dir), "%s", g_exportDir);
    } else {
        snprintf(dir, sizeof(dir), "%s", weightDir);
        if (gguf_path_is_file(weightDir) || pumice_path_is_file(weightDir)) {
            pumice_dir_of(weightDir, dir, sizeof(dir));
        }
    }
    double gb = (double)pumice_vram_bytes(spec) / (1024.0 * 1024.0 * 1024.0);
    snprintf(out, cap, "%s/%s%s-%.1fgb.pumice", dir, spec->name, spec->pruned ? "-pruned" : "", gb);
}

int pumice_file_matches(const char* path, const model_config* spec) {
    if (!pumice_path_is_file(path)) return 0;
    pumice h;
    if (pumice_open(&h, path) != 0) return 0;
    int ok = ((uint64_t)pumice_meta_int(&h, "pumice.fingerprint", 0) == pumice_fingerprint(spec));
    pumice_close(&h);
    return ok;
}

int pumice_resolve(const model_config* spec, const char* weightDir, char* out, size_t cap) {
    if (pumice_path_is_file(weightDir)) {
        snprintf(out, cap, "%s", weightDir);
        return 1;
    }
    pumice_model_path(spec, weightDir, out, cap);
    return pumice_file_matches(out, spec);
}

static void writer_fail(pumice_writer* w) {
    if (w != NULL) w->failed = 1;
}

static int hdr_ensure(pumice_writer* w, int64_t extra) {
    if (w->failed) return 0;
    if (w->hdrLen + extra <= w->hdrCap) return 1;
    int64_t cap = w->hdrCap == 0 ? 4096 : w->hdrCap;
    while (cap < w->hdrLen + extra) cap *= 2;
    uint8_t* p = (uint8_t*)realloc(w->hdr, (size_t)cap);
    if (p == NULL) {
        writer_fail(w);
        return 0;
    }
    w->hdr = p;
    w->hdrCap = cap;
    return 1;
}

static void hdr_bytes(pumice_writer* w, const void* p, int64_t n) {
    if (!hdr_ensure(w, n)) return;
    memcpy(w->hdr + w->hdrLen, p, (size_t)n);
    w->hdrLen += n;
}

static void hdr_u32(pumice_writer* w, uint32_t v) {
    hdr_bytes(w, &v, 4);
}

static void hdr_u64(pumice_writer* w, uint64_t v) {
    hdr_bytes(w, &v, 8);
}

static void hdr_f64(pumice_writer* w, double v) {
    hdr_bytes(w, &v, 8);
}

static void hdr_str(pumice_writer* w, const char* s) {
    uint64_t n = strlen(s);
    hdr_u64(w, n);
    hdr_bytes(w, s, (int64_t)n);
}

static void kv_begin(pumice_writer* w, const char* key, int type) {
    hdr_str(w, key);
    hdr_u32(w, (uint32_t)type);
    w->kvCount++;
}

void pumice_writer_u32(pumice_writer* w, const char* key, uint32_t v) {
    kv_begin(w, key, PUMICE_V_U32);
    hdr_u32(w, v);
}

void pumice_writer_u64(pumice_writer* w, const char* key, uint64_t v) {
    kv_begin(w, key, PUMICE_V_U64);
    hdr_u64(w, v);
}

void pumice_writer_f64(pumice_writer* w, const char* key, double v) {
    kv_begin(w, key, PUMICE_V_F64);
    hdr_f64(w, v);
}

void pumice_writer_bool(pumice_writer* w, const char* key, int v) {
    kv_begin(w, key, PUMICE_V_BOOL);
    hdr_u32(w, (uint32_t)(v ? 1 : 0));
}

void pumice_writer_str(pumice_writer* w, const char* key, const char* s) {
    kv_begin(w, key, PUMICE_V_STR);
    hdr_str(w, s);
}

pumice_writer* pumice_writer_open(const char* path) {
    pumice_writer* w = (pumice_writer*)calloc(1, sizeof(pumice_writer));
    if (w == NULL) return NULL;
    snprintf(w->path, sizeof(w->path), "%s", path);
    snprintf(w->tmp, sizeof(w->tmp), "%s.tmp", path);
    w->f = fopen(w->tmp, "wb+");
    if (w->f == NULL) {
        char dir[512];
        pumice_dir_of(path, dir, sizeof(dir));
        if (dir[0] != '\0') CreateDirectoryA(dir, NULL);
        w->f = fopen(w->tmp, "wb+");
    }
    if (w->f == NULL) {
        free(w);
        return NULL;
    }
    w->dataOffset = PUMICE_HEADER_RESERVE;
    w->running = w->dataOffset;
    pumice_writer_u64(w, "pumice.data_offset", (uint64_t)w->dataOffset);
    return w;
}

static int writer_seek(pumice_writer* w, int64_t pos) {
    if (w->failed) return 0;
    if (_fseeki64(w->f, pos, SEEK_SET) != 0) {
        writer_fail(w);
        return 0;
    }
    return 1;
}

static int writer_write(pumice_writer* w, const void* data, size_t bytes) {
    if (w->failed) return 0;
    if (bytes > 0 && fwrite(data, 1, bytes, w->f) != bytes) {
        writer_fail(w);
        return 0;
    }
    return 1;
}

static int writer_tensor_header(pumice_writer* w, const char* name, int type, const int64_t* dims, int ndim, int64_t* outOffset) {
    if (w == NULL || w->failed) return 0;
    w->running = (w->running + 31) & ~(int64_t)31;
    int64_t offset = w->running - w->dataOffset;
    hdr_str(w, name);
    hdr_u32(w, (uint32_t)ndim);
    for (int i = 0; i < ndim; i++) hdr_u64(w, (uint64_t)dims[i]);
    hdr_u32(w, (uint32_t)type);
    hdr_u64(w, (uint64_t)offset);
    if (w->failed) return 0;
    w->tensorCount++;
    *outOffset = offset;
    return 1;
}

int pumice_writer_tensor(pumice_writer* w, const char* name, int type, const void* data, int64_t bytes, const int64_t* dims, int ndim) {
    int64_t offset = 0;
    if (!writer_tensor_header(w, name, type, dims, ndim, &offset)) return 0;
    if (!writer_seek(w, w->running)) return 0;
    if (bytes > 0) {
        if (data == NULL) {
            writer_fail(w);
            return 0;
        }
        if (!writer_write(w, data, (size_t)bytes)) return 0;
    }
    w->running += bytes;
    return 1;
}

int pumice_writer_tensor_stream(pumice_writer* w, const char* name, int type, const int64_t* dims, int ndim, int64_t bytes, pumice_stream_fill fill, void* ctx) {
    int64_t offset = 0;
    if (!writer_tensor_header(w, name, type, dims, ndim, &offset)) return 0;
    if (!writer_seek(w, w->running)) return 0;
    const int64_t chunk = (int64_t)16 * 1024 * 1024;
    uint8_t* buf = (uint8_t*)malloc((size_t)chunk);
    if (buf == NULL) {
        writer_fail(w);
        return 0;
    }
    int64_t done = 0;
    int ok = 1;
    while (done < bytes) {
        int64_t c = bytes - done;
        if (c > chunk) c = chunk;
        if (!fill(ctx, buf, done, c) || !writer_write(w, buf, (size_t)c)) {
            ok = 0;
            break;
        }
        done += c;
    }
    free(buf);
    if (!ok) {
        writer_fail(w);
        return 0;
    }
    w->running += bytes;
    return 1;
}

void pumice_writer_str_array(pumice_writer* w, const char* name, const char* const* arr, int64_t count) {
    if (w == NULL || w->failed) return;
    int64_t total = 4;
    for (int64_t i = 0; i < count; i++) total += 4 + (int64_t)strlen(arr[i]);
    uint8_t* buf = (uint8_t*)malloc((size_t)total);
    if (buf == NULL) {
        writer_fail(w);
        return;
    }
    uint8_t* p = buf;
    uint32_t n32 = (uint32_t)count;
    memcpy(p, &n32, 4);
    p += 4;
    for (int64_t i = 0; i < count; i++) {
        uint32_t len = (uint32_t)strlen(arr[i]);
        memcpy(p, &len, 4);
        p += 4;
        memcpy(p, arr[i], len);
        p += len;
    }
    int64_t dims[1] = {total};
    pumice_writer_tensor(w, name, PUMICE_T_BYTES, buf, total, dims, 1);
    free(buf);
}

void pumice_writer_i32(pumice_writer* w, const char* name, const int32_t* data, int64_t count) {
    int64_t dims[1] = {count};
    pumice_writer_tensor(w, name, PUMICE_T_I32, data, count * 4, dims, 1);
}

int pumice_writer_finish(pumice_writer* w) {
    if (w == NULL) return 0;
    int ok = !w->failed;
    int64_t total = 24 + w->hdrLen;
    if (total > PUMICE_HEADER_RESERVE) {
        fprintf(stderr, "pumice: header too large (%lld bytes)\n", (long long)total);
        ok = 0;
    }
    if (ok && _fseeki64(w->f, 0, SEEK_SET) != 0) ok = 0;
    uint8_t prefix[24];
    memcpy(prefix, PUMICE_MAGIC, 4);
    uint32_t version = PUMICE_VERSION;
    memcpy(prefix + 4, &version, 4);
    memcpy(prefix + 8, &w->tensorCount, 8);
    memcpy(prefix + 16, &w->kvCount, 8);
    if (ok && fwrite(prefix, 1, 24, w->f) != 24) ok = 0;
    if (ok && w->hdrLen > 0 && fwrite(w->hdr, 1, (size_t)w->hdrLen, w->f) != (size_t)w->hdrLen) ok = 0;
    if (fflush(w->f) != 0) ok = 0;
    if (fclose(w->f) != 0) ok = 0;
    w->f = NULL;
    if (ok && !MoveFileExA(w->tmp, w->path, MOVEFILE_REPLACE_EXISTING)) ok = 0;
    if (!ok) DeleteFileA(w->tmp);
    free(w->hdr);
    free(w);
    return ok;
}

void pumice_writer_abort(pumice_writer* w) {
    if (w == NULL) return;
    if (w->f != NULL) fclose(w->f);
    DeleteFileA(w->tmp);
    free(w->hdr);
    free(w);
}

void pumice_write_config(pumice_writer* w, const model_config* spec) {
    const model_dims* d = &spec->dims;
    pumice_writer_str(w, "general.name", spec->name);
    pumice_writer_str(w, "pumice.shader_dir", spec->shaderDir);
    pumice_writer_u32(w, "pumice.K", (uint32_t)d->K);
    pumice_writer_u32(w, "pumice.layer_count", (uint32_t)d->layerCount);
    pumice_writer_u32(w, "pumice.ffn", (uint32_t)d->ffnN);
    pumice_writer_u32(w, "pumice.heads", (uint32_t)d->heads);
    pumice_writer_u32(w, "pumice.kv_heads", (uint32_t)d->kvHeads);
    pumice_writer_u32(w, "pumice.head_dim", (uint32_t)d->headDim);
    pumice_writer_u32(w, "pumice.rotary_dim", (uint32_t)d->rotaryDim);
    pumice_writer_f64(w, "pumice.rope_theta", d->ropeTheta);
    pumice_writer_u32(w, "pumice.n_qk", (uint32_t)d->nQk);
    pumice_writer_u32(w, "pumice.n_v", (uint32_t)d->nV);
    pumice_writer_u32(w, "pumice.dim", (uint32_t)d->dim);
    pumice_writer_u32(w, "pumice.conv_hist", (uint32_t)d->convHist);
    pumice_writer_u32(w, "pumice.vocab", (uint32_t)d->vocab);
    pumice_writer_u32(w, "pumice.eos", (uint32_t)d->eos);
    pumice_writer_bool(w, "pumice.tied", d->tied);
    pumice_writer_bool(w, "pumice.pruned", spec->pruned);
    pumice_writer_u32(w, "pumice.max_ctx", (uint32_t)d->maxCtx);
    pumice_writer_u32(w, "pumice.prefill_chunk", (uint32_t)d->prefillChunk);
    pumice_writer_u32(w, "pumice.experts", (uint32_t)d->experts);
    pumice_writer_u32(w, "pumice.experts_per_tok", (uint32_t)d->expertsPerTok);
    pumice_writer_u32(w, "pumice.moe_i", (uint32_t)d->moeI);
    pumice_writer_u32(w, "pumice.experts_vram", (uint32_t)spec->expertsVram);
    pumice_writer_u32(w, "pumice.embed_quant", (uint32_t)spec->embedQ);
    pumice_writer_u32(w, "pumice.lm_head_quant", (uint32_t)spec->lmHeadQ);
    pumice_writer_u32(w, "pumice.engram_quant", (uint32_t)spec->engramQ);
    pumice_writer_u32(w, "pumice.arch", (uint32_t)d->arch);
    pumice_writer_u32(w, "pumice.hc_count", (uint32_t)d->hcCount);
    pumice_writer_u32(w, "pumice.hc_lowrank", (uint32_t)d->hcLowrank);
    pumice_writer_u32(w, "pumice.shared_expert_i", (uint32_t)d->sharedExpertI);
    pumice_writer_u32(w, "pumice.has_engram", (uint32_t)d->hasEngram);
    pumice_writer_u32(w, "pumice.ple_layer", (uint32_t)d->pleLayer);
    pumice_writer_u32(w, "pumice.ple_ngram", (uint32_t)d->pleNgram);
    pumice_writer_u32(w, "pumice.ple_heads_per_ngram", (uint32_t)d->pleHeadsPerNgram);
    pumice_writer_u32(w, "pumice.ple_heads", (uint32_t)d->pleHeads);
    pumice_writer_u32(w, "pumice.ple_head_dim", (uint32_t)d->pleHeadDim);
    pumice_writer_u32(w, "pumice.ple_embed_dim", (uint32_t)d->pleEmbedDim);
    pumice_writer_u32(w, "pumice.ple_conv_kernel", (uint32_t)d->pleConvKernel);
    pumice_writer_u32(w, "pumice.ple_conv_dilation", (uint32_t)d->pleConvDilation);
    pumice_writer_u32(w, "pumice.ple_eos", (uint32_t)d->pleEos);
    pumice_writer_u64(w, "pumice.ngram_rows", (uint64_t)d->ngramRows);
    pumice_writer_u32(w, "pumice.indexer_heads", (uint32_t)d->indexerHeads);
    pumice_writer_u32(w, "pumice.indexer_kv_heads", (uint32_t)d->indexerKvHeads);
    pumice_writer_u32(w, "pumice.indexer_head_dim", (uint32_t)d->indexerHeadDim);
    pumice_writer_u32(w, "pumice.indexer_budget", (uint32_t)d->indexerBudget);
    pumice_writer_u32(w, "pumice.indexer_compress_ratio", (uint32_t)d->indexerCompressRatio);
    pumice_writer_u64(w, "pumice.fingerprint", pumice_fingerprint(spec));

    int32_t* tmp = (int32_t*)malloc(sizeof(int32_t) * (size_t)d->layerCount);
    if (tmp == NULL) return;
    for (int i = 0; i < d->layerCount; i++) tmp[i] = spec->layers[i].attn.type;
    pumice_writer_i32(w, "config.layer_type", tmp, d->layerCount);
    for (int i = 0; i < d->layerCount; i++) tmp[i] = (int32_t)spec->layers[i].attn.q;
    pumice_writer_i32(w, "config.layer_attn_quant", tmp, d->layerCount);
    for (int i = 0; i < d->layerCount; i++) tmp[i] = (int32_t)spec->layers[i].ffn.q;
    pumice_writer_i32(w, "config.layer_ffn_quant", tmp, d->layerCount);
    free(tmp);

    if (d->arch == ARCH_QWEN4 && d->hasEngram) {
        int64_t* pv = (int64_t*)malloc(sizeof(int64_t) * (size_t)d->pleHeads * 3);
        if (pv == NULL) return;
        for (int i = 0; i < d->pleHeads; i++) pv[i] = d->pleHeadOffset[i];
        int64_t pd[1] = {d->pleHeads};
        pumice_writer_tensor(w, "config.ple_head_offset", PUMICE_T_I64, pv, d->pleHeads * 8, pd, 1);
        for (int i = 0; i < d->pleHeads; i++) pv[i] = d->pleHeadVocabSize[i];
        pumice_writer_tensor(w, "config.ple_head_vocab", PUMICE_T_I64, pv, d->pleHeads * 8, pd, 1);
        int64_t md[1] = {d->pleNgram};
        for (int i = 0; i < d->pleNgram; i++) pv[i] = d->pleLayerMul[i];
        pumice_writer_tensor(w, "config.ple_layer_mul", PUMICE_T_I64, pv, d->pleNgram * 8, md, 1);
        free(pv);
    }
}
