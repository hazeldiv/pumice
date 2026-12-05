#ifndef pumice_h
#define pumice_h

#include <stdint.h>
#include <stdio.h>
#include "model.h"

#define PUMICE_MAGIC "PUM"
#define PUMICE_VERSION 3
#define PUMICE_HEADER_RESERVE (16 * 1024 * 1024)

enum {
    PUMICE_T_F32 = 0,
    PUMICE_T_FP16 = 1,
    PUMICE_T_INT8 = 2,
    PUMICE_T_INT4 = 3,
    PUMICE_T_BYTES = 4,
    PUMICE_T_I32 = 5,
    PUMICE_T_I64 = 6
};

#define PUMICE_MAX_DIMS 4

typedef struct pumice_writer pumice_writer;

typedef struct {
    char key[64];
    int type;
    int64_t ival;
    double fval;
    char* str;
} pumice_kv;

typedef struct {
    char name[64];
    int type;
    int ndim;
    int64_t dims[PUMICE_MAX_DIMS];
    int64_t offset;
} pumice_tensor;

typedef struct {
    FILE* f;
    char path[512];
    int64_t dataOffset;
    pumice_kv* kvs;
    int kvCount;
    pumice_tensor* tensors;
    int tensorCount;
} pumice;

int pumice_path_is_file(const char* path);
int pumice_open(pumice* h, const char* path);
void pumice_close(pumice* h);
int64_t pumice_meta_int(const pumice* h, const char* key, int64_t def);
double pumice_meta_num(const pumice* h, const char* key, double def);
const char* pumice_meta_str(const pumice* h, const char* key, const char* def);
const pumice_tensor* pumice_tensor_find(const pumice* h, const char* name);
void* pumice_tensor_read(const pumice* h, const pumice_tensor* t, int64_t* outBytes);

void pumice_dir_of(const char* path, char* out, size_t cap);
void pumice_set_export_dir(const char* dir);
void pumice_model_path(const model_config* spec, const char* weightDir, char* out, size_t cap);
int pumice_resolve(const model_config* spec, const char* weightDir, char* out, size_t cap);
int pumice_file_matches(const char* path, const model_config* spec);
uint64_t pumice_fingerprint(const model_config* spec);
void pumice_write_config(pumice_writer* w, const model_config* spec);

pumice_writer* pumice_writer_open(const char* path);
void pumice_writer_u32(pumice_writer* w, const char* key, uint32_t v);
void pumice_writer_u64(pumice_writer* w, const char* key, uint64_t v);
void pumice_writer_f64(pumice_writer* w, const char* key, double v);
void pumice_writer_bool(pumice_writer* w, const char* key, int v);
void pumice_writer_str(pumice_writer* w, const char* key, const char* s);
void pumice_writer_tensor(pumice_writer* w, const char* name, int type, const void* data, int64_t bytes, const int64_t* dims, int ndim);
typedef void (*pumice_stream_fill)(void* ctx, uint8_t* dst, int64_t offset, int64_t len);
void pumice_writer_tensor_stream(pumice_writer* w, const char* name, int type, const int64_t* dims, int ndim, int64_t bytes, pumice_stream_fill fill, void* ctx);
void pumice_writer_str_array(pumice_writer* w, const char* name, const char* const* arr, int64_t count);
void pumice_writer_i32(pumice_writer* w, const char* name, const int32_t* data, int64_t count);
void pumice_writer_finish(pumice_writer* w);
void pumice_writer_abort(pumice_writer* w);

#endif
