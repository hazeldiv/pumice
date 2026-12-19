#ifndef weights_h
#define weights_h

#include <stdint.h>
#include "session.h"
#include "buffer.h"
#include "data.h"
#include "model.h"
#include "safetensors.h"

typedef struct tensor {
    buffer data;
    buffer scale;
    QuantType q;
    int rows;
    int cols;
} tensor;

typedef struct expert_pool {
    buffer vramData;
    buffer vramScale;
    buffer ramData;
    buffer ramScale;
    int vramExperts;
    int ramBase;
    int expertCount;
    int rows;
    int cols;
    QuantType q;
    int64_t dataStride;
    int64_t scaleStride;
    int ramExperts;
} expert_pool;

typedef struct hyper_conn {
    buffer norm;
    tensor downInject;
    tensor up;
} hyper_conn;

typedef struct engram_table {
    FILE* f;
    void* pool;
    char path[512];
    int64_t dataOffset;
    int64_t rowBytes;
    int64_t scaleBytes;
    int64_t scaleOffset;
    QuantType q;
    int dim;
    int block;
} engram_table;

typedef struct model_weights {
    buffer theta;
    buffer embed;
    buffer lmHead;
    tensor lmHeadT;
    int lmHeadQuant;
    buffer gammaFinal;
    buffer* gammaIn;
    buffer* gammaF;
    buffer* qNorm;
    buffer* kNorm;
    tensor* proj;
    tensor* out;
    tensor* gate;
    tensor* up;
    tensor* down;
    expert_pool* guPool;
    expert_pool* dnPool;
    buffer* router;
    buffer* sharedGate;
    buffer* conv;
    buffer* aLog;
    buffer* dtBias;
    buffer* attnNorm;
    hyper_conn* hcAttn;
    hyper_conn* hcFfn;
    hyper_conn hcFinal;
    tensor* indexerQ;
    tensor* indexerK;
    buffer* indexerQNorm;
    buffer* indexerKNorm;
    tensor* pleKey;
    tensor* pleValue;
    buffer* pleConv;
    buffer* pleNormKey;
    buffer* pleNormQuery;
    buffer* pleNormConv;
    engram_table engram;
    buffer* layerBufs;
    tensor* tensorBufs;
    expert_pool* poolBufs;
    tensor mtpEhProj;
    buffer mtpEnorm;
    buffer mtpHnorm;
    hyper_conn mtpHead;
    int vocab;
    int layerCount;
} model_weights;

model_weights createWeights(session s, const model_config* spec, const char* weightDir, int verbose);
void weightsSetExport(int enabled);
void destroyWeights(session s, model_weights* w);
int engramReadRows(engram_table* t, const int64_t* rows, int count, float* out);
int engramReadRowsParallel(engram_table* t, const int64_t* rows, int count, float* out, int threads);

#endif
