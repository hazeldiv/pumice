#ifndef model_h
#define model_h

#include "data.h"

#define MODEL_MAX_LAYERS 72
#define MODEL_EOS 81896
#define MODEL_MAX_OPS 4096
#define MAX_PENALTY_LEN 1024
#define ATT_MAX_CHUNKS 1024
#define ATT_CHUNK_TOKENS 256
#define ACT_QUANT_BLOCK 64
#define MODEL_MAX_PLE_HEADS 32
#define MTP_MAX_DRAFTS 8
#define MTP_MAX_GROUP_TOKENS 16
#define MTP_SNAP_ROWS 3

typedef enum {
    ARCH_QWEN35,
    ARCH_QWEN4
} model_arch;

typedef enum {
    ATTENTION_NONE,
    ATTENTION_FULL,
    ATTENTION_DELTA,
    ATTENTION_SPARSE
} attention_type;

typedef struct attention {
    attention_type type;
    QuantType q;
} attention;

typedef enum {
    FFN_NONE,
    FFN_SWIGLU,
    FFN_MOE
} ffn_type;

typedef struct ffn {
    ffn_type type;
    QuantType q;
} ffn;

typedef struct layer {
    attention attn;
    ffn ffn;
    int hasPle;
} layer;

typedef struct model_dims {
    int arch;
    int layerCount;
    int K;
    int qkvN;
    int projN;
    int ffnN;
    int heads;
    int kvHeads;
    int headDim;
    int rotaryDim;
    int rotaryHalf;
    int nQk;
    int nV;
    int dim;
    int kvRows;
    int qOff;
    int gOff;
    int kOff;
    int vOff;
    int projKOff;
    int projVOff;
    int projZOff;
    int projAOff;
    int projBOff;
    int zqkvN;
    int convHist;
    int experts;
    int expertsPerTok;
    int moeI;
    int sharedExpertI;
    int maxCtx;
    int vocab;
    int eos;
    int prefillChunk;
    double ropeTheta;
    double partialRotary;
    int tied;
    int hcCount;
    int hcLowrank;
    int resN;
    int hasEngram;
    int pleLayer;
    int pleNgram;
    int pleHeadsPerNgram;
    int pleHeads;
    int pleHeadDim;
    int pleEmbedDim;
    int pleConvKernel;
    int pleConvDilation;
    int ngramVocabBase;
    int64_t pleHeadOffset[MODEL_MAX_PLE_HEADS];
    int64_t pleHeadVocabSize[MODEL_MAX_PLE_HEADS];
    int64_t pleLayerMul[8];
    int64_t ngramRows;
    int pleEos;
    int indexerHeads;
    int indexerKvHeads;
    int indexerHeadDim;
    int indexerBudget;
    int indexerCompressRatio;
    int hasMtp;
    int mtpLayerCount;
} model_dims;

typedef struct model_config {
    char name[128];
    char shaderDir[160];
    char ggufPath[512];
    model_dims dims;
    layer layers[MODEL_MAX_LAYERS];
    QuantType embedQ;
    QuantType lmHeadQ;
    QuantType engramQ;
    int expertsVram;
    int pruned;
    int mtpEnabled;
    int mtpExport;
    QuantType mtpQ;
    char mtpPath[512];
    char mtpExportPath[512];
} model_config;

int loadModelConfig(model_config* cfg, const char* modelDir, const char* quantConfigPath, int maxCtxOverride, int pruned, char* err, size_t errCap);
int loadMtpConfig(model_config* cfg, const char* mtpPath, int mtpQuant, int exportMtp, const char* exportDir, char* err, size_t errCap);
int parseEos(model_dims* d, const char* modelDir, int pruned);
const char* model_shader(const char* base, QuantType q);
int model_total_layers(const model_config* cfg);

#endif
