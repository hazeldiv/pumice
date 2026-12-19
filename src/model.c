#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "model.h"
#include "json.h"
#include "gguf.h"
#include "pumice.h"
#include "generated_vocab.h"

const char* model_shader(const char* base, QuantType q) {
    static char buf[160];
    const char* suffix = (q == QUANT_FP16) ? "Q16" : quant_is_q8(q) ? "Q8" : "Q4";
    snprintf(buf, sizeof(buf), "%s-%s.spv", base, suffix);
    return buf;
}

static QuantType parse_quant(const char* s, QuantType def) {
    if (s == NULL) return def;
    if (strcmp(s, "fp16") == 0) return QUANT_FP16;
    if (strcmp(s, "int8") == 0) return QUANT_Q8_256;
    if (strcmp(s, "q8_32") == 0) return QUANT_Q8_32;
    if (strcmp(s, "q8_64") == 0) return QUANT_Q8_64;
    if (strcmp(s, "q8_128") == 0) return QUANT_Q8_128;
    if (strcmp(s, "q8_256") == 0) return QUANT_Q8_256;
    if (strcmp(s, "q4_32") == 0 || strcmp(s, "q4_1_32") == 0) return QUANT_Q4_32;
    if (strcmp(s, "q4_64") == 0 || strcmp(s, "q4_1_64") == 0) return QUANT_Q4_64;
    if (strcmp(s, "q4_128") == 0 || strcmp(s, "q4_1_128") == 0) return QUANT_Q4_128;
    if (strcmp(s, "q4_256") == 0 || strcmp(s, "q4_1_256") == 0 || strcmp(s, "int4") == 0) return QUANT_Q4_256;
    return def;
}

static void cfg_fatal(const char* msg) {
    fprintf(stderr, "model config: %s\n", msg);
    exit(1);
}

static int eosFromVocabJson(model_dims* d, const char* modelDir, const char* eosName) {
    char path[512];
    snprintf(path, sizeof(path), "%s/vocab/vocab.json", modelDir);
    json_value* vj = json_parse_file(path);
    if (vj == NULL || vj->type != JSON_OBJECT) cfg_fatal("cannot parse vocab/vocab.json");
    json_value* eosId = json_get(vj, eosName);
    if (eosId == NULL || eosId->type != JSON_NUMBER) return 0;
    d->eos = (int)eosId->number;
    json_free(vj);
    return 1;
}

static int eosFromTokenizerJson(model_dims* d, const char* modelDir, const char* eosName) {
    char path[512];
    snprintf(path, sizeof(path), "%s/tokenizer.json", modelDir);
    json_value* tj = json_parse_file(path);
    if (tj == NULL) cfg_fatal("cannot parse tokenizer.json");
    json_value* added = json_get(tj, "added_tokens");
    if (added == NULL || added->type != JSON_ARRAY) cfg_fatal("tokenizer.json missing added_tokens");
    int found = 0;
    for (int i = 0; i < added->count; i++) {
        json_value* tok = &added->items[i];
        const char* content = json_get_str(tok, "content", NULL);
        if (content != NULL && strcmp(content, eosName) == 0) {
            d->eos = json_get_int(tok, "id", -1);
            found = 1;
            break;
        }
    }
    json_free(tj);
    return found;
}

int parseEos(model_dims* d, const char* modelDir, int pruned) {
    if (pumice_path_is_file(modelDir)) {
        pumice h;
        if (pumice_open(&h, modelDir) != 0) cfg_fatal("cannot parse pumice");
        d->eos = (int)pumice_meta_int(&h, "pumice.eos", d->eos);
        pumice_close(&h);
        return 0;
    }
    if (!pruned && gguf_path_is_file(modelDir)) {
        gguf g;
        if (gguf_open(&g, modelDir, NULL, 0) != 0) cfg_fatal("cannot open gguf");
        const gguf_kv* kv = gguf_kv_find(&g, "tokenizer.ggml.eos_token_id");
        if (kv == NULL) cfg_fatal("gguf missing eos token id");
        d->eos = (int)kv->ival;
        gguf_close(&g);
        return 0;
    }

    char dir[512];
    snprintf(dir, sizeof(dir), "%s", modelDir);
    if (gguf_path_is_file(modelDir)) gguf_dir_of(modelDir, dir, sizeof(dir));

    char path[512];
    const char* cfgName = pruned ? "vocab/tokenizer_config.json" : "tokenizer_config.json";
    snprintf(path, sizeof(path), "%s/%s", dir, cfgName);
    json_value* tc = json_parse_file(path);
    if (tc == NULL) {
        char msg[256];
        snprintf(msg, sizeof(msg), "cannot parse %s", cfgName);
        cfg_fatal(msg);
    }
    const char* eosSrc = json_get_str(tc, "eos_token", "<|im_end|>");
    json_value* eosTok = json_get(tc, "eos_token");
    if (eosTok != NULL && eosTok->type == JSON_OBJECT) {
        eosSrc = json_get_str(eosTok, "content", "<|im_end|>");
    }
    char eosName[128];
    snprintf(eosName, sizeof(eosName), "%s", eosSrc);
    json_free(tc);

    if (pruned) {
        if (!eosFromVocabJson(d, dir, eosName)) {
            char msg[256];
            snprintf(msg, sizeof(msg), "eos token %s not found in vocab/vocab.json", eosName);
            cfg_fatal(msg);
        }
        return 0;
    }

    char vocabPath[512];
    snprintf(vocabPath, sizeof(vocabPath), "%s/vocab.json", dir);
    json_value* vj = json_parse_file(vocabPath);
    if (vj != NULL && vj->type == JSON_OBJECT) {
        json_value* eosId = json_get(vj, eosName);
        if (eosId != NULL && eosId->type == JSON_NUMBER) {
            d->eos = (int)eosId->number;
            json_free(vj);
            return 0;
        }
        json_free(vj);
    }
    if (!eosFromTokenizerJson(d, dir, eosName)) {
        char msg[256];
        snprintf(msg, sizeof(msg), "eos token %s not found", eosName);
        cfg_fatal(msg);
    }
    return 0;
}

static void deriveDims(model_dims* d) {
    d->rotaryDim = (int)(d->headDim * d->partialRotary);
    d->rotaryHalf = d->rotaryDim / 2;
    d->qOff = d->heads * d->headDim;
    d->gOff = d->qOff;
    d->kOff = (d->heads + d->heads) * d->headDim;
    d->vOff = (d->heads + d->heads + d->kvHeads) * d->headDim;
    d->qkvN = d->vOff + d->kvHeads * d->headDim;
    d->kvRows = d->kvHeads * d->headDim;
    d->projKOff = d->nQk * d->dim;
    d->projVOff = d->projKOff + d->nQk * d->dim;
    d->projZOff = d->projVOff + d->nV * d->dim;
    d->projAOff = d->projZOff + d->nV * d->dim;
    d->projBOff = d->projAOff + d->nV;
    d->projN = d->projBOff + d->nV;
    d->zqkvN = 2 * d->nQk * d->dim + d->nV * d->dim;
    d->resN = d->hcCount > 0 ? d->hcCount * d->K : d->K;
}

static void validateDims(const model_dims* d) {
    if (d->K <= 0 || d->layerCount <= 0 || d->heads <= 0 || d->kvHeads <= 0 ||
        d->headDim <= 0 || d->ffnN <= 0 || d->nQk <= 0 || d->nV <= 0 || d->dim <= 0) {
        cfg_fatal("missing or invalid dimensions");
    }
    if (d->heads % d->kvHeads != 0) cfg_fatal("heads not divisible by kv_heads");
    if (d->nV % d->nQk != 0) cfg_fatal("n_v not divisible by n_qk");
    if (d->layerCount > MODEL_MAX_LAYERS) cfg_fatal("too many layers");
    if (d->convHist < 1) cfg_fatal("invalid linear_conv_kernel_dim");
    if (d->experts > 256) cfg_fatal("too many experts");
    if (d->experts > 0 && d->expertsPerTok != 8) cfg_fatal("only top-8 routing supported");
    if (d->experts > 0 && d->moeI <= 0) cfg_fatal("moe_intermediate_size missing");
}

static void loadQuantConfig(model_config* cfg, const char* dir, const char* overridePath, int maxCtxOverride, int maxPos) {
    model_dims* d = &cfg->dims;
    char path[512];
    if (overridePath != NULL && overridePath[0] != '\0') {
        snprintf(path, sizeof(path), "%s", overridePath);
    } else {
        snprintf(path, sizeof(path), "%s/quant_config.json", dir);
    }
    json_value* qc = json_parse_file(path);
    if (qc == NULL) {
        if (d->arch == ARCH_QWEN4) {
            d->maxCtx = 8192;
            if (maxCtxOverride > 0) d->maxCtx = maxCtxOverride;
            if (maxPos > 0 && d->maxCtx > maxPos) d->maxCtx = maxPos;
            d->prefillChunk = 256;
            cfg->embedQ = QUANT_Q8_256;
            cfg->lmHeadQ = QUANT_Q8_256;
            cfg->engramQ = QUANT_Q8_256;
            for (int i = 0; i < d->layerCount; i++) {
                cfg->layers[i].attn.q = QUANT_Q4_256;
                cfg->layers[i].ffn.q = QUANT_Q4_256;
                cfg->layers[i].ffn.type = FFN_MOE;
            }
            cfg->expertsVram = d->experts;
            snprintf(cfg->name, sizeof(cfg->name), "%s", "model");
            cfg->shaderDir[0] = '\0';
            return;
        }
        cfg_fatal("cannot parse quant_config.json");
    }

    d->maxCtx = json_get_int(qc, "max_ctx", 0);
    if (d->maxCtx <= 0) d->maxCtx = json_get_int(qc, "max-ctx", 32768);
    if (maxCtxOverride > 0) d->maxCtx = maxCtxOverride;
    if (d->maxCtx < 1) cfg_fatal("invalid max_ctx");
    if (maxPos > 0 && d->maxCtx > maxPos) {
        fprintf(stderr, "max_ctx %d exceeds max_position_embeddings %d, clamping\n", d->maxCtx, maxPos);
        d->maxCtx = maxPos;
    }
    d->prefillChunk = json_get_int(qc, "prefill_chunk", 512);

    const char* combined = json_get_str(qc, "embed/lm_head", NULL);
    cfg->embedQ = parse_quant(combined ? combined : json_get_str(qc, "embed", "fp16"), QUANT_FP16);
    cfg->lmHeadQ = parse_quant(combined ? combined : json_get_str(qc, "lm_head", "fp16"), QUANT_FP16);
    cfg->engramQ = parse_quant(json_get_str(qc, "engram", "q8_256"), QUANT_Q8_256);

    json_value* layers = json_get(qc, "layers");
    if (layers == NULL || layers->type != JSON_ARRAY || layers->count != d->layerCount) {
        cfg_fatal("quant_config.json layers mismatch");
    }
    for (int i = 0; i < d->layerCount; i++) {
        json_value* ly = &layers->items[i];
        cfg->layers[i].attn.q = parse_quant(json_get_str(ly, "attn", "fp16"), QUANT_FP16);
        cfg->layers[i].ffn.q = parse_quant(json_get_str(ly, "ffn", "fp16"), QUANT_FP16);
        cfg->layers[i].ffn.type = d->experts > 0 ? FFN_MOE : FFN_SWIGLU;
    }

    cfg->expertsVram = json_get_int(qc, "experts_vram", d->experts);
    if (cfg->expertsVram < 1 || (d->experts > 0 && cfg->expertsVram > d->experts)) {
        cfg->expertsVram = d->experts;
    }

    snprintf(cfg->name, sizeof(cfg->name), "%s", json_get_str(qc, "name", "model"));
    snprintf(cfg->shaderDir, sizeof(cfg->shaderDir), "%s", json_get_str(qc, "shader_dir", ""));
    json_free(qc);
}

static void loadQwen4GgufConfig(model_config* cfg, gguf* g, const char* ggufPath, const char* quantConfigPath, int maxCtxOverride, int pruned) {
    memset(cfg, 0, sizeof(model_config));
    model_dims* d = &cfg->dims;
    d->arch = ARCH_QWEN4;

    d->K = (int)gguf_meta_int_arch(g, "embedding_length", 0);
    d->layerCount = (int)gguf_meta_int_arch(g, "block_count", 0);
    int64_t nextn = gguf_meta_int_arch(g, "nextn_predict_layers", 0);
    if (nextn > 0 && nextn < d->layerCount) d->layerCount -= (int)nextn;
    d->heads = (int)gguf_meta_int_arch(g, "attention.head_count", 0);
    d->kvHeads = (int)gguf_meta_int_arch(g, "attention.head_count_kv", 0);
    d->headDim = (int)gguf_meta_int_arch(g, "attention.key_length", 0);
    d->ropeTheta = gguf_meta_num_arch(g, "rope.freq_base", 1e7);
    d->convHist = (int)gguf_meta_int_arch(g, "ssm.conv_kernel", 4) - 1;
    d->nQk = (int)gguf_meta_int_arch(g, "ssm.group_count", 0);
    d->dim = (int)gguf_meta_int_arch(g, "ssm.state_size", 0);
    d->experts = (int)gguf_meta_int_arch(g, "expert_count", 0);
    d->expertsPerTok = (int)gguf_meta_int_arch(g, "expert_used_count", 0);
    d->moeI = (int)gguf_meta_int_arch(g, "expert_feed_forward_length", 0);
    d->sharedExpertI = (int)gguf_meta_int_arch(g, "expert_shared_feed_forward_length", d->moeI);
    d->ffnN = d->moeI;
    d->hcCount = (int)gguf_meta_int_arch(g, "hyper_connection.count", 4);
    d->hcLowrank = (int)gguf_meta_int_arch(g, "hyper_connection.low_rank", 256);

    int64_t inner = gguf_meta_int_arch(g, "ssm.inner_size", 0);
    if (d->dim > 0 && inner > 0 && inner % d->dim == 0) d->nV = (int)(inner / d->dim);

    int64_t ropeDim = gguf_meta_int_arch(g, "rope.dimension_count", 0);
    d->partialRotary = (d->headDim > 0 && ropeDim > 0) ? (double)ropeDim / d->headDim : 0.25;

    d->indexerHeads = (int)gguf_meta_int_arch(g, "attention.indexer.head_count", 4);
    d->indexerKvHeads = 1;
    d->indexerHeadDim = (int)gguf_meta_int_arch(g, "attention.indexer.key_length", 128);
    d->indexerBudget = (int)gguf_meta_int_arch(g, "attention.indexer.top_k", 2048);

    uint64_t* recurrent = NULL;
    int64_t recurrentCount = 0;
    gguf_meta_u64_array(g, "qwen4exp.attention.recurrent_layers", &recurrent, &recurrentCount);
    uint64_t* ratios = NULL;
    int64_t ratioCount = 0;
    gguf_meta_u64_array(g, "qwen4exp.attention.compress_ratios", &ratios, &ratioCount);
    d->indexerCompressRatio = 4;
    for (int i = 0; i < d->layerCount && i < ratioCount; i++) {
        if (ratios[i] > 0) { d->indexerCompressRatio = (int)ratios[i]; break; }
    }
    for (int i = 0; i < d->layerCount; i++) {
        int isRecurrent = (i < recurrentCount) ? (int)recurrent[i] : ((i + 1) % 4 != 0);
        cfg->layers[i].attn.type = isRecurrent ? ATTENTION_DELTA : ATTENTION_SPARSE;
    }
    free(recurrent);
    free(ratios);
    if (cfg->layers[0].attn.type != ATTENTION_DELTA) cfg_fatal("qwen4 layer 0 must be linear_attention");

    uint64_t* pleLayers = NULL;
    int64_t pleLayerCount = 0;
    gguf_meta_u64_array(g, "qwen4exp.ple.layers", &pleLayers, &pleLayerCount);
    d->pleLayer = -1;
    if (pleLayerCount > 0) {
        d->pleLayer = (int)pleLayers[0];
        d->hasEngram = 1;
    }
    free(pleLayers);
    if (d->pleLayer >= 0 && d->pleLayer < d->layerCount) cfg->layers[d->pleLayer].hasPle = 1;

    if (d->hasEngram) {
        d->pleNgram = (int)gguf_meta_int_arch(g, "ple.ngram_size", 3);
        d->pleHeadsPerNgram = (int)gguf_meta_int_arch(g, "ple.heads_per_ngram", 8);
        d->pleHeads = (d->pleNgram - 1) * d->pleHeadsPerNgram;
        d->pleHeadDim = (int)gguf_meta_int_arch(g, "embedding_length_per_layer_input", 128);
        d->pleEmbedDim = d->pleHeads * d->pleHeadDim;
        d->pleConvKernel = (int)gguf_meta_int_arch(g, "ple.conv_kernel", 4);
        d->pleConvDilation = d->pleNgram;
        d->pleEos = (int)gguf_meta_int_arch(g, "ple.eos_token_id", 0);
        uint64_t* offsets = NULL;
        int64_t offsetCount = 0;
        gguf_meta_u64_array(g, "qwen4exp.ple.head_offsets", &offsets, &offsetCount);
        for (int i = 0; i < d->pleHeads && i < offsetCount; i++) d->pleHeadOffset[i] = (int64_t)offsets[i];
        free(offsets);
        uint64_t* sizes = NULL;
        int64_t sizeCount = 0;
        gguf_meta_u64_array(g, "qwen4exp.ple.head_vocab_sizes", &sizes, &sizeCount);
        for (int i = 0; i < d->pleHeads && i < sizeCount; i++) d->pleHeadVocabSize[i] = (int64_t)sizes[i];
        free(sizes);
        uint64_t* mults = NULL;
        int64_t multCount = 0;
        gguf_meta_u64_array(g, "qwen4exp.ple.layer_multipliers", &mults, &multCount);
        for (int i = 0; i < d->pleNgram && i < multCount; i++) d->pleLayerMul[i] = (int64_t)mults[i];
        free(mults);
        const gguf_tensor* te = gguf_find(g, "per_layer_token_embd.weight");
        if (te != NULL && te->nDims == 2) d->ngramRows = te->dims[1];
        if (d->ngramRows <= 0) cfg_fatal("qwen4 missing engram table");
    }

    d->tied = gguf_find(g, "output.weight") == NULL;
    int64_t vocab = gguf_meta_arr_count(g, "tokenizer.ggml.tokens", 0);
    if (vocab <= 0) {
        const gguf_tensor* te = gguf_find(g, "token_embd.weight");
        if (te != NULL && te->nDims == 2) vocab = te->dims[1];
    }
    d->vocab = pruned ? MODEL_VOCAB : (int)vocab;
    if (d->vocab <= 0) cfg_fatal("invalid vocab size");
    cfg->pruned = pruned;

    int maxPos = (int)gguf_meta_int_arch(g, "context_length", 0);
    validateDims(d);
    deriveDims(d);
    d->resN = d->hcCount * d->K;

    char dir[512];
    gguf_dir_of(ggufPath, dir, sizeof(dir));
    loadQuantConfig(cfg, dir, quantConfigPath, maxCtxOverride, maxPos);
    if (cfg->engramQ == QUANT_FP16) cfg->engramQ = QUANT_Q8_256;
    gguf_close(g);
}

static void loadGgufConfig(model_config* cfg, const char* ggufPath, const char* quantConfigPath, int maxCtxOverride, int pruned) {
    memset(cfg, 0, sizeof(model_config));

    gguf g;
    if (gguf_open(&g, ggufPath, NULL, 0) != 0) cfg_fatal("cannot parse gguf");
    if (gguf_arch(&g)[0] == '\0') cfg_fatal("gguf missing general.architecture");
    if (strcmp(gguf_arch(&g), "qwen4exp") == 0) {
        loadQwen4GgufConfig(cfg, &g, ggufPath, quantConfigPath, maxCtxOverride, pruned);
        return;
    }

    model_dims* d = &cfg->dims;
    d->K = (int)gguf_meta_int_arch(&g, "embedding_length", 0);
    d->layerCount = (int)gguf_meta_int_arch(&g, "block_count", 0);
    int64_t nextn = gguf_meta_int_arch(&g, "nextn_predict_layers", 0);
    if (nextn > 0 && nextn < d->layerCount) d->layerCount -= (int)nextn;
    d->heads = (int)gguf_meta_int_arch(&g, "attention.head_count", 0);
    d->kvHeads = (int)gguf_meta_int_arch(&g, "attention.head_count_kv", 0);
    d->headDim = (int)gguf_meta_int_arch(&g, "attention.key_length", 0);
    d->ffnN = (int)gguf_meta_int_arch(&g, "feed_forward_length", 0);
    d->ropeTheta = gguf_meta_num_arch(&g, "rope.freq_base", 1e7);
    d->convHist = (int)gguf_meta_int_arch(&g, "ssm.conv_kernel", 4) - 1;
    d->nQk = (int)gguf_meta_int_arch(&g, "ssm.group_count", 0);
    d->dim = (int)gguf_meta_int_arch(&g, "ssm.state_size", 0);
    d->experts = (int)gguf_meta_int_arch(&g, "expert_count", 0);
    d->expertsPerTok = (int)gguf_meta_int_arch(&g, "expert_used_count", 0);
    d->moeI = (int)gguf_meta_int_arch(&g, "expert_feed_forward_length", 0);
    if (d->ffnN <= 0 && d->moeI > 0) d->ffnN = d->moeI;

    int64_t inner = gguf_meta_int_arch(&g, "ssm.inner_size", 0);
    if (d->dim > 0 && inner > 0 && inner % d->dim == 0) d->nV = (int)(inner / d->dim);

    int64_t ropeDim = gguf_meta_int_arch(&g, "rope.dimension_count", 0);
    d->partialRotary = (d->headDim > 0 && ropeDim > 0) ? (double)ropeDim / d->headDim : 0.25;

    int64_t interval = gguf_meta_int_arch(&g, "full_attention_interval", 0);
    if (interval <= 0) cfg_fatal("gguf missing full_attention_interval");
    for (int i = 0; i < d->layerCount; i++) {
        cfg->layers[i].attn.type = ((i + 1) % (int)interval == 0) ? ATTENTION_FULL : ATTENTION_DELTA;
    }
    if (cfg->layers[0].attn.type != ATTENTION_DELTA) cfg_fatal("layer 0 must be linear_attention");

    d->tied = gguf_find(&g, "output.weight") == NULL;
    int64_t vocab = gguf_meta_arr_count(&g, "tokenizer.ggml.tokens", 0);
    if (vocab <= 0) {
        const gguf_tensor* te = gguf_find(&g, "token_embd.weight");
        if (te != NULL && te->nDims == 2) vocab = te->dims[1];
    }
    d->vocab = pruned ? MODEL_VOCAB : (int)vocab;
    if (d->vocab <= 0) cfg_fatal("invalid vocab size");
    cfg->pruned = pruned;

    int maxPos = (int)gguf_meta_int_arch(&g, "context_length", 0);
    validateDims(d);
    deriveDims(d);

    char dir[512];
    gguf_dir_of(ggufPath, dir, sizeof(dir));
    loadQuantConfig(cfg, dir, quantConfigPath, maxCtxOverride, maxPos);
    gguf_close(&g);
}

static void loadPumiceConfig(model_config* cfg, const char* pumicePath, int maxCtxOverride) {
    memset(cfg, 0, sizeof(model_config));

    pumice h;
    if (pumice_open(&h, pumicePath) != 0) cfg_fatal("cannot parse pumice");

    model_dims* d = &cfg->dims;
    snprintf(cfg->name, sizeof(cfg->name), "%s", pumice_meta_str(&h, "general.name", "model"));
    snprintf(cfg->shaderDir, sizeof(cfg->shaderDir), "%s", pumice_meta_str(&h, "pumice.shader_dir", ""));
    d->K = (int)pumice_meta_int(&h, "pumice.K", 0);
    d->layerCount = (int)pumice_meta_int(&h, "pumice.layer_count", 0);
    d->ffnN = (int)pumice_meta_int(&h, "pumice.ffn", 0);
    d->heads = (int)pumice_meta_int(&h, "pumice.heads", 0);
    d->kvHeads = (int)pumice_meta_int(&h, "pumice.kv_heads", 0);
    d->headDim = (int)pumice_meta_int(&h, "pumice.head_dim", 0);
    int rotaryDim = (int)pumice_meta_int(&h, "pumice.rotary_dim", 0);
    d->ropeTheta = pumice_meta_num(&h, "pumice.rope_theta", 1e7);
    d->partialRotary = d->headDim > 0 ? (double)rotaryDim / d->headDim : 0.25;
    d->nQk = (int)pumice_meta_int(&h, "pumice.n_qk", 0);
    d->nV = (int)pumice_meta_int(&h, "pumice.n_v", 0);
    d->dim = (int)pumice_meta_int(&h, "pumice.dim", 0);
    d->convHist = (int)pumice_meta_int(&h, "pumice.conv_hist", 3);
    d->vocab = (int)pumice_meta_int(&h, "pumice.vocab", 0);
    d->eos = (int)pumice_meta_int(&h, "pumice.eos", 0);
    d->tied = (int)pumice_meta_int(&h, "pumice.tied", 0);
    d->maxCtx = (int)pumice_meta_int(&h, "pumice.max_ctx", 32768);
    d->prefillChunk = (int)pumice_meta_int(&h, "pumice.prefill_chunk", 512);
    d->experts = (int)pumice_meta_int(&h, "pumice.experts", 0);
    d->expertsPerTok = (int)pumice_meta_int(&h, "pumice.experts_per_tok", 0);
    d->moeI = (int)pumice_meta_int(&h, "pumice.moe_i", 0);
    if (d->ffnN <= 0 && d->moeI > 0) d->ffnN = d->moeI;
    cfg->embedQ = (QuantType)pumice_meta_int(&h, "pumice.embed_quant", QUANT_FP16);
    cfg->lmHeadQ = (QuantType)pumice_meta_int(&h, "pumice.lm_head_quant", QUANT_FP16);
    cfg->expertsVram = (int)pumice_meta_int(&h, "pumice.experts_vram", d->experts);
    cfg->pruned = (int)pumice_meta_int(&h, "pumice.pruned", 0);
    cfg->engramQ = (QuantType)pumice_meta_int(&h, "pumice.engram_quant", QUANT_Q8_256);
    d->arch = (int)pumice_meta_int(&h, "pumice.arch", ARCH_QWEN35);
    d->hcCount = (int)pumice_meta_int(&h, "pumice.hc_count", 0);
    d->hcLowrank = (int)pumice_meta_int(&h, "pumice.hc_lowrank", 0);
    d->sharedExpertI = (int)pumice_meta_int(&h, "pumice.shared_expert_i", d->moeI);
    d->hasEngram = (int)pumice_meta_int(&h, "pumice.has_engram", 0);
    d->pleLayer = (int)pumice_meta_int(&h, "pumice.ple_layer", -1);
    d->pleNgram = (int)pumice_meta_int(&h, "pumice.ple_ngram", 3);
    d->pleHeadsPerNgram = (int)pumice_meta_int(&h, "pumice.ple_heads_per_ngram", 8);
    d->pleHeads = (int)pumice_meta_int(&h, "pumice.ple_heads", 0);
    d->pleHeadDim = (int)pumice_meta_int(&h, "pumice.ple_head_dim", 128);
    d->pleEmbedDim = (int)pumice_meta_int(&h, "pumice.ple_embed_dim", 0);
    d->pleConvKernel = (int)pumice_meta_int(&h, "pumice.ple_conv_kernel", 4);
    d->pleConvDilation = (int)pumice_meta_int(&h, "pumice.ple_conv_dilation", d->pleNgram);
    d->pleEos = (int)pumice_meta_int(&h, "pumice.ple_eos", 0);
    d->ngramRows = pumice_meta_int(&h, "pumice.ngram_rows", 0);
    d->indexerHeads = (int)pumice_meta_int(&h, "pumice.indexer_heads", 0);
    d->indexerKvHeads = (int)pumice_meta_int(&h, "pumice.indexer_kv_heads", 1);
    d->indexerHeadDim = (int)pumice_meta_int(&h, "pumice.indexer_head_dim", 128);
    d->indexerBudget = (int)pumice_meta_int(&h, "pumice.indexer_budget", 2048);
    d->indexerCompressRatio = (int)pumice_meta_int(&h, "pumice.indexer_compress_ratio", 4);
    const pumice_tensor* pleOff = pumice_tensor_find(&h, "config.ple_head_offset");
    const pumice_tensor* pleSz = pumice_tensor_find(&h, "config.ple_head_vocab");
    const pumice_tensor* pleMul = pumice_tensor_find(&h, "config.ple_layer_mul");
    if (pleOff != NULL) {
        int64_t cnt = 0;
        int64_t* v = (int64_t*)pumice_tensor_read(&h, pleOff, &cnt);
        if (v != NULL) {
            for (int i = 0; i < d->pleHeads && i < cnt / 8 && i < MODEL_MAX_PLE_HEADS; i++) d->pleHeadOffset[i] = v[i];
            free(v);
        }
    }
    if (pleSz != NULL) {
        int64_t cnt = 0;
        int64_t* v = (int64_t*)pumice_tensor_read(&h, pleSz, &cnt);
        if (v != NULL) {
            for (int i = 0; i < d->pleHeads && i < cnt / 8 && i < MODEL_MAX_PLE_HEADS; i++) d->pleHeadVocabSize[i] = v[i];
            free(v);
        }
    }
    if (pleMul != NULL) {
        int64_t cnt = 0;
        int64_t* v = (int64_t*)pumice_tensor_read(&h, pleMul, &cnt);
        if (v != NULL) {
            for (int i = 0; i < d->pleNgram && i < cnt / 8; i++) d->pleLayerMul[i] = v[i];
            free(v);
        }
    }

    validateDims(d);
    deriveDims(d);
    d->resN = d->hcCount > 0 ? d->hcCount * d->K : d->K;

    const pumice_tensor* lt = pumice_tensor_find(&h, "config.layer_type");
    const pumice_tensor* la = pumice_tensor_find(&h, "config.layer_attn_quant");
    const pumice_tensor* lf = pumice_tensor_find(&h, "config.layer_ffn_quant");
    if (lt == NULL || la == NULL || lf == NULL) cfg_fatal("pumice missing layer config");
    int64_t n1 = 0, n2 = 0, n3 = 0;
    int32_t* types = (int32_t*)pumice_tensor_read(&h, lt, &n1);
    int32_t* aq = (int32_t*)pumice_tensor_read(&h, la, &n2);
    int32_t* fq = (int32_t*)pumice_tensor_read(&h, lf, &n3);
    if (types == NULL || aq == NULL || fq == NULL ||
        n1 / 4 != d->layerCount || n2 / 4 != d->layerCount || n3 / 4 != d->layerCount) {
        cfg_fatal("pumice layer config mismatch");
    }
    for (int i = 0; i < d->layerCount; i++) {
        cfg->layers[i].attn.type = (attention_type)types[i];
        cfg->layers[i].attn.q = (QuantType)aq[i];
        cfg->layers[i].ffn.type = d->experts > 0 ? FFN_MOE : FFN_SWIGLU;
        cfg->layers[i].ffn.q = (QuantType)fq[i];
        cfg->layers[i].hasPle = (i == d->pleLayer) ? 1 : 0;
    }
    free(types);
    free(aq);
    free(fq);

    if (maxCtxOverride > 0) d->maxCtx = maxCtxOverride;
    if (d->maxCtx < 1) cfg_fatal("invalid max_ctx");
    if (cfg->expertsVram < 1 || (d->experts > 0 && cfg->expertsVram > d->experts)) {
        cfg->expertsVram = d->experts;
    }
    pumice_close(&h);
}

int model_total_layers(const model_config* cfg) {
    if (cfg == NULL) return 0;
    return cfg->dims.layerCount + (cfg->mtpEnabled ? cfg->dims.mtpLayerCount : 0);
}

int loadMtpConfig(model_config* cfg, const char* mtpPath, int mtpQuant, int exportMtp, const char* exportDir, char* err, size_t errCap) {
    if (cfg == NULL || mtpPath == NULL || mtpPath[0] == '\0') return 0;
    if (cfg->dims.arch != ARCH_QWEN4 || cfg->dims.layerCount < 1 || cfg->dims.layerCount >= MODEL_MAX_LAYERS) {
        snprintf(err, errCap, "MTP requires qwen4 and free layer capacity");
        return -1;
    }
    FILE* probe = fopen(mtpPath, "rb");
    if (probe == NULL) {
        snprintf(err, errCap, "MTP file not found: %s", mtpPath);
        return -1;
    }
    fclose(probe);
    QuantType q = (QuantType)mtpQuant;
    if (q != QUANT_FP16 && !quant_is_block(q)) q = QUANT_Q4_32;
    int isPumice = pumice_path_is_file(mtpPath);
    if (isPumice) {
        pumice h;
        if (pumice_open(&h, mtpPath) != 0) {
            snprintf(err, errCap, "cannot open MTP pumice");
            return -1;
        }
        if (pumice_meta_int(&h, "pumice.has_mtp", 0) == 0) {
            pumice_close(&h);
            snprintf(err, errCap, "pumice is not an MTP sidecar");
            return -1;
        }
        uint64_t fp = pumice_fingerprint(cfg);
        uint64_t want = (uint64_t)pumice_meta_int(&h, "pumice.target_fingerprint", 0);
        if (want != 0 && want != fp) {
            pumice_close(&h);
            snprintf(err, errCap, "MTP sidecar does not match target model");
            return -1;
        }
        int baked = (int)pumice_meta_int(&h, "pumice.mtp_quant", (int)q);
        if (baked == QUANT_FP16 || quant_is_block((QuantType)baked)) q = (QuantType)baked;
        pumice_close(&h);
    } else if (gguf_path_is_file(mtpPath)) {
        gguf g;
        if (gguf_open(&g, mtpPath, NULL, 0) != 0) {
            snprintf(err, errCap, "cannot open MTP gguf");
            return -1;
        }
        if (strcmp(gguf_arch(&g), "qwen4exp") != 0 || gguf_find(&g, "blk.40.nextn.hc_head_norm.weight") == NULL) {
            gguf_close(&g);
            snprintf(err, errCap, "gguf is not a qwen4 MTP sidecar");
            return -1;
        }
        gguf_close(&g);
    } else {
        snprintf(err, errCap, "unsupported MTP file format");
        return -1;
    }

    cfg->mtpEnabled = 1;
    cfg->mtpQ = q;
    cfg->dims.hasMtp = 1;
    cfg->dims.mtpLayerCount = 1;
    snprintf(cfg->mtpPath, sizeof(cfg->mtpPath), "%s", mtpPath);
    int L = cfg->dims.layerCount;
    cfg->layers[L].attn.type = ATTENTION_SPARSE;
    cfg->layers[L].attn.q = q;
    cfg->layers[L].ffn.type = FFN_MOE;
    cfg->layers[L].ffn.q = q;
    cfg->layers[L].hasPle = 0;
    cfg->mtpExport = exportMtp && !isPumice;
    if (cfg->mtpExport) {
        char dir[512];
        if (exportDir != NULL && exportDir[0] != '\0') {
            snprintf(dir, sizeof(dir), "%s", exportDir);
        } else {
            pumice_dir_of(mtpPath, dir, sizeof(dir));
            if (dir[0] == '\0') snprintf(dir, sizeof(dir), ".");
        }
        const char* qn = q == QUANT_FP16 ? "fp16" : quant_is_q8(q) ? "q8" : "q4";
        snprintf(cfg->mtpExportPath, sizeof(cfg->mtpExportPath), "%s/mtp-%s-%s.pumice", dir, cfg->name, qn);
    }
    return 0;
}

int loadModelConfig(model_config* cfg, const char* modelDir, const char* quantConfigPath, int maxCtxOverride, int pruned, char* err, size_t errCap) {
    if (pumice_path_is_file(modelDir)) {
        loadPumiceConfig(cfg, modelDir, maxCtxOverride);
        return 0;
    }

    char resolved[512] = {0};
    char ggufErr[256] = {0};
    int ggufRc = gguf_resolve(modelDir, resolved, sizeof(resolved), ggufErr, sizeof(ggufErr));
    if (ggufRc < 0) {
        if (err != NULL && errCap > 0) snprintf(err, errCap, "%s", ggufErr);
        return -1;
    }
    if (ggufRc > 0) {
        loadGgufConfig(cfg, resolved, quantConfigPath, maxCtxOverride, pruned);
        snprintf(cfg->ggufPath, sizeof(cfg->ggufPath), "%s", resolved);
        return 0;
    }

    memset(cfg, 0, sizeof(model_config));

    char path[512];
    snprintf(path, sizeof(path), "%s/config.json", modelDir);
    json_value* hf = json_parse_file(path);
    if (hf == NULL) cfg_fatal("cannot parse config.json");

    json_value* txt = json_get(hf, "text_config");
    if (txt == NULL) cfg_fatal("config.json missing text_config");

    model_dims* d = &cfg->dims;
    d->K = json_get_int(txt, "hidden_size", 0);
    d->layerCount = json_get_int(txt, "num_hidden_layers", 0);
    d->heads = json_get_int(txt, "num_attention_heads", 0);
    d->kvHeads = json_get_int(txt, "num_key_value_heads", 0);
    d->headDim = json_get_int(txt, "head_dim", 0);
    d->ffnN = json_get_int(txt, "intermediate_size", 0);
    d->nQk = json_get_int(txt, "linear_num_key_heads", 0);
    d->nV = json_get_int(txt, "linear_num_value_heads", 0);
    d->dim = json_get_int(txt, "linear_value_head_dim", 0);
    int linKeyDim = json_get_int(txt, "linear_key_head_dim", 0);
    d->convHist = json_get_int(txt, "linear_conv_kernel_dim", 4) - 1;
    d->ropeTheta = json_get_num(txt, "rope_theta", 1e7);
    d->tied = json_get_bool(txt, "tie_word_embeddings", 0);
    d->partialRotary = json_get_num(txt, "partial_rotary_factor", 0.25);
    int hfVocab = json_get_int(txt, "vocab_size", MODEL_VOCAB);
    int maxPos = json_get_int(txt, "max_position_embeddings", 0);
    d->experts = json_get_int(txt, "num_experts", 0);
    d->expertsPerTok = json_get_int(txt, "num_experts_per_tok", 0);
    d->moeI = json_get_int(txt, "moe_intermediate_size", 0);
    if (d->ffnN <= 0 && d->moeI > 0) d->ffnN = d->moeI;
    json_value* rope = json_get(txt, "rope_parameters");
    if (rope != NULL) {
        d->ropeTheta = json_get_num(rope, "rope_theta", d->ropeTheta);
        d->partialRotary = json_get_num(rope, "partial_rotary_factor", d->partialRotary);
    }

    json_value* layerTypes = json_get(txt, "layer_types");
    if (layerTypes == NULL || layerTypes->type != JSON_ARRAY) cfg_fatal("config.json missing layer_types");

    validateDims(d);
    if (linKeyDim != d->dim) cfg_fatal("linear key/value head dims differ");
    if (layerTypes->count != d->layerCount) cfg_fatal("layer_types count mismatch");

    deriveDims(d);

    for (int i = 0; i < d->layerCount; i++) {
        json_value* lt = &layerTypes->items[i];
        if (lt->type != JSON_STRING) cfg_fatal("layer_types entry not a string");
        if (strcmp(lt->string, "full_attention") == 0) {
            cfg->layers[i].attn.type = ATTENTION_FULL;
        } else if (strcmp(lt->string, "linear_attention") == 0) {
            cfg->layers[i].attn.type = ATTENTION_DELTA;
        } else {
            cfg_fatal("unknown layer type");
        }
        if (i == 0 && cfg->layers[i].attn.type != ATTENTION_DELTA) {
            cfg_fatal("layer 0 must be linear_attention");
        }
    }

    json_free(hf);

    d->vocab = pruned ? MODEL_VOCAB : hfVocab;
    if (d->vocab <= 0) cfg_fatal("invalid vocab size");
    cfg->pruned = pruned;

    loadQuantConfig(cfg, modelDir, quantConfigPath, maxCtxOverride, maxPos);

    return 0;
}
