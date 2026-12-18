#ifndef data_h
#define data_h

#include <stdlib.h>
#include <stdint.h>

typedef enum {
    QUANT_Q4_32 = 4,
    QUANT_Q4_64 = 5,
    QUANT_Q4_128 = 6,
    QUANT_Q4_256 = 7,
    QUANT_Q8_32 = 9,
    QUANT_Q8_64 = 10,
    QUANT_Q8_128 = 11,
    QUANT_Q8_256 = 12,
    QUANT_FP16 = 16,
    QUANT_FP32 = 32
} QuantType;

static inline int quant_is_q4(QuantType q) { return q >= QUANT_Q4_32 && q <= QUANT_Q4_256; }
static inline int quant_is_q8(QuantType q) { return q >= QUANT_Q8_32 && q <= QUANT_Q8_256; }
static inline int quant_is_block(QuantType q) { return quant_is_q4(q) || quant_is_q8(q); }
static inline int quant_block(QuantType q) {
    if (quant_is_q4(q)) return 32 << (q - QUANT_Q4_32);
    if (quant_is_q8(q)) return 32 << (q - QUANT_Q8_32);
    return 0;
}
static inline int quant_bits(QuantType q) {
    if (quant_is_q4(q)) return 4;
    if (quant_is_q8(q)) return 8;
    return (int)q;
}
static inline int quant_scale_bytes(QuantType q) { return quant_is_block(q) ? 2 : 0; }
static inline int64_t quant_scale_count(QuantType q, int rows, int cols) {
    if (quant_is_block(q)) {
        int block = quant_block(q);
        return (int64_t)cols * ((rows + block - 1) / block);
    }
    return 0;
}

typedef struct {
    uint8_t* data;
    float* scale;
    int group_size;
    int M;
    int N;
    QuantType type;
} QuantizedData;

float* getData(int seed, int M, int N);
uint16_t* getDataFP16(int seed, int M, int N);
float fp16_to_float(uint16_t h);
uint16_t float_to_fp16(float f);
float bf16_to_float(uint16_t h);
uint16_t float_to_bf16(float f);
QuantizedData quantizeDataQ8(const float* src, int M, int N, QuantType q);
QuantizedData quantizeDataQ4(const float* src, int M, int N, QuantType q);
void transpose(const float* src, float* dest, int m, int n);
void transposeInto(const float* src, float* dest, int srcRows, int srcCols, int destStride, int destOffset);
void transpose_block16(const uint8_t* input, uint8_t* output, int M, int N, QuantType q);
void free_quantized_data(QuantizedData q);

#endif
