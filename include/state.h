#ifndef state_h
#define state_h

#include "session.h"
#include "buffer.h"
#include "model.h"

typedef struct {
    float temperature;
    float repPenalty;
    uint32_t penaltyLength;
    uint32_t topK;
    float topP;
    float minP;
    float presencePenalty;
} sample_params;

typedef struct model_state {
    int maxM;
    buffer h;
    buffer act;
    buffer embOut;
    buffer embStaged;
    buffer yGated;
    buffer gdnNormSum;
    buffer attnOut;
    buffer gAttn;
    buffer qOut;
    buffer qProj;
    buffer kProj;
    buffer vProj;
    buffer zProj;
    buffer aProj;
    buffer bProj;
    buffer* kCache;
    buffer* vCache;
    buffer* kScale;
    buffer* kZero;
    buffer* vScale;
    buffer* vZero;
    buffer* stateS;
    buffer* convHist;
    buffer* layerBufs;
    int layerCount;
    buffer position;
    buffer tokenIds;
    buffer maxValue;
    buffer maxIndex;
    buffer result;
    buffer lastRow;
    buffer gemvPartial;
    buffer qkvPartial;
    buffer ffnPartial;
    buffer linprojPartial;
    buffer attPartial;
    buffer invRms;
    buffer attScores;
    buffer smSum;
    buffer qkvRaw;
    buffer gAct;
    buffer uAct;
    buffer a8;
    buffer aScale;
    buffer zeroK;
    buffer resid;
    buffer hcNormed;
    buffer hcDown;
    buffer hcMix;
    buffer hcMixed;
    buffer hcInj;
    buffer cur;
    buffer pleEmb;
    buffer pleVal;
    buffer pleKey;
    buffer pleKeyNorm;
    buffer pleQueryNorm;
    buffer pleGated;
    buffer pleOut;
    buffer pleConvHist;
    buffer idxQ;
    buffer idxScores;
    buffer idxMask;
    buffer* idxKRaw;
    buffer* idxKCache;
    buffer dbgHc;
    buffer dbgDelta;
    buffer dbgQ;
    buffer dbgResid;
    buffer logits;
    buffer moeIds;
    buffer moeWeights;
    buffer moeSharedW;
    buffer moeXn;
    buffer moeH;
    buffer moeP;
    buffer moeGroupExpert;
    buffer moeGroupOffsets;
    buffer moeGroupOrder;
    buffer moeGroupCount;
    buffer expertMap;
    buffer expertHits;
    buffer mtpResid;
    buffer mtpH;
    buffer mtpDraftProbs;
    buffer mtpTargetProbs;
    buffer mtpLogits;
    buffer mtpArgMax;
    buffer mtpSpec;
    buffer mtpRng;
    buffer mtpStateBak;
    buffer mtpConvBak;
    buffer mtpPleBak;
    buffer mtpPleSnap;
    buffer* stateBakS;
    buffer* convBak;
    buffer* stateSnap;
    buffer* convSnap;
    buffer sampleParams;
    buffer sampleHistory;
    buffer sampleRng;
} model_state;

model_state createState(session s, const model_config* spec, int maxM, int vocab, int verbose);
void destroyState(session s, model_state* st);
void stateSetPosition(session s, model_state* st, uint32_t pos);
uint32_t stateReadPosition(session s, model_state* st);
int stateLayerCount(const model_state* st);

#endif
