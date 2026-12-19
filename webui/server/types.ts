export const QUANTS = ["fp16", "q8_32", "q8_64", "q8_128", "q8_256", "q4_1_32", "q4_1_64", "q4_1_128", "q4_1_256"] as const;

export type Quant = (typeof QUANTS)[number];

export const QUANT_SET: ReadonlySet<string> = new Set(QUANTS);

export interface LayerRow {
  type: string;
  attn: Quant;
  ffn: Quant;
}

export interface ProbeInfo {
  kind: "safetensors" | "gguf" | "pumice";
  path: string;
  ok: boolean;
  errors: string[];
  warnings: string[];
  name: string;
  layers: number;
  layerTypes: string[];
  attnQuants: Quant[];
  ffnQuants: Quant[];
  tied: boolean;
  experts: number;
  maxCtx: number;
  maxPos: number;
  prefillChunk: number;
  embed: Quant;
  lmHead: Quant;
  engram: Quant;
  hasEngram: boolean;
  arch: string;
  firstShard: string | null;
  mtpCandidates?: string[];
}

export interface MtpProbeInfo {
  path: string;
  kind: "gguf" | "pumice";
  ok: boolean;
  baked: boolean;
  quant: Quant;
  errors: string[];
  name: string;
}

export interface Sampling {
  temperature: number;
  repPenalty: number;
  penaltyLength: number;
  topK: number;
  topP: number;
  minP: number;
  presencePenalty: number;
  seed: number;
  mtp?: boolean;
  mtpK?: number;
}

export const QUANT_CODES: Record<Quant, number> = {
  fp16: 16,
  q8_32: 9,
  q8_64: 10,
  q8_128: 11,
  q8_256: 12,
  q4_1_32: 4,
  q4_1_64: 5,
  q4_1_128: 6,
  q4_1_256: 7,
};

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface QuantConfig {
  name: string;
  maxCtx: number;
  prefillChunk: number;
  embed: Quant;
  lmHead: Quant;
  engram?: Quant;
  expertsVram?: number;
  layers: { attn: Quant; ffn: Quant }[];
}
