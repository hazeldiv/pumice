import fs from "node:fs";
import { createRequire } from "node:module";
import { buildQwenPrompt, type ChatMessageInput } from "./chatTemplate";
import type { ChatMessage, ProbeInfo, QuantConfig, Sampling } from "./types";

const require = createRequire(import.meta.url);

const QUEUE_CAPACITY = 8;

export interface RunHandle {
  cancelled: boolean;
}

export function createRunHandle(): RunHandle {
  return { cancelled: false };
}

export class CancelledError extends Error {
  constructor() {
    super("request cancelled");
    this.name = "CancelledError";
  }
}

export interface LoadOptions {
  path: string;
  quant: QuantConfig | null;
  prune: boolean;
  exportModel: boolean;
  exportDir: string;
  maxCtx: number;
  expertsVram: number;
  kvRamBudget: number;
  kvDiskBudget: number;
  kvStoreDir: string;
  mtpPath: string;
  mtpQuant: number;
  mtpExport: boolean;
  mtpExportDir: string;
}

export interface ChatResult {
  tokens: number;
  elapsedMs: number;
  prefillMs: number;
  decodeMs: number;
  finishReason: "stop" | "length";
  cachedTokens: number;
}

export interface ScoreProgress {
  done: number;
  total: number;
  chunkTokens: number;
  chunkTotal: number;
  loss: number;
  count: number;
  ppl: number;
}

export interface ScoreResult {
  loss: number;
  count: number;
  ppl: number;
}

export function buildChatTemplate(messages: ChatMessage[], system: string, thinking: boolean): string {
  const msgs: ChatMessageInput[] = messages.map((m) => ({ role: m.role, content: m.content }));
  if (system) msgs.unshift({ role: "system", content: system });
  return buildQwenPrompt(msgs, [], thinking);
}

export class EngineManager {
  private addon: any;
  private engine: any = null;
  private info: ProbeInfo | null = null;
  private tail: Promise<unknown> = Promise.resolve();
  private pending = 0;
  private active: RunHandle | null = null;

  constructor(addonPath: string, private quantTmp: string) {
    this.addon = require(addonPath);
  }

  private enqueue<T>(handle: RunHandle, fn: () => Promise<T>, force = false): Promise<T> {
    if (!force && this.pending >= QUEUE_CAPACITY) return Promise.reject(new Error("engine busy"));
    this.pending++;
    const execute = async (): Promise<T> => {
      if (handle.cancelled) throw new CancelledError();
      this.active = handle;
      try {
        return await fn();
      } finally {
        if (this.active === handle) this.active = null;
      }
    };
    const run = this.tail.then(execute, execute);
    const settle = () => {
      this.pending--;
    };
    this.tail = run.then(settle, settle);
    return run;
  }

  status(): { loaded: boolean; info: ProbeInfo | null } {
    return { loaded: this.engine !== null, info: this.info };
  }

  async load(opts: LoadOptions, info: ProbeInfo): Promise<void> {
    await this.enqueue(createRunHandle(), () => this.doLoad(opts, info), true);
  }

  private async doLoad(opts: LoadOptions, info: ProbeInfo): Promise<void> {
    if (this.engine) this.unload();
    let quantConfig: string | null = null;
    if (opts.quant) {
      fs.writeFileSync(this.quantTmp, JSON.stringify({
        name: opts.quant.name,
        max_ctx: opts.quant.maxCtx,
        prefill_chunk: opts.quant.prefillChunk,
        embed: opts.quant.embed,
        lm_head: opts.quant.lmHead,
        engram: opts.quant.engram,
        experts_vram: opts.quant.expertsVram,
        layers: opts.quant.layers,
      }, null, 2));
      quantConfig = this.quantTmp;
    }
    const engine = await this.addon.createEngine({
      weights: opts.path,
      quantConfig,
      maxCtx: opts.maxCtx,
      prune: opts.prune,
      expertsVram: opts.expertsVram,
      exportModel: opts.exportModel,
      exportDir: opts.exportDir,
      kvRamBudget: opts.kvRamBudget,
      kvDiskBudget: opts.kvDiskBudget,
      kvStoreDir: opts.kvStoreDir,
      mtpPath: opts.mtpPath || undefined,
      mtpQuant: opts.mtpQuant,
      mtpExport: opts.mtpExport,
      mtpExportDir: opts.mtpExportDir,
    });
    this.engine = engine;
    this.info = info;
  }

  unload(): void {
    if (this.engine) {
      this.addon.destroyEngine(this.engine);
      this.engine = null;
    }
    this.info = null;
  }

  engineInfo(): {
    vocab: number;
    eos: number;
    maxCtx: number;
    kvEnabled: boolean;
    kvBlocks: number;
    kvEntries: number;
    kvSnapshots: number;
    kvHits: number;
    kvColdHits: number;
    kvRestores: number;
    kvEvictions: number;
    kvColdDeletes: number;
    kvUsedBytes: number;
    kvRamBudget: number;
    kvDiskBudget: number;
    kvColdBytes: number;
    kvRestoreMs: number;
    mtp: boolean;
    mtpProposed: number;
    mtpAccepted: number;
    mtpVerifications: number;
    mtpSwaps: number;
    mtpRamHits: number;
    mtpSamples: number;
    mtpReplays: number;
  } | null {
    return this.engine ? this.addon.engineInfo(this.engine) : null;
  }

  stopGeneration(handle?: RunHandle): void {
    if (handle) {
      handle.cancelled = true;
      if (this.active !== handle) return;
    }
    if (this.engine) this.addon.requestStop(this.engine);
  }

  tokenize(text: string): Uint32Array {
    if (!this.engine) throw new Error("no model loaded");
    return this.addon.tokenize(this.engine, text, false);
  }

  async score(
    ids: Uint32Array,
    prefill: number,
    decode: number,
    chunks: number,
    onProgress: (p: ScoreProgress) => void,
    handle: RunHandle = createRunHandle(),
  ): Promise<ScoreResult> {
    if (!this.engine) throw new Error("no model loaded");
    return this.enqueue(handle, () => this.addon.score(this.engine, ids, { prefill, decode, chunks }, onProgress));
  }

  async chat(
    messages: ChatMessage[],
    system: string,
    thinking: boolean,
    sampling: Sampling,
    maxNew: number,
    onDelta: (delta: string) => void,
    handle: RunHandle = createRunHandle(),
  ): Promise<ChatResult> {
    const prompt = buildChatTemplate(messages, system, thinking);
    const ids = this.tokenize(prompt);
    return this.complete(ids, sampling, maxNew, onDelta, handle);
  }

  async complete(
    ids: Uint32Array,
    sampling: Sampling,
    maxNew: number,
    onDelta: (delta: string) => void,
    handle: RunHandle = createRunHandle(),
  ): Promise<ChatResult> {
    if (!this.engine) throw new Error("no model loaded");
    return this.enqueue(handle, async () => {
      const started = Date.now();
      let firstAt = 0;
      const result = await this.addon.generate(this.engine, ids, { ...sampling, maxNew }, (ev: any) => {
        if (ev.delta) {
          if (!firstAt) firstAt = Date.now();
          onDelta(ev.delta);
        }
      });
      const ended = Date.now();
      return {
        tokens: Number(result?.tokens ?? 0),
        elapsedMs: ended - started,
        prefillMs: firstAt ? firstAt - started : ended - started,
        decodeMs: firstAt ? ended - firstAt : 0,
        finishReason: result?.finishReason === "length" ? "length" : "stop",
        cachedTokens: Number(result?.cachedTokens ?? 0),
      };
    });
  }
}
