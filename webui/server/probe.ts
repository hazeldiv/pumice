import fs from "node:fs";
import path from "node:path";
import { QUANT_SET, type MtpProbeInfo, type ProbeInfo, type Quant } from "./types";

const QUANT_BY_VALUE: Record<number, Quant> = {
  4: "q4_1_32", 5: "q4_1_64", 6: "q4_1_128", 7: "q4_1_256",
  9: "q8_32", 10: "q8_64", 11: "q8_128", 12: "q8_256",
  16: "fp16",
};
const TYPE_BY_VALUE: Record<number, string> = { 1: "full_attention", 2: "linear_attention" };
const QUANT_VALUES = QUANT_SET;

function normalizeQuant(value: unknown): Quant {
  const s = String(value ?? "");
  if (s === "int8") return "q8_256";
  return (QUANT_VALUES.has(s) ? s : "fp16") as Quant;
}
const DEFAULT_MAX_CTX = 32768;
const DEFAULT_PREFILL = 512;

const GGUF_SCALAR_SIZE: Record<number, number> = {
  0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
};

class Reader {
  private buf = Buffer.alloc(0);
  private pos = 0;
  private filePos = 0;

  constructor(private fd: number) {}

  private ensure(n: number): void {
    if (this.pos + n <= this.buf.length) return;
    const remain = this.buf.subarray(this.pos);
    const chunk = Buffer.alloc(Math.max(n, 1 << 16));
    const read = fs.readSync(this.fd, chunk, 0, chunk.length, this.filePos);
    this.buf = Buffer.concat([remain, chunk.subarray(0, read)]);
    this.pos = 0;
    this.filePos += read;
  }

  read(n: number): Buffer {
    this.ensure(n);
    const out = this.buf.subarray(this.pos, this.pos + n);
    this.pos += n;
    return out;
  }

  skip(n: number): void {
    const available = this.buf.length - this.pos;
    if (n <= available) {
      this.pos += n;
      return;
    }
    this.filePos += n - available;
    this.pos = this.buf.length;
    this.buf = Buffer.alloc(0);
  }

  u8(): number {
    return this.read(1).readUInt8(0);
  }

  u16(): number {
    return this.read(2).readUInt16LE(0);
  }

  i16(): number {
    return this.read(2).readInt16LE(0);
  }

  u32(): number {
    return this.read(4).readUInt32LE(0);
  }

  i32(): number {
    return this.read(4).readInt32LE(0);
  }

  f32(): number {
    return this.read(4).readFloatLE(0);
  }

  f64(): number {
    return this.read(8).readDoubleLE(0);
  }

  u64(): number {
    return Number(this.read(8).readBigUInt64LE(0));
  }

  i64(): number {
    return Number(this.read(8).readBigInt64LE(0));
  }

  str(): string {
    return this.read(this.u64()).toString("utf8");
  }

  skipString(): void {
    this.skip(this.u64());
  }

  readValue(type: number): unknown {
    switch (type) {
      case 0: return this.u8();
      case 1: return this.read(1).readInt8(0);
      case 2: return this.u16();
      case 3: return this.i16();
      case 4: return this.u32();
      case 5: return this.i32();
      case 6: return this.f32();
      case 7: return this.u8() !== 0;
      case 8: return this.str();
      case 10: return this.u64();
      case 11: return this.i64();
      case 12: return this.f64();
      default: return undefined;
    }
  }

  skipValue(type: number): void {
    if (type === 8) {
      this.skipString();
    } else if (type === 9) {
      const elem = this.u32();
      const count = this.u64();
      if (elem === 8) {
        for (let i = 0; i < count; i++) this.skipString();
      } else {
        this.skip(count * (GGUF_SCALAR_SIZE[elem] ?? 0));
      }
    } else {
      this.skip(GGUF_SCALAR_SIZE[type] ?? 0);
    }
  }
}

function emptyInfo(kind: ProbeInfo["kind"], target: string, name: string): ProbeInfo {
  return {
    kind,
    path: target,
    ok: false,
    errors: [],
    warnings: [],
    name,
    layers: 0,
    layerTypes: [],
    attnQuants: [],
    ffnQuants: [],
    tied: false,
    experts: 0,
    maxCtx: DEFAULT_MAX_CTX,
    maxPos: DEFAULT_MAX_CTX,
    prefillChunk: DEFAULT_PREFILL,
    embed: "fp16",
    lmHead: "fp16",
    engram: "q8_256",
    hasEngram: false,
    arch: "",
    firstShard: null,
  };
}

export interface GgufGroup {
  canonical: string;
  shards: string[];
  missing: string[];
}

export type GgufResolve =
  | { status: "ok"; canonical: string; group: GgufGroup }
  | { status: "none" }
  | { status: "error"; error: string };

function shardMatch(name: string): { prefix: string; total: number; width: number } | null {
  const m = /^(.*?)-(\d+)-of-(\d+)\.gguf$/i.exec(name);
  if (!m) return null;
  const index = Number(m[2]);
  const total = Number(m[3]);
  if (!(index > 0) || !(total > 0) || index > total) return null;
  return { prefix: m[1], total, width: m[3].length };
}

function resolveGroup(file: string): GgufGroup {
  const dir = path.dirname(file);
  const m = shardMatch(path.basename(file));
  if (!m) return { canonical: file, shards: [file], missing: [] };
  const shards: string[] = [];
  const missing: string[] = [];
  for (let i = 1; i <= m.total; i++) {
    const name = `${m.prefix}-${String(i).padStart(m.width, "0")}-of-${String(m.total).padStart(m.width, "0")}.gguf`;
    const full = path.join(dir, name);
    shards.push(full);
    if (!fs.existsSync(full)) missing.push(name);
  }
  return { canonical: shards[0], shards, missing };
}

function collectGgufGroups(dir: string): { first: string; key: string }[] {
  let names: string[];
  try {
    names = fs.readdirSync(dir).filter((n) => n.toLowerCase().endsWith(".gguf")).sort();
  } catch {
    return [];
  }
  const groups: { first: string; key: string }[] = [];
  for (const name of names) {
    const m = shardMatch(name);
    const key = m ? m.prefix : name;
    if (!groups.some((g) => g.key === key)) groups.push({ first: path.join(dir, name), key });
  }
  return groups;
}

function hasGguf(dir: string): boolean {
  if (collectGgufGroups(dir).length > 0) return true;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return false;
  }
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const sub = path.join(dir, entry.name);
    if (fs.existsSync(path.join(sub, "config.json"))) continue;
    if (collectGgufGroups(sub).length > 0) return true;
  }
  return false;
}

export function resolveGgufTarget(target: string): GgufResolve {
  let stat: fs.Stats | null = null;
  try {
    stat = fs.statSync(target);
  } catch {
    stat = null;
  }

  if (stat === null) {
    if (!shardMatch(path.basename(target))) return { status: "none" };
    const group = resolveGroup(target);
    if (group.missing.length) return { status: "error", error: `missing shards: ${group.missing.join(", ")}` };
    return { status: "ok", canonical: group.canonical, group };
  }

  if (stat.isFile()) {
    const group = resolveGroup(target);
    if (group.missing.length) return { status: "error", error: `missing shards: ${group.missing.join(", ")}` };
    return { status: "ok", canonical: group.canonical, group };
  }

  if (!stat.isDirectory()) return { status: "none" };
  if (fs.existsSync(path.join(target, "config.json"))) return { status: "none" };

  const groups = collectGgufGroups(target);
  for (const entry of fs.readdirSync(target, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const sub = path.join(target, entry.name);
    if (fs.existsSync(path.join(sub, "config.json"))) continue;
    for (const g of collectGgufGroups(sub)) groups.push({ first: g.first, key: `${entry.name}/${g.key}` });
  }

  if (groups.length === 0) return { status: "none" };
  if (groups.length > 1) {
    return { status: "error", error: `multiple gguf models in ${target}: ${groups.map((g) => g.key).join(", ")}` };
  }
  const group = resolveGroup(groups[0].first);
  if (group.missing.length) return { status: "error", error: `missing shards: ${group.missing.join(", ")}` };
  return { status: "ok", canonical: group.canonical, group };
}

export function modelKind(target: string): "safetensors" | "gguf" | "pumice" | "unknown" {
  let stat: fs.Stats;
  try {
    stat = fs.statSync(target);
  } catch {
    return "unknown";
  }
  if (stat.isDirectory()) {
    if (fs.existsSync(path.join(target, "config.json"))) return "safetensors";
    return hasGguf(target) ? "gguf" : "safetensors";
  }
  const ext = path.extname(target).toLowerCase();
  if (ext === ".gguf") return "gguf";
  if (ext === ".pumice") return "pumice";
  if (ext === ".safetensors") return "safetensors";
  return "unknown";
}

export function resolveModelDir(target: string): string {
  try {
    return fs.statSync(target).isDirectory() ? target : path.dirname(target);
  } catch {
    return target;
  }
}

function readJson(file: string): any {
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

function applyExistingQuant(info: ProbeInfo, dir: string): void {
  const quantPath = path.join(dir, "quant_config.json");
  if (!fs.existsSync(quantPath)) return;
  let data: any;
  try {
    data = readJson(quantPath);
  } catch {
    return;
  }
  const layers = Array.isArray(data.layers) ? data.layers : [];
  if (layers.length === info.layers) {
    info.attnQuants = layers.map((l: any) => normalizeQuant(l.attn));
    info.ffnQuants = layers.map((l: any) => normalizeQuant(l.ffn));
  }
  const combined = data["embed/lm_head"];
  info.embed = normalizeQuant(combined ?? data.embed);
  info.lmHead = normalizeQuant(combined ?? data.lm_head);
  if (data.engram !== undefined) info.engram = normalizeQuant(data.engram);
  info.prefillChunk = Number(data.prefill_chunk ?? DEFAULT_PREFILL) || DEFAULT_PREFILL;
  if (data.max_ctx) info.maxCtx = Number(data.max_ctx);
}

export function validateSafetensors(dir: string): ProbeInfo {
  const info = emptyInfo("safetensors", dir, path.basename(dir));

  const configPath = path.join(dir, "config.json");
  if (!fs.existsSync(configPath)) {
    info.errors.push("config.json not found");
  } else {
    try {
      const cfg = readJson(configPath);
      const text = cfg.text_config ?? cfg;
      const required = ["hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "layer_types"];
      const missing = required.filter((k) => !(k in text));
      if (missing.length) info.errors.push("config.json missing: " + missing.join(", "));
      const layerTypes: string[] = text.layer_types ?? [];
      const count = Number(text.num_hidden_layers ?? 0) || 0;
      if (count && layerTypes.length !== count) {
        info.errors.push(`layer_types count ${layerTypes.length} != num_hidden_layers ${count}`);
      }
      info.layers = count;
      info.layerTypes = layerTypes;
      const maxPos = Number(text.max_position_embeddings ?? DEFAULT_MAX_CTX) || DEFAULT_MAX_CTX;
      info.maxCtx = maxPos;
      info.maxPos = maxPos;
      info.experts = Number(text.num_experts ?? 0) || 0;
      info.tied = Boolean(text.tie_word_embeddings);
    } catch (e) {
      info.errors.push("config.json invalid: " + String(e));
    }
  }

  let names: string[] = [];
  const index = path.join(dir, "model.safetensors.index.json");
  if (fs.existsSync(index)) {
    try {
      const data = readJson(index);
      names = [...new Set<string>(Object.values(data.weight_map ?? {}))].sort();
    } catch {
      names = [];
    }
  }
  if (!names.length) {
    names = fs.readdirSync(dir).filter((f) => /^model.*\.safetensors$/.test(f)).sort();
  }
  info.firstShard = names[0] ?? null;

  if (!names.length) {
    info.errors.push("no safetensors shards found");
  } else {
    const missing = new Set(names.filter((n) => !fs.existsSync(path.join(dir, n))));
    const totals = new Map<string, number>();
    for (const n of names) {
      const m = /^(.*?)(\d+)-of-(\d+)\.safetensors$/.exec(n);
      if (m) totals.set(m[1], Math.max(totals.get(m[1]) ?? 0, Number(m[3])));
    }
    for (const [prefix, total] of totals) {
      for (let i = 1; i <= total; i++) {
        const candidate = `${prefix}${String(i).padStart(5, "0")}-of-${String(total).padStart(5, "0")}.safetensors`;
        if (!fs.existsSync(path.join(dir, candidate))) missing.add(candidate);
      }
    }
    if (missing.size) info.errors.push("missing shards: " + [...missing].sort().join(", "));
  }

  for (const name of ["tokenizer.json", "tokenizer_config.json", "vocab.json"]) {
    if (!fs.existsSync(path.join(dir, name))) {
      info.warnings.push(`${name} not found (prune mode can supply it)`);
    }
  }

  info.ok = info.errors.length === 0;
  if (info.ok) applyExistingQuant(info, dir);
  return info;
}

function withReader<T>(target: string, fn: (r: Reader) => T): T {
  const fd = fs.openSync(target, "r");
  try {
    return fn(new Reader(fd));
  } finally {
    fs.closeSync(fd);
  }
}

function readGgufMeta(target: string): { meta: Map<string, unknown>; tensors: Set<string> } {
  return withReader(target, (r) => {
    if (r.read(4).toString("ascii") !== "GGUF") throw new Error("not a gguf file");
    r.u32();
    const nTensors = r.u64();
    const nKv = r.u64();
    const meta = new Map<string, unknown>();
    for (let i = 0; i < nKv; i++) {
      const key = r.str();
      const type = r.u32();
      if (type === 9) {
        r.skipValue(type);
        continue;
      }
      meta.set(key, r.readValue(type));
    }
    const tensors = new Set<string>();
    for (let i = 0; i < nTensors; i++) {
      const name = r.str();
      const ndim = r.u32();
      r.skip(ndim * 8);
      r.u32();
      r.u64();
      tensors.add(name);
    }
    return { meta, tensors };
  });
}

function archGet(meta: Map<string, unknown>, suffix: string): unknown {
  for (const [key, value] of meta) {
    if (key === suffix || key.endsWith("." + suffix)) return value;
  }
  return undefined;
}

export function readGgufInfo(target: string): ProbeInfo {
  const resolved = resolveGgufTarget(target);
  if (resolved.status === "error") {
    const info = emptyInfo("gguf", target, path.basename(target, path.extname(target)));
    info.errors.push(resolved.error);
    return info;
  }

  const canonical = resolved.status === "ok" ? resolved.canonical : target;
  const shards = resolved.status === "ok" ? resolved.group.shards.filter((s) => fs.existsSync(s)) : [target];

  let meta = new Map<string, unknown>();
  const tensors = new Set<string>();
  for (let i = 0; i < shards.length; i++) {
    const parsed = readGgufMeta(shards[i]);
    if (i === 0) meta = parsed.meta;
    for (const name of parsed.tensors) tensors.add(name);
  }

  const base = path.basename(canonical, path.extname(canonical));
  const shard = shardMatch(path.basename(canonical));
  const name = String(meta.get("general.name") ?? (shard ? shard.prefix : base));
  const info = emptyInfo("gguf", canonical, name);
  const nextn = Number(archGet(meta, "nextn_predict_layers") ?? 0) || 0;
  const layers = Math.max(0, (Number(archGet(meta, "block_count") ?? 0) || 0) - nextn);
  const interval = Number(archGet(meta, "full_attention_interval") ?? 0) || 0;
  info.layers = layers;
  info.layerTypes = Array.from({ length: layers }, (_, i) =>
    interval && (i + 1) % interval === 0 ? "full_attention" : "linear_attention");
  const maxPos = Number(archGet(meta, "context_length") ?? DEFAULT_MAX_CTX) || DEFAULT_MAX_CTX;
  info.maxCtx = maxPos;
  info.maxPos = maxPos;
  info.experts = Number(archGet(meta, "expert_count") ?? 0) || 0;
  info.tied = !tensors.has("output.weight");
  const arch = String(meta.get("general.architecture") ?? "");
  info.arch = arch === "qwen4exp" ? "qwen4" : arch.startsWith("qwen3") ? "qwen35" : arch;
  info.hasEngram = tensors.has("per_layer_token_embd.weight");
  info.ok = true;
  applyExistingQuant(info, path.dirname(canonical));
  return info;
}

interface PumiceTensor {
  type: number;
  dims: number[];
  offset: number;
}

function readPumiceMeta(target: string): {
  kvs: Map<string, unknown>;
  tensors: Map<string, PumiceTensor>;
  dataOffset: number;
} {
  return withReader(target, (r) => {
    if (r.read(3).toString("ascii") !== "PUM") throw new Error("not a pumice file");
    r.u8();
    const version = r.u32();
    if (version !== 3) throw new Error(`unsupported pumice version ${version} (expected 3); re-export the model`);
    const nTensors = r.u64();
    const nKv = r.u64();
    const kvs = new Map<string, unknown>();
    for (let i = 0; i < nKv; i++) {
      const key = r.str();
      const type = r.u32();
      if (type === 8) {
        kvs.set(key, r.str());
      } else if (type === 12) {
        kvs.set(key, r.f64());
      } else if (type === 4 || type === 7) {
        kvs.set(key, r.u32());
      } else if (type === 10) {
        kvs.set(key, r.u64());
      } else {
        throw new Error(`unknown pumice kv type ${type}`);
      }
    }
    const tensors = new Map<string, PumiceTensor>();
    for (let i = 0; i < nTensors; i++) {
      const name = r.str();
      const ndim = r.u32();
      const dims: number[] = [];
      for (let d = 0; d < ndim; d++) dims.push(r.u64());
      const type = r.u32();
      const offset = r.u64();
      tensors.set(name, { type, dims, offset });
    }
    return { kvs, tensors, dataOffset: Number(kvs.get("pumice.data_offset") ?? 0) };
  });
}

function readPumiceI32(target: string, dataOffset: number, tensor: PumiceTensor | undefined): number[] {
  if (!tensor) return [];
  const count = tensor.dims.reduce((a, b) => a * b, 1);
  const buf = Buffer.alloc(count * 4);
  const fd = fs.openSync(target, "r");
  try {
    fs.readSync(fd, buf, 0, buf.length, dataOffset + tensor.offset);
  } finally {
    fs.closeSync(fd);
  }
  const out: number[] = [];
  for (let i = 0; i < count; i++) out.push(buf.readInt32LE(i * 4));
  return out;
}

export function readPumiceInfo(target: string): ProbeInfo {
  const { kvs, tensors, dataOffset } = readPumiceMeta(target);
  const info = emptyInfo("pumice", target, String(kvs.get("general.name") ?? path.basename(target, ".pumice")));
  const types = readPumiceI32(target, dataOffset, tensors.get("config.layer_type"));
  const aq = readPumiceI32(target, dataOffset, tensors.get("config.layer_attn_quant"));
  const fq = readPumiceI32(target, dataOffset, tensors.get("config.layer_ffn_quant"));
  const maxCtx = Number(kvs.get("pumice.max_ctx") ?? DEFAULT_MAX_CTX) || DEFAULT_MAX_CTX;
  info.layers = Number(kvs.get("pumice.layer_count") ?? 0) || 0;
  info.layerTypes = types.map((v) => TYPE_BY_VALUE[v] ?? "");
  info.attnQuants = aq.map((v) => QUANT_BY_VALUE[v] ?? "fp16");
  info.ffnQuants = fq.map((v) => QUANT_BY_VALUE[v] ?? "fp16");
  info.embed = QUANT_BY_VALUE[Number(kvs.get("pumice.embed_quant") ?? 16)] ?? "fp16";
  info.lmHead = QUANT_BY_VALUE[Number(kvs.get("pumice.lm_head_quant") ?? 16)] ?? "fp16";
  info.engram = QUANT_BY_VALUE[Number(kvs.get("pumice.engram_quant") ?? 12)] ?? "q8_256";
  info.hasEngram = Number(kvs.get("pumice.has_engram") ?? 0) !== 0;
  info.arch = Number(kvs.get("pumice.arch") ?? 0) === 1 ? "qwen4" : "qwen35";
  info.maxCtx = maxCtx;
  info.maxPos = maxCtx;
  info.prefillChunk = Number(kvs.get("pumice.prefill_chunk") ?? DEFAULT_PREFILL) || DEFAULT_PREFILL;
  info.experts = Number(kvs.get("pumice.experts") ?? 0) || 0;
  info.tied = Number(kvs.get("pumice.tied") ?? 0) !== 0;
  info.ok = true;
  return info;
}

export function probeMtpInfo(target: string): MtpProbeInfo {
  const ext = path.extname(target).toLowerCase();
  const base = path.basename(target, ext);
  const info: MtpProbeInfo = {
    path: target,
    kind: ext === ".pumice" ? "pumice" : "gguf",
    ok: false,
    baked: false,
    quant: "q4_1_32",
    errors: [],
    name: base,
  };
  try {
    if (ext === ".pumice") {
      const { kvs } = readPumiceMeta(target);
      if (Number(kvs.get("pumice.has_mtp") ?? 0) === 0) {
        info.errors.push("pumice is not an MTP sidecar");
        return info;
      }
      info.baked = true;
      info.quant = QUANT_BY_VALUE[Number(kvs.get("pumice.mtp_quant") ?? 4)] ?? "q4_1_32";
      info.name = String(kvs.get("general.name") ?? base);
      info.ok = true;
      return info;
    }
    if (ext !== ".gguf") {
      info.errors.push("unsupported MTP file format");
      return info;
    }
    const resolved = resolveGgufTarget(target);
    if (resolved.status === "error") {
      info.errors.push(resolved.error);
      return info;
    }
    const canonical = resolved.status === "ok" ? resolved.canonical : target;
    info.path = canonical;
    info.name = path.basename(canonical, ".gguf");
    const shards = resolved.status === "ok" ? resolved.group.shards.filter((s) => fs.existsSync(s)) : [target];
    const meta = new Map<string, unknown>();
    const tensors = new Set<string>();
    for (let i = 0; i < shards.length; i++) {
      const parsed = readGgufMeta(shards[i]);
      if (i === 0) for (const [k, v] of parsed.meta) meta.set(k, v);
      for (const name of parsed.tensors) tensors.add(name);
    }
    const arch = String(meta.get("general.architecture") ?? "");
    if (arch !== "qwen4exp" || !tensors.has("blk.40.nextn.hc_head_norm.weight")) {
      info.errors.push("gguf is not a qwen4 MTP sidecar");
      return info;
    }
    info.name = String(meta.get("general.name") ?? info.name);
    info.ok = true;
    return info;
  } catch (e) {
    info.errors.push(String((e as Error)?.message ?? e));
    return info;
  }
}

function attachMtpCandidates(info: ProbeInfo, target: string): ProbeInfo {
  if (!info.ok) return info;
  let dir = target;
  try {
    if (fs.statSync(target).isFile()) dir = path.dirname(target);
  } catch {
    return info;
  }
  const out: string[] = [];
  try {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (!entry.isFile()) continue;
      const ext = path.extname(entry.name).toLowerCase();
      if (ext !== ".gguf" && ext !== ".pumice") continue;
      if (!/(^|[._-])mtp([._-]|$)/i.test(entry.name)) continue;
      const full = path.join(dir, entry.name);
      if (path.resolve(full) === path.resolve(info.path)) continue;
      if (ext === ".gguf") {
        const resolved = resolveGgufTarget(full);
        if (resolved.status === "error") continue;
        const canonical = resolved.status === "ok" ? resolved.canonical : full;
        if (path.resolve(canonical) !== path.resolve(full) && !canonical.endsWith(entry.name)) continue;
        if (!out.includes(canonical)) out.push(canonical);
      } else if (!out.includes(full)) {
        out.push(full);
      }
    }
  } catch {
    return info;
  }
  out.sort();
  info.mtpCandidates = out;
  return info;
}

export function probeModel(target: string): ProbeInfo {
  const kind = modelKind(target);
  if (kind === "unknown") {
    const gguf = resolveGgufTarget(target);
    if (gguf.status === "error") {
      const info = emptyInfo("gguf", target, path.basename(target));
      info.errors.push(gguf.error);
      return info;
    }
    return { ...emptyInfo("safetensors", target, path.basename(target)), errors: ["unsupported model path"] };
  }
  try {
    let info: ProbeInfo;
    if (kind === "safetensors") info = validateSafetensors(resolveModelDir(target));
    else if (kind === "gguf") info = readGgufInfo(target);
    else info = readPumiceInfo(target);
    return attachMtpCandidates(info, target);
  } catch (e) {
    const info = emptyInfo(kind, target, path.basename(target));
    info.errors.push(String(e));
    return info;
  }
}

export function scanModels(modelRoot: string): { path: string; label: string; kind: string }[] {
  const results: { path: string; label: string; kind: string }[] = [];
  if (!fs.existsSync(modelRoot)) return results;

  const loose = new Map<string, string[]>();
  for (const entry of fs.readdirSync(modelRoot, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    const full = path.join(modelRoot, entry.name);
    if (entry.isDirectory()) {
      if (fs.existsSync(path.join(full, "config.json"))) {
        results.push({ path: full, label: entry.name, kind: "safetensors" });
        continue;
      }
      const groups = collectGgufGroups(full);
      for (const g of groups) {
        const resolved = resolveGroup(g.first);
        const label = groups.length === 1 ? entry.name : `${entry.name}/${g.key}`;
        results.push({ path: resolved.canonical, label, kind: "gguf" });
      }
    } else {
      const ext = path.extname(entry.name).toLowerCase();
      if (ext === ".pumice") {
        results.push({ path: full, label: entry.name, kind: "pumice" });
      } else if (ext === ".gguf") {
        const key = shardMatch(entry.name)?.prefix ?? entry.name;
        if (!loose.has(key)) loose.set(key, []);
        loose.get(key)!.push(full);
      }
    }
  }

  for (const [key, files] of loose) {
    files.sort();
    results.push({ path: resolveGroup(files[0]).canonical, label: key, kind: "gguf" });
  }

  results.sort((a, b) => a.label.localeCompare(b.label));
  return results;
}
