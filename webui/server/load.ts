import path from "node:path";
import type { LoadOptions } from "./engine";
import { exportRoot, launchCwd } from "./paths";
import { QUANT_CODES, QUANT_SET, type ProbeInfo, type Quant, type QuantConfig } from "./types";

export function toQuant(value: unknown, fallback: Quant = "fp16"): Quant {
  const s = String(value ?? "");
  if (s === "int8") return "q8_256";
  return (QUANT_SET.has(s) ? s : fallback) as Quant;
}

export function resolveInput(target: string): string {
  if (!target) return target;
  return path.isAbsolute(target) ? target : path.resolve(launchCwd, target);
}

export function buildLoadOptions(target: string, info: ProbeInfo, body: any): LoadOptions {
  const maxCtx = Number(body?.maxCtx ?? info.maxCtx);
  const prefillChunk = Number(body?.prefillChunk ?? info.prefillChunk);
  const expertsVram = Number(body?.expertsVram ?? 0);
  const layers: { attn: Quant; ffn: Quant }[] = Array.isArray(body?.layers)
    ? body.layers.map((l: any) => ({ attn: toQuant(l.attn), ffn: toQuant(l.ffn) }))
    : Array.from({ length: info.layers }, (_, i) => ({
        attn: toQuant(info.attnQuants[i] ?? "fp16"),
        ffn: toQuant(info.ffnQuants[i] ?? "fp16"),
      }));

  const quant: QuantConfig | null = info.kind === "pumice" ? null : {
    name: info.name,
    maxCtx,
    prefillChunk,
    embed: toQuant(body?.embed ?? info.embed),
    lmHead: toQuant(body?.lmHead ?? info.lmHead),
    layers,
  };
  if (quant && info.experts > 0) quant.expertsVram = expertsVram;
  if (quant && info.hasEngram) quant.engram = toQuant(body?.engram ?? info.engram, "q8_256");

  const autoPrune = process.env.PUMICE_AUTOLOAD_PRUNE;
  const prune = body?.prune !== undefined
    ? Boolean(body.prune)
    : (autoPrune !== undefined ? autoPrune !== "0" : info.kind !== "pumice");

  const mtpEnabled = Boolean(body?.mtpEnabled ?? false) && Boolean(String(body?.mtpPath ?? "").trim());
  const mtpPath = mtpEnabled ? resolveInput(String(body?.mtpPath ?? "").trim()) : "";
  const mtpQuant = toQuant(body?.mtpQuant, "q4_1_32");
  return {
    path: target,
    quant,
    prune: prune && info.kind !== "pumice",
    exportModel: Boolean(body?.exportModel),
    exportDir: resolveInput(String(body?.exportDir ?? exportRoot)),
    maxCtx,
    expertsVram: info.experts > 0 ? expertsVram : 0,
    kvRamBudget: Number(body?.kvRamBudget ?? 0),
    kvDiskBudget: Number(body?.kvDiskBudget ?? 0),
    kvStoreDir: String(body?.kvStoreDir ?? "kvstore"),
    mtpPath,
    mtpQuant: QUANT_CODES[mtpQuant],
    mtpExport: Boolean(body?.mtpExport ?? false),
    mtpExportDir: resolveInput(String(body?.mtpExportDir ?? body?.exportDir ?? exportRoot)),
  };
}
