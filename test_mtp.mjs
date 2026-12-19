import { createRequire } from "node:module";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const addon = require("./bin/pumice.node");
const root = path.dirname(fileURLToPath(import.meta.url));
process.env.PUMICE_PRUNED_VOCAB_DIR = path.join(root, "pruned-vocab");
process.chdir(path.join(root, "bin"));

const MAIN = path.join(root, "model", "Qwen4-35B-A3B-12.2gb.pumice");
const MTP_GGUF = path.join(root, "model", "mtp-Qwen4-35B-A3B-BF16.gguf");
const EXPORT_DIR = path.join(root, "exported");
const MTP_PUMICE = path.join(EXPORT_DIR, "mtp-Qwen4-35B-A3B-q4.pumice");
const KV = fs.mkdtempSync(path.join(os.tmpdir(), "pumice-mtp-kv-"));
let failures = 0;

function check(name, ok, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  " + detail : ""}`);
  if (!ok) failures++;
}

function eq(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

async function gen(e, ids, params, mtp, maxNew, k = 3) {
  const out = [];
  const t0 = Date.now();
  const before = addon.engineInfo(e);
  const result = await addon.generate(e, Uint32Array.from(ids), {
    ...params, maxNew, mtp, mtpK: k,
  }, (ev) => out.push(ev.token));
  const after = addon.engineInfo(e);
  const stats = {};
  for (const key of ["mtpProposed", "mtpAccepted", "mtpVerifications", "mtpSwaps", "mtpRamHits", "mtpSamples", "mtpReplays"]) {
    stats[key] = after[key] - before[key];
  }
  return { out, result, stats, ms: Date.now() - t0, vocab: after.vocab };
}

async function openEngine(mtpPath, mtpQuant, mtpExport, kvDir) {
  return addon.createEngine({
    weights: MAIN,
    maxCtx: 1024,
    expertsVram: 160,
    mtpPath,
    mtpQuant,
    mtpExport,
    mtpExportDir: EXPORT_DIR,
    exportModel: false,
    kvStoreDir: kvDir,
    kvRamBudget: 16 * 1024 * 1024,
    kvDiskBudget: 4 * 1024 * 1024,
  });
}

async function main() {
  console.log("MTP test: Qwen4-35B-A3B target + sidecar, k=3, Q4_32, 160 experts VRAM");
  const e1 = await openEngine(MTP_GGUF, 4, true, path.join(KV, "kv1"));
  const info1 = addon.engineInfo(e1);
  check("load target + MTP gguf export", info1.mtp === true, `vocab=${info1.vocab} experts=160`);
  check("exported sidecar exists", fs.existsSync(MTP_PUMICE) && fs.statSync(MTP_PUMICE).size > 100 * 1024 * 1024,
    `${fs.existsSync(MTP_PUMICE) ? (fs.statSync(MTP_PUMICE).size / 1048576).toFixed(1) + " MB" : "missing"}`);

  const ids = Array.from(addon.tokenize(e1, "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is", false));
  const greedy = { temperature: 0, seed: 1234, repPenalty: 1, penaltyLength: 0, topK: 0, topP: 1, minP: 0, presencePenalty: 0 };
  const near = { ...greedy, temperature: 0.01 };
  const penalized = { ...greedy, temperature: 0.001, repPenalty: 1.2, penaltyLength: 32, presencePenalty: 0.1, topK: 20, topP: 0.9, minP: 0.01 };
  const sample = { ...greedy, temperature: 1.0, repPenalty: 1.05, penaltyLength: 32, topK: 20, topP: 0.95, minP: 0.01, seed: 1234 };

  const greedyOff = await gen(e1, ids, greedy, false, 16);
  const greedyOn = await gen(e1, ids, greedy, true, 16);
  check("greedy MTP off == on", eq(greedyOff.out, greedyOn.out) && greedyOn.out.length === 16,
    `${JSON.stringify(greedyOn.out)} acc=${greedyOn.stats.mtpAccepted}/${greedyOn.stats.mtpProposed}`);

  const nearOff = await gen(e1, ids, near, false, 12);
  const nearOn = await gen(e1, ids, near, true, 12);
  check("near-greedy sampling MTP off == on", eq(nearOff.out, nearOn.out) && nearOn.out.length === 12,
    `${JSON.stringify(nearOn.out)} samples=${nearOn.stats.mtpSamples}`);

  const penOff = await gen(e1, ids, penalized, false, 12);
  const penOn = await gen(e1, ids, penalized, true, 12);
  check("penalized sampling MTP off == on", eq(penOff.out, penOn.out) && penOn.out.length === 12,
    `${JSON.stringify(penOn.out)} samples=${penOn.stats.mtpSamples}`);

  const sampleOn = await gen(e1, ids, sample, true, 12);
  check("sampling path runs", sampleOn.out.length > 0 && sampleOn.out.every((t) => t < sampleOn.vocab) &&
    sampleOn.stats.mtpSamples > 0 && sampleOn.stats.mtpVerifications > 0,
    `samples=${sampleOn.stats.mtpSamples} accepted=${sampleOn.stats.mtpAccepted} tok=${JSON.stringify(sampleOn.out.slice(0, 6))}`);

  for (const maxNew of [1, 2, 3]) {
    const off = await gen(e1, ids, greedy, false, maxNew);
    const on = await gen(e1, ids, greedy, true, maxNew);
    check(`maxNew=${maxNew}`, eq(off.out, on.out) && on.out.length === maxNew, JSON.stringify(on.out));
  }
  for (const k of [1, 2, 4, 8]) {
    const off = await gen(e1, ids, greedy, false, 10);
    const on = await gen(e1, ids, greedy, true, 10, k);
    check(`draft k=${k}`, eq(off.out, on.out) && on.out.length === 10, JSON.stringify(on.out));
  }
  {
    const off = await gen(e1, ids, greedy, false, 10);
    const on = await gen(e1, ids, greedy, true, 10, 0);
    check("auto draft depth k=0", eq(off.out, on.out) && on.out.length === 10 && on.stats.mtpProposed > 0,
      JSON.stringify(on.out));
  }

  const after1 = addon.engineInfo(e1);
  check("LFRU cache active", after1.mtpSwaps > 0, `swaps=${after1.mtpSwaps} ramHits=${after1.mtpRamHits}`);
  addon.destroyEngine(e1);

  const e2 = await openEngine(MTP_PUMICE, 5, false, path.join(KV, "kv2"));
  const info2 = addon.engineInfo(e2);
  check("reload exported sidecar pumice", info2.mtp === true);
  const ids2 = Array.from(addon.tokenize(e2, "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is", false));
  const nearExported = await gen(e2, ids2, near, true, 12);
  check("GGUF vs exported PUMICE sidecar", eq(nearOn.out, nearExported.out), JSON.stringify(nearExported.out));
  const sampleExported = await gen(e2, ids2, sample, true, 12);
  check("exported sidecar sampling", sampleExported.out.length > 0 &&
    sampleExported.out.every((t) => t < sampleExported.vocab) && sampleExported.stats.mtpSamples > 0,
    JSON.stringify(sampleExported.out.slice(0, 6)));
  addon.destroyEngine(e2);

  let rejected = false;
  let message = "";
  try {
    const e3 = await openEngine(MAIN, 4, false, path.join(KV, "kv3"));
    addon.destroyEngine(e3);
  } catch (err) {
    rejected = true;
    message = String(err?.message ?? err);
  }
  check("non-MTP pumice rejected as sidecar", rejected && /MTP sidecar/.test(message), message);

  fs.rmSync(KV, { recursive: true, force: true });
  console.log(failures === 0 ? "\nALL TESTS PASSED" : `\n${failures} TEST(S) FAILED`);
  process.exit(failures === 0 ? 0 : 1);
}

main().catch((err) => {
  console.error("TEST RUN FAILED:", err);
  fs.rmSync(KV, { recursive: true, force: true });
  process.exit(1);
});
