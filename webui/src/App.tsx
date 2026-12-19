import { useEffect, useRef, useState } from "react";
import { chatStream, loadModel, openPath, probeMtpSidecar, unloadModel, type ModelEntry, type OpenResult } from "./api";
import type { ChatMessage, LayerRow, MtpProbeInfo, ProbeInfo, Quant } from "../server/types";
import { ModelTab, type ModelForm } from "./components/ModelTab";
import { SamplingTab, type SamplingState } from "./components/SamplingTab";
import { ChatTab } from "./components/ChatTab";
import { ScoreTab } from "./components/ScoreTab";

type Tab = "model" | "sampling" | "chat" | "eval";
const SCAN_KEY = "pumice-scan-path";
const MODEL_KEY = "pumice-model-path";
const DEFAULT_FORM: ModelForm = {
  path: "",
  maxCtx: 32768,
  prefillChunk: 512,
  embed: "fp16",
  lmHead: "fp16",
  embedLm: "fp16",
  engram: "q8_256",
  expertsVram: 0,
  kvRamBudgetMB: 512,
  kvDiskBudgetMB: 1024,
  kvStoreDir: "kvstore",
  prune: false,
  exportModel: true,
  exportDir: "model",
  mtpEnabled: false,
  mtpPath: "",
  mtpQuant: "q4_1_32",
  mtpExport: false,
  mtpExportDir: "exported",
};

const DEFAULT_SAMPLING: SamplingState = {
  enabled: false,
  mtp: false,
  mtpK: 3,
  temperature: 0.6,
  topK: 20,
  topP: 0.95,
  minP: 0,
  repPenalty: 1.05,
  penaltyLength: 64,
  presencePenalty: 0,
  seed: 0,
  limitMaxNew: false,
  maxNew: 1024,
  thinking: true,
  hideThinking: false,
  system: "You are a helpful assistant.",
  maxCtx: 32768,
};

export default function App() {
  const [tab, setTab] = useState<Tab>("model");
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [scanPath, setScanPath] = useState("");
  const [info, setInfo] = useState<ProbeInfo | null>(null);
  const [mtpInfo, setMtpInfo] = useState<MtpProbeInfo | null>(null);
  const [layers, setLayers] = useState<LayerRow[]>([]);
  const [form, setForm] = useState<ModelForm>(DEFAULT_FORM);
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [sampling, setSampling] = useState<SamplingState>(DEFAULT_SAMPLING);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [chatStatus, setChatStatus] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  const applyInfo = (p: ProbeInfo) => {
    setInfo(p);
    setLayers(
      Array.from({ length: p.layers }, (_, i) => ({
        type: p.layerTypes[i] ?? "",
        attn: (p.attnQuants[i] ?? "fp16") as Quant,
        ffn: (p.ffnQuants[i] ?? "fp16") as Quant,
      })),
    );
    setForm((f) => {
      const same = f.path === p.path;
      const candidate = p.mtpCandidates?.[0] ?? "";
      const mtpPath = candidate || (same ? f.mtpPath : "");
      return {
        ...f,
        path: p.path,
        maxCtx: p.maxCtx,
        prefillChunk: p.prefillChunk,
        embed: p.embed,
        lmHead: p.lmHead,
        embedLm: p.embed,
        engram: p.engram ?? "q8_256",
        expertsVram: p.experts > 0 ? Math.min(f.expertsVram || p.experts, p.experts) : 0,
        mtpPath,
        mtpEnabled: candidate ? true : (same ? f.mtpEnabled : false),
        mtpExport: candidate ? false : (same ? f.mtpExport : false),
      };
    });
    setSampling((s) => ({ ...s, maxCtx: p.maxCtx, maxNew: Math.min(s.maxNew, p.maxCtx) }));
  };

  useEffect(() => {
    const target = form.mtpPath.trim();
    if (!target) {
      setMtpInfo(null);
      return;
    }
    let alive = true;
    const timer = setTimeout(() => {
      probeMtpSidecar(target)
        .then((r) => {
          if (!alive) return;
          setMtpInfo(r);
          if (r.ok && r.baked) setForm((f) => ({ ...f, mtpQuant: r.quant, mtpExport: false }));
        })
        .catch(() => {
          if (alive) setMtpInfo(null);
        });
    }, 250);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [form.mtpPath]);

  const open = async (target: string): Promise<OpenResult | null> => {
    const value = target.trim();
    if (!value) return null;
    setScanPath(value);
    localStorage.setItem(SCAN_KEY, value);
    setStatus("opening...");
    try {
      const result = await openPath(value);
      if (result.kind === "model" && result.info) {
        applyInfo(result.info);
        setStatus(result.info.ok ? "valid" : "validation failed");
        localStorage.setItem(MODEL_KEY, value);
      } else {
        const found = result.models ?? [];
        setModels(found);
        setStatus(`found ${found.length} model${found.length === 1 ? "" : "s"}`);
      }
      return result;
    } catch (e) {
      setStatus(String(e));
      return null;
    }
  };

  const selectModel = async (path: string) => {
    if (!path) return;
    setStatus("opening...");
    try {
      const result = await openPath(path);
      if (result.kind === "model" && result.info) {
        applyInfo(result.info);
        setStatus(result.info.ok ? "valid" : "validation failed");
        localStorage.setItem(MODEL_KEY, path);
      }
    } catch (e) {
      setStatus(String(e));
    }
  };

  useEffect(() => {
    const savedScan = localStorage.getItem(SCAN_KEY) ?? "";
    const savedModel = localStorage.getItem(MODEL_KEY) ?? "";
    setScanPath(savedScan);
    if (!savedScan) return;
    open(savedScan).then((result) => {
      if (!result || result.kind !== "folder" || !savedModel) return;
      if ((result.models ?? []).some((m) => m.path === savedModel)) selectModel(savedModel);
    });
  }, []);

  const updateForm = (patch: Partial<ModelForm>) => setForm((f) => ({ ...f, ...patch }));

  const load = async () => {
    setLoading(true);
    setStatus("loading...");
    try {
      const result = await loadModel({
        path: form.path,
        maxCtx: form.maxCtx,
        prefillChunk: form.prefillChunk,
        embed: info?.tied ? form.embedLm : form.embed,
        lmHead: info?.tied ? form.embedLm : form.lmHead,
        engram: form.engram,
        expertsVram: form.expertsVram,
        kvRamBudget: Math.round(form.kvRamBudgetMB * 1024 * 1024),
        kvDiskBudget: Math.round(form.kvDiskBudgetMB * 1024 * 1024),
        kvStoreDir: form.kvStoreDir,
        prune: form.prune,
        exportModel: form.exportModel,
        exportDir: form.exportDir,
        mtpEnabled: form.mtpEnabled,
        mtpPath: form.mtpPath,
        mtpQuant: mtpInfo?.ok && mtpInfo.baked ? mtpInfo.quant : form.mtpQuant,
        mtpExport: form.mtpEnabled && form.mtpExport && !(mtpInfo?.ok && mtpInfo.baked),
        mtpExportDir: form.mtpExportDir,
        layers: layers.map((l) => ({ attn: l.attn, ffn: l.ffn })),
      });
      setLoaded(true);
      setStatus(`loaded ${result.info.name} (${result.info.kind})`);
      if (result.engine?.mtp) setSampling((s) => ({ ...s, mtp: true }));
    } catch (e) {
      setStatus(String(e));
    } finally {
      setLoading(false);
    }
  };

  const unload = async () => {
    await unloadModel();
    setLoaded(false);
    setStatus("unloaded");
  };

  const send = async (text: string) => {
    const history: ChatMessage[] = [...messages, { role: "user", content: text }];
    setMessages([...history, { role: "assistant", content: "" }]);
    setStreaming(true);
    setChatStatus("generating...");
    let acc = "";
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const done = await chatStream(
        {
          messages: history,
          system: sampling.system,
          thinking: sampling.thinking,
          sampling: {
            temperature: sampling.enabled ? sampling.temperature : 0,
            repPenalty: sampling.enabled ? sampling.repPenalty : 1,
            penaltyLength: sampling.enabled ? sampling.penaltyLength : 0,
            topK: sampling.enabled ? sampling.topK : 0,
            topP: sampling.enabled ? sampling.topP : 1,
            minP: sampling.enabled ? sampling.minP : 0,
            presencePenalty: sampling.enabled ? sampling.presencePenalty : 0,
            seed: sampling.seed,
            mtp: sampling.mtp,
            mtpK: sampling.mtpK,
          },
          maxNew: sampling.limitMaxNew ? sampling.maxNew : sampling.maxCtx,
        },
        (delta) => {
          acc += delta;
          setMessages([...history, { role: "assistant", content: acc }]);
        },
        controller.signal,
      );
      const decodeRate = done.decodeMs && done.tokens > 1 ? (done.tokens - 1) / (done.decodeMs / 1000) : 0;
      const rate = (decodeRate > 0 ? decodeRate : done.elapsedMs > 0 ? done.tokens / (done.elapsedMs / 1000) : 0).toFixed(1);
      const prefill = done.prefillMs ? ` (prefill ${(done.prefillMs / 1000).toFixed(1)}s)` : "";
      setChatStatus(`${done.tokens} tokens, ${rate} tok/s${prefill}`);
    } catch (e) {
      if ((e as Error)?.name === "AbortError") {
        setChatStatus("stopped");
      } else {
        setChatStatus(String(e));
        setMessages([...history, { role: "assistant", content: `Error: ${e}` }]);
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  };

  const stop = () => {
    abortRef.current?.abort();
  };

  const clearChat = () => {
    setMessages([]);
    setChatStatus("");
  };

  return (
    <div className="app">
      <header>
        <h1>Pumice</h1>
        <nav>
          <button className={tab === "model" ? "active" : ""} onClick={() => setTab("model")}>Model</button>
          <button className={tab === "sampling" ? "active" : ""} onClick={() => setTab("sampling")}>Sampling</button>
          <button className={tab === "chat" ? "active" : ""} onClick={() => setTab("chat")}>Chat</button>
          <button className={tab === "eval" ? "active" : ""} onClick={() => setTab("eval")}>Eval</button>
        </nav>
      </header>
      <main>
        {tab === "model" && (
          <ModelTab
            models={models}
            info={info}
            mtpInfo={mtpInfo}
            layers={layers}
            form={form}
            status={status}
            loading={loading}
            loaded={loaded}
            scanPath={scanPath}
            onScanPath={setScanPath}
            onOpen={open}
            onSelect={selectModel}
            onForm={updateForm}
            onLayers={setLayers}
            onLoad={load}
            onUnload={unload}
          />
        )}
        {tab === "sampling" && (
          <SamplingTab
            state={sampling}
            onChange={(patch) => setSampling((s) => ({ ...s, ...patch }))}
            onReset={() => setSampling((s) => ({ ...DEFAULT_SAMPLING, maxCtx: s.maxCtx }))}
          />
        )}
        {tab === "chat" && (
          <ChatTab
            messages={messages}
            streaming={streaming}
            status={chatStatus}
            thinking={sampling.thinking}
            hideThinking={sampling.hideThinking}
            onOptions={(patch) => setSampling((s) => ({ ...s, ...patch }))}
            onSend={send}
            onStop={stop}
            onClear={clearChat}
          />
        )}
        {tab === "eval" && <ScoreTab loaded={loaded} />}
      </main>
    </div>
  );
}
