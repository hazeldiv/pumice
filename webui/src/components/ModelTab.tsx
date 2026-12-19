import { useState } from "react";
import { QUANTS, type LayerRow, type MtpProbeInfo, type ProbeInfo, type Quant } from "../../server/types";
import type { ModelEntry } from "../api";
import { NumberInput } from "./NumberInput";
import { QuantEditor } from "./QuantEditor";

export interface ModelForm {
  path: string;
  maxCtx: number;
  prefillChunk: number;
  embed: Quant;
  lmHead: Quant;
  embedLm: Quant;
  engram: Quant;
  expertsVram: number;
  kvRamBudgetMB: number;
  kvDiskBudgetMB: number;
  kvStoreDir: string;
  prune: boolean;
  exportModel: boolean;
  exportDir: string;
  mtpEnabled: boolean;
  mtpPath: string;
  mtpQuant: Quant;
  mtpExport: boolean;
  mtpExportDir: string;
}

interface Props {
  models: ModelEntry[];
  info: ProbeInfo | null;
  mtpInfo: MtpProbeInfo | null;
  layers: LayerRow[];
  form: ModelForm;
  status: string;
  loading: boolean;
  loaded: boolean;
  scanPath: string;
  onScanPath: (value: string) => void;
  onOpen: (target: string) => void;
  onSelect: (path: string) => void;
  onForm: (patch: Partial<ModelForm>) => void;
  onLayers: (layers: LayerRow[]) => void;
  onLoad: () => void;
  onUnload: () => void;
}

export function ModelTab(props: Props) {
  const { models, info, mtpInfo, layers, form, status, loading, loaded } = props;
  const [quantOpen, setQuantOpen] = useState(false);
  const locked = info?.kind === "pumice";
  const mtpLocked = Boolean(mtpInfo?.ok && mtpInfo.baked);
  const tied = Boolean(info?.tied);
  const isMoe = (info?.experts ?? 0) > 0;

  return (
    <div className="model">
      <div className="row">
        <input className="grow" type="text" placeholder="models folder or model path" value={props.scanPath}
          onChange={(e) => props.onScanPath(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") props.onOpen(props.scanPath); }} />
        <button className="secondary" onClick={() => props.onOpen(props.scanPath)}>Scan</button>
      </div>
      {models.length > 0 && (
        <div className="row">
          <select value={form.path} onChange={(e) => props.onSelect(e.target.value)}>
            <option value="">select model...</option>
            {models.map((m) => (
              <option key={m.path} value={m.path}>{m.label}</option>
            ))}
          </select>
        </div>
      )}

      {info && (
        <div className={info.ok ? "note ok" : "note error"}>
          <b>{info.kind}</b>
          {info.ok ? ` — ${info.layers} layers` : ""}
          {info.arch ? ` — ${info.arch}` : ""}
          {info.hasEngram ? " — engram" : ""}
          {info.errors.length > 0 && <div>{info.errors.join("; ")}</div>}
          {info.warnings.length > 0 && <div className="muted">{info.warnings.join("; ")}</div>}
        </div>
      )}

      <details className="accordion" open={quantOpen} onToggle={(e) => setQuantOpen((e.target as HTMLDetailsElement).open)}>
        <summary>Quantization</summary>
        <QuantEditor layers={layers} locked={locked} onChange={props.onLayers} />
      </details>

      <details className="accordion">
        <summary>MTP</summary>
        <div className="grid">
          <label className="check">
            <input type="checkbox" checked={form.mtpEnabled}
              onChange={(e) => props.onForm({ mtpEnabled: e.target.checked })} />
            Enable MTP
          </label>
          <label className="field">
            MTP GGUF / PUMICE
            <input type="text" value={form.mtpPath} placeholder="model/mtp-*.gguf or exported/mtp-*.pumice"
              onChange={(e) => props.onForm({ mtpPath: e.target.value })} />
          </label>
          <label className="field">
            MTP quant
            <select value={form.mtpQuant} disabled={mtpLocked}
              onChange={(e) => props.onForm({ mtpQuant: e.target.value as Quant })}>
              {QUANTS.map((q) => <option key={q} value={q}>{q.toUpperCase()}</option>)}
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={form.mtpExport && !mtpLocked}
              disabled={!form.mtpEnabled || mtpLocked}
              onChange={(e) => props.onForm({ mtpExport: e.target.checked })} />
            Export MTP PUMICE
          </label>
          <label className="field">
            MTP export dir
            <input type="text" value={form.mtpExportDir} placeholder={form.exportDir || "exported"}
              onChange={(e) => props.onForm({ mtpExportDir: e.target.value })} />
          </label>
          {form.mtpPath.trim() && mtpInfo && !mtpInfo.ok && (
            <div className="note error">{mtpInfo.errors.join("; ") || "invalid MTP sidecar"}</div>
          )}
          {mtpInfo?.ok && (
            <div className="note ok">
              {mtpInfo.kind === "pumice"
                ? `PUMICE MTP sidecar, quant ${mtpInfo.quant.toUpperCase()} (baked)`
                : "GGUF MTP sidecar"}
            </div>
          )}
        </div>
      </details>

      <div className="grid">
        <label className="field">
          Max context
          <NumberInput value={form.maxCtx} min={1024} max={info?.maxPos ?? 32768} integer
            onChange={(v) => props.onForm({ maxCtx: v })} />
        </label>
        <label className="field">
          Prefill chunk
          <NumberInput value={form.prefillChunk} min={16} integer
            onChange={(v) => props.onForm({ prefillChunk: v })} />
        </label>
        {tied ? (
          <label className="field">
            Embed/LM head quant
            <select value={form.embedLm} disabled={locked}
              onChange={(e) => props.onForm({ embedLm: e.target.value as Quant })}>
              {QUANTS.map((q) => <option key={q} value={q}>{q.toUpperCase()}</option>)}
            </select>
          </label>
        ) : (
          <>
            <label className="field">
              Embed quant
              <select value={form.embed} disabled={locked}
                onChange={(e) => props.onForm({ embed: e.target.value as Quant })}>
                {QUANTS.map((q) => <option key={q} value={q}>{q.toUpperCase()}</option>)}
              </select>
            </label>
            <label className="field">
              LM head quant
              <select value={form.lmHead} disabled={locked}
                onChange={(e) => props.onForm({ lmHead: e.target.value as Quant })}>
                {QUANTS.map((q) => <option key={q} value={q}>{q.toUpperCase()}</option>)}
              </select>
            </label>
          </>
        )}
        {info?.hasEngram && (
          <label className="field">
            Engram quant (disk)
            <select value={form.engram} disabled={locked}
              onChange={(e) => props.onForm({ engram: e.target.value as Quant })}>
              {QUANTS.map((q) => <option key={q} value={q}>{q.toUpperCase()}</option>)}
            </select>
          </label>
        )}
        {isMoe && (
          <label className="field">
            Experts in VRAM
            <NumberInput value={form.expertsVram} min={1} max={info?.experts ?? 0} integer
              onChange={(v) => props.onForm({ expertsVram: v })} />
          </label>
        )}
        <label className="field">
          KV cache RAM (MB)
          <NumberInput value={form.kvRamBudgetMB} min={8} integer
            onChange={(v) => props.onForm({ kvRamBudgetMB: v })} />
        </label>
        <label className="field">
          KV cache disk (MB)
          <NumberInput value={form.kvDiskBudgetMB} min={0} integer
            onChange={(v) => props.onForm({ kvDiskBudgetMB: v })} />
        </label>
        <label className="field">
          KV store dir
          <input type="text" value={form.kvStoreDir}
            onChange={(e) => props.onForm({ kvStoreDir: e.target.value })} />
        </label>
      </div>

      <div className="row">
        <label className="check">
          <input type="checkbox" checked={form.prune} disabled={info?.kind === "pumice"}
            onChange={(e) => props.onForm({ prune: e.target.checked })} />
          Prune vocab
        </label>
        <label className="check">
          <input type="checkbox" checked={form.exportModel}
            onChange={(e) => props.onForm({ exportModel: e.target.checked })} />
          Export PUMICE
        </label>
        <input className="grow" type="text" placeholder="export dir" value={form.exportDir}
          onChange={(e) => props.onForm({ exportDir: e.target.value })} />
      </div>

      <div className="row">
        <button onClick={props.onLoad} disabled={loading || !form.path}>
          {loading ? "Loading..." : "Load / Export PUMICE"}
        </button>
        {loaded && <button className="secondary" onClick={props.onUnload}>Unload</button>}
        {loaded && <span className="note ok">loaded</span>}
      </div>
      <div className="status">{status}</div>
    </div>
  );
}
