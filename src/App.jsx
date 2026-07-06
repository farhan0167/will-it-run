import React, { useState, useMemo, useCallback } from "react";

/*  ────────────────────────────────────────────────────────────────
    WILL-IT-FIT · VRAM budget calculator for LLMs
    Reads architecture live from the HuggingFace Hub (no auth, CORS-open):
      GET /api/models/{id}            → safetensors.total (exact params), gated
      GET /{id}/resolve/main/config.json → layers, hidden, kv heads, head_dim…
    Memory math follows EleutherAI "Transformer Math 101":
      weights   = P · bytes/param
      optimizer = AdamW 12 · 8-bit 6 · SGD 8   (bytes/param)
      gradients = fp16 2 · fp32 4              (bytes/param)
      kv cache  = 2 · L · kvDim · ctx · batch · 2 bytes
      activ.    = s·b·h·L·(10 + 24/t)          [selective recompute]
   ──────────────────────────────────────────────────────────────── */

// In dev, route Hub calls through the Vite proxy (see vite.config.js) so the
// browser hits same-origin — avoids CORS and local browser-level connection
// resets. In a static production build (e.g. GitHub Pages) there is no proxy,
// so call the Hub directly; it sends permissive CORS headers. Override with
// VITE_HF_BASE if you front the Hub with your own proxy.
const HF_BASE =
  import.meta.env.VITE_HF_BASE ??
  (import.meta.env.DEV ? "/hf" : "https://huggingface.co");

const DTYPE = { fp32: 4, bf16: 2, fp16: 2, int8: 1, int4: 0.5 };
const OPT = { adamw: 12, adam8bit: 6, sgd: 8 };
const GB = 1024 ** 3;

const GPUS = [
  { n: "RTX 5090", v: 32, g: "NVIDIA" },
  { n: "RTX 5080", v: 16, g: "NVIDIA" },
  { n: "RTX 5070 Ti", v: 16, g: "NVIDIA" },
  { n: "RTX 4090", v: 24, g: "NVIDIA" },
  { n: "RTX 4080 Super", v: 16, g: "NVIDIA" },
  { n: "RTX 4070 Ti Super", v: 16, g: "NVIDIA" },
  { n: "RTX 3090 / Ti", v: 24, g: "NVIDIA" },
  { n: "RTX 3080 (10G)", v: 10, g: "NVIDIA" },
  { n: "RTX 3060 (12G)", v: 12, g: "NVIDIA" },
  { n: "RTX PRO 6000 Blackwell", v: 96, g: "NVIDIA" },
  { n: "RTX 6000 Ada", v: 48, g: "NVIDIA" },
  { n: "RTX A6000", v: 48, g: "NVIDIA" },
  { n: "L40S", v: 48, g: "NVIDIA" },
  { n: "L4", v: 24, g: "NVIDIA" },
  { n: "A40", v: 48, g: "NVIDIA" },
  { n: "A10", v: 24, g: "NVIDIA" },
  { n: "A100 40GB", v: 40, g: "NVIDIA" },
  { n: "A100 80GB", v: 80, g: "NVIDIA" },
  { n: "H100 PCIe/SXM", v: 80, g: "NVIDIA" },
  { n: "H100 NVL", v: 94, g: "NVIDIA" },
  { n: "H200", v: 141, g: "NVIDIA" },
  { n: "B200", v: 192, g: "NVIDIA" },
  { n: "GB200 (per GPU)", v: 192, g: "NVIDIA" },
  { n: "V100 32GB", v: 32, g: "NVIDIA" },
  { n: "V100 16GB", v: 16, g: "NVIDIA" },
  { n: "T4", v: 16, g: "NVIDIA" },
  { n: "Instinct MI325X", v: 256, g: "AMD" },
  { n: "Instinct MI300X", v: 192, g: "AMD" },
  { n: "Instinct MI250X", v: 128, g: "AMD" },
  { n: "Instinct MI210", v: 64, g: "AMD" },
  { n: "Radeon RX 7900 XTX", v: 24, g: "AMD" },
  { n: "Gaudi 3", v: 128, g: "Intel" },
  { n: "Arc A770", v: 16, g: "Intel" },
  { n: "Mac Studio M3 Ultra 512G", v: 512, g: "Apple", u: true },
  { n: "Mac Studio M2 Ultra 192G", v: 192, g: "Apple", u: true },
  { n: "MacBook Pro M4 Max 128G", v: 128, g: "Apple", u: true },
  { n: "MacBook Pro M4 Pro 48G", v: 48, g: "Apple", u: true },
];

const EXAMPLES = [
  "meta-llama/Llama-3.1-8B-Instruct",
  "Qwen/Qwen2.5-7B-Instruct",
  "mistralai/Mistral-7B-Instruct-v0.3",
  "deepseek-ai/DeepSeek-V3",
];

const SEG = {
  weights: "#38bdaa", kv: "#7cc4ff", optimizer: "#f0b429",
  gradients: "#c084fc", activations: "#f97362", overhead: "#5b6672",
};
const SEG_LABEL = {
  weights: "Weights", kv: "KV cache", optimizer: "Optimizer",
  gradients: "Gradients", activations: "Activations", overhead: "Overhead",
};

const fmt = (gb) => (gb >= 100 ? gb.toFixed(0) : gb >= 10 ? gb.toFixed(1) : gb.toFixed(2));

// pull "org/name" out of a URL or raw id
function parseId(s) {
  if (!s) return "";
  let t = s.trim().replace(/^https?:\/\/(www\.)?huggingface\.co\//i, "").replace(/^\/+/, "");
  const parts = t.split(/[?#]/)[0].split("/").filter(Boolean);
  if (parts.length >= 2) return parts[0] + "/" + parts[1];
  return parts.join("/");
}

export default function App() {
  // ── architecture (editable; filled by HF fetch) ──
  const [arch, setArch] = useState({ p: 8.03, L: 32, h: 4096, kv: 1024 });
  const [meta, setMeta] = useState({
    name: "Llama-3.1-8B", gated: false, moe: false, maxCtx: 131072,
    experts: null, paramSrc: "manual",
  });
  const [hfInput, setHfInput] = useState("meta-llama/Llama-3.1-8B-Instruct");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  // ── precision + workload ──
  const [wtype, setWtype] = useState("fp16");
  const [mode, setMode] = useState("inference");
  const [ctx, setCtx] = useState(4096);
  const [batch, setBatch] = useState(1);
  const [opt, setOpt] = useState("adamw");
  const [gtype, setGtype] = useState("fp16");
  const [recompute, setRecompute] = useState("selective");
  const [tp, setTp] = useState(1);

  // ── gpus ──
  const [rows, setRows] = useState([{ name: "RTX 4090", vram: 24, qty: 1, unified: false, price: 0.69 }]);
  const [usableFrac, setUsableFrac] = useState(90);

  // ── cost ──
  const [hours, setHours] = useState(1);

  // ── HF fetch ──
  const fetchModel = useCallback(async (raw) => {
    const id = parseId(raw);
    if (!id) { setErr("Enter a model id like Qwen/Qwen2.5-7B-Instruct"); return; }
    setBusy(true); setErr("");
    try {
      // 1) metadata → exact param count + gated flag
      let params = null, gated = false, apiCfg = null;
      const rMeta = await fetch(`${HF_BASE}/api/models/${id}`);
      if (rMeta.status === 404) throw new Error("Model not found — check the id.");
      if (rMeta.ok) {
        const j = await rMeta.json();
        gated = j.gated && j.gated !== false;
        apiCfg = j.config || null;
        if (j.safetensors && j.safetensors.total) params = j.safetensors.total;
      }
      // 2) config.json → architecture
      let cfg = null;
      try {
        const rCfg = await fetch(`${HF_BASE}/${id}/resolve/main/config.json`);
        if (rCfg.ok) cfg = await rCfg.json();
      } catch { /* gated/private files 401 — fall through */ }
      if (!cfg) cfg = apiCfg;
      if (!cfg) {
        // last resort: estimate params from the name (e.g. "…-7B…")
        const mm = id.match(/(\d+(?:\.\d+)?)\s*[bB](?![a-z])/);
        if (params == null && mm) params = parseFloat(mm[1]) * 1e9;
        if (params == null) throw new Error(
          gated ? "Gated model — config not public. Enter specs manually below."
                : "Couldn't read this model's config. Enter specs manually below."
        );
        setArch((a) => ({ ...a, p: +(params / 1e9).toFixed(2) }));
        setMeta({ name: id.split("/").pop(), gated, moe: false, maxCtx: null, experts: null, paramSrc: "name-estimate" });
        setErr(gated ? "Gated model: got param count but not full architecture — check the fields below." : "");
        return;
      }
      // handle multimodal nesting
      const t = cfg.text_config || cfg.llm_config || {};
      const pick = (k) => (t[k] !== undefined ? t[k] : cfg[k]);
      const L = pick("num_hidden_layers");
      const h = pick("hidden_size");
      const nHead = pick("num_attention_heads");
      const nKv = pick("num_key_value_heads") ?? nHead;
      const headDim = pick("head_dim") ?? (h && nHead ? Math.round(h / nHead) : null);
      const kvDim = nKv && headDim ? nKv * headDim : h;
      const maxCtx = pick("max_position_embeddings") ?? null;
      const nExp = pick("num_local_experts") ?? pick("num_experts") ?? null;
      const isMoe = !!(nExp && nExp > 1);

      // param count fallback if safetensors metadata was absent
      if (params == null) {
        const mm = id.match(/(\d+(?:\.\d+)?)\s*[bB](?![a-z])/);
        if (mm) params = parseFloat(mm[1]) * 1e9;
      }

      setArch((a) => ({
        p: params != null ? +(params / 1e9).toFixed(2) : a.p,
        L: L ?? a.L, h: h ?? a.h, kv: kvDim ?? a.kv,
      }));
      setMeta({
        name: id.split("/").pop(),
        gated, moe: isMoe, maxCtx,
        experts: isMoe ? { total: nExp, active: pick("num_experts_per_tok") ?? null } : null,
        paramSrc: params != null ? "safetensors" : "name-estimate",
      });
      if (maxCtx) setCtx((c) => Math.min(c, maxCtx));
    } catch (e) {
      const msg = String((e && e.message) || e);
      if (/Failed to fetch|NetworkError|Load failed/i.test(msg))
        setErr("Couldn't reach the Hub — the network may be blocking external requests. Enter specs manually below.");
      else setErr(msg);
    } finally {
      setBusy(false);
    }
  }, []);

  const P = arch.p * 1e9;

  // ── memory model (bytes) ──
  const calc = useMemo(() => {
    const wb = DTYPE[wtype];
    const weights = P * wb;
    const kv = 2 * arch.L * arch.kv * ctx * batch * 2;
    const s = ctx, b = batch, h = arch.h, L = arch.L, t = Math.max(1, tp);
    const activations = recompute === "full"
      ? 2 * s * b * h * L
      : s * b * h * L * (recompute === "selective"
          ? 10 + 24 / t
          : 10 + 24 / t + 5 * (h / 128) * s / (h * t));

    const segs = {};
    if (mode === "inference") {
      segs.weights = weights; segs.kv = kv; segs.overhead = weights * 0.1;
    } else if (mode === "lora") {
      const adapter = 0.02;
      segs.weights = weights;
      segs.optimizer = P * adapter * OPT[opt];
      segs.gradients = P * adapter * DTYPE[gtype];
      segs.activations = activations;
      segs.overhead = weights * 0.05;
    } else {
      segs.weights = P * 2;
      segs.optimizer = P * OPT[opt];
      segs.gradients = P * DTYPE[gtype];
      segs.activations = activations;
      segs.overhead = P * 2 * 0.05;
    }
    const totalB = Object.values(segs).reduce((a, x) => a + x, 0);
    const segGB = Object.fromEntries(Object.entries(segs).map(([k, v]) => [k, v / GB]));
    return { segGB, totalGB: totalB / GB };
  }, [P, arch, wtype, mode, ctx, batch, opt, gtype, recompute, tp]);

  // ── capacity / verdict ──
  const rawVram = rows.reduce((a, r) => a + r.vram * r.qty, 0);
  const anyUnified = rows.some((r) => r.unified);
  const eff = usableFrac / 100;
  const usableGB = rawVram * eff;
  const required = calc.totalGB;
  const fits = required <= usableGB && rawVram > 0;
  const headroom = usableGB - required;
  const primary = rows[0];
  const gpusNeeded = primary && primary.vram > 0 ? Math.ceil(required / (primary.vram * eff)) : null;
  const nextPrecision = { fp32: "bf16", bf16: "int8", fp16: "int8", int8: "int4", int4: null }[wtype];
  const scaleMax = Math.max(required, usableGB) * 1.06 || 1;

  // ── cost ──
  const costPerHour = rows.reduce((a, r) => a + (r.price || 0) * r.qty, 0);
  const totalGpus = rows.reduce((a, r) => a + r.qty, 0);
  const totalCost = costPerHour * Math.max(0, hours);

  const updateRow = (i, patch) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const pickGpu = (i, name) => {
    const g = GPUS.find((x) => x.n === name);
    if (g) updateRow(i, { name: g.n, vram: g.v, unified: !!g.u });
    else updateRow(i, { name });
  };

  return (
    <div style={{ minHeight: "100vh", background: "#0f1216", color: "#e6ebef", fontFamily: "ui-sans-serif, system-ui, sans-serif" }}>
      <style>{`
        * { box-sizing: border-box; }
        .mono { font-family: ui-monospace, "SFMono-Regular", Menlo, monospace; }
        .eyebrow { font-family: ui-monospace, monospace; font-size: 10px; letter-spacing: .18em; text-transform: uppercase; color: #8a97a6; }
        .panel { background: #171b21; border: 1px solid #2b333d; border-radius: 10px; }
        .field { width: 100%; background: #0f1216; border: 1px solid #2b333d; color: #e6ebef; border-radius: 7px; padding: 8px 10px; font-size: 13px; font-family: ui-monospace, monospace; outline: none; }
        .field:focus { border-color: #38bdaa; }
        select.field { appearance: none; cursor: pointer; }
        .seg-btn { flex: 1; padding: 7px 4px; font-size: 12px; text-align: center; cursor: pointer; border: 1px solid #2b333d; background: #0f1216; color: #8a97a6; }
        .seg-btn.on { background: #1e242c; color: #e6ebef; border-color: #38bdaa; }
        .lbl { font-size: 11px; color: #8a97a6; margin-bottom: 5px; display: block; }
        .chip { font-family: ui-monospace, monospace; font-size: 10px; padding: 2px 8px; border-radius: 20px; border: 1px solid #2b333d; color: #9fb0bf; background:#0f1216; }
        a.tpu { color: #7cc4ff; text-decoration: none; font-size: 11px; }
        a.tpu:hover { text-decoration: underline; }
        button.go { background:#38bdaa; border:none; color:#07110f; font-weight:600; border-radius:7px; padding:8px 14px; cursor:pointer; font-size:13px; }
        button.go:disabled { opacity:.5; cursor:wait; }
        button.ghost { background: transparent; border: 1px dashed #2b333d; color: #8a97a6; border-radius: 7px; padding: 8px; cursor: pointer; font-size: 12px; width: 100%; }
        button.ghost:hover { border-color: #38bdaa; color: #e6ebef; }
        button.ex { background:transparent; border:1px solid #2b333d; color:#8a97a6; border-radius:20px; padding:3px 10px; cursor:pointer; font-size:11px; font-family:ui-monospace,monospace; }
        button.ex:hover { border-color:#38bdaa; color:#e6ebef; }
        button.x { background: transparent; border: none; color: #5b6672; cursor: pointer; font-size: 16px; }
        button.x:hover { color: #f97362; }
        @media (max-width: 820px){ .grid2 { grid-template-columns: 1fr !important; } }
      `}</style>

      <div style={{ maxWidth: 1080, margin: "0 auto", padding: "28px 20px 60px" }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap", marginBottom: 4 }}>
          <h1 className="mono" style={{ margin: 0, fontSize: 26, letterSpacing: "-0.02em", fontWeight: 600 }}>will&#8209;it&#8209;fit</h1>
          <span className="eyebrow" style={{ paddingBottom: 2 }}>vram budget · reads any huggingface model</span>
        </div>
        <p style={{ color: "#8a97a6", fontSize: 13, marginTop: 6, marginBottom: 24, maxWidth: 640 }}>
          Paste a HuggingFace model and it pulls the real architecture from the Hub —
          exact params from safetensors, correct GQA/MQA KV-cache math. Math follows
          EleutherAI&rsquo;s Transformer&nbsp;Math&nbsp;101.
        </p>

        <div className="grid2" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          {/* LEFT: model + workload */}
          <div className="panel" style={{ padding: 18 }}>
            <div className="eyebrow" style={{ marginBottom: 12 }}>01 · model</div>

            <label className="lbl">HuggingFace model id or URL</label>
            <div style={{ display: "flex", gap: 8, marginBottom: 10 }}>
              <input className="field" value={hfInput} placeholder="org/model-name"
                onChange={(e) => setHfInput(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && fetchModel(hfInput)} />
              <button className="go" disabled={busy} onClick={() => fetchModel(hfInput)}>
                {busy ? "…" : "Fetch"}
              </button>
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 12 }}>
              {EXAMPLES.map((ex) => (
                <button key={ex} className="ex" onClick={() => { setHfInput(ex); fetchModel(ex); }}>
                  {ex.split("/").pop()}
                </button>
              ))}
            </div>

            {err && (
              <div style={{ fontSize: 12, color: "#f0b429", background: "#1e1a12", border: "1px solid #4a3d1a", borderRadius: 7, padding: "8px 10px", marginBottom: 12 }}>
                {err}
              </div>
            )}

            {/* detected meta */}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", marginBottom: 12 }}>
              <span className="mono" style={{ fontSize: 13, color: "#e6ebef" }}>{meta.name}</span>
              <span className="chip">{arch.p}B params</span>
              <span className="chip" style={{ color: meta.paramSrc === "safetensors" ? "#4ade80" : "#f0b429" }}>
                {meta.paramSrc === "safetensors" ? "✓ safetensors" : meta.paramSrc === "name-estimate" ? "≈ from name" : "manual"}
              </span>
              {meta.gated && <span className="chip" style={{ color: "#f97362" }}>gated</span>}
              {meta.moe && <span className="chip" style={{ color: "#c084fc" }}>MoE{meta.experts?.total ? ` ${meta.experts.total}E` : ""}</span>}
              {meta.maxCtx && <span className="chip">native ctx {meta.maxCtx >= 1000 ? (meta.maxCtx / 1024).toFixed(0) + "K" : meta.maxCtx}</span>}
            </div>

            {/* editable arch */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 8, marginBottom: 16 }}>
              {[["p", "Params B"], ["L", "Layers"], ["h", "Hidden"], ["kv", "KV dim"]].map(([k, l]) => (
                <div key={k}>
                  <label className="lbl">{l}</label>
                  <input className="field" type="number" value={arch[k]}
                    onChange={(e) => setArch({ ...arch, [k]: Number(e.target.value) })} />
                </div>
              ))}
            </div>

            <label className="lbl">Weight precision</label>
            <div style={{ display: "flex", borderRadius: 7, overflow: "hidden", marginBottom: 16 }}>
              {["fp32", "fp16", "int8", "int4"].map((tt, i, a) => (
                <div key={tt} className={"seg-btn mono" + (wtype === tt ? " on" : "")}
                  style={{ borderRight: i < a.length - 1 ? "none" : undefined }}
                  onClick={() => setWtype(tt)}>{tt}</div>
              ))}
            </div>

            <div className="eyebrow" style={{ marginBottom: 12 }}>02 · workload</div>
            <div style={{ display: "flex", borderRadius: 7, overflow: "hidden", marginBottom: 14 }}>
              {[["inference", "Inference"], ["lora", "LoRA"], ["full", "Full train"]].map(([tt, l], i, a) => (
                <div key={tt} className={"seg-btn" + (mode === tt ? " on" : "")}
                  style={{ borderRight: i < a.length - 1 ? "none" : undefined }}
                  onClick={() => setMode(tt)}>{l}</div>
              ))}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <div>
                <label className="lbl">Context length (tokens)</label>
                <input className="field" type="number" value={ctx} onChange={(e) => setCtx(Number(e.target.value))} />
              </div>
              <div>
                <label className="lbl">Batch size</label>
                <input className="field" type="number" value={batch} onChange={(e) => setBatch(Number(e.target.value))} />
              </div>
            </div>

            {mode !== "inference" && (
              <div style={{ marginTop: 12, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <label className="lbl">Optimizer</label>
                  <select className="field" value={opt} onChange={(e) => setOpt(e.target.value)}>
                    <option value="adamw">AdamW (12 B/p)</option>
                    <option value="adam8bit">8-bit Adam (6)</option>
                    <option value="sgd">SGD+momentum (8)</option>
                  </select>
                </div>
                <div>
                  <label className="lbl">Gradients</label>
                  <select className="field" value={gtype} onChange={(e) => setGtype(e.target.value)}>
                    <option value="fp16">fp16 (2 B/p)</option>
                    <option value="fp32">fp32 (4 B/p)</option>
                  </select>
                </div>
                <div>
                  <label className="lbl">Activation recompute</label>
                  <select className="field" value={recompute} onChange={(e) => setRecompute(e.target.value)}>
                    <option value="none">None (max mem)</option>
                    <option value="selective">Selective</option>
                    <option value="full">Full (min mem)</option>
                  </select>
                </div>
                <div>
                  <label className="lbl">Tensor-parallel (t)</label>
                  <input className="field" type="number" min={1} value={tp} onChange={(e) => setTp(Number(e.target.value))} />
                </div>
              </div>
            )}
            {meta.moe && (
              <p style={{ fontSize: 11, color: "#c084fc", marginTop: 12, marginBottom: 0 }}>
                MoE: all {meta.experts?.total || ""} experts stay resident in VRAM (weights use total params);
                only {meta.experts?.active || "a few"} activate per token, so compute is lower than the weight footprint implies.
              </p>
            )}
          </div>

          {/* RIGHT: hardware */}
          <div className="panel" style={{ padding: 18 }}>
            <div className="eyebrow" style={{ marginBottom: 14 }}>03 · hardware</div>
            {rows.map((r, i) => {
              const known = GPUS.some((g) => g.n === r.name);
              return (
                <div key={i} style={{ background: "#0f1216", border: "1px solid #2b333d", borderRadius: 8, padding: 10, marginBottom: 10 }}>
                  <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 8 }}>
                    <select className="field" value={known ? r.name : "__custom"} onChange={(e) => {
                      if (e.target.value === "__custom") updateRow(i, { name: "" });
                      else pickGpu(i, e.target.value);
                    }} style={{ flex: 1 }}>
                      {["NVIDIA", "AMD", "Intel", "Apple"].map((brand) => (
                        <optgroup key={brand} label={brand}>
                          {GPUS.filter((g) => g.g === brand).map((g) => (
                            <option key={g.n} value={g.n}>{g.n} · {g.v}GB</option>
                          ))}
                        </optgroup>
                      ))}
                      <option value="__custom">Custom / other…</option>
                    </select>
                    {rows.length > 1 && <button className="x" onClick={() => setRows(rows.filter((_, j) => j !== i))}>×</button>}
                  </div>
                  <div style={{ display: "flex", gap: 8, alignItems: "flex-end" }}>
                    {!known && (
                      <div style={{ flex: 1 }}>
                        <label className="lbl">Name</label>
                        <input className="field" placeholder="e.g. RTX 5060 Ti" value={r.name}
                          onChange={(e) => updateRow(i, { name: e.target.value })} />
                      </div>
                    )}
                    <div style={{ width: known ? "auto" : 90, flex: known ? 1 : "none" }}>
                      <label className="lbl">VRAM (GB)</label>
                      <input className="field" type="number" value={r.vram} onChange={(e) => updateRow(i, { vram: Number(e.target.value) })} />
                    </div>
                    <div style={{ width: 66 }}>
                      <label className="lbl">Qty ×</label>
                      <input className="field" type="number" min={1} value={r.qty}
                        onChange={(e) => updateRow(i, { qty: Math.max(1, Number(e.target.value)) })} />
                    </div>
                    <div style={{ width: 88 }}>
                      <label className="lbl">$/hr ea.</label>
                      <input className="field" type="number" min={0} step={0.01} value={r.price ?? 0}
                        onChange={(e) => updateRow(i, { price: Math.max(0, Number(e.target.value)) })} />
                    </div>
                  </div>
                  <div style={{ marginTop: 7 }}>
                    <a className="tpu" href={`https://www.techpowerup.com/gpu-specs/?q=${encodeURIComponent(r.name || "")}`} target="_blank" rel="noreferrer">
                      look up specs on TechPowerUp ↗
                    </a>
                  </div>
                </div>
              );
            })}
            <button className="ghost" onClick={() => setRows([...rows, { name: "RTX 4090", vram: 24, qty: 1, unified: false, price: 0.69 }])}>
              + add another GPU
            </button>
            <div style={{ marginTop: 16 }}>
              <label className="lbl">Usable VRAM fraction — {usableFrac}%
                {anyUnified && <span style={{ color: "#f0b429" }}> · unified memory shared w/ OS</span>}
              </label>
              <input type="range" min={50} max={98} value={usableFrac}
                onChange={(e) => setUsableFrac(Number(e.target.value))} style={{ width: "100%", accentColor: "#38bdaa" }} />
              <p style={{ fontSize: 11, color: "#5b6672", margin: "4px 0 0" }}>
                CUDA context, framework buffers, fragmentation. Drop toward 75% for multi-GPU or Apple unified memory.
              </p>
            </div>
          </div>
        </div>

        {/* VERDICT + GAUGE */}
        <div className="panel" style={{ padding: 20, marginTop: 16, borderColor: rawVram === 0 ? "#2b333d" : fits ? "#2f6b4f" : "#7a3535" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: 8 }}>
            <div>
              <span className="eyebrow">verdict</span>
              <div style={{ display: "flex", alignItems: "baseline", gap: 12, marginTop: 4 }}>
                <span className="mono" style={{ fontSize: 30, fontWeight: 700, color: rawVram === 0 ? "#5b6672" : fits ? "#4ade80" : "#f97362" }}>
                  {rawVram === 0 ? "—" : fits ? "FITS" : "OVER BUDGET"}
                </span>
                {rawVram > 0 && (
                  <span className="mono" style={{ fontSize: 14, color: "#8a97a6" }}>
                    {fits ? `${fmt(headroom)} GB to spare` : `short by ${fmt(-headroom)} GB`}
                  </span>
                )}
              </div>
            </div>
            <div style={{ textAlign: "right" }}>
              <div className="mono" style={{ fontSize: 22, fontWeight: 700 }}>{fmt(required)} <span style={{ fontSize: 13, color: "#8a97a6" }}>GB req.</span></div>
              <div className="mono" style={{ fontSize: 13, color: "#8a97a6" }}>of {fmt(usableGB)} usable ({rawVram} GB raw)</div>
            </div>
          </div>

          <div style={{ marginTop: 18, position: "relative" }}>
            <div style={{ display: "flex", height: 34, borderRadius: 7, overflow: "hidden", background: "#0f1216", border: "1px solid #2b333d" }}>
              {Object.entries(calc.segGB).filter(([, v]) => v > 0).map(([k, v]) => (
                <div key={k} title={`${SEG_LABEL[k]}: ${fmt(v)} GB`}
                  style={{ width: `${(v / scaleMax) * 100}%`, background: SEG[k], borderRight: "1px solid rgba(15,18,22,.55)" }} />
              ))}
            </div>
            {rawVram > 0 && (
              <div style={{ position: "absolute", top: -6, bottom: -6, left: `${Math.min(100, (usableGB / scaleMax) * 100)}%`, width: 2, background: "#e6ebef" }}>
                <div className="mono" style={{ position: "absolute", top: -16, left: 4, fontSize: 10, color: "#e6ebef", whiteSpace: "nowrap" }}>
                  capacity {fmt(usableGB)}GB
                </div>
              </div>
            )}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 14, marginTop: 22 }}>
            {Object.entries(calc.segGB).filter(([, v]) => v > 0).map(([k, v]) => (
              <div key={k} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span style={{ width: 10, height: 10, borderRadius: 2, background: SEG[k], display: "inline-block" }} />
                <span style={{ fontSize: 12, color: "#8a97a6" }}>{SEG_LABEL[k]}</span>
                <span className="mono" style={{ fontSize: 12 }}>{fmt(v)}GB</span>
              </div>
            ))}
          </div>

          {rawVram > 0 && !fits && (
            <div style={{ marginTop: 18, borderTop: "1px solid #2b333d", paddingTop: 14, display: "flex", flexDirection: "column", gap: 6 }}>
              <span className="eyebrow">to make it fit</span>
              {nextPrecision && (
                <div style={{ fontSize: 13, color: "#cbd3db" }}>
                  → Quantize weights to <b className="mono" style={{ color: "#38bdaa" }}>{nextPrecision}</b> to shrink weight memory.
                </div>
              )}
              {primary && gpusNeeded && (
                <div style={{ fontSize: 13, color: "#cbd3db" }}>
                  → Or scale out: about <b className="mono" style={{ color: "#38bdaa" }}>{gpusNeeded}×</b> {primary.name || "that GPU"} ({primary.vram}GB), sharded via tensor/pipeline parallelism.
                </div>
              )}
              {mode === "full" && (
                <div style={{ fontSize: 13, color: "#cbd3db" }}>
                  → Or shard optimizer + gradients with ZeRO / FSDP ({fmt((calc.segGB.optimizer || 0) + (calc.segGB.gradients || 0))}GB) across GPUs.
                </div>
              )}
            </div>
          )}
        </div>

        {/* COST */}
        <div className="panel" style={{ padding: 20, marginTop: 16 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 16 }}>
            <div style={{ maxWidth: 360 }}>
              <div className="eyebrow" style={{ marginBottom: 10 }}>04 · cost</div>
              <label className="lbl">Hours to run</label>
              <input className="field" type="number" min={0} step={1} value={hours}
                onChange={(e) => setHours(Math.max(0, Number(e.target.value)))} style={{ maxWidth: 160 }} />
              <p style={{ fontSize: 11, color: "#5b6672", margin: "8px 0 0", lineHeight: 1.6 }}>
                Price per GPU-hour is set per row in the hardware panel above. Setup rate ={" "}
                <span className="mono" style={{ color: "#9fb0bf" }}>Σ ($/hr × qty)</span> over {totalGpus} GPU{totalGpus === 1 ? "" : "s"}.
              </p>
            </div>

            <div style={{ textAlign: "right", minWidth: 200 }}>
              <span className="eyebrow">estimated total</span>
              <div className="mono" style={{ fontSize: 30, fontWeight: 700, color: "#38bdaa", marginTop: 4 }}>
                ${totalCost >= 1000 ? totalCost.toLocaleString(undefined, { maximumFractionDigits: 0 }) : totalCost.toFixed(2)}
              </div>
              <div className="mono" style={{ fontSize: 13, color: "#8a97a6" }}>
                ${costPerHour.toFixed(2)}/hr × {hours} hr{hours === 1 ? "" : "s"}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 22, marginTop: 20, borderTop: "1px solid #2b333d", paddingTop: 16 }}>
            {[["per hour", costPerHour], ["per day (24h)", costPerHour * 24], ["per week", costPerHour * 24 * 7], ["per month (730h)", costPerHour * 730]].map(([lbl, v]) => (
              <div key={lbl}>
                <div style={{ fontSize: 11, color: "#8a97a6", marginBottom: 3 }}>{lbl}</div>
                <div className="mono" style={{ fontSize: 15, fontWeight: 600 }}>
                  ${v >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 }) : v.toFixed(2)}
                </div>
              </div>
            ))}
          </div>
        </div>

        <p style={{ fontSize: 11, color: "#5b6672", marginTop: 16, lineHeight: 1.6 }}>
          Architecture is fetched live from the public HuggingFace Hub API (no login). Gated models return a param count
          but not always full config — fill the fields in manually if so. Estimates, not guarantees: full-training assumes
          mixed precision (2-byte model + fp32 master copy in optimizer). Multi-GPU &ldquo;fits&rdquo; assumes the model is sharded
          (tensor/pipeline parallel) so aggregate VRAM is usable. Math follows{" "}
          <a className="tpu" href="https://blog.eleuther.ai/transformer-math/" target="_blank" rel="noreferrer">EleutherAI Transformer Math 101 ↗</a>.
        </p>
      </div>
    </div>
  );
}
