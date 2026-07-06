# will-it-fit

**A VRAM budget calculator for LLMs.** Paste a HuggingFace model, pick your GPUs, and find out whether it fits — for inference, LoRA, or full training — plus what it costs to run.

🔗 **Live:** https://farhan0167.github.io/will-it-run/

![will-it-fit screenshot](docs/screenshot.png)

## What it does

- **Reads the real architecture from the Hub.** Enter a model id or URL (e.g. `deepseek-ai/DeepSeek-V3`) and it fetches the exact parameter count from safetensors metadata and the layer/hidden/KV dimensions from `config.json` — including correct GQA/MQA KV-cache sizing and MoE detection. Every field stays editable if you'd rather enter specs by hand or the model is gated.
- **Computes the VRAM breakdown.** Weights, KV cache, optimizer state, gradients, activations, and overhead — for **inference**, **LoRA**, or **full training**, across `fp32 / fp16 / int8 / int4` precision, with context length, batch size, optimizer, gradient dtype, activation recompute, and tensor-parallel degree as knobs. Math follows [EleutherAI's Transformer Math 101](https://blog.eleuther.ai/transformer-math/).
- **Gives a verdict against your hardware.** Add one or more GPUs (curated list of NVIDIA / AMD / Intel / Apple cards, or custom VRAM), set a usable-VRAM fraction, and it tells you **FITS** or **OVER BUDGET** with the exact headroom — plus concrete suggestions (quantize a step down, or how many GPUs to shard across).
- **Estimates cost.** Set a `$/hr` per GPU and hours to run for a total, with per-hour / day / week / month projections.

## Running locally

```bash
npm install
npm run dev
```

In development, HuggingFace requests are routed through a Vite proxy (`/hf` → `huggingface.co`) to avoid CORS and local network blocks. The production build calls the Hub directly.

```bash
npm run build      # outputs to dist/
npm run preview    # serve the production build
```

## Deployment

Every push to `main` builds and deploys to GitHub Pages via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml). The workflow sets the Vite base path to the repo name automatically.

## Tech

React 18 + Vite. No backend — architecture is fetched live from the public HuggingFace Hub API (no login required).

> Estimates, not guarantees. Full-training figures assume mixed precision (2-byte model + fp32 master copy in the optimizer); multi-GPU "fits" assumes the model is sharded across devices.
