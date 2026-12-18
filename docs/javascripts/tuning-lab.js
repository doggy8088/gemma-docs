/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* Tuning Lab -- interactive workbench mounted inside overrides/tuning-lab.html.
 *
 * Works alongside docs/javascripts/llm-ascii-shell.js:
 * - llm-ascii-shell.js owns the full-viewport ASCII canvas, stage rail (00 Overview .. 05 GRPO),
 *   keyboard navigation, hash routing, and the bottom reading terminal (.llm-terminal).
 * - tuning-lab.js owns the shared interactive workbench (#lab-workbench), moving it into the
 *   active stage panel's [data-lab-slot], computing live parameter/VRAM/speed/artifact estimates
 *   from window.GEMMA_MODELS, painting the SVG architecture diagram and simulated loss curve,
 *   and rewriting checkpoint ids and hyperparameters in the Markdown .lab-code blocks live.
 */
(function () {
  "use strict";

  const TECHNIQUES = {
    full: {
      speed: 1.0,
      caption: "所有層與綁定的嵌入都就地訓練。",
    },
    lora: {
      speed: 1.25,
      caption: "基礎權重維持凍結；只有 B\u00b7A 適配器參與訓練。",
      captionEmbed: "基礎模型維持凍結；B\u00b7A 適配器 + 嵌入參與訓練。",
    },
    qlora: {
      speed: 0.85,
      caption: "4 位元 NF4 基礎模型；16 位元 B\u00b7A 適配器參與訓練。",
      captionEmbed: "4 位元 NF4 基礎模型；16 位元 B\u00b7A + 嵌入參與訓練。",
    },
    dpo: {
      speed: 0.45,
      caption: "4 位元 QLoRA 策略參與訓練；停用的適配器充當參考模型。",
    },
    grpo: {
      speed: 0.25,
      caption: "4 位元 QLoRA 策略取樣 G 次 rollout；沒有 critic 模型。",
    },
  };

  const GIB = 1024 * 1024 * 1024;
  const SVG_NS = "http://www.w3.org/2000/svg";

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const hash2 = (x, y) => {
    const s = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
    return s - Math.floor(s);
  };

  /* ---------------------------------------------------------------- formatting */
  function fmtParams(n) {
    if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
    return String(Math.round(n));
  }
  function fmtGB(gb) {
    const mb = gb * 1024;
    if (mb < 1) return `${Math.max(1, Math.round(mb * 1024))} KB`;
    if (gb < 1) return `${Math.round(mb)} MB`;
    return `${gb.toFixed(gb >= 100 ? 0 : 1)} GB`;
  }
  function fmtPct(p) {
    if (p >= 10) return `${p.toFixed(0)}%`;
    if (p >= 0.1) return `${p.toFixed(2)}%`;
    if (p >= 0.0001) return `${p.toFixed(4)}%`;
    return "<0.0001%";
  }

  /* ---------------------------------------------------------------- model data */
  function loadSizes() {
    const models = window.GEMMA_MODELS || {};
    const sizes = [];
    for (const [key, m] of Object.entries(models)) {
      if (!key.startsWith("gemma-4/")) continue;
      const bf16 = Number(m.memory && m.memory.bf16) || 0;
      const vocab = Number(m.vocabSize) || 0;
      const overhead = Number(m.memoryOverhead) || 0;
      const hidden = Number(m.hiddenSize) || 0;
      if (!bf16 || !vocab || !overhead || !hidden) continue;
      const q4 = Number(m.memory && m.memory.q4_0) || bf16 / 4;
      const layers = Number(m.layers) || 0;
      const pleDim = Number(m.pleDim) || 0;
      const experts = Number(m.experts) || 0;
      const expertDim = Number(m.expertDim) || 0;
      const loraRank1Params = Number(m.loraRank1Params) || 0;
      const weightsGB = bf16 / overhead;
      // 1 GB in the memory table is 1 GiB (1024^3 bytes); at 2 bytes per bf16 parameter
      // this reflects the multimodal checkpoint footprint alongside the published language
      // parameter counts in models/gemma-4/model-card.md (E2B ~5.1B with PLE embeddings,
      // E4B ~8.0B, 12B ~12.0B, 26B A4B 25.2B + vision encoder, 31B 30.7B + vision encoder).
      const params = (weightsGB * GIB) / 2;
      const pleParams = vocab * layers * pleDim;
      // Each routed MoE expert has 3 projections (gate, up, down) of shape hidden x expertDim.
      const routedExpertParams = layers * experts * 3 * hidden * expertDim;
      // Rank-1 LoRA over fused 3D expert tensors (`experts.gate_up_proj` + `experts.down_proj`).
      const expertLoraRank1Params = layers * experts * (2 * hidden + 3 * expertDim);
      sizes.push({
        id: key.split("/")[1],
        name: m.name,
        fullName: m.fullName,
        parameters: m.parameters || "",
        context: m.context || "",
        architecture: m.architecture || "",
        ids: m.ids || {},
        vocab,
        weightsGB,
        q4GB: q4 / overhead,
        params,
        hidden,
        pleParams,
        routedExpertParams,
        loraRank1Params,
        expertLoraRank1Params,
      });
    }
    if (!sizes.length) {
      // model-data.js did not load. Keep the lab usable with a clearly labelled nominal model.
      sizes.push({
        id: "nominal",
        name: "5B（名義值）",
        fullName: "名義 5B 模型",
        parameters: "",
        context: "",
        architecture: "",
        ids: {},
        vocab: 262144,
        weightsGB: 9.5,
        q4GB: 2.4,
        params: 5.1e9,
        hidden: 1536,
        pleParams: 0,
        routedExpertParams: 0,
        loraRank1Params: 0,
        expertLoraRank1Params: 0,
      });
    }
    return sizes;
  }

  const OPTIM_DEFAULT = {
    full: "adamw_torch_8bit",
    lora: "adamw_torch_8bit",
    qlora: "paged_adamw_8bit",
    dpo: "adamw_bnb_8bit",
    grpo: "adamw_bnb_8bit",
  };

  /* ---------------------------------------------------------------- estimate */
  function estimate(s, size) {
    const t = s.technique;
    const batch = Number(s.batch) || 2;
    const seq = Number(s.seq) || 1024;
    const P = size.params;
    const peft = t !== "full";
    const embedTrain = (t === "lora" || t === "qlora") && s.embed;
    const moeExpertsTrain = peft && size.architecture === "moe" && Boolean(s.moeExperts);
    const embedParams = size.vocab * size.hidden; // one matrix: Gemma ties embed_tokens and lm_head
    const totalEmbedParams = embedParams + size.pleParams;
    const nonEmbedParams = Math.max(0.5e9, P - totalEmbedParams);

    let trainable;
    if (t === "full") trainable = P;
    // On 26B A4B (MoE), Gemma4TextExperts stores the 128 routed experts (~22.84B params) as
    // fused 3D nn.Parameter tensors rather than nn.Linear layers: `target_modules` alone only
    // adapts shared attention + shared MLP (~18.6M at r=16), while `target_parameters` adds
    // LoRA adapters to all 128 routed experts (~475.8M more, 494.4M total at r=16).
    else if (size.loraRank1Params) trainable = s.rank * size.loraRank1Params;
    // Adapter size per unit of rank scales with non-embedding backbone params^0.6 so large
    // 262K-vocab and Per-Layer Embedding (PLE) tables on E2B/E4B do not inflate LoRA counts.
    else trainable = s.rank * 0.9e6 * Math.pow(nonEmbedParams / 1e9, 0.6);
    if (moeExpertsTrain && size.expertLoraRank1Params) {
      trainable += s.rank * size.expertLoraRank1Params;
    }
    if (embedTrain) trainable += embedParams;

    // Resident weights (GiB). QLoRA (also used in DPO/GRPO) keeps nn.Linear in 4-bit while
    // embeddings (including PLE tables on E2B/E4B) and 26B A4B's fused 3D nn.Parameter MoE
    // experts stay in 16-bit, adding back 1.5 B/param for them.
    const isQuant = t === "qlora" || t === "dpo" || t === "grpo";
    const unquantizedParams = totalEmbedParams + size.routedExpertParams;
    let weights = size.weightsGB;
    if (isQuant) weights = Math.min(size.weightsGB, size.q4GB + (unquantizedParams * 1.5) / GIB);
    const adapterGB = peft ? (trainable * 2) / GIB : 0; // adapters train in bf16
    weights += adapterGB;

    const grads = (trainable * 2) / GIB; // bf16 gradients (2 bytes/param)

    // Optimizer states (GiB):
    // - `adamw_torch_8bit` (TorchAO): 2 B/param across ALL trainable weights including PLE/embeddings (6 B/param total).
    // - `paged_adamw_8bit` / `adamw_bnb_8bit` (bitsandbytes): 2 B/param on adapters/linear layers, but
    //   `transformers` keeps every `nn.Embedding` table (including E2B/E4B PLE) in fp32 -> 8 B/param
    //   state on trainable embeddings (~22 GB on E2B full fine-tuning, causing OOMs).
    // - `adamw_torch_fused` (pure bf16): 4 B/param bf16 moments (8 B/param total).
    // - `adamw_torch_fused_fp32` (32-bit states): 8 B/param fp32 moments (12 B/param total).
    const opt = s.optim || OPTIM_DEFAULT[t] || "adamw_torch_8bit";
    const isBnbOptim = opt === "paged_adamw_8bit" || opt === "adamw_bnb_8bit";
    const trainableEmbedParams = Math.min(
      trainable,
      t === "full" ? totalEmbedParams : embedTrain ? embedParams : 0,
    );
    const pleTrap = isBnbOptim && trainableEmbedParams > 0;
    const embedFp32StateGB = pleTrap ? (trainableEmbedParams * 8) / GIB : 0;
    let optim;
    if (opt === "adamw_torch_8bit") {
      optim = (trainable * 2) / GIB;
    } else if (isBnbOptim) {
      const nonEmbedTrainable = Math.max(0, trainable - trainableEmbedParams);
      optim = (nonEmbedTrainable * 2) / GIB + embedFp32StateGB;
    } else if (opt === "adamw_torch_fused_fp32") {
      optim = (trainable * 8) / GIB;
    } else {
      optim = (trainable * 4) / GIB;
    }

    // Activations: a smooth function of model scale, batch and sequence; gradient checkpointing
    // keeps roughly a third. DPO processes the chosen and rejected sequences together; GRPO
    // adds rollout KV cache and per-token log-prob buffers that grow modestly with group size G.
    let act = 0.55 * Math.pow(P / 1e9, 0.75) * (seq / 1024) * batch;
    if (s.ckpt) act *= 0.35;
    if (t === "dpo") act *= 2;
    if (t === "grpo") act *= 1.35 + 0.1 * (s.generations || 4);
    const overhead = 0.6; // CUDA context and workspace buffers
    const total = weights + grads + optim + act + overhead;

    // Throughput relative to full fine-tuning with gradient checkpointing enabled (1.00x).
    // Unchecking gradient checkpointing avoids activation recomputation (~1.30x faster steps).
    // GRPO step time is dominated by sampling G completions autoregressively per prompt.
    const baseSpeed = t === "grpo" ? 1.0 / (2.0 + 0.5 * (s.generations || 4)) : TECHNIQUES[t].speed;
    const speed = baseSpeed * (s.ckpt ? 1.0 : 1.3);
    const speedNote = t === "full" && s.ckpt ? "基準（檢查點開啟）" : "相對完整微調（檢查點開啟）";

    let artifact;
    let artifactNote;
    if (t === "full") {
      artifact = size.weightsGB;
      artifactNote = "完整檢查點";
    } else {
      artifact = (trainable * 2) / GIB;
      if (embedTrain) artifactNote = "適配器 + 嵌入";
      else artifactNote = "僅適配器";
    }

    return {
      trainable,
      pct: (trainable / P) * 100,
      weights,
      grads,
      optim,
      pleTrap,
      embedFp32StateGB,
      act,
      overhead,
      total,
      speed,
      speedNote,
      artifact,
      artifactNote,
      ratio: total / s.gpu,
    };
  }

  /* ---------------------------------------------------------------- diagram */
  function svg(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const key of Object.keys(attrs || {})) {
      if (key === "text") el.textContent = attrs[key];
      else el.setAttribute(key, attrs[key]);
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function buildDiagram(host) {
    host.textContent = "";
    const el = svg("svg", { viewBox: "0 0 560 372", class: "lab-dg", focusable: "false", "aria-hidden": "true" }, host);
    const defs = svg("defs", {}, el);
    const pat = svg("pattern", { id: "lab-hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
    svg("rect", { width: 6, height: 6, class: "lab-dg__hatch-bg" }, pat);
    svg("rect", { width: 2.2, height: 6, class: "lab-dg__hatch-fg" }, pat);
    for (const kind of ["fwd", "bwd"]) {
      const marker = svg("marker", { id: `lab-arrow-${kind}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
      svg("path", { d: "M0 0 L10 5 L0 10 z", class: `lab-dg__head lab-dg__head--${kind}` }, marker);
    }

    const SX = 168, BASE_W = 66, LANE = 46, MX = SX + BASE_W + LANE, BASE_RIGHT = MX + BASE_W, GRAD_X = 404;
    const N = 5, BH = 30, PITCH = 38, Y0 = 236;
    const d = { blocks: [], el };

    // Residual-stream spine connecting embeddings -> transformer blocks -> lm_head -> loss.
    const ax = SX + Math.round(BASE_W / 2);
    const mx = MX + Math.round(BASE_W / 2);
    svg("line", { x1: ax, y1: 282, x2: ax, y2: 70, class: "lab-dg__spine" }, el);
    svg("line", { x1: mx, y1: 282, x2: mx, y2: 70, class: "lab-dg__spine" }, el);
    svg("line", { x1: 257, y1: 44, x2: 257, y2: 30, class: "lab-dg__spine" }, el);

    // Loss, head, embeddings, dataset.
    d.lossBox = svg("rect", { x: 184, y: 6, width: 168, height: 24, rx: 6, class: "lab-dg__box lab-dg__box--loss" }, el);
    d.lossText = svg("text", { x: 268, y: 22, class: "lab-dg__label lab-dg__label--strong", "text-anchor": "middle", text: "交叉熵損失" }, el);
    d.head = svg("rect", { x: SX, y: 44, width: BASE_RIGHT - SX, height: 26, rx: 5, class: "lab-dg__box" }, el);
    svg("text", { x: SX + 8, y: 61, class: "lab-dg__label", text: "lm_head \u00b7 綁定輸出投影" }, el);
    d.headTieText = svg("text", { x: BASE_RIGHT + 6, y: 60, class: "lab-dg__label lab-dg__label--accent", text: "\u2195 綁定" }, el);

    d.actGroup = svg("g", { class: "lab-dg__acts" }, el);
    d.ckptGroup = svg("g", { class: "lab-dg__ckpts" }, el);

    for (let i = 0; i < N; i++) {
      const y = Y0 - i * PITCH;
      const b = { y };
      svg("line", { x1: SX + BASE_W, y1: y + 15, x2: MX, y2: y + 15, class: "lab-dg__spine" }, el);
      b.attn = svg("rect", { x: SX, y, width: BASE_W, height: BH, rx: 5, class: "lab-dg__box" }, el);
      b.mlp = svg("rect", { x: MX, y, width: BASE_W, height: BH, rx: 5, class: "lab-dg__box" }, el);
      svg("text", { x: SX + 8, y: y + 19, class: "lab-dg__label", text: "注意力" }, el);
      b.mlpText = svg("text", { x: MX + 8, y: y + 19, class: "lab-dg__label", text: "MLP" }, el);

      // Cached activation buffer per layer (shown when gradient checkpointing is OFF).
      const actBar = svg("g", { class: "lab-dg__act-item" }, d.actGroup);
      svg("line", { x1: 126, y1: y + 15, x2: SX, y2: y + 15, class: "lab-dg__act-link" }, actBar);
      svg("rect", { x: 142, y: y + 4, width: 18, height: 22, rx: 3, class: "lab-dg__act-box" }, actBar);
      svg("text", { x: 151, y: y + 18, class: "lab-dg__act-text", "text-anchor": "middle", text: "act" }, actBar);

      // Checkpoint boundary + backward recompute arc per layer (shown when gradient checkpointing is ON).
      const ckptItem = svg("g", { class: "lab-dg__ckpt-item" }, d.ckptGroup);
      svg("circle", { cx: 148, cy: y + 25, r: 3, class: "lab-dg__ckpt-dot" }, ckptItem);
      svg("path", { d: `M 148 ${y + 22} C 133 ${y + 20}, 133 ${y + 8}, 164 ${y + 8}`, class: "lab-dg__ckpt-arc", "marker-end": "url(#lab-arrow-bwd)" }, ckptItem);

      // Parallel bypass branches (W·x + B·A·x) added alongside each fixed-size base weight block.
      b.attnBranch = svg("g", { class: "lab-dg__branch" }, el);
      b.attnPath = svg("path", { d: "", class: "lab-dg__bypass" }, b.attnBranch);
      b.attnChip = svg("rect", { x: SX + BASE_W + 6, y: y + 8, width: 24, height: 15, rx: 3, class: "lab-dg__chip" }, b.attnBranch);
      b.attnChipText = svg("text", { x: SX + BASE_W + 18, y: y + 18, class: "lab-dg__chiptext", "text-anchor": "middle", text: "B\u00b7A" }, b.attnBranch);
      svg("circle", { cx: SX + BASE_W - 5, cy: y + 6, r: 4.5, class: "lab-dg__sum" }, b.attnBranch);
      svg("text", { x: SX + BASE_W - 5, y: y + 9, class: "lab-dg__sumtext", "text-anchor": "middle", text: "+" }, b.attnBranch);

      b.mlpBranch = svg("g", { class: "lab-dg__branch" }, el);
      b.mlpPath = svg("path", { d: "", class: "lab-dg__bypass" }, b.mlpBranch);
      b.mlpChip = svg("rect", { x: MX + BASE_W + 6, y: y + 8, width: 24, height: 15, rx: 3, class: "lab-dg__chip" }, b.mlpBranch);
      b.mlpChipText = svg("text", { x: MX + BASE_W + 18, y: y + 18, class: "lab-dg__chiptext", "text-anchor": "middle", text: "B\u00b7A" }, b.mlpBranch);
      svg("circle", { cx: MX + BASE_W - 5, cy: y + 6, r: 4.5, class: "lab-dg__sum" }, b.mlpBranch);
      svg("text", { x: MX + BASE_W - 5, y: y + 9, class: "lab-dg__sumtext", "text-anchor": "middle", text: "+" }, b.mlpBranch);

      d.blocks.push(b);
    }
    // Placed below the rotated FORWARD label so the two never overlap.
    svg("text", { x: 112, y: 224, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "\u00d7L" }, el);

    d.embed = svg("rect", { x: SX, y: 282, width: BASE_RIGHT - SX, height: 26, rx: 5, class: "lab-dg__box" }, el);
    d.embedText = svg("text", { x: SX + 8, y: 299, class: "lab-dg__label", text: "嵌入 \u00b7 d" }, el);
    d.embedChip = svg("rect", { x: BASE_RIGHT + 6, y: 285, width: 36, height: 20, rx: 3, class: "lab-dg__chip lab-dg__chip--full" }, el);
    d.embedChipText = svg("text", { x: BASE_RIGHT + 24, y: 298, class: "lab-dg__chiptext", "text-anchor": "middle", text: "+綁定" }, el);

    svg("rect", { x: 6, y: 278, width: 96, height: 34, rx: 6, class: "lab-dg__box lab-dg__box--data" }, el);
    d.dataText = svg("text", { x: 54, y: 292, class: "lab-dg__label lab-dg__label--strong", "text-anchor": "middle", text: "資料集" }, el);
    d.dataSub = svg("text", { x: 54, y: 305, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "提示 / 回覆" }, el);
    svg("line", { x1: 102, y1: 295, x2: SX - 2, y2: 295, class: "lab-dg__flow lab-dg__flow--fwd", "marker-end": "url(#lab-arrow-fwd)" }, el);

    // Group rollout & reward scoring (GRPO).
    d.grpo = svg("g", { class: "lab-dg__grpo" }, el);
    svg("path", { d: "M 346 57 H 434", class: "lab-dg__flow lab-dg__flow--fwd", "marker-end": "url(#lab-arrow-fwd)" }, d.grpo);
    svg("rect", { x: 436, y: 44, width: 106, height: 22, rx: 5, class: "lab-dg__box lab-dg__box--data" }, d.grpo);
    d.grpoTitle = svg("text", { x: 489, y: 59, class: "lab-dg__label lab-dg__label--strong", "text-anchor": "middle", text: "取樣 G = 4" }, d.grpo);
    d.grpoBars = [];
    const barSamples = [
      [68, "+0.9", true],
      [48, "-0.7", false],
      [74, "+1.2", true],
      [40, "-1.1", false],
      [62, "+0.4", true],
      [52, "-0.5", false],
      [70, "+0.8", true],
      [44, "-0.9", false],
    ];
    for (let i = 0; i < barSamples.length; i++) {
      const [bw, score, win] = barSamples[i];
      const by = 72 + i * 18;
      const g = svg("g", {}, d.grpo);
      svg("rect", { x: 436, y: by, width: bw, height: 14, rx: 3, class: win ? "lab-dg__bar--win" : "lab-dg__bar--lose" }, g);
      svg("text", { x: 540, y: by + 10.5, class: win ? "lab-dg__label lab-dg__label--accent" : "lab-dg__label lab-dg__label--muted", "text-anchor": "end", text: score }, g);
      d.grpoBars.push(g);
    }
    svg("rect", { x: 436, y: 222, width: 106, height: 34, rx: 5, class: "lab-dg__box lab-dg__box--data" }, d.grpo);
    svg("text", { x: 489, y: 236, class: "lab-dg__label lab-dg__label--strong", "text-anchor": "middle", text: "reward_funcs" }, d.grpo);
    svg("text", { x: 489, y: 249, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "A_i = (r_i - \u03bc) / \u03c3" }, d.grpo);
    svg("path", { d: "M 542 239 H 554 V 18 H 352", class: "lab-dg__flow lab-dg__flow--fwd", "marker-end": "url(#lab-arrow-fwd)" }, d.grpo);
    svg("text", { x: 434, y: 14, class: "lab-dg__label lab-dg__label--accent", "text-anchor": "middle", text: "優勢" }, d.grpo);
    svg("rect", { x: 436, y: 270, width: 106, height: 28, rx: 5, class: "lab-dg__box lab-dg__box--ghost" }, d.grpo);
    svg("text", { x: 489, y: 287, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "參考 \u00b7 適配器關閉" }, d.grpo);
    svg("text", { x: 489, y: 314, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "無 critic 網路" }, d.grpo);

    // Forward and backward flows.
    svg("path", { d: "M 168 295 H 126 V 18 H 182", class: "lab-dg__flow lab-dg__flow--fwd", "marker-end": "url(#lab-arrow-fwd)" }, el);
    svg("text", { x: 112, y: 152, class: "lab-dg__label lab-dg__label--muted lab-dg__label--vert", transform: "rotate(-90 112 152)", "text-anchor": "middle", text: "前向傳播" }, el);
    d.bwd = svg("path", { d: "", class: "lab-dg__flow lab-dg__flow--bwd" }, el);
    d.bwdArrows = svg("g", { class: "lab-dg__bwd-arrows" }, el);
    svg("text", { x: GRAD_X + 14, y: 152, class: "lab-dg__label lab-dg__label--accent lab-dg__label--vert", transform: `rotate(90 ${GRAD_X + 14} 152)`, "text-anchor": "middle", text: "梯度" }, el);

    // Reference model (DPO).
    d.ref = svg("g", { class: "lab-dg__ref" }, el);
    for (let i = 0; i < N; i++) {
      svg("rect", { x: 438, y: Y0 - i * PITCH, width: 110, height: BH, rx: 5, class: "lab-dg__box lab-dg__box--ghost" }, d.ref);
    }
    svg("rect", { x: 438, y: 44, width: 110, height: 26, rx: 5, class: "lab-dg__box lab-dg__box--ghost" }, d.ref);
    svg("rect", { x: 438, y: 282, width: 110, height: 26, rx: 5, class: "lab-dg__box lab-dg__box--ghost" }, d.ref);
    svg("text", { x: 493, y: 326, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "參考 \u00b7 適配器關閉" }, d.ref);
    svg("path", { d: "M493 44 V 18 H 352", class: "lab-dg__flow lab-dg__flow--ghost", "marker-end": "url(#lab-arrow-fwd)" }, d.ref);
    svg("text", { x: 428, y: 14, class: "lab-dg__label lab-dg__label--muted", "text-anchor": "middle", text: "對數機率" }, d.ref);

    // Legend.
    const legend = svg("g", { class: "lab-dg__legend" }, el);
    const items = [["trainable", "可訓練", 76], ["frozen", "凍結", 158], ["quant", "4 位元 NF4", 228]];
    items.forEach(([state, label, x]) => {
      svg("rect", { x, y: 346, width: 18, height: 12, rx: 3, class: "lab-dg__box", "data-state": state }, legend);
      svg("text", { x: x + 23, y: 356, class: "lab-dg__label lab-dg__label--muted", text: label }, legend);
    });
    d.ckptLegendDot = svg("circle", { cx: 325, cy: 352, r: 3.5, class: "lab-dg__ckpt-dot" }, legend);
    d.ckptLegendBox = svg("rect", { x: 318, y: 346, width: 14, height: 12, rx: 2.5, class: "lab-dg__act-box" }, legend);
    d.ckptLegendText = svg("text", { x: 337, y: 356, class: "lab-dg__label lab-dg__label--muted", text: "檢查點重算" }, legend);
    svg("line", { x1: 454, y1: 352, x2: 480, y2: 352, class: "lab-dg__flow lab-dg__flow--bwd" }, legend);
    svg("text", { x: 486, y: 356, class: "lab-dg__label lab-dg__label--muted", text: "梯度" }, legend);

    d.geo = { SX, MX, BASE_W, BASE_RIGHT, GRAD_X, BH, Y0, PITCH, N };
    return d;
  }

  function paintDiagram(d, s) {
    const t = s.technique;
    const { SX, MX, BASE_W, BASE_RIGHT, GRAD_X, BH, Y0, PITCH, N } = d.geo;
    const isQuant = t === "qlora" || t === "dpo" || t === "grpo";
    const adapters = t === "lora" || isQuant;
    const base = t === "full" ? "trainable" : isQuant ? "quant" : "frozen";
    const isMoe = s.size && s.size.architecture === "moe";
    const moeExperts = isMoe && s.moeExperts;
    // BitsAndBytes skips 3D Gemma4TextExperts tensors, so MoE experts stay in 16-bit under QLoRA.
    const mlpState = isMoe && isQuant ? "frozen" : base;
    const mlpLabel = isMoe ? (t === "full" || moeExperts ? "MoE 8/128" : "1 個共享") : "MLP";
    const edges = t === "full" ? "trainable" : "frozen";
    const embedSaved = (t === "lora" || t === "qlora") && s.embed;
    const chipW = Math.round(22 + 14 * (s.rank / 128));

    for (const b of d.blocks) {
      b.attn.setAttribute("data-state", base);
      b.mlp.setAttribute("data-state", mlpState);
      if (b.mlpText) b.mlpText.textContent = mlpLabel;
      b.attnBranch.style.display = adapters ? "" : "none";
      b.mlpBranch.style.display = adapters ? "" : "none";
      for (const [chip, text, pathEl, bx] of [
        [b.attnChip, b.attnChipText, b.attnPath, SX + BASE_W],
        [b.mlpChip, b.mlpChipText, b.mlpPath, MX + BASE_W],
      ]) {
        const x0 = bx + 6;
        const cx = x0 + chipW / 2;
        chip.setAttribute("x", x0);
        chip.setAttribute("width", chipW);
        text.setAttribute("x", cx.toFixed(1));
        text.textContent = "B\u00b7A";
        pathEl.setAttribute("d", `M${bx} ${b.y + BH - 5} H ${cx.toFixed(1)} V ${b.y + 6} H ${bx}`);
      }
    }
    d.head.setAttribute("data-state", edges);
    d.embed.setAttribute("data-state", edges);
    d.embedText.textContent = `嵌入 \u00b7 ${Math.round(s.size.vocab / 1000)}K \u00d7 ${s.size.hidden}`;
    for (const node of [d.headTieText, d.embedChip, d.embedChipText]) {
      node.style.display = embedSaved ? "" : "none";
    }

    // Activation caching vs. gradient checkpointing.
    d.actGroup.style.display = s.ckpt ? "none" : "";
    d.ckptGroup.style.display = s.ckpt ? "" : "none";
    d.ckptLegendDot.style.display = s.ckpt ? "" : "none";
    d.ckptLegendBox.style.display = s.ckpt ? "none" : "";
    d.ckptLegendText.textContent = s.ckpt ? "檢查點重算" : "快取啟用值";

    d.ref.style.display = t === "dpo" ? "" : "none";
    d.grpo.style.display = t === "grpo" ? "" : "none";
    const gens = s.generations || 4;
    d.grpoTitle.textContent = `取樣 G = ${gens}`;
    d.grpoBars.forEach((bar, i) => (bar.style.display = i < gens ? "" : "none"));
    d.lossText.textContent =
      t === "dpo" ? "DPO 損失 \u00b7 對數比邊際"
        : t === "grpo" ? "GRPO \u00b7 群組優勢"
          : "交叉熵損失";
    d.dataText.textContent = t === "dpo" ? "配對" : t === "grpo" ? "提示" : "資料集";
    d.dataSub.textContent = t === "dpo" ? "選中 / 拒絕" : t === "grpo" ? "無目標" : "提示 / 回覆";

    // Build the backward gradient trunk and branch arrows into every trainable module.
    const trunk = [`M352 18 H ${GRAD_X}`];
    const branchPaths = [];
    if (t === "full") {
      trunk.push("V 295");
      branchPaths.push(`M ${GRAD_X} 57 H ${BASE_RIGHT + 2}`);
      for (let i = 0; i < N; i++) branchPaths.push(`M ${GRAD_X} ${Y0 - i * PITCH + 15} H ${BASE_RIGHT + 2}`);
      branchPaths.push(`M ${GRAD_X} 295 H ${BASE_RIGHT + 2}`);
    } else {
      const bottomY = embedSaved ? 295 : Y0 + 16;
      trunk.push(`V ${bottomY}`);
      const mlpChipRight = BASE_RIGHT + 6 + chipW + 2;
      const attnTargetX = (SX + BASE_W + 6 + chipW * 0.65).toFixed(1);
      for (let i = 0; i < N; i++) {
        const by = Y0 - i * PITCH;
        branchPaths.push(`M ${GRAD_X} ${by + 16} H ${mlpChipRight}`);
        branchPaths.push(`M ${GRAD_X} ${by - 4} H ${attnTargetX} V ${by + 7}`);
      }
      if (embedSaved) branchPaths.push(`M ${GRAD_X} 295 H ${BASE_RIGHT + 44}`);
    }
    d.bwd.setAttribute("d", trunk.join(" "));
    d.bwdArrows.textContent = "";
    for (const branchD of branchPaths) {
      svg("path", { d: branchD, class: "lab-dg__flow lab-dg__flow--bwd", "marker-end": "url(#lab-arrow-bwd)" }, d.bwdArrows);
    }
    d.el.setAttribute("data-technique", t);
    d.el.setAttribute("data-ckpt", s.ckpt ? "true" : "false");
  }

  /* ---------------------------------------------------------------- loss chart */
  function curveFor(s) {
    const r = s.rank;
    switch (s.technique) {
      case "full":
        return { a: { start: 2.6, floor: 0.28, k: 4.6, noise: 0.025 }, b: { start: 2.6, floor: 0.9, k: 3.4, bend: 1.1 }, labels: ["訓練損失", "評估損失"], note: "評估損失回升：正在死背" };
      case "lora":
        return { a: { start: 2.6, floor: clamp(0.52 - 0.06 * Math.log2(r / 16), 0.34, 0.7), k: 3.4, noise: 0.025 }, b: { start: 2.6, floor: 0.84, k: 3.0, bend: 0.3 }, labels: ["訓練損失", "評估損失"], note: "秩愈高、下限愈低，邊際效益遞減" };
      case "qlora":
        return { a: { start: 2.6, floor: clamp(0.55 - 0.06 * Math.log2(r / 16), 0.36, 0.72), k: 3.2, noise: 0.04 }, b: { start: 2.6, floor: 0.87, k: 2.9, bend: 0.3 }, labels: ["訓練損失", "評估損失"], note: "比 LoRA 更吵，形狀相同" };
      case "dpo":
        return { a: { start: 0.693, floor: 0.11, k: 3.8, noise: 0.02 }, b: { start: 0, floor: 2.4, k: 3.2, rising: true }, labels: ["DPO 損失", "獎勵邊際"], note: "損失趨平後，邊際仍持續上升" };
      default: {
        const gBoost = Math.log2((s.generations || 4) / 2);
        return {
          a: { start: 0.25, floor: clamp(1.8 + 0.25 * gBoost, 1.8, 2.35), k: 2.3 + 0.35 * gBoost, noise: clamp(0.1 - 0.02 * gBoost, 0.05, 0.11), rising: true },
          b: { start: 0.85, floor: 0.28, k: 2.4, noise: 0.045 },
          labels: ["平均獎勵", "獎勵標準差"],
          note: "G 愈大，基準愈精確；獎勵攀升",
        };
      }
    }
  }
  function sampleCurve(c, x, i) {
    const noise = c.noise ? c.noise * (hash2(i, 7) - 0.5) * 2 : 0;
    const bend = c.bend ? c.bend * Math.pow(Math.max(0, x - 0.45), 2) * 3 : 0;
    if (c.rising) return c.start + (c.floor - c.start) * (1 - Math.exp(-c.k * x)) + noise;
    return c.floor + (c.start - c.floor) * Math.exp(-c.k * x) + bend + noise;
  }

  function buildLoss(host) {
    host.textContent = "";
    const el = svg("svg", { viewBox: "0 0 320 132", class: "lab-loss__svg", focusable: "false", "aria-hidden": "true" }, host);
    for (let i = 0; i <= 3; i++) {
      const y = 108 - i * 30;
      svg("line", { x1: 28, y1: y, x2: 310, y2: y, class: "lab-loss__grid" }, el);
      svg("text", { x: 22, y: y + 3, class: "lab-loss__tick", "text-anchor": "end", text: String(i) }, el);
    }
    svg("text", { x: 310, y: 124, class: "lab-loss__tick", "text-anchor": "end", text: "訓練步數 \u2192" }, el);
    const a = svg("polyline", { points: "", class: "lab-loss__line lab-loss__line--a" }, el);
    const b = svg("polyline", { points: "", class: "lab-loss__line lab-loss__line--b" }, el);
    const dot = svg("circle", { cx: 0, cy: 0, r: 3, class: "lab-loss__dot" }, el);
    const la = svg("text", { x: 34, y: 14, class: "lab-loss__legend lab-loss__legend--a", text: "" }, el);
    const lb = svg("text", { x: 120, y: 14, class: "lab-loss__legend lab-loss__legend--b", text: "" }, el);
    const note = svg("text", { x: 34, y: 124, class: "lab-loss__tick", text: "" }, el);
    return { el, a, b, dot, la, lb, note };
  }

  function paintLoss(chart, s, progress, est) {
    const c = curveFor(s);
    const oom = Boolean(est && est.ratio > 1);
    const STEPS = 60;
    const CRASH_STEP = 3;
    const n = oom
      ? Math.max(1, Math.min(CRASH_STEP, Math.round(progress * CRASH_STEP)))
      : Math.max(1, Math.round(progress * STEPS));
    const toY = (v) => 108 - clamp(v, 0, 3) * 30;
    const toX = (i) => 28 + (i / STEPS) * 282;
    const pa = [];
    const pb = [];
    for (let i = 0; i <= n; i++) {
      const x = i / STEPS;
      pa.push(`${toX(i).toFixed(1)},${toY(sampleCurve(c.a, x, i)).toFixed(1)}`);
      if (!oom) pb.push(`${toX(i).toFixed(1)},${toY(sampleCurve(c.b, x, i + 101)).toFixed(1)}`);
    }
    chart.el.dataset.oom = oom ? "true" : "false";
    chart.a.setAttribute("points", pa.join(" "));
    chart.b.setAttribute("points", pb.join(" "));
    chart.dot.setAttribute("cx", toX(n).toFixed(1));
    chart.dot.setAttribute("cy", toY(sampleCurve(c.a, n / STEPS, n)).toFixed(1));
    chart.la.textContent = `\u2014 ${c.labels[0]}`;
    chart.lb.textContent = oom ? "\u2715 CUDA 記憶體不足" : `\u2014 ${c.labels[1]}`;
    chart.note.textContent = progress >= 1
      ? (oom ? `OOM：需要約 ${fmtGB(est.total)} > ${s.gpu} GB GPU` : c.note)
      : "";
  }

  /* ---------------------------------------------------------------- code sync */
  const PARAM_KEYS = new Set([
    "r",
    "lora_alpha",
    "num_generations",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "gradient_checkpointing",
    "optim",
    "max_length",
    "max_completion_length",
  ]);

  function optimCodeValue(opt) {
    return opt === "adamw_torch_fused_fp32" ? '"adamw_torch_fused"' : `"${opt}"`;
  }

  function optimCodeComment(opt, docId, s) {
    const hasPle = Boolean(s.size && s.size.pleParams > 0);
    const embedTrain =
      docId === "full" || ((docId === "lora" || docId === "qlora") && Boolean(s.embed));
    if (opt === "adamw_torch_8bit") {
      return docId === "full"
        ? "# TorchAO 8 位元 AdamW（連 PLE 表一併量化）"
        : "# TorchAO 8 位元 AdamW（所有層每參數 2 B）";
    }
    if (opt === "paged_adamw_8bit" || opt === "adamw_bnb_8bit") {
      if (embedTrain) {
        return hasPle && docId === "full"
          ? "# 警告：bnb 將 nn.Embedding/PLE 保持在 fp32（OOM 風險）"
          : "# 警告：bnb 將可訓練嵌入保持在 fp32";
      }
      return opt === "paged_adamw_8bit"
        ? "# 8 位元分頁 AdamW（嵌入維持凍結時安全）"
        : "# 適配器狀態用 8 位元 AdamW";
    }
    if (opt === "adamw_torch_fused_fp32") {
      return "# fp32 AdamW 狀態每參數 8 B（合計每參數 12 B）";
    }
    return "# 純 bf16 動量（每參數 4 B）；有精度漂移風險";
  }

  function tok(cls, text) {
    const el = document.createElement("span");
    el.className = cls;
    el.textContent = text;
    return el;
  }

  function makeTargetParamsLines(docId) {
    const rows = [
      ["    ", tok("n", "target_parameters"), tok("o", "="), tok("p", "["), "\n"],
      ["        ", tok("s2", '"experts.gate_up_proj"'), tok("p", ","), "\n"],
      ["        ", tok("s2", '"experts.down_proj"'), tok("p", ","), "\n"],
      ["    ", tok("p", "],"), "\n"],
    ];
    return rows.map((parts, idx) => {
      const sp = document.createElement("span");
      sp.id = `__span-lab-${docId}-tp-${idx + 1}`;
      sp.append(...parts);
      return sp;
    });
  }

  function makeEmbedLines(docId) {
    const l0 = document.createElement("span");
    l0.id = `__span-lab-${docId}-embed-ple`;
    l0.append(
      "    ",
      tok("c1", "# 警告：在 E2B/E4B 上不要調整詞彙表大小或解凍 PLE；優先對 <unused*> 使用 trainable_token_indices"),
      "\n",
    );

    const l1 = document.createElement("span");
    l1.id = `__span-lab-${docId}-embed-1`;
    l1.append(
      "    ",
      tok("n", "modules_to_save"),
      tok("o", "="),
      tok("p", "["),
      tok("s2", '"embed_tokens"'),
      tok("p", ","),
      " ",
      tok("s2", '"lm_head"'),
      tok("p", "],"),
      "\n",
    );

    const l2 = document.createElement("span");
    l2.id = `__span-lab-${docId}-embed-2`;
    l2.append(
      "    ",
      tok("n", "ensure_weight_tying"),
      tok("o", "="),
      tok("kc", "True"),
      tok("p", ","),
      "               ",
      tok("c1", "# 讓綁定的輸入/輸出嵌入保持共享"),
      "\n",
    );
    return { pleWarnLine: l0, lines: [l1, l2] };
  }

  function nextNonWsSibling(node) {
    let cur = node ? node.nextSibling : null;
    while (cur) {
      if (cur.nodeType === Node.TEXT_NODE && /^\s*$/.test(cur.nodeValue)) {
        cur = cur.nextSibling;
        continue;
      }
      if (cur.nodeType === Node.ELEMENT_NODE && cur.classList.contains("w")) {
        cur = cur.nextSibling;
        continue;
      }
      return cur;
    }
    return null;
  }

  function buildCodeSync(tContent) {
    if (!tContent) return () => {};
    const commentMeta = new Map();
    const textNodes = [];
    const paramBindings = [];
    const embedBindings = [];
    const moeBindings = [];
    const plainBlocks = [];

    function registerLineComment(lineSpan) {
      if (!lineSpan || commentMeta.has(lineSpan)) return commentMeta.get(lineSpan);
      const c1 = lineSpan.querySelector(":scope > span.c1");
      if (!c1) return null;
      let codeBefore = "";
      for (let n = lineSpan.firstChild; n && n !== c1; n = n.nextSibling) {
        codeBefore += n.textContent;
      }
      if (!codeBefore.trim()) return null;
      let padNode = c1.previousSibling;
      if (!padNode || padNode.nodeType !== Node.TEXT_NODE || !/^[ \t]+$/.test(padNode.nodeValue)) {
        padNode = document.createTextNode("  ");
        lineSpan.insertBefore(padNode, c1);
      }
      let codeLen = 0;
      for (let n = lineSpan.firstChild; n && n !== padNode; n = n.nextSibling) {
        codeLen += n.textContent.length;
      }
      const meta = {
        c1,
        padNode,
        targetCol: codeLen + padNode.nodeValue.length,
        origComment: c1.textContent,
      };
      commentMeta.set(lineSpan, meta);
      return meta;
    }

    function realignComment(lineSpan) {
      const meta = commentMeta.get(lineSpan);
      if (!meta) return;
      let codeLen = 0;
      for (let n = lineSpan.firstChild; n && n !== meta.padNode; n = n.nextSibling) {
        codeLen += n.textContent.length;
      }
      meta.padNode.nodeValue = " ".repeat(Math.max(2, meta.targetCol - codeLen));
    }

    for (const codeEl of tContent.querySelectorAll(".lab-code code")) {
      const docEl = codeEl.closest(".llm-doc");
      const docId = docEl ? docEl.dataset.llmDoc || "" : "";

      if (!codeEl.querySelector("span.n")) {
        plainBlocks.push({ codeEl, docId, original: codeEl.textContent });
        continue;
      }

      const walker = document.createTreeWalker(codeEl, NodeFilter.SHOW_TEXT);
      let tNode;
      while ((tNode = walker.nextNode())) {
        if (/gemma-4-E2B/.test(tNode.nodeValue)) {
          const lineSpan = tNode.parentElement && tNode.parentElement.closest('span[id^="__span-"]');
          if (lineSpan) registerLineComment(lineSpan);
          textNodes.push({ node: tNode, original: tNode.nodeValue, lineSpan });
        }
      }

      for (const nameEl of codeEl.querySelectorAll("span.n")) {
        const key = nameEl.textContent;
        if (!PARAM_KEYS.has(key)) continue;
        const eqEl = nextNonWsSibling(nameEl);
        if (!eqEl || eqEl.nodeType !== Node.ELEMENT_NODE || eqEl.textContent !== "=") continue;
        const valEl = nextNonWsSibling(eqEl);
        if (!valEl || valEl.nodeType !== Node.ELEMENT_NODE) continue;
        const isOptimStr = key === "optim" && (valEl.classList.contains("s2") || valEl.classList.contains("s1"));
        if (!isOptimStr && !valEl.classList.contains("mi") && !valEl.classList.contains("kc")) continue;
        const lineSpan = valEl.closest('span[id^="__span-"]');
        const meta = lineSpan ? registerLineComment(lineSpan) : null;
        paramBindings.push({ key, docId, valEl, lineSpan, meta });
      }

      if (docId === "lora" || docId === "qlora" || docId === "dpo" || docId === "grpo") {
        const loraEl = Array.from(codeEl.querySelectorAll("span.n")).find((el) => {
          if (el.textContent !== "LoraConfig") return false;
          const next = nextNonWsSibling(el);
          return Boolean(next && next.textContent.startsWith("("));
        });
        const startLine = loraEl && loraEl.closest('span[id^="__span-"]');
        if (startLine) {
          const commentLines = [];
          let closingLine = null;
          let excludeLine = null;
          let excludeStrEl = null;
          for (let cur = startLine.nextElementSibling; cur; cur = cur.nextElementSibling) {
            const trimmed = cur.textContent.trim();
            if (trimmed === ")") {
              closingLine = cur;
              break;
            }
            if (!excludeLine && trimmed.startsWith("exclude_modules=")) {
              excludeLine = cur;
              excludeStrEl = cur.querySelector("span.s2");
            }
            if (
              docId === "qlora" &&
              trimmed.startsWith("#") &&
              /For custom tokens|On 12B|modules_to_save|trainable_token_indices|自訂詞元/.test(trimmed)
            ) {
              commentLines.push(cur);
            }
          }
          if (closingLine && (docId === "lora" || docId === "qlora")) {
            const embedCfg = makeEmbedLines(docId);
            embedBindings.push({
              docId,
              closingLine,
              commentLines,
              pleWarnLine: embedCfg.pleWarnLine,
              embedLines: embedCfg.lines,
              active: false,
              pleActive: false,
            });
          }
          if (excludeLine && excludeStrEl) {
            moeBindings.push({
              docId,
              excludeLine,
              excludeStrEl,
              targetParamsLines: makeTargetParamsLines(docId),
              active: false,
            });
          }
        }
      }
    }

    function flashLines(lines) {
      if (reducedMotion()) return;
      for (const line of lines) {
        if (!line || !line.isConnected) continue;
        const doc = line.closest(".llm-doc");
        if (doc && doc.hidden) continue;
        line.classList.remove("lab-code--flash");
        void line.offsetWidth;
        line.classList.add("lab-code--flash");
        line.addEventListener("animationend", () => line.classList.remove("lab-code--flash"), {
          once: true,
        });
      }
    }

    return function syncCode(s, flash) {
      const ids = (s.size && s.size.ids) || {};
      const accum = Math.max(1, Math.round(8 / s.batch));
      const ckptStr = s.ckpt ? "True" : "False";
      const changedLines = new Set();

      for (const { node, original, lineSpan } of textNodes) {
        let text = original;
        if (ids.hf) text = text.split("google/gemma-4-E2B-it").join(ids.hf);
        if (ids.hf_base) text = text.replace(/google\/gemma-4-E2B(?!-it)/g, ids.hf_base);
        if (node.nodeValue !== text) {
          node.nodeValue = text;
          if (lineSpan) {
            realignComment(lineSpan);
            changedLines.add(lineSpan);
          }
        }
      }

      for (const b of paramBindings) {
        let nextVal;
        let nextComment = null;
        switch (b.key) {
          case "r":
            nextVal = String(s.rank);
            break;
          case "lora_alpha":
            nextVal = String(s.rank * 2);
            break;
          case "num_generations":
            nextVal = String(s.generations);
            if (b.meta && /completions scored per prompt|每個提示評分/.test(b.meta.origComment)) {
              nextComment = `# 每個提示評分 ${s.generations} 個候選完成`;
            }
            break;
          case "per_device_train_batch_size":
            nextVal = String(s.batch);
            break;
          case "gradient_accumulation_steps":
            nextVal = String(accum);
            if (b.meta && /effective batch|有效批次/.test(b.meta.origComment)) {
              nextComment =
                accum > 1
                  ? `# 有效批次 ${s.batch * accum}，不佔額外記憶體`
                  : `# 有效批次 ${s.batch}（不需累積）`;
            }
            break;
          case "gradient_checkpointing":
            nextVal = ckptStr;
            if (b.meta && /recompute activations|重新計算啟用值/.test(b.meta.origComment)) {
              nextComment = s.ckpt
                ? "# 重算啟用值而非儲存"
                : "# 將啟用值快取在 VRAM，加快反向傳播";
            }
            break;
          case "optim": {
            const opt = (s.optimByTech && s.optimByTech[b.docId]) || s.optim || "adamw_torch_8bit";
            nextVal = optimCodeValue(opt);
            if (b.meta) nextComment = optimCodeComment(opt, b.docId, s);
            break;
          }
          case "max_length":
          case "max_completion_length":
            nextVal = String(s.seq);
            break;
          default:
            continue;
        }
        let dirty = false;
        if (b.valEl.textContent !== nextVal) {
          b.valEl.textContent = nextVal;
          dirty = true;
        }
        if (nextComment !== null && b.meta && b.meta.c1.textContent !== nextComment) {
          b.meta.c1.textContent = nextComment;
          dirty = true;
        }
        if (dirty && b.lineSpan) {
          realignComment(b.lineSpan);
          changedLines.add(b.lineSpan);
        }
      }

      const wantEmbed = Boolean(s.embed);
      const wantPleWarn = wantEmbed && Boolean(s.size && s.size.pleParams > 0);
      for (const eb of embedBindings) {
        if (eb.active === wantEmbed && eb.pleActive === wantPleWarn) continue;
        eb.active = wantEmbed;
        eb.pleActive = wantPleWarn;
        const parent = eb.closingLine.parentNode;
        if (!parent) continue;
        if (wantEmbed) {
          for (const cl of eb.commentLines) if (cl.parentNode) cl.remove();
          if (wantPleWarn) {
            if (eb.pleWarnLine.parentNode !== parent) {
              parent.insertBefore(eb.pleWarnLine, eb.embedLines[0].parentNode === parent ? eb.embedLines[0] : eb.closingLine);
              changedLines.add(eb.pleWarnLine);
            }
          } else if (eb.pleWarnLine.parentNode) {
            eb.pleWarnLine.remove();
          }
          for (const el of eb.embedLines) {
            if (el.parentNode !== parent) {
              parent.insertBefore(el, eb.closingLine);
              changedLines.add(el);
            }
          }
        } else {
          if (eb.pleWarnLine.parentNode) eb.pleWarnLine.remove();
          for (const el of eb.embedLines) if (el.parentNode) el.remove();
          for (const cl of eb.commentLines) {
            if (cl.parentNode !== parent) {
              parent.insertBefore(cl, eb.closingLine);
              changedLines.add(cl);
            }
          }
        }
      }

      const isMoe = Boolean(s.size && s.size.architecture === "moe");
      const wantTargetParams = isMoe && Boolean(s.moeExperts);
      const nextExclude = isMoe
        ? '"(model\\.(vision_tower|audio_tower)\\..*|.*router.*)"'
        : '"model\\.(vision_tower|audio_tower)\\..*"';
      for (const mb of moeBindings) {
        if (mb.excludeStrEl.textContent !== nextExclude) {
          mb.excludeStrEl.textContent = nextExclude;
          changedLines.add(mb.excludeLine);
        }
        if (mb.active === wantTargetParams) continue;
        mb.active = wantTargetParams;
        const parent = mb.excludeLine.parentNode;
        if (!parent) continue;
        if (wantTargetParams) {
          for (const el of mb.targetParamsLines) {
            parent.insertBefore(el, mb.excludeLine);
            changedLines.add(el);
          }
        } else {
          for (const el of mb.targetParamsLines) if (el.parentNode) el.remove();
        }
      }

      for (const pb of plainBlocks) {
        let text = pb.original;
        const pbOpt = (s.optimByTech && s.optimByTech[pb.docId]) || s.optim || "adamw_torch_8bit";
        if (ids.hf) text = text.split("google/gemma-4-E2B-it").join(ids.hf);
        if (ids.hf_base) text = text.replace(/google\/gemma-4-E2B(?!-it)/g, ids.hf_base);
        text = text
          .replace(/\br\s*=\s*\d+/g, `r=${s.rank}`)
          .replace(/\blora_alpha\s*=\s*\d+/g, `lora_alpha=${s.rank * 2}`)
          .replace(/\bnum_generations\s*=\s*\d+/g, `num_generations=${s.generations}`)
          .replace(/\bper_device_train_batch_size\s*=\s*\d+/g, `per_device_train_batch_size=${s.batch}`)
          .replace(/\bgradient_accumulation_steps\s*=\s*\d+/g, `gradient_accumulation_steps=${accum}`)
          .replace(/\bgradient_checkpointing\s*=\s*(?:True|False)/g, `gradient_checkpointing=${ckptStr}`)
          .replace(/\boptim\s*=\s*["'][^"']+["']/g, `optim=${optimCodeValue(pbOpt)}`)
          .replace(/\b(max_length|max_completion_length)\s*=\s*\d+/g, (_, k) => `${k}=${s.seq}`);
        if (isMoe) {
          if (wantTargetParams) {
            text = text.replace(
              /([ \t]*exclude_modules=)/,
              '    target_parameters=[\n        "experts.gate_up_proj",\n        "experts.down_proj",\n    ],\n$1',
            );
          }
          text = text.replace(
            'exclude_modules=r"model\\.(vision_tower|audio_tower)\\..*"',
            'exclude_modules=r"(model\\.(vision_tower|audio_tower)\\..*|.*router.*)"',
          );
        }
        if ((pb.docId === "lora" || pb.docId === "qlora") && wantEmbed) {
          const pleComment = wantPleWarn
            ? "    # 警告：在 E2B/E4B 上不要調整詞彙表大小或解凍 PLE；優先對 <unused*> 使用 trainable_token_indices\n"
            : "";
          const embedSnippet =
            pleComment +
            '    modules_to_save=["embed_tokens", "lm_head"],\n' +
            "    ensure_weight_tying=True,               # 讓綁定的輸入/輸出嵌入保持共享\n";
          if (pb.docId === "qlora") {
            text = text.replace(
              /^[ \t]*# (?:For custom tokens|自訂詞元)[^\n]*\n[ \t]*# (?:On 12B|12B)[^\n]*\n/m,
              embedSnippet,
            );
          } else {
            text = text.replace(/(peft_config\s*=\s*LoraConfig\([\s\S]*?)(\n\))/, `$1\n${embedSnippet.trimEnd()}$2`);
          }
        }
        if (pb.codeEl.textContent !== text) pb.codeEl.textContent = text;
      }

      if (flash && changedLines.size) flashLines(changedLines);
    };
  }

  const escapeHtml = (str) =>
    String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  /* ---------------------------------------------------------------- overview */
  const OVERVIEW_TERMS = [
    {
      id: "activations",
      label: "啟用值",
      stepId: "full",
      cta: "在完整微調中測試 \u2192",
      traceLabel: "啟用值",
      traceHtml:
        "前向傳播時儲存的中間層輸出，讓反向傳播能計算梯度——記憶體隨批次大小與序列長度成長。",
      orb: { pts: [[98, 45], [540, 45]], ms: 2000 },
      svg() {
        const layers = [0, 1, 2, 3]
          .map((i) => {
            const lx = 122 + i * 104;
            const wire =
              i < 3
                ? `<line x1="${lx + 82}" y1="45" x2="${lx + 100}" y2="45" class="lab-ov-wire--accent" />
                   <polygon points="${lx + 104},45 ${lx + 98},41.5 ${lx + 98},48.5" fill="var(--gemma-accent)" />`
                : "";
            return `
              <rect x="${lx}" y="24" width="82" height="42" rx="6" class="lab-ov-chip" />
              <text x="${lx + 41}" y="42" text-anchor="middle" class="lab-ov-title">層 ${i + 1}</text>
              <text x="${lx + 41}" y="56" text-anchor="middle" class="lab-ov-sub">Attn + MLP</text>
              <line x1="${lx + 41}" y1="66" x2="${lx + 41}" y2="100" stroke="var(--gemma-accent)" stroke-width="1.3" stroke-dasharray="3 2" />
              <polygon points="${lx + 41},104 ${lx + 37.5},98 ${lx + 44.5},98" fill="var(--gemma-accent)" />
              <rect x="${lx + 7}" y="104" width="68" height="24" rx="4.5" class="lab-ov-chip--accent" />
              <text x="${lx + 41}" y="119" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">act L${i + 1}</text>
              ${wire}
            `;
          })
          .join("");
        return `
          <rect x="112" y="80" width="414" height="58" rx="8" class="lab-ov-panel" />
          <text x="122" y="94" class="lab-ov-heading">VRAM 啟用值快取</text>
          <text x="516" y="94" text-anchor="end" class="lab-ov-sub">隨批次 \u00d7 seq_len 成長</text>
          <rect x="10" y="24" width="88" height="42" rx="6" class="lab-ov-chip--muted" />
          <text x="54" y="42" text-anchor="middle" class="lab-ov-title">輸入</text>
          <text x="54" y="56" text-anchor="middle" class="lab-ov-sub">批次 \u00d7 序列</text>
          <line x1="98" y1="45" x2="118" y2="45" class="lab-ov-wire--accent" />
          <polygon points="122,45 116,41.5 116,48.5" fill="var(--gemma-accent)" />
          <line x1="98" y1="45" x2="536" y2="45" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" opacity="0.5" />
          ${layers}
          <line x1="516" y1="45" x2="536" y2="45" class="lab-ov-wire--accent" />
          <polygon points="540,45 534,41.5 534,48.5" fill="var(--gemma-accent)" />
          <rect x="540" y="24" width="106" height="42" rx="6" class="lab-ov-chip--warn" />
          <text x="593" y="42" text-anchor="middle" class="lab-ov-title lab-ov-title--warn">Logits</text>
          <text x="593" y="56" text-anchor="middle" class="lab-ov-sub">下一個詞元分數</text>
        `;
      },
    },
    {
      id: "checkpointing",
      label: "檢查點",
      stepId: "full",
      cta: "在完整微調中切換 \u2192",
      traceLabel: "梯度檢查點",
      traceHtml:
        "丟棄層內部的啟用值，只儲存離開檢查點區段的那一個邊界張量（例如 <code>L3 out = L4 in</code>）；反向傳播只重算到最近的已儲存邊界，使啟用值 VRAM 減少約 65%。",
      orb: { pts: [[524, 97], [114, 97]], ms: 2200 },
      svg() {
        const layerX = [124, 184, 244, 354, 414, 474];
        const offBlocks = layerX
          .map((lx, i) => `
            <rect x="${lx}" y="9" width="50" height="17" rx="4" class="lab-ov-chip" />
            <text x="${lx + 25}" y="20.5" text-anchor="middle" class="lab-ov-mono">L${i + 1}</text>
            <rect x="${lx}" y="28" width="50" height="21" rx="4" class="lab-ov-chip--accent" />
            <text x="${lx + 25}" y="41.5" text-anchor="middle" class="lab-ov-sub lab-ov-mono--accent">完整啟用</text>
          `)
          .join("");
        const dashedBounds = [179, 239, 409, 469]
          .map(
            (bx) =>
              `<line x1="${bx}" y1="65" x2="${bx}" y2="128" stroke="var(--gemma-border-strong)" stroke-width="1" stroke-dasharray="2.5 2.5" />`,
          )
          .join("");
        const onBlocks = layerX
          .map((lx, i) => `
            <rect x="${lx}" y="66" width="50" height="19" rx="4" class="lab-ov-chip" />
            <text x="${lx + 25}" y="78.5" text-anchor="middle" class="lab-ov-mono">L${i + 1}</text>
            <rect x="${lx}" y="109" width="50" height="19" rx="4" class="lab-ov-chip--ghost" />
            <text x="${lx + 25}" y="121.5" text-anchor="middle" class="lab-ov-sub">已丟棄</text>
          `)
          .join("");
        return `
          <rect x="6" y="4" width="644" height="50" rx="7" class="lab-ov-panel" />
          <rect x="12" y="9" width="88" height="40" rx="5.5" class="lab-ov-chip" />
          <text x="56" y="25" text-anchor="middle" class="lab-ov-title">檢查點關</text>
          <text x="56" y="39" text-anchor="middle" class="lab-ov-sub">100% 啟用 VRAM</text>
          <line x1="294" y1="18" x2="354" y2="18" class="lab-ov-wire" />
          ${offBlocks}
          <rect x="550" y="9" width="94" height="40" rx="5.5" class="lab-ov-chip" />
          <text x="597" y="25" text-anchor="middle" class="lab-ov-title">快速反向</text>
          <text x="597" y="39" text-anchor="middle" class="lab-ov-sub">1.0\u00d7 步時間</text>

          <rect x="6" y="60" width="644" height="84" rx="7" class="lab-ov-panel" />
          <rect x="12" y="66" width="88" height="72" rx="5.5" class="lab-ov-chip--tool" />
          <text x="56" y="88" text-anchor="middle" class="lab-ov-title lab-ov-title--tool">檢查點開</text>
          <text x="56" y="103" text-anchor="middle" class="lab-ov-sub">約 35% 啟用 VRAM</text>
          <text x="56" y="118" text-anchor="middle" class="lab-ov-sub">僅邊界</text>

          <line x1="114" y1="75" x2="528" y2="75" class="lab-ov-wire--accent" />
          <line x1="524" y1="97" x2="114" y2="97" stroke="var(--gemma-border-strong)" stroke-width="1" />
          ${dashedBounds}
          <line x1="114" y1="64" x2="114" y2="128" stroke="var(--gemma-accent)" stroke-width="1.5" />
          <line x1="324" y1="62" x2="324" y2="128" stroke="var(--gemma-accent)" stroke-width="1.5" />
          ${onBlocks}

          <rect x="299" y="65" width="50" height="25" rx="4.5" class="lab-ov-chip--accent" />
          <text x="324" y="75.5" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">ckpt</text>
          <text x="324" y="86" text-anchor="middle" class="lab-ov-sub">1 個張量</text>

          <path d="M 294 103 Q 204 85 114 97" fill="none" stroke="var(--gemma-accent)" stroke-width="1.5" class="llm-ov-flow" />
          <path d="M 524 103 Q 424 85 324 97" fill="none" stroke="var(--gemma-accent)" stroke-width="1.5" class="llm-ov-flow" />
          <circle cx="114" cy="97" r="3.8" fill="var(--gemma-accent-fill)" stroke="var(--gemma-white)" stroke-width="1.1" />
          <circle cx="324" cy="97" r="3.8" fill="var(--gemma-accent-fill)" stroke="var(--gemma-white)" stroke-width="1.1" />

          <text x="114" y="139" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">x\u2080</text>
          <text x="324" y="139" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">L3 out = L4 in</text>
          <text x="456" y="139" text-anchor="middle" class="lab-ov-sub">重算在檢查點停止</text>

          <rect x="550" y="66" width="94" height="72" rx="5.5" class="lab-ov-chip--tool" />
          <text x="597" y="88" text-anchor="middle" class="lab-ov-title lab-ov-title--tool">\u221265% VRAM</text>
          <text x="597" y="103" text-anchor="middle" class="lab-ov-sub">約 1.3\u00d7 計算 \u21ba</text>
          <text x="597" y="118" text-anchor="middle" class="lab-ov-sub">有界重算</text>
        `;
      },
    },
    {
      id: "loss",
      label: "損失",
      stepId: "dpo",
      cta: "在 DPO 中比較 \u2192",
      traceLabel: "損失計算",
      traceHtml:
        "衡量模型輸出與目標訊號之間的差距——提示詞元遮罩為 <code>-100</code> 的僅完成交叉熵（SFT）、選中與拒絕之間的邊際（DPO），或群組獎勵（GRPO）。",
      orb: { pts: [[242, 74], [456, 74]], ms: 1300 },
      svg() {
        const bars = [
          ["\u2581mat", 0.58, true],
          ["\u2581rug", 0.24, false],
          ["\u2581floor", 0.12, false],
          ["\u2581bed", 0.06, false],
        ]
          .map(([tok, p, win], i) => {
            const y = 38 + i * 23;
            const bw = Math.round(p * 114);
            return `
              <text x="20" y="${y + 10}" class="lab-ov-mono ${win ? "lab-ov-mono--accent" : ""}">${tok}</text>
              <rect x="74" y="${y}" width="114" height="12" rx="4" class="lab-ov-chip" />
              <rect x="74" y="${y}" width="${bw}" height="12" rx="4" class="${win ? "lab-ov-chip--fill" : "lab-ov-chip--accent"}" />
              <text x="230" y="${y + 10}" text-anchor="end" class="lab-ov-mono">${Math.round(p * 100)}%</text>
            `;
          })
          .join("");
        return `
          <rect x="10" y="12" width="232" height="124" rx="8" class="lab-ov-panel" />
          <text x="20" y="28" class="lab-ov-heading">模型輸出 (\u0177)</text>
          ${bars}

          <line x1="242" y1="74" x2="262" y2="74" class="lab-ov-wire--accent" />
          <rect x="264" y="12" width="148" height="124" rx="8" class="lab-ov-panel" />
          <text x="276" y="28" class="lab-ov-heading">目標 (y)</text>
          <rect x="276" y="40" width="124" height="30" rx="6" class="lab-ov-chip--tool" />
          <text x="338" y="59" text-anchor="middle" class="lab-ov-mono lab-ov-mono--tool">"\u2581mat" = 100%</text>
          <text x="338" y="94" text-anchor="middle" class="lab-ov-mono">L = \u2212log(0.58)</text>
          <text x="338" y="112" text-anchor="middle" class="lab-ov-sub">交叉熵誤差</text>

          <line x1="412" y1="74" x2="450" y2="74" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="456,74 449,70 449,78" fill="var(--gemma-accent)" />

          <rect x="456" y="12" width="190" height="124" rx="8" class="lab-ov-panel" />
          <text x="468" y="28" class="lab-ov-heading">純量損失</text>
          <rect x="470" y="38" width="162" height="32" rx="6" class="lab-ov-chip--warn" />
          <text x="551" y="58.5" text-anchor="middle" class="lab-ov-title lab-ov-title--warn">L = 0.54</text>
          <text x="470" y="89" class="lab-ov-sub">SFT：僅完成損失</text>
          <text x="470" y="105" class="lab-ov-sub">DPO：配對對數比邊際</text>
          <text x="470" y="121" class="lab-ov-sub">GRPO：群組獎勵分數</text>
        `;
      },
    },
    {
      id: "gradients",
      label: "梯度",
      stepId: "full",
      cta: "在完整微調中追蹤 \u2192",
      traceLabel: "梯度",
      traceHtml:
        "反向傳播的導數（<code>\u2202L/\u2202W</code>），告訴每個可訓練權重該如何移動。梯度記憶體總量與可訓練參數數量成線性關係（凍結權重為 <code>0</code>）：純 <code>bf16</code> 時每參數 <code>2 位元組</code>，混合精度 <code>fp32</code> 梯度累積時每參數 <code>4 位元組</code>（以 <code>bf16</code> 計算、同時以 <code>fp32</code> 累積更新，避免精度損失）。",
      orb: { pts: [[574, 56], [288, 56]], ms: 1800 },
      svg() {
        const layers = [0, 1, 2]
          .map((i) => {
            const lx = 288 + i * 94;
            return `
              <rect x="${lx}" y="38" width="84" height="36" rx="5" class="lab-ov-chip" />
              <text x="${lx + 42}" y="59" text-anchor="middle" class="lab-ov-title">層 ${i + 1}</text>
              <rect x="${lx + 1}" y="82" width="82" height="20" rx="4" class="lab-ov-chip--accent" />
              <text x="${lx + 42}" y="95" text-anchor="middle" class="lab-ov-mono lab-ov-mono--turn">每參數 2\u20134 B</text>
            `;
          })
          .join("");
        return `
          <rect x="10" y="12" width="236" height="124" rx="8" class="lab-ov-panel" />
          <text x="22" y="28" class="lab-ov-heading">損失地貌</text>
          <path d="M 38 42 Q 128 134 218 42" fill="none" stroke="var(--gemma-border-strong)" stroke-width="2" stroke-linecap="round" />
          <line x1="68" y1="67" x2="104" y2="85" stroke="var(--gemma-accent)" stroke-width="2.2" stroke-linecap="round" />
          <polygon points="109,87.5 101,88 104,81" fill="var(--gemma-accent)" />
          <circle cx="68" cy="67" r="4.8" fill="var(--gemma-accent-fill)" />
          <text x="128" y="114" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">\u2212\u2207L 指向下坡</text>
          <text x="128" y="127" text-anchor="middle" class="lab-ov-sub">斜率 = \u2202L / \u2202W</text>

          <line x1="278" y1="74" x2="252" y2="74" class="lab-ov-wire--accent" />
          <polygon points="246,74 253,70 253,78" fill="var(--gemma-accent)" />

          <rect x="280" y="12" width="366" height="124" rx="8" class="lab-ov-panel" />
          <text x="292" y="28" class="lab-ov-heading">反向訊號（右 \u2192 左）</text>
          <line x1="574" y1="56" x2="288" y2="56" stroke="var(--gemma-accent)" stroke-width="2" class="llm-ov-flow" />
          ${layers}
          <rect x="574" y="38" width="62" height="36" rx="5" class="lab-ov-chip--warn" />
          <text x="605" y="59" text-anchor="middle" class="lab-ov-title lab-ov-title--warn">損失 L</text>
          <rect x="288" y="109" width="114" height="19" rx="4" class="lab-ov-chip--muted" />
          <text x="345" y="121.5" text-anchor="middle" class="lab-ov-sub">凍結時 0 B</text>
          <rect x="408" y="109" width="228" height="19" rx="4" class="lab-ov-chip" />
          <text x="522" y="121.5" text-anchor="middle" class="lab-ov-sub">混合精度累積：bf16 (2 B) 對 fp32 (4 B)</text>
        `;
      },
    },
    {
      id: "optimizer",
      label: "最佳化器",
      stepId: "full",
      cta: "檢查 VRAM \u2192",
      traceLabel: "最佳化器 (AdamW)",
      traceHtml:
        "結合 <code>bf16</code> 權重（<code>2 B</code>）與梯度（<code>2 B</code>）及兩個動量緩衝區（<code>m</code>、<code>v</code>）：8 位元 AdamW 每參數 <code>2 B</code>（合計每參數 <code>6 B</code>；在 E2B/E4B 上使用 TorchAO <code>adamw_torch_8bit</code> 量化 PLE 表），32 位元 AdamW 則每參數 <code>8 B</code>（合計每參數 <code>12 B</code>）。",
      svg() {
        const bytes = [
          ["權重 W", "2 B", "lab-ov-chip", ""],
          ["梯度 \u2207", "2 B", "lab-ov-chip--accent", "lab-ov-mono--accent"],
          ["8 位元 m、v", "2 B (6 B)", "lab-ov-chip--tool", "lab-ov-mono--tool"],
          ["fp32 m、v", "8 B (12 B)", "lab-ov-chip--warn", "lab-ov-mono--warn"],
        ]
          .map(([name, sz, cls, tcls], i) => {
            const bx = 22 + i * 154;
            return `
              <rect x="${bx}" y="102" width="148" height="26" rx="5" class="${cls}" />
              <text x="${bx + 74}" y="118.5" text-anchor="middle" class="lab-ov-mono ${tcls}">${name} \u00b7 ${sz}</text>
            `;
          })
          .join("");
        return `
          <rect x="10" y="6" width="114" height="29" rx="6" class="lab-ov-chip" />
          <text x="67" y="18.5" text-anchor="middle" class="lab-ov-title">權重 W</text>
          <text x="67" y="29.5" text-anchor="middle" class="lab-ov-sub">bf16（2 位元組）</text>

          <rect x="10" y="39" width="114" height="29" rx="6" class="lab-ov-chip--accent" />
          <text x="67" y="51.5" text-anchor="middle" class="lab-ov-title lab-ov-title--accent">梯度 \u2207</text>
          <text x="67" y="62.5" text-anchor="middle" class="lab-ov-sub">bf16（2 位元組）</text>

          <line x1="124" y1="20.5" x2="152" y2="20.5" class="lab-ov-wire" />
          <polygon points="158,20.5 151,16.5 151,24.5" fill="var(--gemma-border-strong)" />

          <line x1="124" y1="53.5" x2="152" y2="53.5" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="158,53.5 151,49.5 151,57.5" fill="var(--gemma-accent)" />

          <rect x="158" y="6" width="320" height="62" rx="7" class="lab-ov-chip--warn" />
          <text x="318" y="21.5" text-anchor="middle" class="lab-ov-title lab-ov-title--warn">AdamW 更新</text>
          <text x="318" y="35.5" text-anchor="middle" class="lab-ov-sub">8 位元 (2 B) 或 fp32 (8 B) m、v \u00b7 PLE 避免用 bnb</text>
          <text x="318" y="56.5" text-anchor="middle" class="lab-ov-mono">W' = W \u2212 lr \u00b7 (m\u0302 / (\u221av\u0302 + \u03b5) + \u03bbW)</text>

          <line x1="478" y1="37" x2="504" y2="37" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="510,37 503,33 503,41" fill="var(--gemma-accent)" />

          <rect x="510" y="14" width="136" height="46" rx="6" class="lab-ov-chip--tool" />
          <text x="578" y="34" text-anchor="middle" class="lab-ov-title lab-ov-title--tool">更新後 W'</text>
          <text x="578" y="49" text-anchor="middle" class="lab-ov-sub">下一步就緒</text>

          <rect x="10" y="78" width="636" height="60" rx="8" class="lab-ov-panel" />
          <text x="22" y="94" class="lab-ov-heading">每個可訓練參數的記憶體（BF16 權重 + 梯度）</text>
          <text x="634" y="94" text-anchor="end" class="lab-ov-mono lab-ov-mono--tool">6 B（8 位元）對 12 B (fp32)</text>
          ${bytes}
        `;
      },
    },
    {
      id: "lora",
      label: "LoRA",
      stepId: "lora",
      cta: "探索 LoRA \u2192",
      traceLabel: "LoRA 適配器",
      traceHtml:
        "凍結基礎權重 <code>W</code>，訓練薄薄的秩 <code>r</code> 適配器 <code>A</code>（<code>d<sub>in</sub> \u2192 r</code>）與 <code>B</code>（<code>r \u2192 d<sub>out</sub></code>），把梯度與最佳化器狀態從數 GB 縮小到數 MB。",
      svg() {
        const renderGrid = ({ x, y, cols, rows, cw, ch, cls, opacities, zero }) => {
          const w = cols * cw;
          const h = rows * ch;
          let cells = "";
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const cx = x + c * cw;
              const cy = y + r * ch;
              if (opacities) {
                const op = opacities[r * cols + c];
                cells += `<rect x="${cx}" y="${cy}" width="${cw}" height="${ch}" class="${cls}" fill-opacity="${op}" />`;
              } else if (zero) {
                cells += `<text x="${cx + cw / 2}" y="${cy + ch - 2}" text-anchor="middle" class="lab-ov-zero">0</text>`;
              }
            }
          }
          const vLines = Array.from({ length: cols - 1 }, (_, i) => `M ${x + (i + 1) * cw} ${y} V ${y + h}`).join(" ");
          const hLines = Array.from({ length: rows - 1 }, (_, i) => `M ${x} ${y + (i + 1) * ch} H ${x + w}`).join(" ");
          return `
            <rect x="${x}" y="${y}" width="${w}" height="${h}" class="lab-ov-mat" />
            ${cells}
            <path d="${vLines} ${hLines}" class="lab-ov-grid" />
            <rect x="${x}" y="${y}" width="${w}" height="${h}" class="lab-ov-mat-frame" />
          `;
        };
        const wMatrix = renderGrid({
          x: 118,
          y: 9,
          cols: 6,
          rows: 4,
          cw: 8,
          ch: 7,
          cls: "lab-ov-frozen-cell",
          opacities: [
            0.18, 0.08, 0.24, 0.12, 0.2, 0.1,
            0.1, 0.22, 0.14, 0.25, 0.09, 0.19,
            0.24, 0.13, 0.09, 0.18, 0.23, 0.11,
            0.12, 0.2, 0.22, 0.1, 0.15, 0.24,
          ],
        });
        const aMatrix = renderGrid({
          x: 112,
          y: 83,
          cols: 6,
          rows: 2,
          cw: 9,
          ch: 8,
          cls: "lab-ov-noise",
          opacities: [0.88, 0.24, 0.62, 0.14, 0.74, 0.38, 0.18, 0.82, 0.46, 0.92, 0.16, 0.66],
        });
        const bMatrix = renderGrid({
          x: 299,
          y: 83,
          cols: 2,
          rows: 4,
          cw: 10,
          ch: 9,
          zero: true,
        });
        return `
          <rect x="6" y="44" width="60" height="52" rx="6" class="lab-ov-chip" />
          <text x="36" y="65" text-anchor="middle" class="lab-ov-title">輸入 x</text>
          <text x="36" y="81" text-anchor="middle" class="lab-ov-sub">d_in 維度</text>

          <path d="M 66 70 H 82 V 29 H 98" class="lab-ov-wire" />
          <polygon points="102,29 96,25.5 96,32.5" fill="var(--gemma-border-strong)" />
          <path d="M 82 70 V 103 H 98" stroke="var(--gemma-accent)" stroke-width="1.8" fill="none" class="llm-ov-flow" />
          <polygon points="102,103 96,99.5 96,106.5" fill="var(--gemma-accent)" />

          <rect x="102" y="4" width="320" height="50" rx="7" class="lab-ov-chip--muted" />
          ${wMatrix}
          <text x="142" y="48" text-anchor="middle" class="lab-ov-sub">d_out \u00d7 d_in</text>
          <text x="296" y="20" text-anchor="middle" class="lab-ov-title">基礎權重 W（凍結）</text>
          <text x="296" y="34" text-anchor="middle" class="lab-ov-sub">d_in \u2192 d_out</text>
          <text x="296" y="46" text-anchor="middle" class="lab-ov-sub">梯度 0 位元組 \u00b7 最佳化器 0 位元組</text>

          <rect x="102" y="62" width="138" height="82" rx="6" class="lab-ov-chip--accent" />
          <text x="171" y="75" text-anchor="middle" class="lab-ov-title lab-ov-title--accent">適配器 A (d_in \u2192 r)</text>
          ${aMatrix}
          <text x="139" y="110" text-anchor="middle" class="lab-ov-sub">r \u00d7 d_in</text>
          <line x1="181" y1="99" x2="229" y2="99" class="lab-ov-wire" />
          <path d="M 184 99 C 192 99, 197 80, 205 80 C 213 80, 218 99, 226 99" class="lab-ov-bell" />
          <text x="205" y="110" text-anchor="middle" class="lab-ov-sub">N(0, \u03c3\u00b2)</text>
          <text x="171" y="125" text-anchor="middle" class="lab-ov-mono lab-ov-mono--turn">初始化：高斯雜訊</text>
          <text x="171" y="137" text-anchor="middle" class="lab-ov-sub">可訓練</text>

          <line x1="240" y1="103" x2="282" y2="103" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="286,103 280,99.5 280,106.5" fill="var(--gemma-accent)" />
          <rect x="243" y="93" width="38" height="20" rx="10" class="lab-ov-chip--fill" />
          <text x="262" y="106" text-anchor="middle" class="lab-ov-mono lab-ov-mono--inv">秩 r</text>

          <rect x="286" y="62" width="136" height="82" rx="6" class="lab-ov-chip--accent" />
          <text x="354" y="75" text-anchor="middle" class="lab-ov-title lab-ov-title--accent">適配器 B (r \u2192 d_out)</text>
          ${bMatrix}
          <text x="309" y="131" text-anchor="middle" class="lab-ov-sub">d_out \u00d7 r</text>
          <text x="372" y="98" text-anchor="middle" class="lab-ov-mono lab-ov-mono--turn">初始化：全為零</text>
          <text x="372" y="112" text-anchor="middle" class="lab-ov-mono">B = 0</text>
          <text x="372" y="128" text-anchor="middle" class="lab-ov-sub">可訓練</text>

          <path d="M 422 29 H 448 V 55" class="lab-ov-wire" />
          <path d="M 422 103 H 448 V 81" stroke="var(--gemma-accent)" stroke-width="1.8" fill="none" class="llm-ov-flow" />
          <circle cx="448" cy="68" r="13" class="lab-ov-chip--accent" />
          <text x="448" y="72" text-anchor="middle" class="lab-ov-title lab-ov-title--accent">+</text>

          <line x1="461" y1="68" x2="474" y2="68" stroke="var(--gemma-accent)" stroke-width="1.8" />
          <polygon points="478,68 472,64.5 472,71.5" fill="var(--gemma-accent)" />

          <rect x="478" y="10" width="172" height="122" rx="7" class="lab-ov-chip--tool" />
          <text x="564" y="30" text-anchor="middle" class="lab-ov-title lab-ov-title--tool">輸出 y (d_out)</text>
          <text x="564" y="47" text-anchor="middle" class="lab-ov-mono">W\u00b7x + (\u03b1/r)\u00b7B\u00b7A\u00b7x</text>
          <rect x="488" y="57" width="152" height="34" rx="5" class="lab-ov-chip" />
          <text x="564" y="71" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">步驟 0：B\u00b7A = 0</text>
          <text x="564" y="84" text-anchor="middle" class="lab-ov-sub">從基礎 W\u00b7x 開始</text>
          <text x="564" y="108" text-anchor="middle" class="lab-ov-sub">約 1% 參數訓練</text>
          <text x="564" y="121" text-anchor="middle" class="lab-ov-sub">產物：磁碟上數 MB</text>
        `;
      },
    },
    {
      id: "quantization",
      label: "量化",
      stepId: "qlora",
      cta: "探索 QLoRA \u2192",
      traceLabel: "量化（4 位元 NF4）",
      traceHtml:
        "把凍結的 <code>nn.Linear</code> 權重從 16 位元（每參數 <code>2 位元組</code>）壓縮為 4 位元 NormalFloat（<code>NF4</code>，16 個分位數等級，每參數約 <code>0.5 位元組</code>），再在每次矩陣乘法時即時把區塊反量化為 16 位元——使權重 VRAM 縮小約 4\u00d7，讓更大的模型能放進單張 GPU。",
      svg() {
        const bellY = (dx) => 80 - 44 * Math.exp(-(dx * dx) / (2 * 28 * 28));
        const curvePts = (cx) => {
          const pts = [];
          for (let dx = -72; dx <= 72; dx += 4) pts.push(`${cx + dx},${bellY(dx).toFixed(1)}`);
          return pts;
        };
        const leftPts = curvePts(101);
        const leftFill = `M 29,80 L ${leftPts.join(" L ")} L 173,80 Z`;
        const leftStroke = `M ${leftPts.join(" L ")}`;
        const midStroke = `M ${curvePts(335).join(" L ")}`;
        const bins = [-72, -52, -39, -29, -21, -14, -8, -2.5, 2.5, 8, 14, 21, 29, 39, 52, 72];
        const barSvg = bins
          .map((dx, i) => {
            const prev = i === 0 ? -78 : (bins[i - 1] + dx) / 2;
            const next = i === bins.length - 1 ? 78 : (dx + bins[i + 1]) / 2;
            const topY = bellY(dx);
            const bw = Math.max(2.2, next - prev - 1.2);
            const bh = Math.max(3, 80 - topY);
            return `<rect x="${(335 + prev).toFixed(1)}" y="${topY.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="1" class="lab-ov-qbin" />`;
          })
          .join("");
        return `
          <rect x="6" y="8" width="190" height="132" rx="8" class="lab-ov-panel" />
          <text x="18" y="23" class="lab-ov-heading">基礎權重 (BF16)</text>
          <line x1="22" y1="80" x2="180" y2="80" class="lab-ov-wire" />
          <path d="${leftFill}" class="lab-ov-bell-fill" />
          <path d="${leftStroke}" class="lab-ov-bell-line" />
          <text x="101" y="94" text-anchor="middle" class="lab-ov-sub">16 位元浮點數</text>
          <rect x="18" y="103" width="166" height="29" rx="5" class="lab-ov-chip" />
          <text x="101" y="116" text-anchor="middle" class="lab-ov-mono">每參數 2 位元組</text>
          <text x="101" y="127" text-anchor="middle" class="lab-ov-sub">每個權重 65,536 個等級</text>

          <line x1="196" y1="60" x2="228" y2="60" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="232,60 226,56.5 226,63.5" fill="var(--gemma-accent)" />
          <text x="214" y="51" text-anchor="middle" class="lab-ov-sub">4 位元</text>

          <rect x="232" y="8" width="206" height="132" rx="8" class="lab-ov-panel" />
          <text x="244" y="23" class="lab-ov-heading">量化為 16 個等級 (NF4)</text>
          <line x1="254" y1="80" x2="416" y2="80" class="lab-ov-wire" />
          ${barSvg}
          <path d="${midStroke}" class="lab-ov-bell-ghost" />
          <text x="335" y="94" text-anchor="middle" class="lab-ov-sub">16 個分位數區間 + 區塊縮放</text>
          <rect x="244" y="103" width="182" height="29" rx="5" class="lab-ov-chip--accent" />
          <text x="335" y="116" text-anchor="middle" class="lab-ov-mono lab-ov-mono--turn">每參數 0.5 位元組（約小 4\u00d7）</text>
          <text x="335" y="127" text-anchor="middle" class="lab-ov-sub">雙重量化縮小縮放值</text>

          <line x1="438" y1="60" x2="470" y2="60" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="474,60 468,56.5 468,63.5" fill="var(--gemma-accent)" />
          <text x="456" y="51" text-anchor="middle" class="lab-ov-sub">步</text>

          <rect x="474" y="8" width="176" height="132" rx="8" class="lab-ov-panel" />
          <text x="486" y="23" class="lab-ov-heading">QLORA 計算</text>
          <rect x="486" y="31" width="152" height="34" rx="5" class="lab-ov-chip" />
          <text x="562" y="45" text-anchor="middle" class="lab-ov-mono lab-ov-mono--accent">反量化區塊</text>
          <text x="562" y="58" text-anchor="middle" class="lab-ov-sub">4 位元 NF4 \u2192 16 位元暫存</text>
          <line x1="562" y1="65" x2="562" y2="75" class="lab-ov-wire--accent" />
          <polygon points="562,79 558.5,73 565.5,73" fill="var(--gemma-accent)" />
          <rect x="486" y="79" width="152" height="34" rx="5" class="lab-ov-chip--tool" />
          <text x="562" y="93" text-anchor="middle" class="lab-ov-title lab-ov-title--tool">16 位元矩陣乘法</text>
          <text x="562" y="106" text-anchor="middle" class="lab-ov-sub">丟棄副本 \u00b7 訓練 B\u00b7A</text>
          <text x="562" y="128" text-anchor="middle" class="lab-ov-sub">每步約慢 20\u201340%</text>
        `;
      },
    },
    {
      id: "embeddings",
      label: "訓練嵌入",
      stepId: "lora",
      cta: "在 LoRA 中切換 \u2192",
      traceLabel: "自訂詞元（<unused*> 對 modules_to_save）",
      traceHtml:
        "優先使用 Gemma 4 的 <code>6,227</code> 個保留 <code>&lt;unused*&gt;</code> 槽位搭配 <code>trainable_token_indices</code>（少於 <code>100K</code> 個權重，在 E2B/E4B PLE 上安全），而非透過 <code>modules_to_save</code> 解凍完整的 <code>262,144 \u00d7 d</code> 副本（僅限 <code>12B+</code> 詞彙表調整，<code>+0.74B\u20131.41B</code> 個參數）。用既有子詞把基礎模型轉為對話模型，兩者都不需要。",
      svg() {
        return `
          <rect x="6" y="4" width="180" height="140" rx="8" class="lab-ov-panel" />
          <text x="14" y="18" class="lab-ov-heading">1. 詞元情況</text>

          <rect x="214" y="4" width="228" height="140" rx="8" class="lab-ov-panel" />
          <text x="222" y="18" class="lab-ov-heading">2. PEFT 策略</text>

          <rect x="470" y="4" width="180" height="140" rx="8" class="lab-ov-panel" />
          <text x="478" y="18" class="lab-ov-heading">3. 額外嵌入成本</text>

          <rect x="12" y="26" width="168" height="33" rx="5" class="lab-ov-chip--muted" />
          <text x="96" y="40" text-anchor="middle" class="lab-ov-title">-it / subword ChatML</text>
          <text x="96" y="52.5" text-anchor="middle" class="lab-ov-sub">既有詞彙表詞元</text>
          <line x1="180" y1="42.5" x2="215" y2="42.5" class="lab-ov-wire" />
          <polygon points="220,42.5 214,39 214,46" fill="var(--gemma-border-strong)" />
          <rect x="220" y="26" width="216" height="33" rx="5" class="lab-ov-chip" />
          <text x="328" y="40" text-anchor="middle" class="lab-ov-title">嵌入維持凍結</text>
          <text x="328" y="52.5" text-anchor="middle" class="lab-ov-sub">僅 LoRA B\u00b7A（預設）</text>
          <line x1="436" y1="42.5" x2="471" y2="42.5" class="lab-ov-wire" />
          <polygon points="476,42.5 470,39 470,46" fill="var(--gemma-border-strong)" />
          <rect x="476" y="26" width="168" height="33" rx="5" class="lab-ov-chip--muted" />
          <text x="560" y="40" text-anchor="middle" class="lab-ov-mono">0 個額外參數</text>
          <text x="560" y="52.5" text-anchor="middle" class="lab-ov-sub">僅適配器數 MB</text>

          <rect x="12" y="65" width="168" height="36" rx="5" class="lab-ov-chip--tool" />
          <text x="96" y="80" text-anchor="middle" class="lab-ov-title lab-ov-title--tool">自訂詞元 (\u22646,227)</text>
          <text x="96" y="93" text-anchor="middle" class="lab-ov-sub">重用 &lt;unused0&gt;\u2013&lt;unused6226&gt;</text>
          <line x1="180" y1="83" x2="215" y2="83" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="220,83 214,79.5 214,86.5" fill="var(--gemma-accent)" />
          <rect x="220" y="65" width="216" height="36" rx="5" class="lab-ov-chip--tool" />
          <text x="328" y="80" text-anchor="middle" class="lab-ov-mono lab-ov-mono--tool">trainable_token_indices</text>
          <text x="328" y="93" text-anchor="middle" class="lab-ov-sub">僅所選列 \u00b7 E2B\u201331B</text>
          <line x1="436" y1="83" x2="471" y2="83" stroke="var(--gemma-accent)" stroke-width="1.8" class="llm-ov-flow" />
          <polygon points="476,83 470,79.5 470,86.5" fill="var(--gemma-accent)" />
          <rect x="476" y="65" width="168" height="36" rx="5" class="lab-ov-chip--tool" />
          <text x="560" y="80" text-anchor="middle" class="lab-ov-mono lab-ov-mono--tool">&lt;100K 個權重</text>
          <text x="560" y="93" text-anchor="middle" class="lab-ov-sub">保持 262K 與 PLE 完整</text>

          <rect x="12" y="107" width="168" height="33" rx="5" class="lab-ov-chip--warn" />
          <text x="96" y="121" text-anchor="middle" class="lab-ov-title lab-ov-title--warn">擴充詞彙表 (&gt;6,227)</text>
          <text x="96" y="133.5" text-anchor="middle" class="lab-ov-sub">resize_token_embeddings()</text>
          <line x1="180" y1="123.5" x2="215" y2="123.5" class="lab-ov-wire--warn" />
          <polygon points="220,123.5 214,120 214,127" fill="var(--gemma-status-warning)" />
          <rect x="220" y="107" width="216" height="33" rx="5" class="lab-ov-chip--warn" />
          <text x="328" y="121" text-anchor="middle" class="lab-ov-mono lab-ov-mono--warn">modules_to_save（僅 12B+）</text>
          <text x="328" y="133.5" text-anchor="middle" class="lab-ov-sub">embed_tokens \u2194 lm_head \u00b7 跳過 E2B/E4B</text>
          <line x1="436" y1="123.5" x2="471" y2="123.5" class="lab-ov-wire--warn" />
          <polygon points="476,123.5 470,120 470,127" fill="var(--gemma-status-warning)" />
          <rect x="476" y="107" width="168" height="33" rx="5" class="lab-ov-chip--warn" />
          <text x="560" y="121" text-anchor="middle" class="lab-ov-mono lab-ov-mono--warn">+0.74B\u20131.41B 個參數</text>
          <text x="560" y="133.5" text-anchor="middle" class="lab-ov-sub">+1.5\u20132.8 GB 完整副本</text>
        `;
      },
    },
  ];

  function pointOnPolyline(pts, t) {
    let total = 0;
    const segs = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const dx = pts[i + 1][0] - pts[i][0];
      const dy = pts[i + 1][1] - pts[i][1];
      const len = Math.hypot(dx, dy);
      segs.push({ x0: pts[i][0], y0: pts[i][1], dx, dy, len });
      total += len;
    }
    let dist = clamp(t, 0, 1) * total;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (dist <= seg.len || i === segs.length - 1) {
        const u = seg.len > 0 ? dist / seg.len : 0;
        return [seg.x0 + seg.dx * u, seg.y0 + seg.dy * u];
      }
      dist -= seg.len;
    }
    return pts[0];
  }

  function mountOverview(root, host) {
    if (!host || host.dataset.labOverviewReady === "true") return;
    host.dataset.labOverviewReady = "true";

    let activeIdx = 0;
    let orbRaf = 0;

    host.innerHTML = `
      <div class="llm-overview-pipe" role="region" aria-label="微調概念探索">
        <div class="llm-overview-pipe__head">
          <div class="llm-toolbar__group" role="tablist" aria-label="微調術語" data-role="lab-ov-tabs">
            <span class="llm-overview-pipe__kicker">概念</span>
            <div class="llm-seg lab-ov-seg" data-role="lab-ov-seg"></div>
          </div>
        </div>
        <svg class="lab-ov-svg" viewBox="0 0 656 148" data-role="lab-ov-svg" role="tabpanel" aria-label="微調術語的視覺說明"></svg>
        <div class="llm-overview-pipe__trace lab-ov-trace" data-role="lab-ov-trace"></div>
      </div>
    `;

    const segEl = host.querySelector('[data-role="lab-ov-seg"]');
    const svgEl = host.querySelector('[data-role="lab-ov-svg"]');
    const traceEl = host.querySelector('[data-role="lab-ov-trace"]');

    const isOverviewVisible = () => !root.dataset.step || root.dataset.step === "overview";

    const stopOrb = () => {
      if (orbRaf) {
        window.cancelAnimationFrame(orbRaf);
        orbRaf = 0;
      }
    };

    const startOrb = () => {
      stopOrb();
      if (reducedMotion() || !isOverviewVisible() || !OVERVIEW_TERMS[activeIdx].orb) return;
      const tick = (now) => {
        if (!host.isConnected || !isOverviewVisible()) {
          orbRaf = 0;
          return;
        }
        const orb = svgEl.querySelector('[data-role="lab-ov-orb"]');
        const halo = svgEl.querySelector('[data-role="lab-ov-orb-halo"]');
        const spec = OVERVIEW_TERMS[activeIdx].orb;
        if (orb && halo && spec) {
          const { pts, ms } = spec;
          const [px, py] = pointOnPolyline(pts, (now % ms) / ms);
          orb.setAttribute("cx", px.toFixed(1));
          orb.setAttribute("cy", py.toFixed(1));
          halo.setAttribute("cx", px.toFixed(1));
          halo.setAttribute("cy", py.toFixed(1));
        }
        orbRaf = window.requestAnimationFrame(tick);
      };
      orbRaf = window.requestAnimationFrame(tick);
    };

    const renderOverview = () => {
      if (!segEl.children.length) {
        segEl.innerHTML = OVERVIEW_TERMS.map(
          (item, i) =>
            `<button type="button" class="llm-seg__btn" role="tab" id="lab-ov-tab-${item.id}" data-ov-idx="${i}">${escapeHtml(item.label)}</button>`,
        ).join("");
      }
      segEl.querySelectorAll("[data-ov-idx]").forEach((btn) => {
        const isAct = Number(btn.dataset.ovIdx) === activeIdx;
        btn.classList.toggle("llm-seg__btn--active", isAct);
        btn.setAttribute("aria-selected", String(isAct));
        btn.tabIndex = isAct ? 0 : -1;
      });

      const cur = OVERVIEW_TERMS[activeIdx];
      let orbSvg = "";
      if (cur.orb && !reducedMotion()) {
        const [initX, initY] = cur.orb.pts[0];
        orbSvg = `<g pointer-events="none">
            <circle data-role="lab-ov-orb-halo" cx="${initX}" cy="${initY}" r="7" fill="var(--gemma-accent)" opacity="0.22" />
            <circle data-role="lab-ov-orb" cx="${initX}" cy="${initY}" r="3.4" fill="var(--gemma-accent-fill)" stroke="var(--gemma-white)" stroke-width="1" />
          </g>`;
      }

      svgEl.setAttribute("aria-labelledby", `lab-ov-tab-${cur.id}`);
      svgEl.innerHTML = `${cur.svg()}${orbSvg}`;

      if (!traceEl.children.length) {
        traceEl.innerHTML = OVERVIEW_TERMS.map(
          (item, i) => `
            <div class="lab-ov-trace__item" data-ov-trace-idx="${i}">
              <div class="llm-overview-pipe__trace-body">
                <strong class="lab-ov-trace__label">${escapeHtml(item.traceLabel)}:</strong>${item.traceHtml}
              </div>
              <button type="button" class="llm-overview-pipe__jump" data-llm-step="${item.stepId}">${escapeHtml(item.cta)}</button>
            </div>
          `,
        ).join("");
      }
      traceEl.querySelectorAll("[data-ov-trace-idx]").forEach((itemEl) => {
        const isAct = Number(itemEl.dataset.ovTraceIdx) === activeIdx;
        itemEl.classList.toggle("is-active", isAct);
        itemEl.setAttribute("aria-hidden", String(!isAct));
        const jumpBtn = itemEl.querySelector(".llm-overview-pipe__jump");
        if (jumpBtn) jumpBtn.tabIndex = isAct ? 0 : -1;
      });
    };

    const selectTab = (idx, focus) => {
      activeIdx = (idx + OVERVIEW_TERMS.length) % OVERVIEW_TERMS.length;
      renderOverview();
      startOrb();
      if (focus) {
        const activeBtn = segEl.querySelector(`[data-ov-idx="${activeIdx}"]`);
        if (activeBtn) activeBtn.focus();
      }
    };

    segEl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-ov-idx]");
      if (!btn) return;
      selectTab(Number(btn.dataset.ovIdx), false);
    });

    segEl.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        selectTab(activeIdx + 1, true);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        selectTab(activeIdx - 1, true);
      } else if (e.key === "Home") {
        e.preventDefault();
        selectTab(0, true);
      } else if (e.key === "End") {
        e.preventDefault();
        selectTab(OVERVIEW_TERMS.length - 1, true);
      }
    });

    root.addEventListener("llm:step", () => {
      if (isOverviewVisible()) startOrb();
      else stopOrb();
    });

    renderOverview();
    startOrb();
    window.requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
  }

  function stageCaptionFor(s, tech) {
    const t = s.technique;
    const isMoe = s.size && s.size.architecture === "moe";
    const embedActive = (t === "lora" || t === "qlora") && s.embed;
    if (!isMoe || t === "full") {
      return embedActive && tech.captionEmbed ? tech.captionEmbed : tech.caption;
    }
    const experts = s.moeExperts ? "共享層 + 128 個專家" : "僅共享層";
    const embedNote = embedActive ? " + 嵌入" : "";
    if (t === "qlora") {
      return `bnb 跳過 3D MoE 專家（保持 16 位元）；路由器凍結；${experts}${embedNote}進行適配。`;
    }
    if (t === "dpo") {
      return `bnb 跳過 3D MoE 專家（保持 16 位元）；路由器凍結；${experts}進行適配；停用的適配器 = 參考模型。`;
    }
    if (t === "grpo") {
      return `bnb 跳過 3D MoE 專家（保持 16 位元）；路由器凍結；${experts}進行適配；G 次 rollout，無 critic。`;
    }
    return `基礎模型 + 路由器維持凍結；B\u00b7A 適配${experts}${embedNote}。`;
  }

  /* ---------------------------------------------------------------- init */
  function init() {
    const root = document.getElementById("tuning-lab");
    if (!root || root.dataset.labReady === "true") return;
    root.dataset.labReady = "true";

    const $ = (id) => document.getElementById(id);
    mountOverview(root, $("lab-overview-widget"));
    const sizes = loadSizes();
    const state = {
      technique: "lora",
      size: sizes[0],
      rank: 16,
      generations: 4,
      embed: false,
      moeExperts: true,
      batch: 2,
      seq: 1024,
      ckpt: true,
      optim: OPTIM_DEFAULT.lora,
      optimByTech: { ...OPTIM_DEFAULT },
      gpu: 24,
      progress: 1,
      running: false,
    };

    /* ---- Markdown chapters in the terminal */
    const tContent = root.querySelector("[data-llm-terminal-content]");

    const params = new URLSearchParams(window.location.search);
    const hashStep = decodeURIComponent(window.location.hash.replace(/^#/, ""));
    let hashDocStep = "";
    if (hashStep && !TECHNIQUES[hashStep] && tContent) {
      try {
        const target = tContent.querySelector(`#${CSS.escape(hashStep)}`);
        const doc = target && target.closest(".llm-doc");
        if (doc) hashDocStep = doc.dataset.llmDoc || "";
      } catch (_) {
        hashDocStep = "";
      }
    }
    if (TECHNIQUES[hashStep]) state.technique = hashStep;
    else if (TECHNIQUES[hashDocStep]) state.technique = hashDocStep;
    else if (TECHNIQUES[root.dataset.step]) state.technique = root.dataset.step;
    else if (TECHNIQUES[params.get("t")]) state.technique = params.get("t");
    const wanted = sizes.find((x) => x.id === params.get("size"));
    if (wanted) state.size = wanted;

    // Live-sync checkpoint ids and hyperparameters inside opted-in .lab-code blocks.
    const syncCode = buildCodeSync(tContent);

    /* ---- controls */
    const sizeSelect = $("lab-size");
    sizes.forEach((sz) => {
      const opt = document.createElement("option");
      opt.value = sz.id;
      opt.textContent = sz.fullName;
      sizeSelect.appendChild(opt);
    });
    sizeSelect.value = state.size.id;
    if (sizes.length === 1 && sizes[0].id === "nominal") sizeSelect.closest(".lab-field").hidden = true;

    const rank = $("lab-rank");
    const generationsSelect = $("lab-generations");
    const embed = $("lab-embed");
    const moeExperts = $("lab-moe-experts");
    const batch = $("lab-batch");
    const seq = $("lab-seq");
    const ckpt = $("lab-ckpt");
    const optimSelect = $("lab-optim");
    const gpu = $("lab-gpu");
    const runBtn = $("lab-run");
    const workbench = $("lab-workbench");

    function placeWorkbench(id) {
      const slot = root.querySelector(`[data-lab-slot="${id}"]`);
      if (slot && workbench && workbench.parentElement !== slot) {
        slot.appendChild(workbench);
      }
    }

    sizeSelect.addEventListener("change", () => {
      state.size = sizes.find((x) => x.id === sizeSelect.value) || sizes[0];
      syncFieldVisibility();
      render({ flashCode: true });
      syncUrl();
      run();
    });
    rank.addEventListener("input", () => {
      state.rank = Number(rank.value);
      render({ flashCode: true });
    });
    rank.addEventListener("change", () => run());
    generationsSelect.addEventListener("change", () => {
      state.generations = Number(generationsSelect.value);
      render({ flashCode: true });
      run();
    });
    embed.addEventListener("change", () => {
      state.embed = embed.checked;
      render({ flashCode: true });
      run();
    });
    if (moeExperts) {
      moeExperts.checked = state.moeExperts;
      moeExperts.addEventListener("change", () => {
        state.moeExperts = moeExperts.checked;
        render({ flashCode: true });
        run();
      });
    }
    batch.addEventListener("change", () => {
      state.batch = Number(batch.value);
      render({ flashCode: true });
      run();
    });
    seq.addEventListener("change", () => {
      state.seq = Number(seq.value);
      render({ flashCode: true });
      run();
    });
    ckpt.addEventListener("change", () => {
      state.ckpt = ckpt.checked;
      render({ flashCode: true });
      run();
    });
    if (optimSelect) {
      optimSelect.addEventListener("change", () => {
        state.optim = optimSelect.value;
        state.optimByTech[state.technique] = state.optim;
        render({ flashCode: true });
        run();
      });
    }
    gpu.addEventListener("change", () => {
      state.gpu = Number(gpu.value);
      render();
      run();
    });
    runBtn.addEventListener("click", () => run());

    /* ---- stage, chart */
    const diagram = buildDiagram($("lab-stage"));
    const chart = buildLoss($("lab-loss"));

    /* ---- rendering */
    function syncUrl() {
      if (!state.size || state.size.id === "nominal") return;
      const url = new URL(window.location.href);
      if (state.size.id === sizes[0].id && !url.searchParams.has("size")) return;
      url.searchParams.set("size", state.size.id);
      window.history.replaceState(window.history.state, "", url);
    }

    function syncFieldVisibility() {
      const id = state.technique;
      const arch = state.size.architecture || "";
      for (const field of root.querySelectorAll(".lab-field[data-for]")) {
        const techOk = field.dataset.for.split(" ").includes(id);
        const archOk = !field.dataset.arch || field.dataset.arch.split(" ").includes(arch);
        field.hidden = !(techOk && archOk);
      }
    }

    function setTechnique(id, opts) {
      if (!TECHNIQUES[id]) return;
      const changed = state.technique !== id || Boolean(opts && opts.initial);
      state.technique = id;
      root.dataset.technique = id;
      placeWorkbench(id);
      syncFieldVisibility();
      if ((id === "lora" || id === "qlora") && changed && !embed.dataset.touched) {
        state.embed = false;
        embed.checked = false;
      }
      state.optim = state.optimByTech[id] || OPTIM_DEFAULT[id] || "adamw_torch_8bit";
      if (optimSelect) optimSelect.value = state.optim;
      render();
      if (changed) run();
    }
    embed.addEventListener("change", () => (embed.dataset.touched = "true"), { once: true });

    root.addEventListener("llm:step", (e) => {
      const step = e.detail && e.detail.step;
      if (TECHNIQUES[step]) setTechnique(step);
    });

    const fit = (ratio) => (ratio <= 0.85 ? ["放得下", "ok"] : ratio <= 1 ? ["吃緊", "warn"] : [`需要 ${Math.ceil(ratio)}\u00d7`, "over"]);

    function render(opts) {
      const s = state;
      const size = s.size;
      const est = estimate(s, size);
      const tech = TECHNIQUES[s.technique];
      syncCode(s, Boolean(opts && opts.flashCode));

      $("lab-rank-out").textContent = String(s.rank);
      const isQuant = s.technique === "qlora" || s.technique === "dpo" || s.technique === "grpo";
      const storedStr = fmtParams(size.params);
      const sizeParts = [];
      if (size.parameters && size.parameters !== storedStr) sizeParts.push(size.parameters);
      if (size.architecture === "moe" && isQuant) {
        sizeParts.push("bnb 將 128 個專家保持在 16 位元");
      } else if (size.parameters && size.parameters !== storedStr) {
        sizeParts.push(`儲存 ${storedStr}`);
      } else {
        sizeParts.push(`${storedStr} 個參數`);
      }
      $("lab-size-note").textContent = sizeParts.join(" \u00b7 ");

      const embedNote = $("lab-embed-note");
      if (embedNote) {
        const showEmbed = s.technique === "lora" || s.technique === "qlora";
        let note = "";
        let warn = false;
        if (showEmbed) {
          if (s.embed && size.pleParams > 0) {
            warn = true;
            note =
              "E2B/E4B 使用 PLE：避免 resize_token_embeddings() 或解凍 PLE——優先使用 <unused*> + trainable_token_indices（少於 100K 個權重）";
          } else if (s.embed) {
            note =
              "12B+ 詞彙表調整（搭配約低 5\u00d7 的嵌入學習率）；\u22646,227 個自訂詞元請使用 <unused*> + trainable_token_indices（少於 100K）";
          } else {
            note =
              "任何尺寸的自訂詞元（包括 E2B/E4B）都請重用 <unused*> + trainable_token_indices（少於 100K 個權重）";
          }
        }
        embedNote.textContent = note;
        embedNote.hidden = !note;
        if (warn) embedNote.setAttribute("data-warn", "true");
        else embedNote.removeAttribute("data-warn");
      }

      const optimNote = $("lab-optim-note");
      if (optimNote) {
        const fullRun = s.technique === "full";
        let note = "";
        let warn = false;
        if (est.pleTrap) {
          warn = true;
          note =
            size.pleParams > 0 && fullRun
              ? `PLE OOM 陷阱：bnb 將嵌入 + PLE 保持在 fp32（${fmtGB(est.embedFp32StateGB)} 最佳化器狀態）——請使用 adamw_torch_8bit`
              : `bnb 將可訓練嵌入保持在 fp32（${fmtGB(est.embedFp32StateGB)} 最佳化器狀態）——優先使用 adamw_torch_8bit`;
        } else if (s.optim === "adamw_torch_8bit") {
          note =
            size.pleParams > 0 && fullRun
              ? "TorchAO 8 位元 \u00b7 合計每參數 6 B（連 PLE 表一併量化）"
              : fullRun
                ? "TorchAO 8 位元 \u00b7 合計每參數 6 B（權重 2 B + 梯度 2 B + 狀態 2 B）"
                : "TorchAO 8 位元 \u00b7 狀態每參數 2 B（可訓練權重每參數 6 B）";
        } else if (s.optim === "paged_adamw_8bit") {
          note = "bnb 分頁 8 位元 \u00b7 適配器每參數 2 B；尖峰分頁到 CPU";
        } else if (s.optim === "adamw_bnb_8bit") {
          note = "bnb 8 位元 \u00b7 適配器每參數 2 B";
        } else if (s.optim === "adamw_torch_fused") {
          note = fullRun
            ? "純 bf16 動量 \u00b7 合計每參數 8 B（2+2+4）；有精度漂移風險"
            : "純 bf16 動量 \u00b7 狀態每參數 4 B（可訓練部分每參數 8 B）";
        } else if (s.optim === "adamw_torch_fused_fp32") {
          note = fullRun
            ? "32 位元 AdamW 狀態 \u00b7 合計每參數 12 B（2+2+8）"
            : "32 位元 AdamW 狀態 \u00b7 狀態每參數 8 B（可訓練部分每參數 12 B）";
        }
        optimNote.textContent = note;
        optimNote.hidden = !note;
        if (warn) optimNote.setAttribute("data-warn", "true");
        else optimNote.removeAttribute("data-warn");
      }

      const gpuNote = $("lab-gpu-note");
      if (gpuNote) {
        const notes = [];
        if (s.gpu === 16) {
          notes.push(
            isQuant
              ? "T4 使用 fp16（僅文字；視覺需要 bf16 GPU，E2B/E4B 音訊會溢位 fp16 並避開 NF4）"
              : "T4 沒有 bf16——fp16 僅限文字（視覺需要 bf16 GPU，E2B/E4B 音訊會溢位 fp16）",
          );
        }
        if (size.architecture === "moe" && isQuant) {
          notes.push("bnb 跳過 3D MoE 專家（保持 16 位元）；需要 80 GB，或 Unsloth 4 位元（約 21 GB）");
        }
        gpuNote.textContent = notes.join(" \u00b7 ");
        gpuNote.hidden = !notes.length;
      }

      const baseShare = 76;
      const baseBar = $("m-base-bar");
      const trainableBar = $("m-trainable-bar");
      if (s.technique === "full") {
        $("m-trainable").textContent = fmtParams(est.trainable);
        $("m-trainable-sub").textContent = `佔 ${fmtParams(size.params)} 的 100%`;
        if (baseBar) baseBar.style.width = "0%";
        trainableBar.style.width = `${baseShare}%`;
      } else {
        $("m-trainable").textContent = `+${fmtParams(est.trainable)}`;
        $("m-trainable-sub").textContent = `佔 ${fmtParams(size.params)} 的 +${fmtPct(est.pct)}`;
        if (baseBar) {
          baseBar.dataset.state = isQuant ? "quant" : "frozen";
          baseBar.style.width = `${baseShare}%`;
        }
        const addedWidth = clamp(1.5 + Math.sqrt(est.pct) * 5.2, 1.5, 100 - baseShare);
        trainableBar.style.width = `${addedWidth.toFixed(1)}%`;
      }

      $("m-vram").textContent = `~${fmtGB(est.total)}`;
      const [fitLabel, fitClass] = fit(est.ratio);
      const badge = $("m-fit");
      badge.textContent = `在 ${s.gpu} GB 上${fitLabel}`;
      badge.dataset.fit = fitClass;
      const scale = Math.max(est.total, s.gpu) * 1.06;
      const bar = $("m-vram-bar");
      const segs = { weights: est.weights, grads: est.grads, optim: est.optim, act: est.act + est.overhead };
      for (const seg of bar.querySelectorAll(".lab-vram__seg")) {
        seg.style.width = `${(segs[seg.dataset.seg] / scale) * 100}%`;
      }
      $("m-budget").style.left = `${(s.gpu / scale) * 100}%`;
      $("m-legend").innerHTML = [
        ["weights", `權重 ${fmtGB(est.weights)}`],
        ["grads", `梯度 ${fmtGB(est.grads)}`],
        ["optim", `最佳化器 ${fmtGB(est.optim)}`],
        ["act", `啟用值 ${fmtGB(est.act + est.overhead)}`],
      ].map(([k, label]) => `<span class="lab-legend__item" data-seg="${k}"><i></i>${label}</span>`).join("");

      $("m-speed").textContent = `${est.speed.toFixed(2)}\u00d7`;
      const speedSub = $("m-speed-sub");
      if (speedSub) speedSub.textContent = est.speedNote;
      $("m-artifact").textContent = fmtGB(est.artifact);
      $("m-artifact-sub").textContent = est.artifactNote;

      $("lab-stage-caption").textContent = stageCaptionFor(s, tech);
      root.dataset.oom = est.ratio > 1 ? "true" : "false";
      paintDiagram(diagram, s);
      paintLoss(chart, s, s.progress, est);
    }

    /* ---- simulated training run */
    let runId = 0;
    function run() {
      runId += 1;
      const id = runId;
      const est = estimate(state, state.size);
      const oom = est.ratio > 1;
      if (reducedMotion()) {
        state.progress = 1;
        render();
        return;
      }
      const start = performance.now();
      const duration = oom ? 480 : 2600;
      state.running = true;
      root.dataset.running = "true";
      runBtn.disabled = true;
      const step = (now) => {
        if (id !== runId || !document.body.contains(root)) return;
        const p = clamp((now - start) / duration, 0, 1);
        state.progress = p;
        paintLoss(chart, state, p, est);
        if (p < 1) {
          window.requestAnimationFrame(step);
        } else {
          state.running = false;
          root.dataset.running = "false";
          runBtn.disabled = false;
          render();
        }
      };
      window.requestAnimationFrame(step);
    }

    /* ---- boot */
    rank.value = String(state.rank);
    generationsSelect.value = String(state.generations);
    batch.value = String(state.batch);
    seq.value = String(state.seq);
    ckpt.checked = state.ckpt;
    if (optimSelect) optimSelect.value = state.optim;
    gpu.value = String(state.gpu);
    setTechnique(state.technique, { initial: true });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(init);
  }
})();
