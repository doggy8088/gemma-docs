---
title: CellGemma 互動示範
description: 在瀏覽器中使用 CellGemma 互動探索單細胞藥物與 CRISPR 基因敲降預測。
models: [cellgemma]
hide:
  - toc
---

# CellGemma 互動示範

直接在瀏覽器中探索 [CellGemma](model-card.md) 如何預測單細胞轉錄反應。選擇作用於 A549 肺細胞的小分子藥物（例如 Panobinostat、Dasatinib 或 Trametinib），或作用於 K562 細胞的 CRISPR 基因敲降（例如 `MYC` 或 `DNMT1`），查看預測的放射狀表現量變化，以及表現量上升與下降最多的基因。

<div class="demo-embed demo-embed--wide">
  <button
    type="button"
    class="demo-fullscreen-btn"
    aria-label="Toggle full screen"
    title="Toggle full screen"
    onclick="const embed = this.closest('.demo-embed'); if (!document.fullscreenElement) { embed.requestFullscreen(); } else { document.exitFullscreen(); }"
  >
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="currentColor">
      <path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/>
    </svg>
    <span>全螢幕</span>
  </button>
  <iframe
    src="https://google-cellgemma.hf.space"
    title="CellGemma Perturbation Studio interactive demo"
    loading="lazy"
    allow="clipboard-read; clipboard-write; fullscreen"
    allowfullscreen
  ></iframe>
</div>

若內嵌示範無法載入，請[直接在 Hugging Face 上開啟](https://huggingface.co/spaces/google/cellgemma)。想用 Python 執行相同的兩階段管線嗎？請參閱[擾動預測指南](inference.md)。
