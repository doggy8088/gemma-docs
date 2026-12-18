---
title: DataGemma
description: DataGemma 是 2024 年的研究發布，探索如何以 Data Commons 的統計資料為 Gemma 2 模型接地。託管端點與配套的 Colab 筆記本已停用。
models: [datagemma]
source_url: "https://ai.google.dev/gemma/docs/datagemma.md.txt"
---
# DataGemma

!!! note "2024 年研究發布，已完成"
    DataGemma 是 2024 年的研究發布。託管的 DataGemma 端點與配套的 Colab 筆記本已停用。開發者若想在今天以 Data Commons 為 Gemini 與其他 AI 模型接地，可使用 [Data Commons MCP Server](https://docs.datacommons.org/mcp/)。

DataGemma 曾是一款研究工具，探索如何運用 [Data Commons](https://datacommons.org/) 儲存庫中公開的統計資料，回答以淺白語言提出的問題。此專案使用經過微調的 [Gemma 2](../gemma-2/index.md) 版本、搭載 Gemini 1.5 Pro 的 [Gemini API](https://ai.google.dev/gemini-api)，以及一組為查詢 Data Commons 而打造的函式庫。

DataGemma 探索了兩種以 Data Commons 統計資料為回應接地的技術：

- **檢索交錯生成**（Retrieval-Interleaved Generation, RIG）：Gemma 2 的變體，經過微調，能識別何時應以 Data Commons 的統計資訊取代生成的數字。模型權重仍可在 [Kaggle](https://www.kaggle.com/models/google/datagemma-rig){ data-model="datagemma" } 與 [Hugging Face](https://huggingface.co/google/datagemma-rig-27b-it){ data-model="datagemma" } 上取得，供參考。
- **檢索增強生成**（Retrieval-Augmented Generation, RAG）：Gemma 2 的變體，經過微調，能從 Data Commons 檢索相關的統計查詢，並為 Gemini 1.5 Pro 建立擴展提示。模型權重仍可在 [Kaggle](https://www.kaggle.com/models/google/datagemma-rag){ data-model="datagemma" } 與 [Hugging Face](https://huggingface.co/google/datagemma-rag-27b-it){ data-model="datagemma" } 上取得，供參考。

如需研究與技術細節，請見 [DataGemma 技術論文](https://datacommons.org/link/DataGemmaPaper){ data-model="datagemma" }。

## 深入了解

### [Data Commons MCP Server](https://docs.datacommons.org/mcp/)

運用 Data Commons MCP Server，在今天以 Data Commons 為 Gemini、Gemma 與其他 AI 模型接地。

### [Hugging Face 上的 DataGemma](https://huggingface.co/collections/google/datagemma-release){ data-model="datagemma" }

在 Hugging Face 上查看已封存的 DataGemma RIG 與 RAG 模型卡與權重。

### [Kaggle 上的 DataGemma RIG](https://www.kaggle.com/models/google/datagemma-rig){ data-model="datagemma" }

在 Kaggle 上查看已封存的 DataGemma RIG 模型卡與權重。

### [Kaggle 上的 DataGemma RAG](https://www.kaggle.com/models/google/datagemma-rag){ data-model="datagemma" }

在 Kaggle 上查看已封存的 DataGemma RAG 模型卡與權重。
