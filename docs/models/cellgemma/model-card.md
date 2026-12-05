---
title: CellGemma 模型卡
description: "CellGemma（E4B）模型卡：架構、擾動預測的輸入與輸出、基準測試、最佳實務、訓練資料與預期用途。"
models: [cellgemma]
---
<div class="model-card-header" markdown>

![CellGemma 橫幅](../../assets/cellgemma/cellgemma_banner.png)

[Hugging Face](https://huggingface.co/google/cellgemma-e4b) \|
[GitHub][gemma-github] \|
[發佈部落格](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/) \|
[文件](inference.md)

**授權**：[Apache 2.0](https://gemma.ai/resources/apache-2/) \| **作者**：[Google DeepMind](https://deepmind.google/models/gemma/)

</div>

### 說明

CellGemma 是由 Google DeepMind 以 Gemma 4 E4B 架構打造的輕量開放模型，經微調後可預測細胞對擾動的反應。CellGemma 設計為可同時處理基準基因表現與擾動資訊。

CellGemma 是非對話式模型。它採用 Gemma 4 E4B 架構，並以人類蛋白質編碼基因符號擴充基礎分詞器的詞彙。它先在 scBaseCount、HCA 與 CellxGene 的非擾動單細胞 RNA-seq 資料上預訓練，任務包括細胞類型標註等，再於 10 個公開擾動資料集上微調，涵蓋小分子處理、單一與組合式 CRISPR 擾動、細胞激素與臨床研究。

CellGemma 預測的不是完整反應，而是相對於平均偏移基線的殘差。平均偏移捕捉了各種擾動共有的反應，因此 CellGemma 只需預測各擾動特有的、未被共享的反應。單一 CellGemma 檢查點涵蓋所有資料集與擾動類型，而 ExpressionDecoder 則依資料集而異。CellGemma 以兩階段系統運作：

- 第 1 階段（`CellGemma`）：僅解碼器語言模型，具備擴充的基因原生詞彙，可預測排序後的殘差差異表現基因（`+GENE` 為上調，`-GENE` 為下調）。
- 第 2 階段（`ExpressionDecoder`）：輕量的資料集專屬 MLP 解碼器（`decoders/<dataset>/`），可將第 1 階段排序後的基因輸出與基準表現，對應為連續的擾動後基因表現與對數倍數變化（LFC）向量。此存放庫提供以下預訓練解碼器：
    - 小分子：`tahoe, l1000, emeraldbay, sciplex`
    - CRISPR 基因擾動：`nadig/replogle, vcc, norman`
    - 細胞激素與臨床：`parse, dong, tisch`

### 輸入與輸出

- **輸入**：包含以下內容的文字提示：
    - 描述預測任務的前言指示；
    - 擾動與實驗條件（例如小分子的藥物名稱、SMILES 與濃度）；
    - 基準細胞，以其表現量最高的 1,000 個基因排序列表呈現（`Source:`）
    - 資料集範圍的平均偏移預測，以排序後的基因列表呈現（`Mean Global prediction:`）。
- **輸出**：相對於平均偏移預測、排序後的殘差差異表現基因列表（`+GENE` 為上調，`-GENE` 為下調）。

## 模型總覽

CellGemma 以 [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B){ data-model="gemma-4" } 為基礎，並以 20K 個人類蛋白質編碼基因符號擴充基礎分詞器。每個基因都編碼為單一詞元，而非拆成次詞片段。

E4B 中的「E」代表有效參數。E4B 採用逐層嵌入（Per-Layer Embeddings，PLE），為每個解碼器層的每個詞元提供各自的小型嵌入。這些表格雖然龐大，但僅用於快速查表，因此有效參數量遠小於總參數量。CellGemma 也承襲了 E4B 的混合注意力機制，交錯使用局部滑動視窗注意力與全域注意力，以保持推論快速且節省記憶體。為了最佳化長上下文的記憶體使用，全域層採用統一的鍵（Key）與值（Value），並套用比例式 RoPE（Proportional RoPE，p-RoPE）。

| **屬性** | **值** |
| --- | :---: |
| 基礎架構 | Gemma 4 E4B（密集） |
| 總參數量 | 8B（含嵌入） |
| 有效參數量 | 4.5B |
| 層數 | 42 |
| 滑動視窗 | 512 個詞元 |
| 上下文長度 | 16K 個詞元 |
| 詞彙量 | 282K |
| 支援的模態 | 文字 |
| 輸出 | 排序後的殘差差異表現基因（+GENE / -GENE） |

推論時，CellGemma 會相對於平均偏移基線，產生排序後的基因列表（+GENE / -GENE）。接著，輕量的資料集專屬 ExpressionDecoder 會將此列表轉換為連續的表現量與對數倍數變化（LFC）向量。

## 基準測試結果

CellGemma 的效能已在 10 項擾動基準測試中驗證，涵蓋 32 個保留泛化切分（包括未見過的擾動、未見過的藥物作用機制、未見過的捐贈者、未見過的細胞株，以及未見過的組合）。下表中的指標為 Pearson Δ。基準測試資料集的詳細資訊，請參閱「模型資料」一節。

| **資料集** | **切分** | **CellGemma** | **平均偏移基線** |
| --- | :---: | :---: | :---: |
| Tahoe | 未見過的擾動／細胞 | 0.76 ± 0.01 | 0.56 ± 0.02 |
| Tahoe | 未見過的擾動 | 0.56 ± 0.02 | 0.26 ± 0.02 |
| Tahoe | 未見過的作用機制 | 0.56 ± 0.01 | 0.30 ± 0.02 |
| Tahoe | 未見過的細胞株 | 0.73 ± 0.01 | 0.59 ± 0.02 |
| EmeraldBay | 未見過的擾動／細胞 | 0.48 ± 0.02 | 0.30 ± 0.02 |
| EmeraldBay | 未見過的擾動 | 0.25 ± 0.01 | 0.05 ± 0.01 |
| EmeraldBay | 未見過的作用機制 | 0.34 ± 0.02 | 0.08 ± 0.01 |
| EmeraldBay | 未見過的細胞株 | 0.43 ± 0.02 | 0.25 ± 0.02 |
| SciPlex | 未見過的擾動／細胞 | 0.23 ± 0.02 | 0.09 ± 0.02 |
| SciPlex | 未見過的擾動 | 0.28 ± 0.02 | 0.10 ± 0.01 |
| SciPlex | 未見過的作用機制 | 0.24 ± 0.04 | 0.11 ± 0.03 |
| L1000 | 未見過的擾動／細胞 | 0.38 ± 0.01 | 0.28 ± 0.01 |
| L1000 | 未見過的擾動 | 0.34 ± 0.01 | 0.18 ± 0.01 |
| L1000 | 未見過的細胞株 | 0.15 ± 0.01 | 0.13 ± 0.01 |
| Parse | 未見過的擾動／細胞 | 0.30 ± 0.01 | 0.20 ± 0.01 |
| Parse | 未見過的擾動 | 0.16 ± 0.01 | 0.06 ± 0.01 |
| Parse | 未見過的捐贈者 | 0.20 ± 0.02 | 0.16 ± 0.01 |
| Parse | 未見過的細胞類型 | 0.29 ± 0.02 | 0.21 ± 0.02 |
| Dong | 未見過的擾動／細胞 | 0.56 ± 0.10 | 0.39 ± 0.11 |
| Dong | 未見過的擾動 | 0.47 ± 0.06 | 0.36 ± 0.06 |
| Dong | 未見過的捐贈者 | 0.58 ± 0.05 | 0.47 ± 0.06 |
| Dong | 未見過的細胞類型 | 0.53 ± 0.06 | 0.50 ± 0.06 |
| Nadig/Replogle HepG2 | 未見過的擾動 | 0.57 ± 0.01 | 0.44 ± 0.01 |
| Nadig/Replogle Jurkat | 未見過的擾動 | 0.45 ± 0.02 | 0.35 ± 0.01 |
| Nadig/Replogle K562 | 未見過的擾動 | 0.45 ± 0.02 | 0.34 ± 0.01 |
| Nadig/Replogle RPE1 | 未見過的擾動 | 0.61 ± 0.02 | 0.54 ± 0.02 |
| VCC | 未見過的擾動 | 0.16 ± 0.02 | 0.11 ± 0.01 |
| Norman | 兩個基因皆見過 | 0.74 ± 0.02 | 0.53 ± 0.05 |
| Norman | 僅一個基因見過 | 0.49 ± 0.02 | 0.46 ± 0.02 |
| Norman | 兩個基因皆未見過 | 0.55 ± 0.03 | 0.48 ± 0.05 |
| TISCH | 研究內 | 0.53 ± 0.01 | 0.22 ± 0.01 |
| TISCH | 跨研究 | 0.28 ± 0.02 | 0.05 ± 0.01 |

## 快速入門

以下範例示範如何載入 `CellGemma` 與 `ExpressionDecoder`，以預測藥物擾動與基因敲降造成的轉錄變化。

首先，請在您的環境中安裝必要的相依套件：

```bash
pip install -U transformers torch accelerate safetensors huggingface_hub
```

### 1. 載入 `CellGemma` 與 `ExpressionDecoder`

```python
import json
from huggingface_hub import hf_hub_download
import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "google/cellgemma-e4b"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto", dtype=torch.bfloat16
).eval()


def load_hf_json(filename: str):
    """Download a JSON file from the CellGemma Hub repo."""
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts the expression change relative to baseline.
    The raw output goes through an ELU-like activation scaled by the control
    expression. This keeps negative deltas above baseline, so the predicted
    expression (baseline + delta) is never negative.
    Args:
        input_dim: Size of the input feature vector.
        hidden_dims: Hidden layer widths.
        max_exp_arg: Clamp on the exponent to avoid overflow.
    """
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str):
    """Load the named ExpressionDecoder and its global mean deltas."""
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas
```

### 2. 執行 `CellGemma` 生成與 `ExpressionDecoder` 重建

```python
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

controls_all = load_hf_json("controls_sample.json")

def load_control_cell(dataset: str, cell_idx: int, mean_deltas: dict):
    """Returns genes, control expression and mean-shift baseline."""
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline

def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Formats the top-k expressed genes, highest first, as a sentence."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])

def build_prompt(perturbation_text, genes, ctrl_expr, baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )

def generate(
    prompt: str, temperature: float = 0.7, max_new_tokens: int = 8192
) -> str:
    """Generates ranked residual DEGs (+GENE / -GENE) with CellGemma."""
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    return tokenizer.decode(
        outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()

def parse_genes(text: str, gene_to_idx: dict) -> tuple[list, list]:
    """Splits model output into known upregulated and downregulated genes."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down

def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    """Returns (predicted_expr, predicted_lfc) using the ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + task_oh
                )
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr

def predict(
    dataset: str,
    perturbation_text: str,
    cell_idx: int = 0,
    max_new_tokens: int = 8192,
):
    """Returns (text_output, predicted_expr, predicted_lfc) for one cell."""
    decoder, mean_deltas = load_decoder(dataset)
    genes, ctrl_expr, baseline = load_control_cell(
        dataset, cell_idx, mean_deltas
    )
    prompt = build_prompt(perturbation_text, genes, ctrl_expr, baseline)
    text = generate(prompt, max_new_tokens=max_new_tokens)
    predicted_expr, predicted_lfc = reconstruct(
        text, genes, ctrl_expr, baseline, decoder
    )
    return text, predicted_expr, predicted_lfc


# Drug perturbation (Tahoe)
drug_text, drug_expr, drug_lfc = predict(
    "tahoe",
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM",
)
# Genetic knockdown (K562), described with its knowledge-graph sentence
kg = load_hf_json("kg_sentences.json")
myc_kg = kg["MYC"].strip()
ko_text, ko_expr, ko_lfc = predict("k562", f"Gene knockdown: {myc_kg}")
print(f"Panobinostat text output: {drug_text[:200]}...")
print(f"Predicted expression shape: {drug_expr.shape}")
print(f"MYC knockdown text output: {ko_text[:200]}...")
print(f"Predicted expression shape: {ko_expr.shape}")
```

## 最佳實務

為獲得最佳效能，請使用以下設定與最佳實務：

### 1. 取樣參數

請使用以下取樣設定，與評估設定一致：

- `do_sample=True`
- `temperature=0.7`
- `max_new_tokens=8192`

### 2. 提示格式

CellGemma 是以固定的提示範本訓練而成，變更範本可能會降低預測品質。

- 將提示包裝在 Gemma 4 的對話格式中：`<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`。請以 `add_special_tokens=False` 進行分詞，以免重複加入 `<bos>`。
- 請保持各段落的順序，並使用完全相同的標籤：前言 → 擾動描述 → `Source:` → `Mean Global prediction:` → `Target:`。
- 請逐字使用「快速入門」範例中的前言。
- 請勿加入系統提示、`<|think|>` 詞元或自由形式的提問。CellGemma 是非對話式模型，不支援思考模式。

### 3. 輸入表現量前處理

基準表現量應以與訓練資料相同的方式處理：

- 將原始計數擬聚合、篩選為蛋白質編碼基因、依文庫大小正規化，並套用 `log1p`。
- 請使用大寫的 HGNC 基因符號。超出擴充詞彙的基因會以基礎 Gemma 4 分詞器進行分詞。
- 針對 `Source:`，請列出表現量大於零的前 1,000 個基因，由高至低排序。
- 針對 `Mean Global prediction:`，請使用您所用解碼器對應的 `mean_delta_global.json`，計算 `max(0, control + mean_delta_global)`，再以相同方式排序前 1,000 個基因。

### 4. 描述擾動

請使用訓練時出現的欄位格式：

- **小分子**：`Drug name:`、`Drug SMILES:` 與 `Concentration:`，並明確標示單位，例如 `0.5 uM`。
- **基因擾動**：`Gene knockdown:`，後接該基因在 `kg_sentences.json` 中的知識圖譜語句，而非僅寫基因符號。
- **細胞激素**：請寫出細胞激素的基因名稱，後接該基因在 `kg_sentences.json` 中的知識圖譜語句。例如，將 IFN-γ 寫為 `IFNG` 加上其語句。
- **臨床治療**：請以純文字寫出治療名稱。
- **組合式擾動**：請將每個擾動完整寫出，一個接一個，格式與單獨使用時相同。例如，雙重敲降就是連續兩個 `Gene knockdown:` 項目，各自附上自己的知識圖譜語句。

### 5. 選擇 ExpressionDecoder

- 請選擇資料集與您的檢測方法、細胞背景及正規化方式最相符的解碼器。例如，癌細胞株的單細胞藥物篩選請使用 `tahoe`，K562 CRISPRi 請使用 `k562`。
- 解碼器無法跨越正規化方式或定序技術不同的檢測方法使用（例如大量 L1000 與單細胞）。針對新的檢測方法，請以少量相符的資料重新訓練解碼器。

### 6. 輸出處理

- 請解析以 `+`（上調）或 `-`（下調）為前綴的詞元，並捨棄不在您資料集基因列表中的詞元。
- 排序具有意義：排在前面的基因，預測的殘差變化較大。將輸出傳入解碼器時，請保持順序。

## 模型資料

用於模型訓練的資料，以及資料的處理方式。

### 訓練資料集

CellGemma 的訓練資料集分為兩類：包含未經擾動之單細胞表現譜的預訓練資料集，以及涵蓋小分子、單一與組合式 CRISPR 篩選、免疫細胞激素與臨床病患世代的微調資料集。所有微調用的擾動資料集皆為公開資料。CellGemma 在各擾動資料集上的表現，請參閱「基準測試結果」一節。

- **預訓練資料集**
    - CZ CELLxGENE Discover & Human Cell Atlas (HCA)：精選的公開單細胞 RNA-seq 資料集，涵蓋多樣的人類原代組織、發育階段與疾病狀態。
    - scBaseCount：多物種單細胞基因表現語料庫，涵蓋人類與模式生物在 24 個物種中的轉錄體圖譜。
    - WikiCrow：源自文獻的人類蛋白質編碼基因功能摘要，提供文字形式的生物學背景、路徑描述與基因功能。
- **擾動微調資料集**
    - **小分子化學篩選**
        - Tahoe-100M：高通量組合條碼單細胞化學篩選，描繪多種人類癌細胞株在廣泛劑量範圍內接觸小分子文庫後的表現。
        - SciPlex 3：針對癌細胞株（A549、K562、MCF7）以多種濃度的小分子處理的單細胞化學篩選，並標註作用機制。
        - EmeraldBay：單細胞癌症藥理學篩選，描繪癌細胞株對標靶小分子與組合療法的轉錄體反應。
        - LINCS L1000：高通量大量化學篩選，描繪數千種小分子在廣泛人類癌細胞株 panel 中的表現。
    - **基因擾動篩選**
        - Norman Combinatorial CRISPRa：於 K562 細胞中進行的單細胞 CRISPR 活化 Perturb-seq，描繪轉錄因子與訊號傳遞分子的單一與成對活化。
        - Nadig & Replogle Perturb-seq：基因組規模的單細胞 CRISPR 干擾篩選，描繪四種細胞株（HepG2、Jurkat、K562 與 RPE1）中必需與非必需基因的敲降。
        - Virtual Cell Challenge (VCC)：單細胞 CRISPR 敲降篩選，描繪人類胚胎幹細胞中的基因敲降。
    - **細胞激素擾動與臨床微環境世代**
        - Parse 10M PBMC：針對多位人類捐贈者的周邊血液單核細胞，以廣泛的細胞激素組合刺激後進行的組合式單細胞 RNA-seq 篩選。
        - Dong PBMC：在單一與組合式細胞激素刺激下，描繪周邊血液單核細胞亞群的單細胞圖譜。
        - TISCH2 Clinical Cohorts：接受臨床治療之臨床世代的病患腫瘤微環境單細胞圖譜。

### 資料前處理

訓練資料經過多種資料清理與過濾方法：

- **轉錄體格式**：原始單細胞計數經過擬聚合、篩選為蛋白質編碼基因、依文庫大小正規化，並進行 `log1p` 轉換。
- **CSAM 過濾**：資料準備過程的多個階段皆套用了嚴格的 CSAM（兒童性虐待內容）過濾，以確保排除有害與非法內容。
- **敏感資料過濾**：為了讓 Gemma 預訓練模型安全可靠，訓練集採用自動化技術，過濾掉特定個人資訊與其他敏感資料。
- **其他方法**：依據[我們的政策](https://ai.google/static/documents/ai-responsibility-update-published-february-2025.pdf)，依內容品質與安全性進行過濾。

## 倫理與安全

CellGemma 是專為預測細胞對擾動的反應而微調的專門生物模型。與通用語言模型不同，它不經過對話對齊、指令遵循安全微調或對話層級的審核。CellGemma 嚴格來說是非對話式模型，無法透過提示工程使其具備對話能力，因為其學到的行為與輸出專門用於基因符號。開發期間的安全緩解措施著重於資料過濾，以減少接觸有害內容、個人資訊與低品質資料，並遵循 [Google 的 AI 原則](https://ai.google/principles/)。

由於 CellGemma 產出的是基因列表，而非開放式、面向使用者的對話文字，傳統的對話安全風險並不會出現在其直接輸出中。安全與可靠性的考量，轉而出現在下游如何解讀與應用這些生物學預測。

開發者與部署者有責任評估並實施應用層級的防護措施，例如實驗室驗證，以及對照生物學基準控制組進行驗證，以符合其特定的研究用途。

## 用途與限制

CellGemma 有一些使用者應注意的限制。

### 預期用途

CellGemma 是專門的生物預測模型，不適用於通用自然語言對話。CellGemma 會根據基準細胞表現與擾動的輸入內容產生基因列表，可用於多種下游應用。以下潛在用途清單並非詳盡無遺，其目的在於提供背景資訊，說明模型建立者在訓練與開發過程中考慮過的可能使用情境。

- **臨床前探索與轉譯研究**
    - In Silico 化合物篩選：計算多種小分子預測的轉錄變化，以在體外測試前優先排序候選化合物。
    - 標靶優先排序：以 In Silico 方式評估單一與組合式基因敲降，以識別並排序候選治療標靶。
    - 作用機制（MoA）探索：分析預測的殘差差異表現圖譜，以針對藥物路徑與細胞下游反應提出假設。

- **計算生物學與基礎模型研究**
    - 跨條件泛化：針對保留的細胞株、未經表徵的化合物，以及多樣的捐贈者或組織背景，建模轉錄變異。
    - 組合式擾動建模：針對組合式介入（例如雙基因 CRISPR 篩選），在組合式實驗室資料稀少的情況下，提出初步假設。
    - 遷移學習與自訂微調：作為預訓練的生物學骨幹，供研究人員針對專門檢測方法、專有的單細胞擾動篩選或自訂解碼器進行微調。

### 限制

- **僅限研究用途**：CellGemma 嚴格限於研究用途，不得用於臨床診斷、病患照護或醫療決策。
- **需要實驗驗證**：模型預測反映了從高通量實驗篩選中學到的統計模式。所有生物學假設與候選標靶都應在實驗室環境中獨立驗證。
- **資料集校準**：連續表現量重建仰賴基準對照圖譜與適合該資料集的 ExpressionDecoder。將解碼器套用於正規化方式不同的新檢測方法時，需要重新訓練解碼器。

### 倫理考量與風險

在建立開放語言模型的過程中，我們審慎考量了以下事項：

- **偏見與公平性**
    - 以大規模真實世界的文字與圖像資料訓練的模型，可能反映訓練資料中蘊含的社會文化偏見。
    - CellGemma 的訓練資料經過安全過濾，以降低此類偏見的風險。
- **錯誤資訊與誤用**
    - 若未經實驗驗證，模型預測可能被誤解或誤用，進而得出錯誤、誤導或有害的結論。
    - 模型負責任使用的指南，請參閱[負責任生成式 AI 工具包][responsible-ai]。
- **透明度與問責**
    - 本模型卡彙整了模型架構、能力、限制與評估流程的詳細資訊。
    - 一個負責任開發的開放模型，能讓 AI 生態系中的開發者與研究人員都取得生物基礎模型技術，進而分享創新。

### 已識別的風險與緩解措施

- **惡意用途的誤用**：技術限制，以及對開發者與終端使用者的教育，有助於緩解模型的惡意應用。我們也提供教育資源與通報機制，供使用者檢舉誤用。
- **隱私侵害**：模型以經過過濾、移除特定個人資訊與其他敏感資料的資料進行訓練。我們鼓勵開發者採用隱私保護技術，遵循隱私法規。
- **偏見的延續**：我們鼓勵在模型訓練、微調與其他使用情境中持續監測（使用評估指標、人工審查），並探索去偏見技術。

### 優點

CellGemma 是一個輕量開放模型，可預測多種擾動造成的轉錄反應。我們很期待看到開發者如何使用與調整此模型，應用於 In Silico 化合物篩選、基因標靶優先排序，以及探索新穎的細胞機制。

此模型從設計之初就以負責任的 AI 開發為目標，與其他 Gemma 家族模型相同。

--8<-- "glossary.md"
