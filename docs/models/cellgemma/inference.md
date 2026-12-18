---
title: 以 CellGemma 預測細胞擾動
description: 使用 CellGemma 與 ExpressionDecoder，透過 Hugging Face Transformers 執行單細胞藥物與 CRISPR 基因敲降預測。
models: [cellgemma]
frameworks: [transformers, pytorch]
colab: https://colab.research.google.com/github/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb
---

# 以 CellGemma 預測細胞擾動

CellGemma 是一個以 Gemma 4 E4B 為基礎的開放生物學基礎模型。與對話型 Gemma 模型不同，它不會聊天，也不會回答開放式問題。它的作用是接收一個細胞的基準基因表現與一項擾動（例如小分子藥物或基因敲降），預測細胞的轉錄體如何隨之改變。

為了讓基因層級的建模能在語言模型中順利運作，CellGemma 將 Gemma 4 的分詞器擴充了 20,000 個人類蛋白質編碼基因符號，讓每個基因都對應單一詞元。

!!! tip "在瀏覽器中試用 CellGemma"
    想在撰寫任何程式碼之前先探索 CellGemma 嗎？可以在 [CellGemma Hugging Face Space](https://huggingface.co/spaces/google/cellgemma) 互動式地試用藥物與基因敲降預測。

## 兩階段管線如何運作

細胞受到擾動時，轉錄反應中有很大一部分是資料集中多種處理方式共通的。CellGemma 不從頭預測整個擾動後的表現輪廓，而是只預測**殘差**——也就是超出資料集整體平均偏移基線的擾動特異性變化。

推論分兩個階段進行：

1. **第 1 階段**（`CellGemma`）：單一 Gemma 4 E4B 檢查點會接收控制組細胞的基準表現（`Source:`）以及資料集平均偏移基線（`Mean Global prediction:`），兩者皆以表現量最高的前 1,000 個基因的排序清單表示。它會輸出殘差差異表現基因的排序清單（`+GENE` 表示上調，`-GENE` 表示下調），依變化幅度排序。
2. **第 2 階段**（`ExpressionDecoder`）：一個輕量、資料集專屬的 MLP 解碼器（`decoders/<dataset>/`）會將這些排序後的 `+GENE` / `-GENE` 詞元與基準表現轉換回連續的擾動後基因表現與對數倍數變化（LFC）向量。

<!-- notebook:skip-start -->
<figure class="figure" markdown>
<!-- notebook:skip-end -->
![CellGemma two-stage residual perturbation pipeline](../../assets/cellgemma/cellgemma_architecture.svg)
<!-- notebook:skip-start -->
<figcaption>CellGemma 的兩階段殘差管線：經過微調的 Gemma 4 E4B 檢查點預測排序後的殘差基因詞元，而資料集專屬的 ExpressionDecoder 會將其與繞過的平均偏移基線結合，重建連續表現量與對數倍數變化。</figcaption>
</figure>
<!-- notebook:skip-end -->

請依檢測方法與細胞情境選擇相符的解碼器。[Hugging Face 儲存庫](https://huggingface.co/google/cellgemma-e4b)提供涵蓋小分子篩選（例如 `tahoe`）、CRISPR 基因敲降（例如 `k562`）、細胞激素與臨床族群的預訓練解碼器。

## 1. 載入 CellGemma 與 ExpressionDecoder

使用 Hugging Face Transformers，以 `bfloat16` 載入 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) 的分詞器與權重：

```python { .notebook-cell }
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
    MODEL_ID,
    device_map="auto",
    dtype=torch.bfloat16,
).eval()

print(f"Loaded {MODEL_ID} on {model.device}.")
```

!!! tip "在較小的 GPU 上執行"
    以完整 `bfloat16` 執行 CellGemma 約需 18 GB 視訊記憶體。若使用較小的 GPU（例如 16 GB 的 T4），可以安裝 `bitsandbytes`，並以 4 位元精度載入權重，搭配 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)`。請注意，4 位元量化僅適用於輕量示範——其準確度尚未經過正式基準測試。

接著，定義 `ExpressionDecoder` 架構，並從 Hub 儲存庫載入隨附的輔助檔案：

- `controls_sample.json` — 各支援資料集的未擾動控制組細胞樣本。
- `kg_sentences.json` — 目標基因的知識圖譜功能描述（用於描述 CRISPR 基因敲降與細胞激素）。
- `decoders/<dataset>/` — 預訓練的 MLP 權重與資料集整體的 `mean_delta_global.json` 偏移量。

請注意 `ExpressionDecoder.forward()` 如何對依控制組表現量縮放的負向 delta 套用指數軟箝制——這保證預測表現量（`baseline + delta`）永遠不會低於零。

```python { .notebook-cell }
def load_hf_json(filename: str, repo_id: str = MODEL_ID):
    """Download and parse a JSON file from the CellGemma Hub repository."""
    with open(hf_hub_download(repo_id, filename), encoding="utf-8") as f:
        return json.load(f)


controls_data = load_hf_json("controls_sample.json")
kg_sentences = load_hf_json("kg_sentences.json")


class ExpressionDecoder(nn.Module):
    """MLP that reconstructs expression deltas from rank features and baseline expression.

    Concatenates the baseline `control_expression` to the feature vector (`input_dim + 1`),
    applies `BatchNorm1d`, passes the result through the MLP, and softly clamps negative
    deltas so that `baseline + delta >= 0`.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        max_exp_arg: float = 88.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load a dataset-specific ExpressionDecoder and its global mean deltas."""
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


tahoe_decoder, tahoe_mean_deltas = load_decoder("tahoe")
k562_decoder, k562_mean_deltas = load_decoder("k562")
print("Loaded `tahoe` (drug) and `k562` (genetic) ExpressionDecoders.")
```

## 2. 設定擾動提示格式

CellGemma 是以嚴格的提示結構訓練而成。請依序保留各個區段，並保持指示前言不變——改寫前言、加入系統提示，或插入 `<|think|>` 詞元都可能降低預測品質。

| 區段 | 內容 |
| :--- | :--- |
| **指示** | 描述殘差擾動預測任務的固定前言。 |
| **擾動中繼資料** | 藥物：`Drug name:`、`Drug SMILES:` 與 `Concentration:`（須標明單位）。基因敲降：`Gene knockdown:`，後接目標基因取自 `kg_sentences.json` 的知識圖譜語句。 |
| **`Source:`** | 控制組細胞中表現量為正的前 1,000 個基因，依表現量由高至低排序。 |
| **`Mean Global prediction:`** | `max(0, control_expr + mean_delta_global)` 的前 1,000 個基因，提供 CellGemma 據以預測殘差的基準線。 |

定義輔助函式，載入控制組細胞、排序其表現量最高的基因，並為小分子與基因敲降組裝提示：

```python { .notebook-cell }
PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)


def load_control_cell(
    dataset: str, cell_idx: int, mean_deltas: dict[str, float]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (genes, control expression, mean-shift baseline) for one cell."""
    controls = controls_data[dataset]
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(
        controls["cells"][cell_idx]["expression"], dtype=np.float32
    )
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def build_source_sentence(
    expr: np.ndarray, gene_names: list[str], top_k: int = 1000
) -> str:
    """Format an expression vector into a rank-ordered top-K gene sentence."""
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def build_prompt(
    perturbation_text: str,
    gene_names: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
) -> str:
    """Assemble the fixed CellGemma perturbation prompt template."""
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {build_source_sentence(ctrl_expr, gene_names)}\n\n"
        f"Mean Global prediction: {build_source_sentence(baseline, gene_names)}\n"
        "Target: "
    )


def drug_perturbation_text(
    drug_name: str, smiles: str, concentration_um: float
) -> str:
    """Format small-molecule perturbation metadata."""
    return (
        f"Drug name: {drug_name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration_um} uM"
    )


def knockdown_perturbation_text(target_gene: str) -> str:
    """Format a genetic knockdown using the target's knowledge-graph sentence."""
    return f"Gene knockdown: {kg_sentences[target_gene].strip()}"
```

讓我們從 `tahoe` 資料集選取一個控制組細胞，並為 **Panobinostat**（濃度 `0.5 uM`）建立藥物擾動提示：

```python { .notebook-cell }
tahoe_genes, tahoe_ctrl_expr, tahoe_baseline = load_control_cell(
    "tahoe", cell_idx=0, mean_deltas=tahoe_mean_deltas
)

DRUG_PROMPT = build_prompt(
    drug_perturbation_text(
        drug_name="Panobinostat",
        smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        concentration_um=0.5,
    ),
    tahoe_genes,
    tahoe_ctrl_expr,
    tahoe_baseline,
)

print(DRUG_PROMPT[:500] + "...")
```

## 3. 預測藥物擾動

現在執行第 1 階段。將提示包入 Gemma 4 的輪次詞元（`<bos><|turn>user\n...<turn|>\n<|turn>model\n`），並以 `add_special_tokens=False` 進行分詞，避免 `<bos>` 被重複加入。CellGemma 以 `temperature=0.7` 進行取樣，因此每次執行產生的基因清單會略有差異。

!!! note "快速入門的詞元上限"
    下方將 `MAX_NEW_TOKENS` 設為 `50`，讓本教學能快速完成。若要取得與模型卡基準測試相符的完整預測，請將 `MAX_NEW_TOKENS` 提高至 `8192`，讓 CellGemma 能完成整個排序基因清單。

```python { .notebook-cell }
MAX_NEW_TOKENS = 50
TEMPERATURE = 0.7


def generate_cellgemma_response(
    prompt: str,
    temperature: float = TEMPERATURE,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    """Generate ranked residual DEGs (+GENE / -GENE) for a CellGemma prompt."""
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
    gen_tokens = outputs[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


drug_response = generate_cellgemma_response(DRUG_PROMPT)
print(drug_response)
```

## 4. 重建連續基因表現

第 2 階段會將這些離散的 `+GENE` 與 `-GENE` 詞元轉換回連續的表現數值。

首先，我們將生成的詞元拆分為上調（`+`）與下調（`-`）清單，捨棄不在該資料集基因詞彙表中的任何詞元，同時**保留排序順序**——預測順序較早的基因對應較大的殘差變化。接著，將每個基因的方向、排序、清單長度、任務指示器與基準表現傳入 `tahoe_decoder`，取得每個基因的殘差 delta（`residual_vec`）。

將 `residual_vec` 加上 `baseline`，即可得到預測的擾動後表現量；再減去 `ctrl_expr`，即可得到預測的對數倍數變化（LFC）：

```python { .notebook-cell }
# Task one-hot encoding for the `mean_global` residual task
_MEAN_GLOBAL_TASK_ONE_HOT = [0.0] * 7 + [1.0]


def parse_output_sentence(
    sentence: str, gene_to_idx: dict[str, int]
) -> tuple[list[str], list[str]]:
    """Split model output into known upregulated and downregulated genes."""
    tokens = sentence.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct_expression(
    response_text: str,
    gene_names: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted_expr, predicted_lfc) using the ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    up, down = parse_output_sentence(response_text, gene_to_idx)

    residual_vec = np.zeros_like(baseline)
    if up or down:
        features, ctrl_vals, indices = [], [], []
        for is_up, genes in ((1.0, up), (0.0, down)):
            for rank, gene in enumerate(genes):
                idx = gene_to_idx[gene]
                features.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + _MEAN_GLOBAL_TASK_ONE_HOT
                )
                ctrl_vals.append(baseline[idx])
                indices.append(idx)

        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[indices] = deltas.cpu().numpy().flatten()

    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr


pred_drug_expr, drug_lfc_vec = reconstruct_expression(
    response_text=drug_response,
    gene_names=tahoe_genes,
    ctrl_expr=tahoe_ctrl_expr,
    baseline=tahoe_baseline,
    decoder=tahoe_decoder,
)

print(f"Control expression shape:   {tahoe_ctrl_expr.shape}")
print(f"Predicted expression shape: {pred_drug_expr.shape}")
print(f"Predicted LFC vector shape: {drug_lfc_vec.shape}")
```

## 5. 預測基因敲降

同一個 CellGemma 檢查點不需更換權重，即可處理 CRISPR 擾動。只有兩個部分需要更換：

1. 透過 `knockdown_perturbation_text("MYC")`，以目標基因（`MYC`）取自 `kg_sentences.json` 的知識圖譜語句來描述，而非直接傳入裸基因符號。
2. 將 `k562` 控制組細胞與相符的 `k562` `ExpressionDecoder` 配對。

```python { .notebook-cell }
k562_genes, k562_ctrl_expr, k562_baseline = load_control_cell(
    "k562", cell_idx=0, mean_deltas=k562_mean_deltas
)

GENETIC_PROMPT = build_prompt(
    knockdown_perturbation_text("MYC"),
    k562_genes,
    k562_ctrl_expr,
    k562_baseline,
)

genetic_response = generate_cellgemma_response(GENETIC_PROMPT)
print(genetic_response)

pred_ko_expr, ko_lfc_vec = reconstruct_expression(
    response_text=genetic_response,
    gene_names=k562_genes,
    ctrl_expr=k562_ctrl_expr,
    baseline=k562_baseline,
    decoder=k562_decoder,
)

print(f"Control expression shape:   {k562_ctrl_expr.shape}")
print(f"Predicted expression shape: {pred_ko_expr.shape}")
print(f"Predicted LFC vector shape: {ko_lfc_vec.shape}")
```

## 接下來

<div class="card-grid">
<a class="card" href="demo.md">
  <span class="card-icon">{{ icon('lucide/play') }}</span>
  <div class="card-title">體驗互動式示範</div>
  <p class="card-desc">在瀏覽器中互動式地探索藥物與 CRISPR 擾動預測。</p>
</a>
<a class="card" href="https://huggingface.co/google/cellgemma-e4b" target="_blank" rel="noopener">
  <span class="card-icon">{{ icon('simple/huggingface') }}</span>
  <div class="card-title">Hugging Face 上的 CellGemma <span class="card-ext">↗</span></div>
  <p class="card-desc">下載 E4B 權重、預訓練資料集解碼器與輔助檔案。</p>
</a>
<a class="card" href="model-card.md">
  <span class="card-icon">{{ icon('lucide/book-open') }}</span>
  <div class="card-title">CellGemma 模型卡</div>
  <p class="card-desc">完整的架構細節、32 個基準測試分割、預處理規則與限制。</p>
</a>
</div>

--8<-- "glossary.md"
