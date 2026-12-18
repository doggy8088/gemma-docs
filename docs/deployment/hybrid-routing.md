---
title: Gemma 與 Gemini 混合式模型路由
seo_title: Gemma 4 與 Gemini 混合式模型路由
description: 將本機或自架的 Gemma 4 與託管的 Gemini 搭配，降低推論成本與延遲，並讓私人資料完全不上網路。
models: [gemma-4]
frameworks: [ollama, gemini-api]
---

# Gemma 與 Gemini 混合式模型路由

把應用程式中的每個提示都送往前沿模型，原型做起來很簡單，但規模一大，很快就會變得又貴又慢。
高流量的分流、結構化擷取、本機隱私過濾與反覆重試迴圈，很少需要前沿模型的推理能力。

**混合式模型路由**將在本機或自有基礎架構上執行的精巧開放權重
[Gemma 4](../models/gemma-4/index.md) 模型，與透過 Gemini API 提供的託管前沿
[Gemini](https://ai.google.dev/gemini-api/docs/models) 模型搭配使用。Gemma 處理例行、
對延遲敏感或受隱私限制的工作；Gemini 處理含糊、多步驟或高風險的推理。

## 決定哪些工作留在 Gemma

合適的分工取決於您的延遲預算、資料敏感度、流量大小與硬體。先依四項特徵將請求分組，
再用您真實輸入的樣本對 Gemma 4 做效能評測：

| 特徵 | 先用 Gemma 4 | 升級至 Gemini |
|---|---|---|
| **流量型態** | 高流量的分類、擷取、格式化或串流過濾 | 低流量的開放式彙整或新穎推理 |
| **延遲預算** | 次秒級的本機或邊緣互動、可離線運作的應用程式 | 數秒級推理與長上下文規劃 |
| **資料敏感度** | PII 遮蔽、私有儲存庫、本機檔案或實體隔離的裝置 | 去識別化的摘要、公開上下文或已核准上雲的資料 |
| **迭代次數** | 多輪代理迴圈、lint／測試重試、背景批次工作 | 一次性的架構規劃、合約產生或最終審查 |

### 從簡單開始：何時加入 Gemma 4

在為可上雲的功能做原型時，先用單一託管的 Gemini 端點——尤其是提示快取或批次處理已能
滿足延遲與預算目標時。當您的工作負載碰到以下四種限制之一，再導入 Gemma 4
（託管、自架或裝置端）：

- **隱私或離線需求**：原始文件、PII 或本機感測器資料不能離開裝置或私有網路。
- **高頻或常駐迴圈**：連續的影片影格、雜訊多的事件串流，或反覆的編輯與測試重試，
  產生的呼叫量遠多於面向使用者的對話輪次。
- **規模或使用者自有硬體**：持續流量讓專屬 GPU 部署比依詞元計費更便宜，
  或工作可以直接在使用者的筆電與手機上執行。
- **權重所有權與專門化**：您需要固定版本的 Apache 2.0 檢查點，
  或領域專屬的 LoRA 微調。

!!! tip "用您自己的提示做效能評測"
    模型能力會隨尺寸與微調版本而變化。請用您流量的真實樣本，測試
    **Gemma 4 E2B 或 E4B**（適用於筆電、邊緣裝置與快速的單輪分流），以及
    **12B、26B A4B 或 31B**（適用於以 [vLLM](vllm.md) 或 [SGLang](sglang.md)
    自架 GPU 服務）。記憶體與上下文規格請參閱
    [Gemma 4 模型總覽](../models/gemma-4/index.md)。

## 路由模式

生產系統通常會組合不只一種路由策略。四種模式涵蓋大多數工作負載——
把它們當作起點，依您的延遲、隱私、硬體與流量型態加以組合與調校：

<figure class="figure" markdown>
![混合式模型路由流程，將僅限本機的 PII 流量與可上雲的 Gemma 4、Gemini 路由分開](../assets/deployment/hybrid-routing-flow.svg){ .only-light }
![混合式模型路由流程，將僅限本機的 PII 流量與可上雲的 Gemma 4、Gemini 路由分開](../assets/deployment/hybrid-routing-flow-dark.svg){ .only-dark }
<figcaption>結合政策閘門與驗證串聯的範例拓撲：私人流量僅限本機且失敗時封閉，例行的可上雲請求先試 Gemma 4、僅在程式碼或結構描述驗證失敗時才升級，複雜請求則直接路由至 Gemini。</figcaption>
</figure>

| 模式 | 最適合的工作負載 | 主要收益 | 關鍵注意事項 |
|---|---|---|---|
| **分流路由器** | 政策或複雜度界線清楚的混合流量 | 第一跳就把困難提示送往 Gemini，不必付兩次延遲 | 分流保持輕量並停用思考模式；先強制執行隱私規則 |
| **相關性閘門** | 連續的影片、音訊、記錄或多代理串流 | 在計費的雲端呼叫之前，先在本機丟棄例行雜訊 | 切換流量前，先在影子模式下調校偽陰性的召回率 |
| **驗證串聯** | 結構化擷取、SQL、程式碼或工具呼叫等可檢核的輸出 | 例行案例由 Gemma 4 處理，同時保留前沿模型的準確度 | 重試上限設為 1 跳以保護 p95 延遲；絕不把原始 PII 升級送出 |
| **一次合成、本機執行** | 可重複的程式撰寫迴圈、檢查清單或裝置工作流程 | 離線使用 Gemini 一次，Gemma 4 處理常態迴圈 | 本機執行前須經人工核准或自動化測試 |

### 分流路由器

在任何模型呼叫之前，先套用確定性的限制漏斗：把私人或受合規限制的請求送進僅限本機的
通道，把冗長或高風險的提示直接路由至 Gemini，例行流量則送往 Gemma 4。
當規則不夠用時，用 [EmbeddingGemma 2](../models/embeddinggemma/index.md)
或停用思考模式的小型分類器來分類意圖。

### 相關性閘門

把 Gemma 4 E2B 或 E4B 放在高頻串流旁——攝影機影格、記錄行或聊天動態——
讓它在無需採取行動時發出一個短的 `PASS` 詞元，使 70–90% 的事件永遠到不了雲端 API。
對於視覺串流，使用 Gemma 4 的
[可變圖像詞元預算](../get-started/best-practices.md#5-可變圖像解析度)，
設為 `70` 或 `140` 個詞元做快速閘門，把 `560`／`1120` 個詞元或 Gemini
保留給密集 OCR 與細粒度檢視。

### 驗證串聯

可上雲的例行請求先在 Gemma 4 上執行，再以確定性程式碼驗證輸出——
嚴格的 Pydantic 結構描述、SQL 或 AST 剖析器、單元測試或領域不變量。
僅在驗證失敗或模型明確表示無法判斷時才升級至 Gemini，
且絕不讓受隱私限制的資料跨越備援邊界。

### 一次合成、本機執行

對去識別化或公開的輸入（例如公開 API 簽章、結構描述或裝置手冊）使用 Gemini 一次，
產出架構計畫、評估套件或工作流程提示。當人工或自動化測試套件核准該產出後，
改用本機 Gemma 4 對私人資料執行常態迴圈與反覆重試。

## 最小混合式路由器

以下範例以 Python 結合**政策與隱私閘門**和**驗證串聯**，使用本機
[Ollama](ollama.md) 伺服器執行 Gemma 4，並以 `google-genai` SDK
升級至 Gemini。私人票券僅限本機且失敗時封閉；可上雲的例行票券先以停用思考模式的
Gemma 4 處理，僅在結構描述驗證失敗、逾時或模型明確表示無法判斷時才升級。

安裝相依套件並在本機拉取 Gemma 4：

```bash { .model-swap }
pip install openai google-genai pydantic
ollama pull gemma4:12b
```

在環境中設定 `GEMINI_API_KEY`（金鑰設定請參閱
[透過 Gemini API 執行 Gemma](gemini-api.md)），然後執行路由器：

```python { .model-swap }
from typing import Literal

from google import genai
from google.genai import types
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI
from pydantic import BaseModel, ValidationError

# 透過 Ollama 的 OpenAI 相容伺服器使用本機 Gemma 4（連接埠 11434）。
local_client = OpenAI(base_url="http://localhost:11434/v1/", api_key="ollama")
# 託管的 Gemini 會自動從環境讀取 GEMINI_API_KEY。
cloud_client = genai.Client()

LOCAL_MODEL = "gemma4:12b"
# 免費層預設值；較重的推理可改用 gemini-4-neon 或 gemini-4-carbon。
FRONTIER_MODEL = "gemini-4-hydrogen"


class TicketTriage(BaseModel):
    category: Literal["billing", "bug", "account", "other"]
    priority: Literal["low", "normal", "high"]
    needs_escalation: bool
    summary: str


def is_private(text: str) -> bool:
    """Hard local-only guard: private payloads never leave the local runtime."""
    lowered = text.lower()
    return any(marker in lowered for marker in ("ssn", "passport", "credit card"))


def needs_frontier(text: str) -> bool:
    """Fast, zero-token pre-filter for complex cloud-eligible requests."""
    lowered = text.lower()
    return len(text) > 4000 or any(
        phrase in lowered for phrase in ("enterprise contract", "refund dispute")
    )


def is_valid_triage(triage: TicketTriage) -> bool:
    """Deterministic validation instead of uncalibrated confidence scores."""
    return not triage.needs_escalation and 10 <= len(triage.summary.strip()) <= 240


def route_ticket(ticket_text: str) -> tuple[TicketTriage, str]:
    prompt = (
        "Classify this support ticket. Set needs_escalation to true if the "
        "request is ambiguous, multi-part, or requires policy judgment.\n\n"
        f"Ticket:\n{ticket_text}"
    )
    private = is_private(ticket_text)

    # 1. 私人或例行請求先試本機 Gemma 4（停用思考模式）。
    if private or not needs_frontier(ticket_text):
        try:
            resp = local_client.beta.chat.completions.parse(
                model=LOCAL_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format=TicketTriage,
                extra_body={"reasoning_effort": "none"},
                timeout=8.0,
            )
            parsed = resp.choices[0].message.parsed
            if parsed is not None and (private or is_valid_triage(parsed)):
                # 私人票券即使 needs_escalation 為 True 也留在本機
                # （改送本機人工佇列，不要送上雲端）。
                return parsed, LOCAL_MODEL
        except (ValidationError, APIError, APITimeoutError, APIConnectionError) as exc:
            if private:
                raise RuntimeError(
                    "Local triage failed for private ticket; cloud escalation blocked."
                ) from exc

        if private:
            raise RuntimeError(
                "Local triage returned an invalid response; cloud escalation blocked."
            )

    # 2. 可上雲的複雜請求或失敗請求，升級至 Gemini。
    resp = cloud_client.models.generate_content(
        model=FRONTIER_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TicketTriage,
        ),
    )
    return TicketTriage.model_validate_json(resp.text), FRONTIER_MODEL


result, engine = route_ticket("Hi, I was billed twice for my Pro plan this month.")
print(f"Handled by {engine}: {result.model_dump_json()}")
```

!!! tip "先不用本機 GPU 試作，並留意 Ollama 的上下文上限"
    您可以在完全不架設本機 GPU 的情況下試作混合式路由：透過同一個 `google-genai` SDK，
    在 [Gemini API](gemini-api.md) 上呼叫託管的 Gemma 4
    （`gemma-4-26b-a4b-it`，並設定 `thinking_level="minimal"`），
    之後再移往本機或自架伺服器。由於 [vLLM](vllm.md)、[SGLang](sglang.md)、
    [llama.cpp](llamacpp.md) 與 [LM Studio](lmstudio.md)
    也提供 OpenAI 相容端點，切換執行環境時只需改 `base_url` 與 `LOCAL_MODEL`。
    若您在 VRAM 不足 24 GiB 的機器上執行 Ollama，請注意其預設上下文視窗為 4K——
    提高 `num_ctx` 的方法請參閱 [Ollama](ollama.md)。

## 生產環境防護措施

路由在您的應用程式與使用者之間多加了一層故障面。在把正式流量切換過來之前，
先落實四項防護措施：

<ol class="steps" markdown>
<li markdown>
**先用確定性規則，並限制尾端延遲**

避免「路由器稅」：不要只為了選路由，就在一個 LLM 前面再放一個大型 LLM；
快速分流呼叫請停用思考模式。先從確定性規則開始
（輸入長度、端點、租戶層級、隱私旗標），規則不夠用時，再加入
[EmbeddingGemma 2](../models/embeddinggemma/index.md)、
[FunctionGemma](../models/functiongemma/index.md)，
或訓練進 Gemma 4 [未使用詞元](../tuning/unused-tokens.md)的單詞元路由標籤。
量測 **p95 尾端延遲**，而不是中位數延遲（中位數會掩蓋升級重試的成本）；
串聯上限設為 **1 跳**；長對話歷史不要在對話中途切換模型——
換模型會破壞 KV 快取前綴重用，因此讓每一輪固定使用同一模型，
或跨越邊界時傳遞精簡的去識別化摘要。
</li>
<li markdown>
**強制執行確定性驗證與感知政策的斷路器**

優先採用確定性程式碼檢核（嚴格的結構描述、剖析器、領域不變量或單元測試），
而不是未校準的自報信心浮點數；若使用數值門檻，請在保留的評估集上校準，
或讀取單詞元的 logprobs。把**失敗時開放**的路由
（成本最佳化流量在逾時、OOM 或 HTTP 429 時直接開放升級至 Gemini）與
**失敗時封閉**的路由（受隱私限制的流量在本機重試或降級，
絕不把原始資料升級送上雲端）分開。讓工具呼叫具備冪等性，
升級後的重試才不會重複產生副作用。
</li>
<li markdown>
**在影子模式下驗證，並閉合微調迴圈**

將一部分生產環境請求非同步鏡像給 Gemma 4，同時仍由 Gemini 服務使用者。
切換流量前追蹤四項指標：準確度與結構描述有效性、p95 延遲、
每個成功任務的混合成本，以及升級率。記錄每一個升級的提示與 Gemini 已驗證的回應，
累積成精選資料集供 LoRA [微調](../tuning/index.md)使用，逐步降低升級率。
</li>
<li markdown>
**依流量曲線調整託管規模**

閒置的 GPU 會吃掉混合式路由省下的成本。先從 [Gemini API](gemini-api.md)
上的託管 Gemma 4 端點，或 [Cloud Run](google-cloud.md#cloud-run)
上可縮減至零的 GPU 開始；等持續 QPS 足以讓 GPU 保持忙碌，
再移往專用的 [vLLM](vllm.md) 或 [SGLang](sglang.md) 叢集。
使用者硬體可用時，用 [LiteRT-LM](litert.md) 或 [Ollama](ollama.md)
在裝置上執行。多個服務或租戶共用模型時，
把金鑰、各租戶預算與快取隔離集中在 AI 閘道之後管理。
</li>
</ol>

## 參考實作

兩個 Apache 2.0 參考儲存庫都以 Gemma 4 端到端示範了這些模式：

<div class="card-grid">
<a class="card" href="https://github.com/google-gemma/gembassy" target="_blank" rel="noopener">
  <div class="card-title">Gembassy <span class="card-ext">↗</span></div>
  <p class="card-desc">離線多代理智慧家庭議事會，執行階段在本機離線運作五個隔離的 Gemma 4 E4B 代理與本機視覺。</p>
</a>
<a class="card" href="https://github.com/google-gemma/cookbook/tree/main/apps/antigravity-hybrid-orchestrator" target="_blank" rel="noopener">
  <div class="card-title">Antigravity Hybrid Orchestrator <span class="card-ext">↗</span></div>
  <p class="card-desc">以確定性的 Python <code>ast.parse</code> 剝除簽章，搭配 Gemini 架構藍圖與本機 Gemma 4 雙建構者、盲評者與 <code>pytest</code> 迴圈，降低雲端詞元用量。</p>
</a>
</div>

## 下一步

<div class="card-grid">
<a class="card" href="vllm.md">
  <span class="card-icon">{{ icon('lucide/zap') }}</span>
  <div class="card-title">用 vLLM 提供 Gemma 服務</div>
  <p class="card-desc">以 OpenAI 相容 API 執行高吞吐量的自架 Gemma 4 端點。</p>
</a>
<a class="card" href="google-cloud.md">
  <span class="card-icon">{{ icon('lucide/rocket') }}</span>
  <div class="card-title">Google Cloud 上的 Gemma</div>
  <p class="card-desc">在可縮減至零的 Cloud Run GPU、GKE 或 TPU 上部署 Gemma 4。</p>
</a>
<a class="card" href="../tuning/index.md">
  <span class="card-icon">{{ icon('lucide/sliders-horizontal') }}</span>
  <div class="card-title">微調總覽</div>
  <p class="card-desc">以 LoRA 或 QLoRA，針對升級流量專門化 Gemma 4。</p>
</a>
</div>

--8<-- "glossary.md"
