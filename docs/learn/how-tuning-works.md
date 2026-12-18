---
title: 微調如何運作（搭配 Gemma 4）
description: 一個互動遊樂場，在同一畫面比較 Gemma 4 的完整微調、LoRA、QLoRA、DPO 與 GRPO，並附每種技術可直接複製貼上的程式碼。
models: [gemma-4]
frameworks: [transformers, peft, trl]
name: how-tuning-works
prerequisites: [tuning/index.md]
hide:
  - navigation
  - toc
template: tuning-lab.html
---

# 微調如何運作（搭配 Gemma 4）

這份指南把調整 Gemma 4 的全部五種方式放在同一畫面比較。點選側邊欄的技術，開啟它的互動模擬器；想看可直接執行的程式碼片段、常見陷阱，以及**微調**一節中完整教學的連結時，隨時展開這個終端機。

<!--
  Each <section class="llm-doc"> is one terminal "file": the shell (overrides/tuning-lab.html,
  javascripts/llm-ascii-shell.js) shows the one matching the active stage, and the paragraph
  above belongs to the overview. Keep `data-llm-doc` in step with the stage ids in the template.
  Use <section>, not <div>, as the wrapper: nested admonitions close with </div>.
-->

<section class="llm-doc" data-llm-doc="overview" markdown="1">

## 如何使用這個示範

點選側邊欄的技術，調整模型大小、秩（rank）、批次、序列長度、最佳化器與 GPU，比較**哪些權重會移動**、**記憶體**、**每步速度**與**輸出產物大小**。每個階段的**程式碼**區塊都會隨設定即時更新，讓檢查點 ID 與參數保持同步。

模擬器中的所有 VRAM 與速度數字，都是根據 [Gemma 4 推論記憶體](../models/gemma-4/index.md#gemma-4-推論記憶體需求)，以及[微調總覽](../tuning/index.md#3-gpu-記憶體)中的訓練記憶體拆解估算而來。完整的端到端 notebook、檢查點選擇（`-it` 與預訓練版的差別）與超參數表，請見**微調**一節——從[微調總覽](../tuning/index.md)與[最佳實務](../tuning/best-practices.md)開始。

### 該選哪種技術？

| 目標 | 技術 | 微調指南 |
|---|---|---|
| 在大型資料集上移動每一個權重，或塑造嚴格的人格（40 GB 以上 GPU） | [完整微調](#full-fine-tuning) | [完整微調](../tuning/full-finetune.md) |
| 用只有數 MB 的適配器，在單張 GPU 上調整任何大小的模型 | [LoRA](#lora-adaptation) | [(Q)LoRA](../tuning/qlora.md) · [MoE 微調](../tuning/moe-finetune.md) |
| 在單張 16–24 GB GPU 上微調 12B 或 31B | [QLoRA](#qlora-4bit) | [(Q)LoRA](../tuning/qlora.md) · [Unsloth](../tuning/unsloth.md) |
| 用 chosen／rejected 配對引導語氣、風格或簡潔程度 | [DPO](#dpo-alignment) | [偏好最佳化](../tuning/preference-alignment.md) |
| 用可驗證獎勵提升數學、程式碼、SQL 或推理能力 | [GRPO](#grpo-rl) | [可驗證獎勵](../tuning/reinforcement-learning.md) |

想從預訓練的基礎檢查點（沒有 `-it`）出發，處理原始領域文字或自訂格式嗎？請從[持續預訓練](../tuning/continued-pretraining.md)與[自訂聊天範本](../tuning/custom-chat-template.md)開始。

### 共用設定

五段程式碼都使用 Hugging Face 的 `transformers`、`trl` 與 `peft`：

```bash
pip install -U "transformers>=5.10.1" "trl>=0.16.0" "peft>=0.19.0" accelerate datasets bitsandbytes torchao tensorboard
```

Gemma 4 權重以 Apache 2.0 開放——只有在 `push_to_hub=True` 時才需要 `huggingface_hub.login()`。三段監督式程式碼都把每一列格式化成分開的 `prompt` 與 `completion` 訊息清單，讓 TRL 遮罩提示詞元（`-100`），只對助理回應計算損失。多輪對話、思考詞元與工具呼叫格式請見[資料集格式](../tuning/datasets-formatting.md)；多模態資料集請見[視覺微調](../tuning/vision-qlora.md)／[音訊微調](../tuning/audio-qlora.md)。

</section>

<section class="llm-doc" data-llm-doc="full" markdown="1">

## 完整微調 { #full-fine-tuning }

模型中的每一個參數都可訓練。完整微調以 `bfloat16` 更新 100% 的權重，在大型資料集或深度風格轉變上天花板最高，代價則是最高的 VRAM 用量與遺忘風險。

### 有哪些改變 { #full-what-changes }

- **記憶體隨所有參數擴展**。訓練時每個參數都要保存權重（`bfloat16` 為 `2 B`）、梯度（`2 B`）與最佳化器狀態（`adamw_torch_8bit` 為 `2 B`，32 位元 AdamW 為 `8 B`），另外還要加上啟用值。
- **較小的模型可能很快過度擬合或遺忘**。在狹窄的資料集上，模型一旦開始死記，驗證損失就會上升；如果在意一般助理品質，請保留通用重播範例。
- **交付的是完整檢查點**。`trainer.save_model()` 會寫出一整套 `safetensors` 權重。

### 程式碼 { #full-code }

```python { .lab-code }
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "google/gemma-4-E2B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)

def to_prompt_completion(sample):
    return {
        "prompt": [{"role": "user", "content": sample["player"]}],
        "completion": [{"role": "assistant", "content": sample["alien"]}],
    }

dataset = load_dataset("bebechien/MobileGameNPC", "martian", split="train")
dataset = dataset.map(to_prompt_completion, remove_columns=dataset.features)
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

args = SFTConfig(
    output_dir="gemma-4-npc-full",
    num_train_epochs=5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,          # 有效批次為 8，不佔額外記憶體
    gradient_checkpointing=True,            # 重新計算啟用值，而非儲存它們
    optim="adamw_torch_8bit",               # TorchAO 8 位元 AdamW（也會量化 PLE 表）
    learning_rate=5e-5,                     # 遠低於 LoRA（1e-5 到 5e-5）
    lr_scheduler_type="cosine",
    warmup_steps=0.10,                      # [0, 1) 的浮點數：總步數的比例
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,
    max_length=512,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    model_init_kwargs={"dtype": "bfloat16"},
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model_id,                         # 沒有 peft_config：整個模型都可訓練
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model()                        # 寫出一整套 safetensors 權重
```

### 閱讀完整指南 { #full-guide }

- **[完整微調](../tuning/full-finetune.md)**：`bebechien/MobileGameNPC` 的端到端教學、基準與微調後模型的評估比較，以及顯示驗證損失在第 2 個 epoch 觸底的損失曲線。
- **[最佳實務](../tuning/best-practices.md)**：五種 Gemma 4 尺寸的建議學習率（預設 `1e-5`–`2e-5`；小型 NPC E2B 執行用 `5e-5`）、批次大小與重播混合比例。
- **[擴展規模](../tuning/scaling.md)與[匯出](../tuning/export.md)**：12B–31B 的多 GPU PyTorch FSDP2 分片，以及透過 vLLM、GGUF 與 LiteRT-LM 提供服務（E2B／E4B 使用 `--externalize_embedder`）。

### 常見陷阱 { #full-pitfalls }

- **在 E2B／E4B 上使用 bitsandbytes 8 位元最佳化器（PLE OOM 陷阱）**。使用 `adamw_bnb_8bit` 或 `paged_adamw_8bit` 時，`transformers` 會把 `nn.Embedding` 表——包括 E2B／E4B 的逐層嵌入（`embed_tokens_per_layer`）——保持在 32 位元精度，在 E2B 上多出約 22 GB 的最佳化器狀態並造成 OOM。請改用 TorchAO 的 `optim="adamw_torch_8bit"`。
- **沿用 LoRA 的學習率（`2e-4`）**。每一個權重在第 1 步就會移動；LoRA 等級的學習率會覆寫預訓練的注意力頭。請使用 `1e-5`–`5e-5`，搭配 cosine warmup（`0.10`）與梯度裁剪。
- **未遮罩的提示損失（沒有 {% raw %}`{% generation %}`{% endraw %} 的 `"messages"`）**。Gemma 4 的預設聊天範本缺少 {% raw %}`{% generation %}`{% endraw %} 標籤，因此傳入單一 `"messages"` 欄位會連使用者／系統詞元一起訓練。請把每一列拆成 `"prompt"` 與 `"completion"` 兩個清單。
- **失去推理模式或發生遺忘**。保留至少 50% 的推理範例以維持 `<|channel>thought`，助理任務混入 5%–15% 的通用重播資料，並在驗證損失最低處停下。
- **注意力與停止詞元**。保留 PyTorch `sdpa`（FlashAttention-2 不支援 Gemma 4 的 `global_head_dim=512`），並在 `<turn|>`（`ID 106`）與 `<eos>`（`ID 1`）兩者都停止生成。

</section>

<section class="llm-doc" data-llm-doc="lora" markdown="1">

## LoRA { #lora-adaptation }

Low-Rank Adaptation 將基礎權重以 `bfloat16` 凍結，在每個線性層旁訓練小型的秩 $r$ 矩陣 $A$ 與 $B$（$W x + \frac{\alpha}{r} B A x$），把可訓練參數、最佳化器狀態與儲存的檢查點都縮減到數 MB 的規模。

### 有哪些改變 { #lora-what-changes }

- **基礎模型保持凍結；初始化時 `B = 0`**。第 0 步與基礎模型完全一致，同時梯度立刻流經 $A$ 與 $B$，讓災難性遺忘比完整微調輕微得多。
- **秩 `r` 與 `lora_alpha` 決定容量**。語氣／格式／SQL 從 `r=16` 開始（`lora_alpha` 用 `16` 或 `32`），領域推理或工具使用用 `r=32`，大幅轉變用 `64`–`128`。
- **鎖定全部七個解碼器投影**。調整 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj` 與 `down_proj`，並排除 `vision_tower`／`audio_tower`。
- **26B A4B（MoE）需要 `target_parameters` 與凍結的路由器**。傳入 `target_parameters=["experts.gate_up_proj", "experts.down_proj"]` 以調整全部 128 個路由專家，並把 `|.*router.*` 加入 `exclude_modules`，避免路由器崩潰。

### 程式碼 { #lora-code }

```python { .lab-code }
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "google/gemma-4-E2B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)

def to_prompt_completion(sample):
    return {
        "prompt": [{"role": "user", "content": sample["player"]}],
        "completion": [{"role": "assistant", "content": sample["alien"]}],
    }

dataset = load_dataset("bebechien/MobileGameNPC", "martian", split="train")
dataset = dataset.map(to_prompt_completion, remove_columns=dataset.features)
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

peft_config = LoraConfig(
    r=16,                                   # 更新 B @ A 的秩：容量與大小的取捨
    lora_alpha=32,                          # 更新以 alpha / r 縮放（預設 2 * r）
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir="gemma-4-npc-lora",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    optim="adamw_torch_8bit",               # TorchAO 8 位元 AdamW（嵌入解凍時也安全）
    learning_rate=2e-4,                     # 約為完整微調的 10 倍：只有適配器會移動
    lr_scheduler_type="cosine",
    warmup_steps=0.05,                      # [0, 1) 的浮點數：總步數的比例
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,
    max_length=512,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    model_init_kwargs={"dtype": "bfloat16"},
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model_id,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    peft_config=peft_config,                # 凍結基礎模型並插入 A 與 B
)
trainer.train()
trainer.save_model()                        # 寫出 adapter_model.safetensors，只有數 MB 而非數 GB
```

把適配器合併進 `bfloat16` 基礎模型以便獨立部署（或直接在 [vLLM](../tuning/export.md#1-vllm) 中熱切換適配器）：

```python { .lab-code }
import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

model = AutoModelForMultimodalLM.from_pretrained(
    "google/gemma-4-E2B-it",
    low_cpu_mem_usage=True,
    dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, "gemma-4-npc-lora").merge_and_unload()
model.save_pretrained("merged_model", safe_serialization=True, max_shard_size="2GB")
AutoProcessor.from_pretrained("google/gemma-4-E2B-it").save_pretrained("merged_model")
```

### 閱讀完整指南 { #lora-guide }

- **[(Q)LoRA](../tuning/qlora.md)**：完整的適配器訓練、秩／alpha 準則、評估與合併教學。
- **[MoE 微調](../tuning/moe-finetune.md)**：以分組 GEMM 與凍結的路由器，微調 Gemma 4 26B A4B 的 128 個路由專家。
- **[未使用詞元](../tuning/unused-tokens.md)**：用 `trainable_token_indices` 重新利用 `<unused0>`–`<unused6226>` 作為自訂路由／領域標籤，不必調整嵌入大小。
- **[視覺微調](../tuning/vision-qlora.md)與[音訊微調](../tuning/audio-qlora.md)**：多模態適配器設定（音訊在 E2B、E4B 與 12B 上以 `bfloat16` LoRA 執行）。
- **[匯出](../tuning/export.md)**：以 vLLM、GGUF 與 LiteRT-LM 提供合併後或多 LoRA 檢查點的服務。

### 常見陷阱 { #lora-pitfalls }

- **秩不是免費的**。`r` 加倍只會讓適配器大小加倍，品質不會加倍；只有當驗證損失停滯在高於完整微調的水準時，才提高 `r`。
- **在 E2B／E4B 上調整嵌入大小或解凍 PLE**。`resize_token_embeddings()` 會跳過 `embed_tokens_per_layer`，可能破壞 GGUF／LiteRT-LM 匯出。所有尺寸都優先使用以子詞平均初始化的 `<unused0>`–`<unused6226>` 搭配 `trainable_token_indices`；`resize_token_embeddings()` 加 `modules_to_save=["embed_tokens", "lm_head"]`（`ensure_weight_tying=True`、嵌入學習率降為 1/5）只保留給 12B 以上的詞彙表擴充（見[持續預訓練](../tuning/continued-pretraining.md)）。
- **在 26B A4B 上略過 `target_parameters` 或解凍路由器**。只用 `target_modules` 會跳過 128 個路由專家，而訓練路由器會在小資料集上造成路由器崩潰。
- **合併進量化過的基礎模型**。呼叫 `merge_and_unload()` 前，一律以 `bfloat16` 重新載入基礎模型。

</section>

<section class="llm-doc" data-llm-doc="qlora" markdown="1">

## QLoRA { #qlora-4bit }

QLoRA 保留同樣可訓練的 `bfloat16` LoRA 適配器，同時把凍結的 `nn.Linear` 基礎權重壓縮為 4 位元 NormalFloat（`nf4`），讓 12B 與 31B 能放進單張 24 GB GPU，E2B 也能在 10 GB 以下的 VRAM 執行。

### 有哪些改變 { #qlora-what-changes }

- **4 位元 NF4 基礎權重、16 位元運算**。`BitsAndBytesConfig` 以雙重量化把 `nn.Linear` 權重存為 4 位元 NF4（`~0.5 B/param`），並即時把區塊反量化為 `bfloat16`（或 T4 上僅限文字的 `float16`），以每步慢約 20–40% 換取小約 4 倍的基礎權重。
- **非線性權重維持 16 位元**。詞元嵌入、E2B／E4B 的逐層嵌入（PLE），以及 26B A4B 融合的 3D 路由專家（`Gemma4TextExperts`），在 `bitsandbytes` 下都維持 16 位元。
- **預設保持嵌入凍結**。任何尺寸需要自訂單一詞元時，使用 `<unused*>` 加 `trainable_token_indices`，不要解凍整張嵌入表。

### 程式碼 { #qlora-code }

```python { .lab-code }
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

model_id = "google/gemma-4-E2B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"   # T4 GPU 沒有 bf16

def to_prompt_completion(sample):
    return {
        "prompt": [{"role": "user", "content": sample["player"]}],
        "completion": [{"role": "assistant", "content": sample["alien"]}],
    }

dataset = load_dataset("bebechien/MobileGameNPC", "martian", split="train")
dataset = dataset.map(to_prompt_completion, remove_columns=dataset.features)
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # 凍結的基礎權重以 4 位元 NF4 儲存
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,         # 連量化常數也一起量化
    bnb_4bit_compute_dtype=dtype,           # 每次矩陣乘法都反量化為此 dtype
    bnb_4bit_quant_storage=dtype,
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
    # 自訂詞元（任何尺寸，含 E2B/E4B）：重用 <unused*> 槽位 + trainable_token_indices={...}
    # 12B / 26B A4B / 31B 在 resize_token_embeddings() 之後：modules_to_save=["embed_tokens", "lm_head"]、ensure_weight_tying=True
)

args = SFTConfig(
    output_dir="gemma-4-npc-qlora",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",               # 8 位元分頁 AdamW（嵌入保持凍結時安全）
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    weight_decay=0.01,
    max_grad_norm=1.0,
    fp16=dtype == "float16",
    bf16=dtype == "bfloat16",
    max_length=512,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    model_init_kwargs={"dtype": dtype},     # 未量化權重的 dtype
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model_id,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    quantization_config=quantization_config,   # SFTTrainer 載入並量化模型
    peft_config=peft_config,
)
trainer.train()
trainer.save_model()
```

### 閱讀完整指南 { #qlora-guide }

- **[(Q)LoRA](../tuning/qlora.md)**：在 E2B 上以 10 GB 以下 VRAM 完成的端到端 Multilingual-Thinking 指南，包含 NF4 機制、評估與合併回 `bfloat16`。
- **[Unsloth](../tuning/unsloth.md)**：更快的單 GPU 4 位元訓練——包括以約 21 GB VRAM 訓練 26B A4B，以及 T4 上的音訊執行。
- **[最佳實務](../tuning/best-practices.md)與[擴展規模](../tuning/scaling.md)**：各模型的 VRAM 表、多 GPU QLoRA 資料平行，以及 TorchAO 量化感知訓練（QAT）。

### 常見陷阱 { #qlora-pitfalls }

- **合併進 4 位元模型**。4 位元權重只是近似值；呼叫 `merge_and_unload()` 前，先以 `bfloat16` 重新載入基礎模型。
- **dtype 不一致**。讓 `bnb_4bit_compute_dtype`、`model_init_kwargs["dtype"]` 與 trainer 的 `bf16`／`fp16` 保持一致，避免默默向上轉型為 `fp32`。
- **期待 `bitsandbytes` QLoRA 把 26B A4B 縮到 24 GB**。融合的 3D 路由專家維持 16 位元；請在 80 GB GPU 上用 `bfloat16` [MoE 微調](../tuning/moe-finetune.md)，或在 24–40 GB GPU 上用 [Unsloth](../tuning/unsloth.md)（約 21 GB）。
- **在多模態塔上執行 `fp16` 或 4 位元 NF4**。T4 的 `fp16` 備援僅限文字：[視覺微調](../tuning/vision-qlora.md)需要 `bfloat16` GPU，E2B／E4B 的音訊編碼器也會讓 `fp16` 溢位（[音訊微調](../tuning/audio-qlora.md)——在 T4 上請用 `bfloat16` LoRA 或 Unsloth）。
- **嵌入解凍時使用 `paged_adamw_8bit`**。若 `modules_to_save` 解凍了嵌入，請改用 `adamw_torch_8bit`。

</section>

<section class="llm-doc" data-llm-doc="dpo" markdown="1">

## DPO { #dpo-alignment }

Direct Preference Optimization 以 `(prompt, chosen, rejected)` 配對對齊已指令微調的模型——同時教它該避開什麼、偏好什麼，不需要另外的獎勵模型或線上取樣迴圈。

### 有哪些改變 { #dpo-what-changes }

- **共用參考模型的雙重前向傳遞**。每一對都在策略模型與凍結的參考模型下，為 chosen 與 rejected 兩種完成評分；使用 QLoRA（`ref_model=None`）時，停用適配器即可重用凍結的基礎模型，不需額外的權重記憶體。
- **正規化防止漂移與長度鑽漏洞**。`beta=0.1` 錨定 KL 漂移，`ld_alpha=0.1` 降低長度不對稱配對中尾端詞元的權重，`loss_type=["apo_zero", "sft"]`（`loss_weights=[1.0, 0.1]`）則維持乾淨的 `<turn|>` 結尾。
- **在 SFT 之後執行**。從 `-it` 檢查點或合併後的 SFT 模型開始。

### 程式碼 { #dpo-code }

```python { .lab-code }
from collections import defaultdict
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

model_id = "google/gemma-4-E2B-it"          # -it 或合併後的 SFT 檢查點（先 merge_and_unload）
tokenizer = AutoTokenizer.from_pretrained(model_id)
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"

def parse_prompt(text):
    parts = text.split("\n<extra_id_1>")
    messages = [{"role": "user", "content": parts[0].strip()}]
    for part in parts[1:]:
        role_line, content = part.split("\n", 1)
        role = "assistant" if role_line.strip().lower() == "assistant" else "user"
        messages.append({"role": role, "content": content.strip()})
    return messages

# 來自 nvidia/HelpSteer2 的簡潔度配對：準確簡潔的答案 vs. 冗長的答案
def build_concise_pairs(split_data):
    grouped = defaultdict(list)
    for row in split_data:
        grouped[row["prompt"]].append(row)
    pairs = []
    for prompt, rows in grouped.items():
        if len(rows) != 2:
            continue
        a, b = rows
        if min(a["correctness"], b["correctness"]) < 3 or min(a["helpfulness"], b["helpfulness"]) < 3:
            continue
        chosen, rejected = (a, b) if a["verbosity"] < b["verbosity"] else (b, a)
        if chosen["verbosity"] <= 1 and rejected["verbosity"] >= 2 and len(rejected["response"].split()) > len(chosen["response"].split()):
            pairs.append({
                "prompt": parse_prompt(prompt),
                "chosen": [{"role": "assistant", "content": chosen["response"]}],
                "rejected": [{"role": "assistant", "content": rejected["response"]}],
            })
    return Dataset.from_list(pairs)

dataset = build_concise_pairs(load_dataset("nvidia/HelpSteer2", split="train"))

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_storage=dtype,
)
model = AutoModelForMultimodalLM.from_pretrained(model_id, quantization_config=quantization_config, dtype=dtype)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

args = DPOConfig(
    output_dir="gemma-4-dpo",
    beta=0.1,                               # 策略可偏離參考模型的程度
    ld_alpha=0.1,                           # 長配對的長度去敏感加權
    loss_type=["apo_zero", "sft"],
    loss_weights=[1.0, 0.1],
    learning_rate=1e-4,                     # 短程 apo_zero 執行；on-policy 配對用 5e-6..5e-5
    lr_scheduler_type="cosine",
    warmup_steps=0.10,
    weight_decay=0.01,
    max_grad_norm=1.0,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,          # 有效批次為 8，不佔額外記憶體
    gradient_checkpointing=True,
    optim="adamw_bnb_8bit",                 # 適配器狀態用 8 位元 AdamW
    max_length=1024,                        # 提示加完成，每對評分兩次
    fp16=dtype == "float16",
    bf16=dtype == "bfloat16",
    logging_steps=10,
    save_strategy="epoch",
    report_to="tensorboard",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,                         # 使用 QLoRA 時，參考模型是停用適配器的基礎模型
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model()
```

### 閱讀完整指南 { #dpo-guide }

- **[偏好最佳化](../tuning/preference-alignment.md)**：完整的 `nvidia/HelpSteer2` 簡潔度教學、如何判讀 `rewards/chosen`／`rewards/rejected`／`rewards/margins` 記錄，以及何時改用 **`ORPOTrainer`**（還沒有 SFT 檢查點時）或 **`KTOTrainer`**（未配對的按讚／倒讚回饋）。
- **[可驗證獎勵](../tuning/reinforcement-learning.md)與 [Gemma trainer 技能](../tuning/gemma-trainer.md)**：當生成結果能以程式評分時改用 GRPO，或用 `gemma-trainer` 技能自動化 DPO／SFT 工作。

### 常見陷阱 { #dpo-pitfalls }

- **在未合併的 SFT 適配器上執行 DPO**。使用 `ref_model=None` 時，未合併的 PEFT 適配器會把你的 SFT 增量凍結進參考模型。請先呼叫 `merge_and_unload()`，再掛上全新的 LoRA 適配器。
- **跳過 SFT**。在還不會遵循指令的預訓練基礎模型上做 DPO，學不到多少東西。
- **訓練多個 epoch**。一個 epoch 通常就夠了；重複靜態的偏好配對會讓適配器死記捷徑，推高驗證損失。
- **長度偏誤與輕信 100% 訓練配對準確率**。平衡回應長度或設定 `ld_alpha=0.1`，並以保留的配對加上通用提示評估，不要只看訓練準確率。

</section>

<section class="llm-doc" data-llm-doc="grpo" markdown="1">

## 群組相對策略最佳化（GRPO） { #grpo-rl }

GRPO 是一種線上強化學習方法，捨棄了 PPO 學習而來的評論家（critic）模型。它改為每個提示取樣 $G$ 個候選完成，用 Python `reward_funcs` 評分，並強化那些勝過群組平均的完成。

### 有哪些改變 { #grpo-what-changes }

對每個提示，`GRPOTrainer` 取樣 $G$（`num_generations`）個完成，評估 `reward_funcs` 得到 $r_1, \dots, r_G$，再計算每個完成的相對優勢：

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}$$

- **沒有評論家模型**。移除價值網路，省下整整第二個模型的權重、梯度與最佳化器狀態。
- **確定性且可組合的 `reward_funcs`**。結合格式檢查、數學解析器、SQL 執行或單元測試，並可選擇加入 KL 正規化（`beta=0.0` 跳過參考模型傳遞；搭配 PEFT 時 `beta > 0` 會透過 `disable_adapter()` 重用基礎模型）。
- **原生思考模式**。傳入 `chat_template_kwargs={"enable_thinking": True}` 會生成 `<|channel>thought...<channel|>` 軌跡；以 `CHANNEL_END_TOKEN_ID = 101`（`<channel|>`）切分 `completion_ids`，讓獎勵只評看得見的答案。

### 程式碼 { #grpo-code }

```python { .lab-code }
import re
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

model_id = "google/gemma-4-E2B-it"          # 從 SFT 或指令微調後的模型開始
tokenizer = AutoTokenizer.from_pretrained(model_id)
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
CHANNEL_END_TOKEN_ID = 101                  # <channel|> 關閉 Gemma 4 的思考軌跡
ANSWER_PATTERN = re.compile(r"Answer:\s*(-?\d[\d,]*(?:\.\d+)?)")

def to_prompt(sample):
    return {
        "prompt": [
            {
                "role": "system",
                "content": "Reason concisely inside your thinking block, then output only the final answer formatted as: Answer: <number>",
            },
            {"role": "user", "content": sample["question"]},
        ],
        "gold_answer": sample["answer"].split("####")[-1].replace(",", "").strip(),
    }

dataset = load_dataset("openai/gsm8k", "main", split="train[:500]")
dataset = dataset.map(to_prompt, remove_columns=dataset.column_names)

def _split_completion(completion, token_ids=None):
    if token_ids is not None:
        if CHANNEL_END_TOKEN_ID in token_ids:
            i = len(token_ids) - 1 - token_ids[::-1].index(CHANNEL_END_TOKEN_ID)
            return (
                tokenizer.decode(token_ids[:i], skip_special_tokens=True).strip(),
                tokenizer.decode(token_ids[i + 1:], skip_special_tokens=True).strip(),
            )
        return tokenizer.decode(token_ids, skip_special_tokens=True).strip(), ""
    text = completion[0]["content"] if isinstance(completion, list) else str(completion)
    if "<channel|>" in text:
        t, a = text.rsplit("<channel|>", 1)
        return t.replace("<|channel>thought", "").strip(), a.strip()
    return "", text.strip()

def format_reward(completions, **kwargs):
    ids_batch = kwargs.get("completion_ids") or [None] * len(completions)
    rewards = []
    for c, ids in zip(completions, ids_batch):
        thinking, answer = _split_completion(c, ids)
        rewards.append(0.5 if (thinking and ANSWER_PATTERN.search(answer)) else 0.0)
    return rewards

def correctness_reward(completions, gold_answer, **kwargs):
    ids_batch = kwargs.get("completion_ids") or [None] * len(completions)
    rewards = []
    for c, gold, ids in zip(completions, gold_answer, ids_batch):
        _, answer = _split_completion(c, ids)
        m = ANSWER_PATTERN.search(answer)
        rewards.append(2.0 if (m and m.group(1).replace(",", "") == gold) else 0.0)
    return rewards

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_storage=dtype,
)
model = AutoModelForMultimodalLM.from_pretrained(model_id, quantization_config=quantization_config, dtype=dtype)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

args = GRPOConfig(
    output_dir="gemma-4-grpo",
    num_generations=4,                      # 每個提示評分 4 個候選完成
    max_prompt_length=512,
    max_completion_length=512,              # E2B 上 QLoRA 尖峰約 11 GB（放得進 16 GB T4）
    beta=0.0,                               # 0.0 停用參考模型傳遞；設為 >0 以抑制漂移
    learning_rate=1.5e-4,                   # QLoRA GRPO 學習率；bf16 LoRA 或完整權重時調低
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    max_grad_norm=0.5,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,          # 有效批次為 8，不佔額外記憶體
    gradient_checkpointing=True,            # 重新計算啟用值，而非儲存它們
    optim="adamw_bnb_8bit",                 # 適配器狀態用 8 位元 AdamW
    chat_template_kwargs={"enable_thinking": True},
    fp16=dtype == "float16",
    bf16=dtype == "bfloat16",
    logging_steps=10,
    save_strategy="epoch",
    remove_unused_columns=False,            # 保留 "gold_answer"，讓 correctness_reward 收到它
    report_to="tensorboard",
)

trainer = GRPOTrainer(
    model=model,                            # QLoRA + beta > 0 時，KL 參考模型會停用適配器
    reward_funcs=[format_reward, correctness_reward],
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model()
```

### 閱讀完整指南 { #grpo-guide }

- **[可驗證獎勵](../tuning/reinforcement-learning.md)**：完整的三部分獎勵評分標準（`Format` +0.5、`Parseable number` +0.5、`Correctness` +2.0）、以同置的 vLLM 加速 rollout（`use_vllm=True`、`vllm_mode="colocate"`），以及 GSM8K 訓練前後的評估（`512` 個詞元下由 `28.0%` 提升至 `83.0%`）。
- **[最佳實務](../tuning/best-practices.md)與[匯出](../tuning/export.md)**：超參數範圍（`max_grad_norm` `0.1`–`0.5`）與部署你的推理適配器。

### 常見陷阱 { #grpo-pitfalls }

- **在 `<|channel>thought` 內評分**。先以 `CHANNEL_END_TOKEN_ID = 101`（`<channel|>`）切分 `completion_ids`，讓正則表達式只評最終看得見的答案。
- **零變異群組**。當某個提示的全部 $G$ 個完成得到相同獎勵時，$r_i - \text{mean}$ 為零，不會產生梯度。請讓提示難度與模型相稱，並使用塑形過的部分獎勵。
- **獎勵鑽漏洞（reward hacking）**。策略會利用弱驗證器的漏洞（例如不推理就輸出 `Answer: 0`）；請把結構檢查與精確驗證結合，必要時加上小幅的 `beta > 0`。
- **完成被截斷**。若 `max_completion_length` 在 `<channel|>` 之前就切斷，有效的推理也會得到 `0.0` 分。請在 TensorBoard 中留意完成長度。
- **批次整除錯誤**。TRL 要求 `per_device_train_batch_size * num_processes * steps_per_generation`（`steps_per_generation` 預設為 `gradient_accumulation_steps`）必須能被 `num_generations` 整除。

### 接下來

<div class="card-grid">
<a class="card" href="../tuning/qlora.md">
  <span class="card-icon">{{ icon('lucide/graduation-cap') }}</span>
  <div class="card-title">(Q)LoRA，端到端</div>
  <p class="card-desc">在 10 GB 以下 VRAM 以 Multilingual-Thinking 微調 Gemma 4 E2B-it，從資料集到合併後的模型。</p>
</a>
<a class="card" href="../tuning/full-finetune.md">
  <span class="card-icon">{{ icon('lucide/notebook-pen') }}</span>
  <div class="card-title">完整微調，端到端</div>
  <p class="card-desc">訓練火星 NPC 並檢視驗證損失曲線，及早發現過度擬合。</p>
</a>
<a class="card" href="../tuning/preference-alignment.md">
  <span class="card-icon">{{ icon('lucide/sliders-horizontal') }}</span>
  <div class="card-title">偏好最佳化</div>
  <p class="card-desc">以 DPO、ORPO 或 KTO 用 chosen 與 rejected 配對對齊語氣與簡潔度。</p>
</a>
<a class="card" href="../tuning/reinforcement-learning.md">
  <span class="card-icon">{{ icon('lucide/zap') }}</span>
  <div class="card-title">可驗證獎勵</div>
  <p class="card-desc">以 GRPO、多部分獎勵評分標準與同置的 vLLM，訓練簡潔的思考鏈。</p>
</a>
</div>

</section>

--8<-- "glossary.md"
