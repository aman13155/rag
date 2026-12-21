---
title: PDF RAG Chatbot — Reader & Teller
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Grounded PDF Q&A, summaries & voice narration with Qwen2.5-3B
---

# 📚🎙️ PDF RAG Chatbot — Reader & Teller

Upload any PDF, ask questions with inline `[Page X]` citations, generate summaries, and listen to neural voice narration — powered by your Kaggle-trained **QLoRA `Qwen/Qwen2.5-3B-Instruct`** adapter hosted on Hugging Face Hub.

## Environment Variables (Space Settings → Variables & Secrets)

| Name | Type | Description |
|---|---|---|
| `ADAPTER_REPO_ID` | Variable | Your Hugging Face model repo pushed from Kaggle, e.g. `username/qwen2.5-3b-pdf-rag-lora`. Leave empty to run the base `Qwen/Qwen2.5-3B-Instruct` model. |
| `BASE_MODEL_ID` | Variable | Optional override for base model (default: `Qwen/Qwen2.5-3B-Instruct`). |
| `HF_TOKEN` | Secret | Only needed if your adapter repo or base model is private/gated. |

> **Privacy note:** Uploaded files in a public Gradio Space are stored temporarily in app cache. Avoid uploading confidential/private PDFs to a public Space — make the Space **Private** or run locally instead.
