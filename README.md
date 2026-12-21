# 📚🎙️ PDF RAG Chatbot — Reader & Teller (Kaggle QLoRA)

An end-to-end **Retrieval-Augmented Generation (RAG)** PDF reader, Q&A chatbot, summarizer, and **voice narrator ("teller")** powered by a **QLoRA fine-tuned `Qwen/Qwen2.5-3B-Instruct`** model trained on Kaggle's free GPU.

## What's Included

- [kaggle_pdf_rag_chatbot_teller.ipynb](kaggle_pdf_rag_chatbot_teller.ipynb) — Complete, self-contained Kaggle notebook:
  - **QLoRA Fine-Tuning (4-bit NF4)** of `Qwen/Qwen2.5-3B-Instruct` on Kaggle GPU (`T4 x2` or `P100`) to strictly cite `[Page X]` and refuse hallucinations when answers aren't in the PDF.
  - **PDF Reader & RAG Engine** (`PyMuPDF` + `sentence-transformers/all-MiniLM-L6-v2` + `FAISS`) supporting multi-PDF upload, page-aware overlapping chunks, and scanned-PDF warnings.
  - **Teller / Audio Narration** (`edge-tts` neural voices with US, UK, and Indian English options + automatic `gTTS` fallback).
  - **3-Tab Gradio Web UI** with a public `*.gradio.live` link:
    1. **Chat with PDF** — grounded Q&A, expandable source excerpts with relevance scores, and auto-spoken audio replies.
    2. **Summary & Storyteller** — Executive Summary, Key Bullet Points, or Storyteller Audio Script (with map-reduce handling for long page ranges).
    3. **Read Aloud (Page Teller)** — narrate selected pages verbatim or explained simply as downloadable MP3 audio.
- [sample_qa_format.jsonl](sample_qa_format.jsonl) — Example JSONL format if you want to fine-tune on your own custom PDF Q&A dataset.
- [requirements.txt](requirements.txt) — Package reference list.

## How to Run on Kaggle (Step-by-Step)

1. Go to [Kaggle](https://www.kaggle.com/) → **Create** → **New Notebook**.
2. Click **File** → **Import Notebook** and upload `kaggle_pdf_rag_chatbot_teller.ipynb`.
3. In the right-hand **Settings** panel:
   - **Accelerator:** `GPU T4 x2` (recommended) or `GPU P100`
   - **Internet:** `ON`
4. Run all cells top to bottom (**interactively** in the editor):
   - Training takes **~6–10 minutes** on a T4 GPU with the default `1,600` examples (`1` epoch).
   - Your trained LoRA adapter is automatically saved to `/kaggle/working/qwen-pdf-rag-lora/` and zipped as `/kaggle/working/qwen-pdf-rag-lora.zip`.
   - The final cell prints a live **`https://xxxx.gradio.live`** link — open it, upload any PDF, click **Index Uploaded PDFs**, and start chatting or listening!

## Reusing Your Trained Model (Skip Re-Training)

1. Download `qwen-pdf-rag-lora.zip` from Kaggle's **Output** tab and upload it as a private **Kaggle Dataset**.
2. Attach that dataset to your notebook via **+ Add Input**.
3. In **Step 2 (`CONFIG`)**, change:
   ```python
   "skip_training": True,
   "existing_adapter_path": "/kaggle/input/<your-dataset-name>/qwen-pdf-rag-lora",
   ```
4. Re-run Steps 1, 2, 3, 4, 7, 8, and 9 — the web app launches in under a minute!

## Training on Your Own PDF Q&A Data

Create a `.jsonl` file following [sample_qa_format.jsonl](sample_qa_format.jsonl), upload it as a Kaggle Dataset, and update **Step 2 (`CONFIG`)**:
```python
"dataset_mode": "custom_jsonl",  # or "mixed" to combine with SQuAD v2
"custom_jsonl_path": "/kaggle/input/<your-dataset>/train_qa.jsonl",
```

Two schemas are supported per line:
- Simple RAG schema: `{"source": "manual.pdf", "page": 3, "context": "...", "question": "...", "answer": "Based on the document, ... [Page 3]."}`
- Chat messages schema: `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`

## Troubleshooting

- **No GPU detected:** Enable **Settings → Accelerator → GPU T4 x2** and restart the session.
- **No text extracted from a PDF:** The PDF may be scanned/image-only; run OCR on it first (e.g., `ocrmypdf` or Adobe/Google OCR) before uploading.
- **Out of memory (OOM):** Lower `CONFIG["batch_size"]` to `1` and raise `CONFIG["grad_accum"]` to `16`, or reduce `CONFIG["max_length"]` to `768`.
- **Want to push your adapter to Hugging Face Hub?** Add an `HF_TOKEN` secret in Kaggle (**Add-ons → Secrets**) and set `CONFIG["hf_push_repo"] = "your-username/my-pdf-rag-lora"`.
