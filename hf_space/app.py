"""Hugging Face Space (Gradio + ZeroGPU-ready) for PDF RAG Chatbot — Reader & Teller.

Loads Qwen/Qwen2.5-3B-Instruct and optionally attaches your Kaggle-trained LoRA
adapter from Hugging Face Hub (set ADAPTER_REPO_ID in Space Settings -> Variables).
"""

import asyncio
import inspect
import os
import re
import tempfile
import threading
import uuid

import edge_tts
import faiss
import pymupdf as fitz  # PyMuPDF
import gradio as gr
from gtts import gTTS
from peft import PeftModel
from sentence_transformers import SentenceTransformer
import spaces  # Safe no-op outside ZeroGPU
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuration (override via HF Space Settings -> Variables / Secrets)
# ---------------------------------------------------------------------------
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct").strip()
ADAPTER_REPO_ID = os.environ.get("ADAPTER_REPO_ID", "").strip()
EMBED_MODEL_ID = os.environ.get("EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2").strip()
HF_TOKEN = os.environ.get("HF_TOKEN") or None

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "140"))
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.15"))
DEFAULT_TOP_K = int(os.environ.get("DEFAULT_TOP_K", "4"))

AUDIO_DIR = os.path.join(tempfile.gettempdir(), "pdf_rag_teller_audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

VOICE_CHOICES = {
    "US Female — Aria (Warm Storyteller)": "en-US-AriaNeural",
    "US Male — Guy (Clear Narrator)": "en-US-GuyNeural",
    "UK Female — Sonia (Crisp Reader)": "en-GB-SoniaNeural",
    "India Female — Neerja (Natural)": "en-IN-NeerjaNeural",
    "India Male — Prabhat (Natural)": "en-IN-PrabhatNeural",
}
DEFAULT_VOICE = "en-US-AriaNeural"

SYSTEM_PROMPT = (
    "You are a helpful PDF Reader and Teller assistant. "
    "Answer the user's question ONLY using the provided document excerpts. "
    "Cite the page number(s) inline using [Page X] whenever you state a fact from the excerpts. "
    "If the answer is not present in the excerpts, respond clearly: "
    "'I could not find this information in the provided document.'"
)

# ---------------------------------------------------------------------------
# Load models at module scope (required for ZeroGPU migration)
# ---------------------------------------------------------------------------
print(f"[startup] Loading tokenizer & base model: {BASE_MODEL_ID}", flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=DTYPE,
    token=HF_TOKEN,
)

if ADAPTER_REPO_ID:
    print(f"[startup] Attaching LoRA adapter: {ADAPTER_REPO_ID}", flush=True)
    model = PeftModel.from_pretrained(base_model, ADAPTER_REPO_ID, token=HF_TOKEN)
    # Merge for faster inference on ZeroGPU / GPU
    model = model.merge_and_unload()
    ACTIVE_MODEL_LABEL = f"{BASE_MODEL_ID} + `{ADAPTER_REPO_ID}`"
else:
    print("[startup] No ADAPTER_REPO_ID set — using base instruct model.", flush=True)
    model = base_model
    ACTIVE_MODEL_LABEL = f"`{BASE_MODEL_ID}` (base — set `ADAPTER_REPO_ID` to load your Kaggle LoRA)"

model.to(DEVICE)
model.eval()
print(f"[startup] LLM ready on {DEVICE} ({DTYPE})", flush=True)

# Keep embeddings on CPU so GPU time/quota is reserved strictly for generation
embedder = SentenceTransformer(EMBED_MODEL_ID, device="cpu")
print(f"[startup] Embedder ready on CPU: {EMBED_MODEL_ID}", flush=True)


# ---------------------------------------------------------------------------
# Shared prompt formatter & GPU inference
# ---------------------------------------------------------------------------
def format_context_block(chunks):
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        src = ch.get("source", "Document")
        page = ch.get("page", 1)
        text = ch.get("text", "").strip()
        blocks.append(f"[Excerpt {idx} | {src} | Page {page}]\n{text}")
    return "\n\n".join(blocks)


def build_rag_messages(chunks, question):
    context_str = format_context_block(chunks)
    user_content = (
        f"Document Excerpts:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely and cite page numbers like [Page X]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


@spaces.GPU(duration=60)
@torch.inference_mode()
def generate_chat(messages, max_new_tokens=320, temperature=0.15, top_p=0.9):
    print("[gpu] generate_chat invoked", flush=True)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "repetition_penalty": 1.08,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    output_ids = model.generate(**inputs, **gen_kwargs)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# PDF extraction, chunking & FAISS index (CPU)
# ---------------------------------------------------------------------------
def extract_pdf_pages(file_paths):
    pages = []
    warnings = []
    for fp in file_paths:
        path_str = fp if isinstance(fp, str) else getattr(fp, "name", str(fp))
        filename = os.path.basename(path_str)
        try:
            doc = fitz.open(path_str)
        except Exception as exc:
            warnings.append(f"Could not open **{filename}**: {exc}")
            continue

        text_pages = 0
        for page_idx, page in enumerate(doc, start=1):
            raw = page.get_text("text") or ""
            cleaned = re.sub(r"[ \t]+", " ", raw)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
            if len(cleaned) >= 20:
                text_pages += 1
                pages.append({"source": filename, "page": page_idx, "text": cleaned})
        total_pages = len(doc)
        doc.close()

        if text_pages == 0:
            warnings.append(
                f"**{filename}** has no selectable text ({total_pages} pages) — "
                "it may be a scanned/image-only PDF."
            )
    return pages, warnings


def chunk_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    chunks = []
    for p in pages:
        text = p["text"]
        if len(text) <= chunk_size:
            chunks.append(
                {"chunk_id": len(chunks), "source": p["source"], "page": p["page"], "text": text}
            )
            continue

        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            if end < n:
                window_start = start + int(chunk_size * 0.65)
                split_at = -1
                for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                    pos = text.rfind(sep, window_start, end)
                    if pos != -1:
                        split_at = pos + len(sep)
                        break
                if split_at > start:
                    end = split_at

            piece = text[start:end].strip()
            if len(piece) >= 30:
                chunks.append(
                    {"chunk_id": len(chunks), "source": p["source"], "page": p["page"], "text": piece}
                )
            if end >= n:
                break
            start = max(start + 1, end - chunk_overlap)
    return chunks


def new_kb_state():
    """Per-session knowledge base so concurrent Space visitors never mix PDFs."""
    return {"pages": [], "chunks": [], "embeddings": None, "files": []}


def index_pdfs_for_session(file_paths):
    state = new_kb_state()
    if not file_paths:
        return state, "Please upload at least one PDF file.", [], 1

    pages, warnings = extract_pdf_pages(file_paths)
    if not pages:
        msg = "No readable text found in the uploaded PDF(s)."
        if warnings:
            msg += "\n" + "\n".join(f"- {w}" for w in warnings)
        return state, msg, [], 1

    chunks = chunk_pages(pages)
    embeddings = embedder.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    files = sorted({p["source"] for p in pages})
    max_page = max((p["page"] for p in pages), default=1)
    state = {
        "pages": pages,
        "chunks": chunks,
        "embeddings": embeddings,
        "files": files,
    }

    status = (
        f"Indexed **{len(files)}** PDF(s) | "
        f"**{len(pages)}** readable pages | "
        f"**{len(chunks)}** searchable chunks.\n"
        f"Files: " + ", ".join(files)
    )
    if warnings:
        status += "\n\n⚠️ Warnings:\n" + "\n".join(f"- {w}" for w in warnings)
    return state, status, files, max_page


def retrieve_chunks(state, query, top_k=DEFAULT_TOP_K, min_score=MIN_SCORE):
    embs = state.get("embeddings")
    chunks = state.get("chunks")
    if embs is None or not chunks:
        return []

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    q_emb = embedder.encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")
    scores, idxs = index.search(q_emb, min(int(top_k), len(chunks)))

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or score < min_score:
            continue
        item = dict(chunks[idx])
        item["score"] = float(score)
        results.append(item)
    return results


def get_page_slice(state, start_page=1, end_page=3, source_filter="All PDFs"):
    start_page = max(1, int(start_page))
    end_page = max(start_page, int(end_page))
    return [
        p for p in state.get("pages", [])
        if start_page <= p["page"] <= end_page
        and (source_filter == "All PDFs" or p["source"] == source_filter)
    ]


# ---------------------------------------------------------------------------
# Text-to-Speech ("Teller")
# ---------------------------------------------------------------------------
def clean_text_for_speech(text):
    if not text:
        return ""
    s = text
    s = re.sub(r"\[Page\s+(\d+)\]", r", page \1,", s)
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*|__|\*|_", "", s)
    s = re.sub(r"^#{1,6}\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-*•]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*([.;:!?])", r"\1", s)
    s = re.sub(r",{2,}", ",", s)
    return s.strip()


def split_for_tts(text, max_chars=2800):
    if len(text) <= max_chars:
        return [text]
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if len(cur) + len(sent) + 1 <= max_chars:
            cur = (cur + " " + sent).strip()
        else:
            if cur:
                parts.append(cur)
            cur = sent[:max_chars]
    if cur:
        parts.append(cur)
    return parts


def _edge_tts_worker(text, voice, rate_str, out_path, error_box):
    async def _run():
        with open(out_path, "wb") as out_f:
            for part in split_for_tts(text):
                comm = edge_tts.Communicate(part, voice=voice, rate=rate_str)
                async for event in comm.stream():
                    if event["type"] == "audio":
                        out_f.write(event["data"])

    try:
        asyncio.run(_run())
    except Exception as exc:
        error_box.append(exc)


def synthesize_speech(text, voice_label=None, rate_pct=0):
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return None, "No text to read aloud."

    if len(cleaned) > 6000:
        cleaned = cleaned[:6000] + " ... End of audio preview."

    voice_id = VOICE_CHOICES.get(voice_label, DEFAULT_VOICE)
    rate_int = int(rate_pct)
    rate_str = f"{rate_int:+d}%"
    out_path = os.path.join(AUDIO_DIR, f"tell_{uuid.uuid4().hex[:10]}.mp3")

    error_box = []
    t = threading.Thread(
        target=_edge_tts_worker,
        args=(cleaned, voice_id, rate_str, out_path, error_box),
        daemon=True,
    )
    t.start()
    t.join(timeout=60)

    if not error_box and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path, f"Audio ready ({voice_id}, speed {rate_str})."

    try:
        tld = "co.in" if "en-IN" in voice_id else ("co.uk" if "en-GB" in voice_id else "com")
        gTTS(text=cleaned, lang="en", tld=tld, slow=(rate_int <= -20)).save(out_path)
        return out_path, "Audio ready (gTTS fallback)."
    except Exception as exc:
        return None, f"TTS failed: {exc}"


# ---------------------------------------------------------------------------
# Gradio callbacks & UI (compatible with Gradio 4, 5, and 6)
# ---------------------------------------------------------------------------
_cb_params = inspect.signature(gr.Chatbot.__init__).parameters
_chatbot_kwargs = {"height": 420}
if "type" in _cb_params:
    _chatbot_kwargs["type"] = "messages"


def ui_index_pdfs(files):
    state, status, file_names, max_page = index_pdfs_for_session(files)
    source_choices = ["All PDFs"] + file_names
    return (
        state,
        status,
        gr.update(choices=source_choices, value="All PDFs"),
        gr.update(choices=source_choices, value="All PDFs"),
        gr.update(value=1, maximum=max_page),
        gr.update(value=min(5, max_page), maximum=max_page),
        gr.update(value=1, maximum=max_page),
        gr.update(value=min(2, max_page), maximum=max_page),
    )


def ui_chat(state, user_msg, history, top_k, auto_speak, voice_label, speed_pct):
    history = history or []
    user_msg = (user_msg or "").strip()
    if not user_msg:
        return "", history, "", None, ""

    if not state or state.get("embeddings") is None:
        answer = "Please upload and index a PDF first!"
        sources_md = "No PDF indexed yet."
    else:
        retrieved = retrieve_chunks(state, user_msg, top_k=int(top_k))
        if not retrieved:
            answer = "I could not find this information in the provided document."
            sources_md = "No passages exceeded the relevance threshold."
        else:
            answer = generate_chat(build_rag_messages(retrieved, user_msg))
            src_lines = []
            for i, ch in enumerate(retrieved, start=1):
                snippet = ch["text"][:260].replace("\n", " ")
                if len(ch["text"]) > 260:
                    snippet += "..."
                src_lines.append(
                    f"**{i}. {ch['source']} — Page {ch['page']}** (score: `{ch['score']:.2f}`)\n> {snippet}"
                )
            sources_md = "\n\n".join(src_lines)

    history = history + [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": answer},
    ]

    audio_path, tts_status = (None, "")
    if auto_speak:
        audio_path, tts_status = synthesize_speech(answer, voice_label, speed_pct)
    return "", history, sources_md, audio_path, tts_status


def ui_speak_last(history, voice_label, speed_pct):
    if not history:
        return None, "Ask a question first!"
    last = history[-1]
    text = last.get("content", "") if isinstance(last, dict) else str(last[1])
    if isinstance(text, list):
        text = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
    return synthesize_speech(text, voice_label, speed_pct)


def ui_summarize(state, style, start_p, end_p, src_filter, auto_audio, voice_label, speed_pct):
    pages = get_page_slice(state or {}, start_p, end_p, src_filter)
    if not pages:
        msg = "No readable pages found in that range. Index a PDF and check the page numbers."
        return msg, None, ""

    combined = "\n\n".join(f"[Page {p['page']}] {p['text']}" for p in pages)
    if len(combined) > 5500:
        parts = [combined[i:i + 4000] for i in range(0, min(len(combined), 20000), 4000)]
        partials = []
        for idx, part in enumerate(parts, start=1):
            partial_msgs = [
                {"role": "system", "content": "Summarize this section accurately in 4-6 concise facts. Keep page references."},
                {"role": "user", "content": f"Section {idx}:\n{part}"},
            ]
            partials.append(generate_chat(partial_msgs, max_new_tokens=200, temperature=0.2))
        combined = "\n\n".join(partials)

    style_prompts = {
        "Executive Summary": (
            "Write a clear executive summary (1 short overview paragraph followed by 3-5 key highlights). "
            "Rely strictly on the provided text."
        ),
        "Key Bullet Points": (
            "Extract the 6 to 8 most important facts and takeaways as crisp bullet points. "
            "Rely strictly on the provided text."
        ),
        "Storyteller Audio Script": (
            "Retell the main ideas like a friendly podcast host explaining it aloud. "
            "Use smooth spoken sentences with NO markdown, NO bullet symbols, and NO asterisks."
        ),
    }
    msgs = [
        {"role": "system", "content": "You are a clear, faithful PDF Reader and Teller."},
        {"role": "user", "content": f"{style_prompts.get(style, style_prompts['Executive Summary'])}\n\nDocument Text:\n{combined}"},
    ]
    summary = generate_chat(msgs, max_new_tokens=450, temperature=0.25)
    audio_path, tts_status = (None, "")
    if auto_audio:
        audio_path, tts_status = synthesize_speech(summary, voice_label, speed_pct)
    return summary, audio_path, tts_status


def ui_tell_pages(state, start_p, end_p, mode, src_filter, voice_label, speed_pct):
    pages = get_page_slice(state or {}, start_p, end_p, src_filter)
    if not pages:
        msg = "No readable pages found in that range."
        return msg, None, msg

    raw_text = "\n\n".join(f"Page {p['page']}. {p['text']}" for p in pages)
    if mode == "Read verbatim":
        script = raw_text[:6000]
    else:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a warm, clear audiobook narrator and teacher. "
                    "Explain and narrate the given PDF pages in plain spoken English. "
                    "Do NOT use markdown, bullet points, code blocks, or asterisks."
                ),
            },
            {"role": "user", "content": f"Pages to narrate:\n{raw_text[:6000]}"},
        ]
        script = generate_chat(msgs, max_new_tokens=480, temperature=0.3)

    audio_path, tts_status = synthesize_speech(script, voice_label, speed_pct)
    return script, audio_path, tts_status


voice_names = list(VOICE_CHOICES.keys())

with gr.Blocks(title="PDF RAG Chatbot — Reader & Teller") as demo:
    kb_state = gr.State(value=new_kb_state)

    gr.Markdown(
        "# 📚🎙️ PDF RAG Chatbot — Reader & Teller\n"
        f"**Active model:** {ACTIVE_MODEL_LABEL} • **Retrieval:** FAISS + MiniLM • **Voice:** edge-tts\n\n"
        "> *Each visitor gets an isolated session index. Do not upload confidential PDFs to a public Space.*"
    )

    with gr.Row():
        with gr.Column(scale=2):
            pdf_files = gr.File(
                label="1. Upload PDF file(s)",
                file_types=[".pdf"],
                file_count="multiple",
            )
            index_btn = gr.Button("🔍 Index Uploaded PDFs", variant="primary")
            index_status = gr.Markdown("No PDF indexed yet.")
        with gr.Column(scale=1):
            voice_dropdown = gr.Dropdown(
                label="Narrator Voice",
                choices=voice_names,
                value=voice_names[0],
            )
            speed_slider = gr.Slider(
                label="Speaking Speed (%)",
                minimum=-25,
                maximum=40,
                step=5,
                value=0,
            )

    with gr.Tabs():
        with gr.Tab("💬 Chat with PDF"):
            chatbot = gr.Chatbot(label="PDF Assistant", **_chatbot_kwargs)
            with gr.Row():
                msg_box = gr.Textbox(
                    label="Ask a question about your PDF",
                    placeholder="e.g., What are the main conclusions in this document?",
                    scale=4,
                )
                send_btn = gr.Button("Ask", variant="primary", scale=1)
            with gr.Row():
                top_k_slider = gr.Slider(1, 8, value=DEFAULT_TOP_K, step=1, label="Retrieved Chunks (Top-K)")
                auto_speak_cb = gr.Checkbox(label="Auto-speak answers", value=True)
                speak_last_btn = gr.Button("🔊 Speak Last Answer")
                clear_chat_btn = gr.Button("Clear Chat")

            chat_audio = gr.Audio(label="Voice Reply", type="filepath", autoplay=False)
            chat_tts_status = gr.Markdown("")
            with gr.Accordion("📄 Retrieved Source Passages & Page Citations", open=True):
                sources_out = gr.Markdown("Ask a question to inspect the exact PDF excerpts used.")

        with gr.Tab("📝 Summary & Storyteller"):
            with gr.Row():
                sum_source = gr.Dropdown(label="Filter PDF", choices=["All PDFs"], value="All PDFs")
                sum_style = gr.Radio(
                    label="Output Style",
                    choices=["Executive Summary", "Key Bullet Points", "Storyteller Audio Script"],
                    value="Executive Summary",
                )
            with gr.Row():
                sum_start = gr.Number(label="Start Page", value=1, precision=0, minimum=1)
                sum_end = gr.Number(label="End Page", value=5, precision=0, minimum=1)
                sum_audio_cb = gr.Checkbox(label="Generate Audio", value=True)
            sum_btn = gr.Button("✨ Generate Summary", variant="primary")
            sum_out = gr.Textbox(label="Generated Summary", lines=10)
            sum_audio = gr.Audio(label="Audio Summary", type="filepath")
            sum_status = gr.Markdown("")

        with gr.Tab("🎙️ Read Aloud (Page Teller)"):
            with gr.Row():
                tell_source = gr.Dropdown(label="Filter PDF", choices=["All PDFs"], value="All PDFs")
                tell_mode = gr.Radio(
                    label="Narration Mode",
                    choices=["Explain simply & narrate", "Read verbatim"],
                    value="Explain simply & narrate",
                )
            with gr.Row():
                tell_start = gr.Number(label="Start Page", value=1, precision=0, minimum=1)
                tell_end = gr.Number(label="End Page", value=2, precision=0, minimum=1)
            tell_btn = gr.Button("🎙️ Narrate Pages", variant="primary")
            tell_audio = gr.Audio(label="Narrated Audio (MP3)", type="filepath")
            tell_status = gr.Markdown("")
            tell_script = gr.Textbox(label="Narration Script / Text", lines=10)

    index_btn.click(
        ui_index_pdfs,
        inputs=[pdf_files],
        outputs=[kb_state, index_status, sum_source, tell_source, sum_start, sum_end, tell_start, tell_end],
    )
    send_btn.click(
        ui_chat,
        inputs=[kb_state, msg_box, chatbot, top_k_slider, auto_speak_cb, voice_dropdown, speed_slider],
        outputs=[msg_box, chatbot, sources_out, chat_audio, chat_tts_status],
    )
    msg_box.submit(
        ui_chat,
        inputs=[kb_state, msg_box, chatbot, top_k_slider, auto_speak_cb, voice_dropdown, speed_slider],
        outputs=[msg_box, chatbot, sources_out, chat_audio, chat_tts_status],
    )
    speak_last_btn.click(
        ui_speak_last,
        inputs=[chatbot, voice_dropdown, speed_slider],
        outputs=[chat_audio, chat_tts_status],
    )
    clear_chat_btn.click(lambda: ([], "", None, ""), outputs=[chatbot, sources_out, chat_audio, chat_tts_status])

    sum_btn.click(
        ui_summarize,
        inputs=[kb_state, sum_style, sum_start, sum_end, sum_source, sum_audio_cb, voice_dropdown, speed_slider],
        outputs=[sum_out, sum_audio, sum_status],
    )
    tell_btn.click(
        ui_tell_pages,
        inputs=[kb_state, tell_start, tell_end, tell_mode, tell_source, voice_dropdown, speed_slider],
        outputs=[tell_script, tell_audio, tell_status],
    )

if __name__ == "__main__":
    demo.queue().launch()
