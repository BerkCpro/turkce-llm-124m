"""Türkçe 124M LLM — Ücretsiz Hugging Face Spaces Gradio Canlı Demo.

Çalıştırma (lokal veya HF Spaces):
  - Varsayılan olarak `HF_MODEL_REPO` (veya yerel `checkpoints/sft_124m/sft_best.pt`) yükler.
  - Ücretsiz HF Spaces CPU üzerinde KV-cache ile akıcı yanıt verir.
  - `<tool>calc(...)</tool>`, `<tool>tarih()`, `<tool>saat()` araçlarını güvenli AST ile çalıştırır.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import gradio as gr
import torch

from src.inference import TurkishChatEngine

DEFAULT_REPO = os.environ.get("HF_MODEL_REPO", "BerkCpro/turkce-llm-124m")
DEFAULT_FILENAME = os.environ.get("HF_MODEL_FILE", "sft_best.pt")
LOCAL_CKPT = Path(os.environ.get("LOCAL_CKPT", "checkpoints/sft_124m/sft_best.pt"))


def resolve_checkpoint() -> Path:
    if LOCAL_CKPT.exists():
        return LOCAL_CKPT
    from huggingface_hub import hf_hub_download

    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    downloaded = hf_hub_download(repo_id=DEFAULT_REPO, repo_type="model", filename=DEFAULT_FILENAME, token=token)
    return Path(downloaded)


ENGINE: TurkishChatEngine | None = None


def get_engine() -> TurkishChatEngine:
    global ENGINE
    if ENGINE is None:
        ckpt = resolve_checkpoint()
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
        ENGINE = TurkishChatEngine(ckpt, tokenizer_path="tokenizer/tokenizer.json", dtype=dtype)
    return ENGINE


def respond(
    message: str,
    chat_history: list[dict[str, str]],
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    max_new_tokens: int,
    enable_tools: bool,
):
    if not message.strip():
        return "", chat_history

    engine = get_engine()
    history_msgs = []
    for item in chat_history[-6:]:
        role = item.get("role")
        content = item.get("content", "")
        if role in ("user", "assistant") and content:
            history_msgs.append({"role": role, "content": content})
    history_msgs.append({"role": "user", "content": message})

    res = engine.chat(
        history=history_msgs,
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        repetition_penalty=float(repetition_penalty),
        enable_tools=bool(enable_tools),
    )

    reply = res.reply or "(Boş yanıt)"
    if res.tool_events:
        badges = "\n".join(f"> 🛠️ `{ev['call']}` → **`{ev['result']}`**" for ev in res.tool_events)
        reply = f"{badges}\n\n{reply}"

    chat_history = list(chat_history) + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return "", chat_history


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Türkçe 124M LLM — Canlı Demo") as demo:
        gr.Markdown(
            "# 🇹🇷 Türkçe 124M LLM (Sıfırdan Pretraining + SFT + Tool Calling)\n"
            "124.28M parametre Llama tarzı Decoder-only Transformer (`RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`, `KV-cache`), "
            "custom `32,768` Türkçe BPE tokenizer (`1.748 tok/kelime`), `2.50B` Türkçe token üzerinde sıfırdan eğitildi.\n\n"
            "> *Not: 124M küçük ölçekli eğitim amaçlı bir modeldir; temel sohbet ve hesap makinesi (`calc`) / `tarih` / `saat` "
            "araçları için uygundur, karmaşık olgusal sorularda halüsinasyon yapabilir.*"
        )

        cb_kwargs = {"height": 420, "label": "Sohbet"}
        if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
            cb_kwargs["type"] = "messages"
        chatbot = gr.Chatbot(**cb_kwargs)
        with gr.Row():
            msg = gr.Textbox(placeholder="Bir şey sor (ör. 'Merhaba', '47 ile 89'u topla', 'Bugünün tarihi nedir?')", scale=5)
            send = gr.Button("Gönder", variant="primary", scale=1)
            clear = gr.Button("Temizle", scale=1)

        with gr.Accordion("Üretim Ayarları (Decoding & Tool Calling)", open=False):
            with gr.Row():
                temperature = gr.Slider(0.0, 1.2, value=0.5, step=0.05, label="Temperature")
                top_p = gr.Slider(0.5, 1.0, value=0.9, step=0.05, label="Top-p")
                repetition_penalty = gr.Slider(1.0, 1.5, value=1.15, step=0.05, label="Repetition Penalty")
                max_new_tokens = gr.Slider(32, 256, value=128, step=16, label="Max New Tokens")
                enable_tools = gr.Checkbox(value=True, label="Tool Calling (calc / tarih / saat)")

        gr.Examples(
            examples=[
                ["Merhaba, sen kimsin?"],
                ["Türkiye'nin başkenti neresidir?"],
                ["47 ile 89'u topla."],
                ["(15 + 25) * 4 kaç eder?"],
                ["Bugünün tarihi nedir?"],
                ["Yapay zekâ nedir? Kısaca açıkla."],
            ],
            inputs=msg,
        )

        inputs = [msg, chatbot, temperature, top_p, repetition_penalty, max_new_tokens, enable_tools]
        msg.submit(respond, inputs=inputs, outputs=[msg, chatbot])
        send.click(respond, inputs=inputs, outputs=[msg, chatbot])
        clear.click(lambda: ("", []), outputs=[msg, chatbot])

    return demo


if __name__ == "__main__":
    demo = build_demo()
    launch_kwargs = {}
    if "ssr_mode" in inspect.signature(demo.launch).parameters:
        launch_kwargs["ssr_mode"] = False
    demo.launch(**launch_kwargs)
