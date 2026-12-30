"""Türkçe 124M LLM — Ücretsiz Hugging Face Spaces (ZeroGPU / CPU) Gradio Canlı Demo.

ZeroGPU uyumluluğu:
- Başlangıçta CUDA başlatılmaz; model CPU'da belleğe alınır.
- `@spaces.GPU(duration=30)` çağrısında GPU'ya taşınıp KV-cache ile milisaniyeler içinde yanıt üretir.
- Yerelde `spaces` paketi yoksa otomatik CPU/CUDA fallback ile sorunsuz çalışır.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import gradio as gr
import torch

from src.inference import TurkishChatEngine

try:
    import spaces

    gpu_decorator = spaces.GPU(duration=30)
except ImportError:
    def gpu_decorator(fn):
        return fn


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


def get_engine_cpu() -> TurkishChatEngine:
    global ENGINE
    if ENGINE is None:
        ckpt = resolve_checkpoint()
        # ZeroGPU kuralı: startup / ana süreçte CUDA başlatılmaz, CPU'da yüklenir
        ENGINE = TurkishChatEngine(ckpt, tokenizer_path="tokenizer/tokenizer.json", device="cpu")
    return ENGINE


@gpu_decorator
def respond(
    message: str,
    chat_history: list[dict[str, str]],
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    max_new_tokens: int,
    enable_tools: bool,
    keep_history: bool,
):
    if not message.strip():
        return "", chat_history

    engine = get_engine_cpu()
    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if engine.device != target_device:
        engine.device = target_device
        if target_device.type == "cuda" and torch.cuda.is_bf16_supported():
            engine.model = engine.model.to(device=target_device, dtype=torch.bfloat16)
        else:
            engine.model = engine.model.to(device=target_device)

    history_msgs = []
    if keep_history:
        for item in chat_history[-6:]:
            role = item.get("role")
            content = item.get("content", "")
            # Tool badge satırlarını model geçmişine sokma
            if role == "assistant" and "\n\n" in content and content.startswith("> "):
                content = content.split("\n\n", 1)[1]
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
            "# Türkçe 124M LLM (Sıfırdan Pretraining + SFT + Tool Calling)\n"
            "124.28M parametre Llama tarzı Decoder-only Transformer (`RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`, `KV-cache`), "
            "custom `32,768` Türkçe BPE tokenizer (`1.748 tok/kelime`), `2.50B` Türkçe token üzerinde sıfırdan eğitildi.\n\n"
            "> *Not: 124M küçük ölçekli eğitim amaçlı bir modeldir; temel sohbet ve hesap makinesi (`calc`) / `tarih` / `saat` "
            "araçları için uygundur, ayrıntılı olgusal sorularda halüsinasyon yapabilir.*"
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
                temperature = gr.Slider(0.0, 1.2, value=0.45, step=0.05, label="Temperature")
                top_p = gr.Slider(0.5, 1.0, value=0.9, step=0.05, label="Top-p")
                repetition_penalty = gr.Slider(1.0, 1.5, value=1.15, step=0.05, label="Repetition Penalty")
                max_new_tokens = gr.Slider(32, 256, value=128, step=16, label="Max New Tokens")
                enable_tools = gr.Checkbox(value=True, label="Tool Calling (calc / tarih / saat)")
                keep_history = gr.Checkbox(value=False, label="Çok turlu bağlamı koru (deneysel)")

        gr.Examples(
            examples=[
                ["Merhaba, nasılsın?"],
                ["Türkiye'nin başkenti neresidir?"],
                ["47 ile 89'u topla."],
                ["(15 + 25) * 4 işleminin sonucu kaçtır?"],
                ["Bugünün tarihi nedir?"],
                ["Yapay zekâ nedir? Kısaca açıkla."],
            ],
            inputs=msg,
        )

        inputs = [msg, chatbot, temperature, top_p, repetition_penalty, max_new_tokens, enable_tools, keep_history]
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
