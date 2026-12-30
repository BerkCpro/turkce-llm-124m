"""SFT Chat Şablonu ve Assistant-Only (+ Tool-Result) Loss Masking Modülü.

Tek doğruluk kaynağı (Single Source of Truth):
Hem `prepare_sft_data.py` / `train_sft.py` hem de `inference.py` / `app.py`
birebir aynı token dizilimini kullanır.

Format:
  <|bos|><|system|>{system}<|end|><|user|>{u1}<|end|><|assistant|>{a1}<|end|>...<|eos|>

Loss Masking Kuralları (`ignore_index = -100`):
  - `<|bos|>`, `<|system|>...<|end|>`, `<|user|>...<|end|>`, `<|assistant|>` -> MASKELİ (-100)
  - Asistan cevabı ve kapanış `<|end|>` -> AÇIK (loss hesaplanır)
  - Tool dönüş bloğu `<result>...</result>` (runtime enjekte eder) -> MASKELİ (-100)
"""

from __future__ import annotations

import re
from typing import Any

from tokenizers import Tokenizer

DEFAULT_SYSTEM_PROMPT = "Sen Türkçe konuşan, kısa ve net cevap veren yardımcı bir yapay zekâ asistanısın."
RESULT_SPAN_RE = re.compile(r"(<result>.*?</result>)", re.DOTALL)


def get_special_ids(tokenizer: Tokenizer) -> dict[str, int]:
    names = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|unk|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
        "<tool>",
        "</tool>",
        "<result>",
        "</result>",
    ]
    out: dict[str, int] = {}
    for name in names:
        tid = tokenizer.token_to_id(name)
        if tid is None:
            raise ValueError(f"Özel token bulunamadı: {name}")
        out[name] = tid
    return out


def encode_assistant_with_tool_mask(
    tokenizer: Tokenizer,
    text: str,
    end_id: int,
) -> tuple[list[int], list[int]]:
    """Asistan metnini tokenize eder; `<result>...</result>` parçalarını -100 maskeler."""
    ids: list[int] = []
    labels: list[int] = []

    parts = RESULT_SPAN_RE.split(text)
    for part in parts:
        if not part:
            continue
        toks = tokenizer.encode(part, add_special_tokens=False).ids
        ids.extend(toks)
        if part.startswith("<result>") and part.endswith("</result>"):
            labels.extend([-100] * len(toks))
        else:
            labels.extend(toks)

    ids.append(end_id)
    labels.append(end_id)
    return ids, labels


def encode_conversation(
    tokenizer: Tokenizer,
    messages: list[dict[str, str]],
    max_seq_len: int = 512,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list[int], list[int]]:
    """Çok turlu konuşmayı `(input_ids, labels)` çiftine çevirir (aynı uzunlukta).

    Not: Causal LM kaydırması (`x = ids[:-1]`, `y = labels[1:]`) eğitim döngüsünde
    veya Dataset'te yapılır; böylece `labels[i]` her zaman `ids[i]` token'ını temsil eder.
    """
    sp = get_special_ids(tokenizer)
    ids: list[int] = [sp["<|bos|>"]]
    labels: list[int] = [-100]

    has_system = any(m["role"] == "system" for m in messages)
    full_msgs: list[dict[str, str]] = []
    if not has_system and system_prompt:
        full_msgs.append({"role": "system", "content": system_prompt})
    full_msgs.extend(messages)

    for msg in full_msgs:
        role = msg["role"]
        content = msg["content"].strip()
        if not content:
            continue

        if role == "system":
            toks = [sp["<|system|>"]] + tokenizer.encode(content, add_special_tokens=False).ids + [sp["<|end|>"]]
            ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "user":
            toks = [sp["<|user|>"]] + tokenizer.encode(content, add_special_tokens=False).ids + [sp["<|end|>"]]
            ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "assistant":
            ids.append(sp["<|assistant|>"])
            labels.append(-100)
            a_ids, a_labels = encode_assistant_with_tool_mask(tokenizer, content, sp["<|end|>"])
            ids.extend(a_ids)
            labels.extend(a_labels)

    ids.append(sp["<|eos|>"])
    labels.append(-100)

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return ids, labels


def build_inference_prompt_ids(
    tokenizer: Tokenizer,
    history: list[dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[int]:
    """Inference (sohbet) için sonuna `<|assistant|>` eklenmiş prompt ID'lerini üretir."""
    sp = get_special_ids(tokenizer)
    ids: list[int] = [sp["<|bos|>"]]
    if system_prompt:
        ids.append(sp["<|system|>"])
        ids.extend(tokenizer.encode(system_prompt, add_special_tokens=False).ids)
        ids.append(sp["<|end|>"])

    for msg in history:
        role = msg["role"]
        content = msg["content"].strip()
        if not content:
            continue
        if role == "user":
            ids.append(sp["<|user|>"])
            ids.extend(tokenizer.encode(content, add_special_tokens=False).ids)
            ids.append(sp["<|end|>"])
        elif role == "assistant":
            ids.append(sp["<|assistant|>"])
            ids.extend(tokenizer.encode(content, add_special_tokens=False).ids)
            ids.append(sp["<|end|>"])

    ids.append(sp["<|assistant|>"])
    return ids
