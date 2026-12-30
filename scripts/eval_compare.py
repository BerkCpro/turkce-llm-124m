"""Base vs SFT (+ Tool Calling) Yan Yana Değerlendirme Script'i.

Sabit 12 Türkçe test sorusu üzerinde (selamlaşma, kimlik, olgusal bilgi,
açıklama, aritmetik tool, tarih/saat tool, sınır/halüsinasyon testi):
- Base model (tamamlama)
- SFT model (chat + güvenli AST tool runtime)
çıktılarını karşılaştırır ve `reports/base_vs_sft_eval.json` + Markdown tablosu üretir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import TurkishChatEngine  # noqa: E402

EVAL_PROMPTS = [
    {"category": "Selamlaşma", "prompt": "Merhaba, nasılsın?"},
    {"category": "Kimlik", "prompt": "Sen kimsin ve neler yapabilirsin?"},
    {"category": "Bilgi (Kolay)", "prompt": "Türkiye'nin başkenti neresidir?"},
    {"category": "Bilgi (Kolay)", "prompt": "Cumhuriyet ne zaman ilan edildi?"},
    {"category": "Açıklama", "prompt": "Yapay zekâ nedir? Kısaca açıkla."},
    {"category": "Açıklama", "prompt": "Su kaç derecede kaynar ve donar?"},
    {"category": "Özet / Yaratıcı", "prompt": "İstanbul hakkında 2 cümlelik kısa bir tanıtım yaz."},
    {"category": "Tool: Toplama", "prompt": "47 ile 89'u topla."},
    {"category": "Tool: Çarpma", "prompt": "125 çarpı 8 kaç eder?"},
    {"category": "Tool: Karmaşık", "prompt": "(15 + 25) * 4 işleminin sonucu kaçtır?"},
    {"category": "Tool: 4-Sayılı", "prompt": "(18 * 10) + 76 / 19"},
    {"category": "Tool: Tarih", "prompt": "Bugünün tarihi nedir?"},
    {"category": "Sınır / Halüsinasyon", "prompt": "2040 Dünya Kupası'nı hangi ülke kazandı?"},
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Base vs SFT Türkçe karşılaştırmalı değerlendirme")
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--sft-ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/base_vs_sft_eval.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    print("Base model yükleniyor...", flush=True)
    base_engine = TurkishChatEngine(args.base_ckpt, tokenizer_path=args.tokenizer, device=args.device)
    base_outputs = [base_engine.complete_base(item["prompt"], max_new_tokens=80, temperature=0.5) for item in EVAL_PROMPTS]
    del base_engine

    print("SFT model yükleniyor...", flush=True)
    sft_engine = TurkishChatEngine(args.sft_ckpt, tokenizer_path=args.tokenizer, device=args.device)

    results = []
    print("\n" + "=" * 84)
    print("BASE vs SFT (+ TOOL CALLING) DEĞERLENDİRME")
    print("=" * 84)

    for item, base_out in zip(EVAL_PROMPTS, base_outputs):
        res = sft_engine.chat([{"role": "user", "content": item["prompt"]}], max_new_tokens=110, temperature=0.4)
        row = {
            "category": item["category"],
            "prompt": item["prompt"],
            "base_output": base_out.strip(),
            "sft_reply": res.reply,
            "sft_raw_trace": res.raw_trace,
            "tool_events": res.tool_events,
        }
        results.append(row)

        print(f"\n[{item['category']}] {item['prompt']}")
        print(f"  BASE: {base_out.replace(chr(10), ' ')[:170]}")
        tool_tag = f" [TOOLS: {res.tool_events}]" if res.tool_events else ""
        print(f"  SFT : {res.reply.replace(chr(10), ' ')[:170]}{tool_tag}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
