"""Temiz Türkçe SFT + Minimal Tool Calling Veri Seti Hazırlama Script'i.

Kaynaklar (124M ölçeği için kısa, net, akıcı Türkçe odaklı):
1. `TFLai/Turkish-Alpaca` — kısa/doğrudan Türkçe instruction & soru-cevap
2. `serhatkagans/turkish-chat-sft-v4` — `thinking=False` ve `tools=None` doğal günlük Türkçe sohbet
3. Seçilmiş temel Türkçe selamlaşma / kimlik / kısa sohbet örnekleri
4. Sentetik Türkçe Minimal Tool Calling (`<tool>calc(...)</tool>`, `<tool>tarih()</tool>`, `<tool>saat()</tool>`)

Çıktı: `data/sft/train.jsonl`, `data/sft/val.jsonl`, `data/sft/sft_stats.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chat_format import DEFAULT_SYSTEM_PROMPT, encode_conversation  # noqa: E402
from src.tools import TR_DAYS, TR_MONTHS, safe_calc  # noqa: E402

NON_LATIN_TR_RE = re.compile(r"[^A-Za-zçğıöşüÇĞİÖŞÜâîûÂÎÛ]")
CODE_FENCE_RE = re.compile(r"```|<think>|</think>|def |class |import |#include|SELECT .* FROM", re.IGNORECASE)


def clean_str(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def is_clean_turkish_text(s: str, min_chars: int = 8, max_chars: int = 900) -> bool:
    if len(s) < min_chars or len(s) > max_chars:
        return False
    if CODE_FENCE_RE.search(s):
        return False
    if "http://" in s or "https://" in s:
        return False
    # Harf oranı makul olmalı (bozuk sembol/tablo çöpü elenir)
    n_latin = len(NON_LATIN_TR_RE.sub("", s))
    if (n_latin / len(s)) < 0.55:
        return False
    return True


def build_curated_smalltalk() -> list[dict[str, Any]]:
    """Canlı demoda ilk sorulacak selamlaşma, kimlik ve kısa sohbet örnekleri."""
    pairs = [
        ("Merhaba", "Merhaba! Sana nasıl yardımcı olabilirim?"),
        ("Selam", "Selam! Bugün ne hakkında konuşmak istersin?"),
        ("Selamlar", "Selamlar! Nasıl yardımcı olabilirim?"),
        ("Günaydın", "Günaydın! Harika bir gün dilerim, sana nasıl yardımcı olabilirim?"),
        ("İyi akşamlar", "İyi akşamlar! Bir konuda yardıma ihtiyacın var mı?"),
        ("İyi geceler", "İyi geceler! Yarın görüşmek üzere."),
        ("Nasılsın?", "İyiyim, teşekkür ederim! Sen nasılsın, nasıl yardımcı olabilirim?"),
        ("Naber?", "İyidir, teşekkürler! Senden ne haber, ne konuda yardımcı olayım?"),
        ("Sen kimsin?", "Ben BerkLM — sıfırdan Türkçe verilerle eğitilmiş 124 milyon parametreli bir yapay zekâ dil modeliyim."),
        ("Adın ne?", "Adım BerkLM. Sorularını yanıtlamak ve basit hesaplamalar yapmak için eğitilmiş 124M parametreli bir Türkçe dil modeliyim."),
        ("Seni kim yaptı?", "Berk tarafından Türkçe dil modelleme projesi kapsamında sıfırdan PyTorch ile eğitildim."),
        ("Neler yapabilirsin?", "Basit Türkçe soruları yanıtlayabilir, kısa metinler özetleyebilir, sohbet edebilir ve hesap makinesi aracıyla dört işlem yapabilirim."),
        ("Teşekkürler", "Rica ederim! Başka bir sorun olursa buradayım."),
        ("Çok teşekkür ederim", "Rica ederim, her zaman yardımcı olmaktan mutluluk duyarım!"),
        ("Sağ ol", "Rica ederim! Başka bir konuda yardım lazım mı?"),
        ("Hoşça kal", "Hoşça kal! Görüşmek üzere."),
        ("Görüşürüz", "Görüşürüz, kendine iyi bak!"),
        ("Yardım eder misin?", "Elbette! Hangi konuda yardıma ihtiyacın var?"),
        ("Bana kendini tanıtır mısın?", "Ben BerkLM; 124M parametreli, özel Türkçe BPE tokenizer kullanan ve sıfırdan eğitilmiş küçük bir Türkçe dil modeliyim. Kısa sohbet, temel bilgi ve hesaplama konularında yardımcı olabilirim."),
        ("Türkiye'nin başkenti neresidir?", "Türkiye'nin başkenti Ankara'dır."),
        ("Türkiye'nin en kalabalık şehri hangisidir?", "Türkiye'nin en kalabalık şehri İstanbul'dur."),
        ("Cumhuriyet ne zaman ilan edildi?", "Türkiye Cumhuriyeti 29 Ekim 1923 tarihinde ilan edildi."),
        ("Mustafa Kemal Atatürk kimdir?", "Mustafa Kemal Atatürk, Türkiye Cumhuriyeti'nin kurucusu ve ilk cumhurbaşkanıdır."),
        ("Yapay zekâ nedir?", "Yapay zekâ, bilgisayar sistemlerinin öğrenme, akıl yürütme ve dil anlama gibi insan zekâsına benzer görevleri yerine getirmesini sağlayan teknoloji alanıdır."),
        ("Makine öğrenmesi nedir?", "Makine öğrenmesi, bilgisayarların açıkça programlanmadan verilerden örüntü öğrenerek tahmin veya karar üretebilmesidir."),
        ("Büyük dil modeli (LLM) nedir?", "Büyük dil modeli, çok miktarda metin verisi üzerinde bir sonraki kelimeyi tahmin etmeyi öğrenerek metin üretebilen derin öğrenme modelidir."),
        ("Python nedir?", "Python, okunabilir sözdizimi ve zengin kütüphaneleri sayesinde özellikle veri bilimi, yapay zekâ ve web geliştirmede yaygın kullanılan bir programlama dilidir."),
        ("İstanbul hangi kıtalardadır?", "İstanbul, hem Asya hem de Avrupa kıtalarında toprakları bulunan kıtalararası bir şehirdir."),
        ("Dünya'nın uydusu nedir?", "Dünya'nın tek doğal uydusu Ay'dır."),
        ("Su kaç derecede kaynar?", "Saf su, deniz seviyesinde normal atmosfer basıncında 100 santigrat derecede kaynar."),
        ("Su kaç derecede kaynar ve donar?", "Saf su deniz seviyesinde 100°C'de kaynar ve 0°C'de donar."),
        ("Su kaç derecede donar?", "Saf su deniz seviyesinde 0 santigrat derecede donar."),
        ("Sen kimsin ve neler yapabilirsin?", "Ben BerkLM, sıfırdan Türkçe verilerle eğitilmiş 124 milyon parametreli bir yapay zekâ modeliyim. Kısa sohbet edebilir, temel kavramları açıklayabilir ve araç kullanarak hesaplama, tarih ve saat soruları yanıtlayabilirim."),
        ("Kim tarafından geliştirildin?", "Berk tarafından, sıfırdan Türkçe dil modelleme projesi kapsamında PyTorch kullanılarak eğitildim."),
        ("Kaç parametrelisin?", "BerkLM olarak yaklaşık 124 milyon (124.28M) parametreli, Llama tarzı bir decoder-only Transformer modeliyim."),
        ("Türkiye'nin en uzun nehri hangisidir?", "Türkiye sınırları içindeki en uzun nehir Kızılırmak'tır."),
        ("Türkiye'de kaç il vardır?", "Türkiye'de 81 il bulunmaktadır."),
        ("Güneş sistemindeki en büyük gezegen hangisidir?", "Güneş sistemindeki en büyük gezegen Jüpiter'dir."),
        ("İnsan vücudundaki en büyük organ nedir?", "İnsan vücudundaki en büyük organ deridir."),
        ("Atatürk ne zaman doğdu?", "Mustafa Kemal Atatürk 1881 yılında Selanik'te doğdu."),
        ("Anıtkabir nerededir?", "Anıtkabir, Türkiye'nin başkenti Ankara'dadır."),
        # Dürüst belirsizlik / gelecek tarih reddetme örnekleri
        ("2040 Dünya Kupası'nı hangi ülke kazandı?", "Gelecekteki olayları veya henüz gerçekleşmemiş maçların sonuçlarını bilemiyorum."),
        ("Yarın dolar kaç lira olacak?", "Gelecekteki döviz kurlarını veya piyasa fiyatlarını tahmin edemiyorum."),
        ("Yarın hava nasıl olacak?", "Anlık hava durumu bilgisine erişimim yok, güncel bir hava durumu uygulamasını kontrol edebilirsin."),
        ("2035 yılında kim cumhurbaşkanı olacak?", "Gelecekteki seçim sonuçlarını bilemiyorum."),
        ("Şu an borsa kaç puanda?", "Anlık borsa verilerine erişimim yok."),
        ("Bana bir şifre söyle.", "Güvenlik nedeniyle gerçek veya kişisel şifreler hakkında bilgim yok."),
    ]
    out = []
    # 5x hafif ağırlıklandırma (~250 örnek / 30K ≈ %0.8 — ezberlemeden net kimlik & dürüst reddetme)
    for _ in range(5):
        for u, a in pairs:
            out.append({"source": "curated_smalltalk", "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    return out


def build_synthetic_tool_examples(n_calc: int = 3200, n_datetime: int = 400, seed: int = 42) -> list[dict[str, Any]]:
    """Sentetik Türkçe tek & çok turlu `<tool>calc(...)</tool>`, `<tool>tarih()</tool>`, `<tool>saat()</tool>`."""
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    answer_templates = [
        "Sonuç {res}.",
        "İşlemin sonucu {res}.",
        "Hesaplama sonucu: {res}.",
        "Cevap {res}.",
        "{expr} işleminin sonucu {res}'dir.",
    ]
    warmup_turns = [
        ("Merhaba", "Merhaba! Sana nasıl yardımcı olabilirim?"),
        ("Selam", "Selam! Ne konuda yardımcı olabilirim?"),
        ("Naber", "İyidir, teşekkürler! Sana nasıl yardımcı olabilirim?"),
        ("Nasılsın?", "İyiyim, teşekkür ederim! Bir sorun varsa sorabilirsin."),
        ("Teşekkürler", "Rica ederim! Başka bir şey sormak ister misin?"),
    ]

    for _ in range(n_calc):
        kind = rng.choice(["add", "sub", "mul", "div", "combo3", "combo4", "combo5", "pow"])
        if kind == "add":
            a, b = rng.randint(2, 999), rng.randint(2, 999)
            expr = f"{a} + {b}"
            prompts = [
                f"{a} ile {b}'i topla.",
                f"{a} + {b} kaç eder?",
                f"{a} artı {b} nedir?",
                f"Hesapla: {a} + {b}",
                f"{a} ve {b} sayılarının toplamı kaçtır?",
            ]
        elif kind == "sub":
            a, b = rng.randint(20, 999), rng.randint(1, 500)
            if b > a:
                a, b = b, a
            expr = f"{a} - {b}"
            prompts = [
                f"{a}'dan {b} çıkar.",
                f"{a} - {b} kaç eder?",
                f"{a} eksi {b} nedir?",
                f"Hesapla: {a} - {b}",
                f"{a} ile {b} arasındaki fark nedir?",
            ]
        elif kind == "mul":
            a, b = rng.randint(2, 199), rng.randint(2, 99)
            expr = f"{a} * {b}"
            prompts = [
                f"{a} ile {b}'yi çarp.",
                f"{a} çarpı {b} kaç eder?",
                f"{a} * {b} nedir?",
                f"Hesapla: {a} * {b}",
                f"{a} kere {b} kaç yapar?",
            ]
        elif kind == "div":
            b = rng.randint(2, 50)
            q = rng.randint(2, 150)
            a = b * q if rng.random() < 0.75 else rng.randint(10, 500)
            expr = f"{a} / {b}"
            prompts = [
                f"{a}'yı {b}'ye böl.",
                f"{a} bölü {b} kaç eder?",
                f"{a} / {b} nedir?",
                f"Hesapla: {a} / {b}",
            ]
        elif kind == "combo3":
            a, b, c = rng.randint(2, 80), rng.randint(2, 80), rng.randint(2, 20)
            expr = rng.choice([f"({a} + {b}) * {c}", f"{a} * {c} + {b}", f"{a} * {c} - {b}"])
            prompts = [
                f"{expr} işleminin sonucu kaçtır?",
                f"Şunu hesaplar mısın: {expr}",
                f"{expr} kaç eder?",
                expr,
            ]
        elif kind == "combo4":
            a, b = rng.randint(2, 50), rng.randint(2, 20)
            d = rng.randint(2, 20)
            c = d * rng.randint(2, 15)
            expr = rng.choice([
                f"({a} * {b}) + {c} / {d}",
                f"({a} + {b}) * ({c} - {d})",
                f"{a} * {b} + {c} - {d}",
                f"({a} * {b} - {d}) + {c}",
            ])
            prompts = [
                f"{expr} kaç eder?",
                f"{expr} işleminin sonucu kaçtır?",
                f"Hesapla: {expr}",
                expr,
            ]
        elif kind == "combo5":
            a, b, c, d, e = (
                rng.randint(2, 30), rng.randint(2, 20), rng.randint(2, 20), rng.randint(2, 20), rng.randint(2, 20)
            )
            expr = rng.choice([
                f"({a} + {b}) * {c} - {d} + {e}",
                f"{a} * {b} + {c} * {d} - {e}",
                f"({a} * {b} + {c}) - ({d} + {e})",
            ])
            prompts = [
                f"{expr} kaç eder?",
                f"Hesapla: {expr}",
                expr,
            ]
        else:  # pow
            a = rng.randint(2, 35)
            p = rng.choice([2, 3])
            expr = f"{a} ** {p}"
            word = "karesi" if p == 2 else "küpü"
            prompts = [
                f"{a}'nın {word} kaçtır?",
                f"{a} üzeri {p} kaç eder?",
                f"Hesapla: {a} ** {p}",
            ]

        res = safe_calc(expr)
        if res.startswith("Hata"):
            continue
        user_msg = rng.choice(prompts)
        reply_text = rng.choice(answer_templates).format(res=res, expr=expr)
        assistant_msg = f"<tool>calc({expr})</tool><result>{res}</result>{reply_text}"

        # %30 olasılıkla 2. turda (sohbetten sonra) tool çağrısı öğret -> çok turlu modda bozulmasın!
        if rng.random() < 0.30:
            wu, wa = rng.choice(warmup_turns)
            msgs = [
                {"role": "user", "content": wu},
                {"role": "assistant", "content": wa},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ]
        else:
            msgs = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ]
        examples.append({"source": "synthetic_tool_calc", "messages": msgs})

    date_prompts = [
        "Bugün günlerden ne?",
        "Bugünün tarihi nedir?",
        "Hangi tarihteyiz?",
        "Bugün ayın kaçı?",
        "Tarih nedir?",
    ]
    time_prompts = [
        "Saat kaç?",
        "Şu an saat kaç?",
        "Güncel saati söyler misin?",
        "Saat kaç oldu?",
    ]
    for _ in range(n_datetime // 2):
        day = rng.randint(1, 28)
        month = rng.choice(TR_MONTHS)
        year = rng.randint(2025, 2027)
        dow = rng.choice(TR_DAYS)
        res = f"{day} {month} {year}, {dow}"
        examples.append(
            {
                "source": "synthetic_tool_datetime",
                "messages": [
                    {"role": "user", "content": rng.choice(date_prompts)},
                    {"role": "assistant", "content": f"<tool>tarih()</tool><result>{res}</result>Bugün {res}."},
                ],
            }
        )
    for _ in range(n_datetime // 2):
        hh, mm = rng.randint(0, 23), rng.randint(0, 59)
        res = f"{hh:02d}:{mm:02d}"
        examples.append(
            {
                "source": "synthetic_tool_datetime",
                "messages": [
                    {"role": "user", "content": rng.choice(time_prompts)},
                    {"role": "assistant", "content": f"<tool>saat()</tool><result>{res}</result>Şu an saat {res}."},
                ],
            }
        )

    return examples


def load_alpaca_tr(max_samples: int, seed: int) -> list[dict[str, Any]]:
    print("[SFT Veri] TFLai/Turkish-Alpaca indiriliyor...", flush=True)
    ds = load_dataset("TFLai/Turkish-Alpaca", split="train")
    out: list[dict[str, Any]] = []
    for row in ds:
        inst = clean_str(row.get("instruction") or "")
        inp = clean_str(row.get("input") or "")
        ans = clean_str(row.get("output") or "")
        user_msg = f"{inst}\n{inp}".strip() if inp else inst
        if not is_clean_turkish_text(user_msg, min_chars=6, max_chars=500):
            continue
        if not is_clean_turkish_text(ans, min_chars=8, max_chars=750):
            continue
        out.append(
            {
                "source": "TFLai/Turkish-Alpaca",
                "messages": [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": ans},
                ],
            }
        )
    rng = random.Random(seed)
    rng.shuffle(out)
    print(f"  -> Turkish-Alpaca temiz: {len(out):,} (alınan: {min(len(out), max_samples):,})", flush=True)
    return out[:max_samples]


def load_turkish_chat_v4(max_samples: int, seed: int) -> list[dict[str, Any]]:
    print("[SFT Veri] serhatkagans/turkish-chat-sft-v4 indiriliyor...", flush=True)
    ds = load_dataset("serhatkagans/turkish-chat-sft-v4", split="train")
    out: list[dict[str, Any]] = []
    for row in ds:
        if row.get("thinking"):
            continue
        if row.get("tools"):
            continue
        raw_msgs = row.get("messages") or []
        msgs: list[dict[str, str]] = []
        ok = True
        for m in raw_msgs:
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            if m.get("tool_calls"):
                ok = False
                break
            content = clean_str(m.get("content") or "")
            if not is_clean_turkish_text(content, min_chars=6, max_chars=850):
                ok = False
                break
            msgs.append({"role": role, "content": content})
        if not ok or len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
            continue
        # 124M context için max 2 tur (4 mesaj) tut
        if len(msgs) > 4:
            msgs = msgs[:4]
            if msgs[-1]["role"] != "assistant":
                continue
        out.append({"source": "serhatkagans/turkish-chat-sft-v4", "messages": msgs})

    rng = random.Random(seed)
    rng.shuffle(out)
    print(f"  -> turkish-chat-sft-v4 temiz: {len(out):,} (alınan: {min(len(out), max_samples):,})", flush=True)
    return out[:max_samples]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Temiz Türkçe SFT + Tool Calling veri seti oluştur")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-alpaca", type=int, default=20000)
    parser.add_argument("--max-chat", type=int, default=8000)
    parser.add_argument("--n-calc", type=int, default=3200)
    parser.add_argument("--n-datetime", type=int, default=400)
    parser.add_argument("--val-ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer_path))

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(load_alpaca_tr(args.max_alpaca, args.seed))
    all_rows.extend(load_turkish_chat_v4(args.max_chat, args.seed + 1))
    all_rows.extend(build_curated_smalltalk())
    all_rows.extend(build_synthetic_tool_examples(args.n_calc, args.n_datetime, args.seed + 2))

    # Exact deduplication + max_seq_len token filtresi
    seen: set[bytes] = set()
    filtered: list[dict[str, Any]] = []
    too_long = 0
    dups = 0
    total_tokens = 0
    total_active_labels = 0

    for item in all_rows:
        msgs = item["messages"]
        key = "\n".join(f"{m['role']}:{m['content'].lower()}" for m in msgs)
        # Curated smalltalk'ta kasıtlı 3x tekrar korunur
        if item["source"] != "curated_smalltalk":
            fp = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
            if fp in seen:
                dups += 1
                continue
            seen.add(fp)

        ids, labels = encode_conversation(tokenizer, msgs, max_seq_len=args.max_seq_len + 1)
        if len(ids) > args.max_seq_len:
            too_long += 1
            continue
        active = sum(1 for y in labels if y != -100)
        if active < 2:
            continue
        total_tokens += len(ids)
        total_active_labels += active
        item["n_tokens"] = len(ids)
        item["n_active_labels"] = active
        filtered.append(item)

    rng = random.Random(args.seed)
    rng.shuffle(filtered)

    n_val = max(200, int(len(filtered) * args.val_ratio))
    val_rows = filtered[:n_val]
    train_rows = filtered[n_val:]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        p = args.output_dir / name
        with p.open("w", encoding="utf-8", newline="\n") as fout:
            for r in rows:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    src_counts = Counter(r["source"] for r in filtered)
    stats = {
        "total_examples": len(filtered),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "dropped_too_long": too_long,
        "dropped_dups": dups,
        "max_seq_len": args.max_seq_len,
        "avg_tokens_per_example": round(total_tokens / max(len(filtered), 1), 1),
        "avg_active_assistant_tokens": round(total_active_labels / max(len(filtered), 1), 1),
        "active_label_ratio": round(total_active_labels / max(total_tokens, 1), 3),
        "by_source": dict(src_counts),
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
    }
    (args.output_dir / "sft_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("SFT VERİ SETİ HAZIR")
    print("=" * 72)
    print(f"• Train: {len(train_rows):,} | Val: {len(val_rows):,} | Elenen (uzun={too_long}, dup={dups})")
    print(f"• Ort. token/örnek: {stats['avg_tokens_per_example']} | Asistan aktif token: {stats['avg_active_assistant_tokens']} (%{stats['active_label_ratio']*100:.1f})")
    print(f"• Kaynak dağılımı: {stats['by_source']}")


if __name__ == "__main__":
    main()
