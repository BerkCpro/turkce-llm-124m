"""Gün 1 — Türkçe Pretraining Verisi Streaming, Temizlik ve Dedup Testi.

Mantık:
1. Hugging Face'ten `streaming=True` ile küçük bir örnek çeker (büyük indirme yok).
2. Unicode NFC normalizasyonu uygular (özellikle ş, ğ, ç, ö, ü, ı, İ birleşik
   karakter tutarsızlıklarını önlemek için kritik).
3. Temel kalite filtrelerinden geçirir (kısa/çok uzun doküman, düşük harf oranı,
   Latin dışı spam, tekrarlı satır / boilerplate, aşırı rakam yoğunluğu).
4. Exact document deduplication (SHA-256) ve uzun paragraf tekrar oranını ölçer.
5. Örnek temiz dokümanları ve JSON raporu `data/samples/` altına kaydeder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

# Türkçe dahil temel Latin karakter kümesi (sayı/noktalama hariç harf kontrolü için)
TURKISH_EXTRA_LETTERS = set("çğıöşüÇĞİÖŞÜâîûÂÎÛ")
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WIKI_DISAMBIG_RE = re.compile(
    r"\b(?:şu|aşağıdaki)\s+anlamlara\s+gelebilir\b"
    r"|\b(?:şu|aşağıdaki)\s+anlama\s+gelebilir\b"
    r"|\bşunlara\s+işaret\s+edebilir\b"
)


def turkish_lower(text: str) -> str:
    """Türkçe I/ı ve İ/i ayrımına duyarlı küçük harfe çevirme."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def normalize_text(text: str) -> str:
    """Unicode NFC + kontrol karakteri ve boşluk temizliği."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL_CHARS_RE.sub("", text)
    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def is_latin_or_turkish_letter(ch: str) -> bool:
    if ch in TURKISH_EXTRA_LETTERS:
        return True
    if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
        return True
    name = unicodedata.name(ch, "")
    return "LATIN" in name


def filter_reason(text: str, source_cfg: dict[str, Any], clean_cfg: dict[str, Any]) -> str | None:
    """Doküman reddedilecekse nedenini, tutulacaksa None döndürür."""
    n_chars = len(text)
    if n_chars < source_cfg["min_chars"]:
        return "too_short_chars"
    if n_chars > clean_cfg["max_chars"]:
        return "too_long_chars"

    words = text.split()
    if len(words) < source_cfg["min_words"]:
        return "too_short_words"

    n_alpha = 0
    n_latin_alpha = 0
    n_digit = 0
    for ch in text:
        if ch.isalpha():
            n_alpha += 1
            if is_latin_or_turkish_letter(ch):
                n_latin_alpha += 1
        elif ch.isdigit():
            n_digit += 1

    if n_alpha == 0 or (n_alpha / n_chars) < clean_cfg["min_alpha_ratio"]:
        return "low_alpha_ratio"

    if (n_latin_alpha / n_alpha) < clean_cfg["min_turkish_latin_ratio"]:
        return "low_latin_ratio"

    if (n_digit / n_chars) > clean_cfg["max_digit_ratio"]:
        return "high_digit_ratio"

    if source_cfg.get("filter_disambiguation", False):
        if WIKI_DISAMBIG_RE.search(turkish_lower(text[:300])):
            return "wiki_disambiguation"

    non_empty_lines = [ln for ln in text.split("\n") if ln]
    if len(non_empty_lines) >= 6:
        counts = Counter(non_empty_lines)
        dup_lines = sum(c - 1 for c in counts.values() if c > 1)
        if (dup_lines / len(non_empty_lines)) > clean_cfg["max_duplicate_line_ratio"]:
            return "high_duplicate_lines"

    return None


def doc_fingerprint(text: str) -> str:
    """Exact deduplication için normalize edilmiş SHA-256 parmak izi."""
    canonical = MULTI_SPACE_RE.sub(" ", turkish_lower(text)).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def analyze_source(
    source_name: str,
    source_cfg: dict[str, Any],
    clean_cfg: dict[str, Any],
    limit: int,
    output_dir: Path,
    preview_count: int,
) -> dict[str, Any]:
    dataset_id = source_cfg["dataset_id"]
    config_name = source_cfg["config_name"]
    split = source_cfg["split"]
    text_col = source_cfg["text_column"]

    print(f"\n[{source_name}] Streaming: {dataset_id} ({config_name}, split={split}), limit={limit}")
    t0 = time.perf_counter()

    ds = load_dataset(dataset_id, name=config_name, split=split, streaming=True)

    seen = 0
    kept = 0
    raw_chars = 0
    kept_chars = 0
    kept_words = 0
    url_hits = 0
    exact_dups = 0
    rejected: Counter[str] = Counter()

    seen_hashes: set[str] = set()
    seen_paragraphs: set[str] = set()
    total_long_paragraphs = 0
    dup_long_paragraphs = 0
    para_min = clean_cfg["dedup_paragraph_min_chars"]

    previews: list[str] = []
    sample_path = output_dir / f"{source_name}_sample.jsonl"

    with sample_path.open("w", encoding="utf-8") as fout:
        for row in ds:
            if seen >= limit:
                break
            seen += 1

            raw_text = row.get(text_col) or ""
            raw_chars += len(raw_text)
            text = normalize_text(raw_text)

            reason = filter_reason(text, source_cfg, clean_cfg)
            if reason is not None:
                rejected[reason] += 1
                continue

            fp = doc_fingerprint(text)
            if fp in seen_hashes:
                exact_dups += 1
                rejected["exact_duplicate_doc"] += 1
                continue
            seen_hashes.add(fp)

            # Dokümanlar arası tekrar eden uzun paragraf (boilerplate) ölçümü
            # Not: FineWeb-2 tek '\n', Vikipedi '\n\n' kullandığı için satır bazlı bölünür.
            for para in text.split("\n"):
                p = para.strip()
                if len(p) >= para_min:
                    total_long_paragraphs += 1
                    pfp = doc_fingerprint(p)
                    if pfp in seen_paragraphs:
                        dup_long_paragraphs += 1
                    else:
                        seen_paragraphs.add(pfp)

            kept += 1
            kept_chars += len(text)
            kept_words += len(text.split())
            url_hits += len(URL_RE.findall(text))

            record = {
                "source": source_name,
                "chars": len(text),
                "words": len(text.split()),
                "text": text,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            if len(previews) < preview_count:
                snippet = text[:220].replace("\n", " ")
                previews.append(snippet + ("..." if len(text) > 220 else ""))

    elapsed = time.perf_counter() - t0
    dup_para_ratio = (dup_long_paragraphs / total_long_paragraphs) if total_long_paragraphs else 0.0
    kept_ratio = (kept / seen) if seen else 0.0
    avg_chars = (kept_chars / kept) if kept else 0.0
    avg_words = (kept_words / kept) if kept else 0.0
    # Custom Türkçe BPE için kaba tahmin (~1.3–1.5 token/kelime); gerçek değer Gün 2'de ölçülecek.
    est_tokens_low = int(kept_words * 1.3)
    est_tokens_high = int(kept_words * 1.5)

    return {
        "source": source_name,
        "dataset_id": dataset_id,
        "config_name": config_name,
        "target_weight": source_cfg["target_weight"],
        "seen_docs": seen,
        "kept_docs": kept,
        "kept_ratio": round(kept_ratio, 4),
        "exact_duplicate_docs": exact_dups,
        "rejected_by_reason": dict(rejected),
        "raw_chars": raw_chars,
        "kept_chars": kept_chars,
        "kept_words": kept_words,
        "avg_chars_per_doc": round(avg_chars, 1),
        "avg_words_per_doc": round(avg_words, 1),
        "est_tokens_range_custom_bpe": [est_tokens_low, est_tokens_high],
        "long_paragraphs_total": total_long_paragraphs,
        "long_paragraphs_dup": dup_long_paragraphs,
        "dup_paragraph_ratio": round(dup_para_ratio, 4),
        "url_matches_in_kept": url_hits,
        "elapsed_sec": round(elapsed, 2),
        "sample_file": str(sample_path),
        "previews": previews,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Türkçe LLM veri kaynakları streaming & temizlik testi")
    parser.add_argument("--config", type=Path, default=Path("configs/data_config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--limit", type=int, default=200, help="Her kaynaktan çekilecek örnek doküman sayısı")
    parser.add_argument("--sources", nargs="*", help="Sadece belirli kaynakları çalıştır (ör. fineweb2_tr)")
    parser.add_argument("--previews", type=int, default=2, help="Yazdırılacak örnek kesit sayısı")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = args.sources or list(cfg["sources"].keys())
    reports: list[dict[str, Any]] = []

    for name in selected:
        if name not in cfg["sources"]:
            raise ValueError(f"Bilinmeyen kaynak: {name}. Geçerli seçenekler: {list(cfg['sources'].keys())}")
        report = analyze_source(
            source_name=name,
            source_cfg=cfg["sources"][name],
            clean_cfg=cfg["cleaning"],
            limit=args.limit,
            output_dir=args.output_dir,
            preview_count=args.previews,
        )
        reports.append(report)

    report_path = args.output_dir / "day1_report.json"
    summary = {
        "target_total_tokens": cfg["target_total_tokens"],
        "limit_per_source": args.limit,
        "sources": reports,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("GÜN 1 — VERİ STREAMING & TEMİZLİK ÖZETİ")
    print("=" * 72)
    for r in reports:
        print(
            f"\n• {r['source']} ({r['dataset_id']} / {r['config_name']}) — Hedef ağırlık: %{r['target_weight']*100:.0f}"
        )
        print(
            f"  Tutulan: {r['kept_docs']}/{r['seen_docs']} (%{r['kept_ratio']*100:.1f}) | "
            f"Süre: {r['elapsed_sec']}s"
        )
        print(
            f"  Ort. uzunluk: {r['avg_chars_per_doc']:.0f} karakter / {r['avg_words_per_doc']:.0f} kelime | "
            f"Tahmini token: {r['est_tokens_range_custom_bpe'][0]:,}–{r['est_tokens_range_custom_bpe'][1]:,}"
        )
        print(
            f"  Tekrarlı paragraf oranı: %{r['dup_paragraph_ratio']*100:.2f} "
            f"({r['long_paragraphs_dup']}/{r['long_paragraphs_total']}) | URL sayısı: {r['url_matches_in_kept']}"
        )
        print(f"  Reddedilen nedenler: {r['rejected_by_reason'] or 'yok'}")
        for i, prev in enumerate(r["previews"], 1):
            print(f"  Örnek {i}: {prev}")

    print(f"\nRapor kaydedildi: {report_path}")


if __name__ == "__main__":
    main()
