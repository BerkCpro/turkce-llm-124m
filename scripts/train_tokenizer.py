"""Gün 2 — Custom Türkçe Byte-Level BPE Tokenizer Eğitimi & GPT-2 Karşılaştırması.

Tasarım kararları:
1. Algoritma: Byte-Level BPE (`vocab_size=32768`) — 256 byte başlangıç alfabesiyle
   sıfır `<unk>` ve kayıpsız UTF-8 round-trip. 32768 sayısı Tensor Core için 64'ün katı.
2. Normalizer: Unicode NFC (Türkçe ş, ğ, ç, ö, ü, ı, İ birleşik/ayrık tutarlılığı için).
3. Pre-tokenizer: GPT-2'nin İngilizce `'s/'d/'m/'t` regex'i yerine Türkçe dostu Unicode
   regex (`Split` + `ByteLevel(use_regex=False)`):
   - `"İstanbul'daki"` -> `["İstanbul", "'", "daki"]` (İngilizce `'d` hatası yok).
   - ` ?\\p{N}` ile tekil rakam bölme (124M aritmetik ve `<tool>calc(...)</tool>` için),
     ancak ilk rakamdaki baştaki boşluk korunur (gereksiz standalone `Ġ` token'ı yok).
4. Sızıntısız eval: Her kaynaktan ilk `eval_docs_per_source` temiz doküman eğitimden
   ayrı tutulur (held-out) ve SHA-256 ile train/eval çakışması engellenir.
5. Benchmark: Aynı held-out Türkçe metinler üzerinde `gpt2`, `cl100k_base` (GPT-4) ve
   `o200k_base` (GPT-4o) ile token/kelime (fertility) ve karakter/token karşılaştırması.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import tiktoken
from datasets import load_dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from test_data_stream import doc_fingerprint, filter_reason, normalize_text  # noqa: E402


def cache_clean_source(
    source_name: str,
    source_cfg: dict[str, Any],
    clean_cfg: dict[str, Any],
    target_bytes: int,
    eval_docs_needed: int,
    max_docs: int,
    train_txt_path: Path,
    eval_jsonl_path: Path,
    log_every_bytes: int = 10 * 1024 * 1024,
) -> dict[str, Any]:
    """Streaming olarak temiz dokümanları diske önbelleğe alır (ilk N doküman held-out eval)."""
    dataset_id = source_cfg["dataset_id"]
    config_name = source_cfg["config_name"]
    split = source_cfg["split"]
    text_col = source_cfg["text_column"]

    print(
        f"[{source_name}] Streaming başlatılıyor: {dataset_id} ({config_name}) | "
        f"Hedef train: {target_bytes / (1024 * 1024):.1f} MB | Held-out eval: {eval_docs_needed} doc"
    )
    t0 = time.perf_counter()
    ds = load_dataset(dataset_id, name=config_name, split=split, streaming=True)

    train_txt_path.parent.mkdir(parents=True, exist_ok=True)
    eval_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_train = train_txt_path.with_suffix(".txt.tmp")
    tmp_eval = eval_jsonl_path.with_suffix(".jsonl.tmp")

    seen_hashes: set[str] = set()
    eval_hashes: set[str] = set()
    eval_count = 0
    train_bytes = 0
    train_docs = 0
    seen_docs = 0
    rejected_docs = 0
    next_log = log_every_bytes

    with tmp_train.open("w", encoding="utf-8", newline="\n") as ftrain, tmp_eval.open(
        "w", encoding="utf-8", newline="\n"
    ) as feval:
        for row in ds:
            if seen_docs >= max_docs:
                break
            seen_docs += 1

            raw_text = row.get(text_col) or ""
            text = normalize_text(raw_text)
            if filter_reason(text, source_cfg, clean_cfg) is not None:
                rejected_docs += 1
                continue

            fp = doc_fingerprint(text)
            if fp in seen_hashes or fp in eval_hashes:
                rejected_docs += 1
                continue
            seen_hashes.add(fp)

            if eval_count < eval_docs_needed:
                feval.write(json.dumps({"source": source_name, "text": text}, ensure_ascii=False) + "\n")
                eval_hashes.add(fp)
                eval_count += 1
                continue

            ftrain.write(text + "\n\n")
            text_bytes = len(text.encode("utf-8"))
            train_bytes += text_bytes
            train_docs += 1

            if train_bytes >= next_log:
                elapsed = time.perf_counter() - t0
                mb = train_bytes / (1024 * 1024)
                print(
                    f"  [{source_name}] {mb:.1f} MB ({train_docs:,} doc) — {elapsed:.1f}s ({mb / elapsed:.2f} MB/s)",
                    flush=True,
                )
                next_log += log_every_bytes

            if train_bytes >= target_bytes:
                break

    tmp_train.replace(train_txt_path)
    tmp_eval.replace(eval_jsonl_path)
    elapsed = time.perf_counter() - t0
    print(
        f"[{source_name}] Tamamlandı: {train_docs:,} train doc ({train_bytes / (1024 * 1024):.1f} MB), "
        f"{eval_count} eval doc, süre {elapsed:.1f}s",
        flush=True,
    )
    return {
        "dataset_id": dataset_id,
        "config_name": config_name,
        "seen_docs": seen_docs,
        "rejected_or_dup_docs": rejected_docs,
        "eval_docs": eval_count,
        "train_docs": train_docs,
        "train_mb": round(train_bytes / (1024 * 1024), 2),
        "elapsed_sec": round(elapsed, 2),
        "cached": False,
    }


def prepare_corpus(
    data_cfg: dict[str, Any],
    tok_cfg: dict[str, Any],
    target_total_mb: float,
    eval_docs_per_source: int,
    corpus_dir: Path,
    eval_dir: Path,
    force_refresh: bool,
) -> tuple[list[Path], dict[str, list[str]], dict[str, Any]]:
    clean_cfg = data_cfg["cleaning"]
    max_docs = int(tok_cfg.get("max_docs_per_source", 500_000))
    total_bytes = int(target_total_mb * 1024 * 1024)

    train_files: list[Path] = []
    eval_by_source: dict[str, list[str]] = {}
    stream_stats: dict[str, Any] = {}

    for source_name, source_cfg in data_cfg["sources"].items():
        source_bytes = int(total_bytes * float(source_cfg["target_weight"]))
        train_path = corpus_dir / f"{source_name}_train.txt"
        eval_path = eval_dir / f"tokenizer_eval_{source_name}.jsonl"

        if not force_refresh and train_path.exists() and eval_path.exists():
            mb = train_path.stat().st_size / (1024 * 1024)
            print(f"[{source_name}] Önbellek kullanılıyor: {train_path} ({mb:.1f} MB)", flush=True)
            docs = [json.loads(ln)["text"] for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            eval_by_source[source_name] = docs
            stream_stats[source_name] = {
                "dataset_id": source_cfg["dataset_id"],
                "config_name": source_cfg["config_name"],
                "eval_docs": len(docs),
                "train_mb": round(mb, 2),
                "cached": True,
            }
        else:
            stats = cache_clean_source(
                source_name=source_name,
                source_cfg=source_cfg,
                clean_cfg=clean_cfg,
                target_bytes=source_bytes,
                eval_docs_needed=eval_docs_per_source,
                max_docs=max_docs,
                train_txt_path=train_path,
                eval_jsonl_path=eval_path,
            )
            docs = [json.loads(ln)["text"] for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            eval_by_source[source_name] = docs
            stream_stats[source_name] = stats

        train_files.append(train_path)

    return train_files, eval_by_source, stream_stats


def build_tokenizer(tok_cfg: dict[str, Any]) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.NFC()

    pattern = tok_cfg["pretokenizer_regex"]
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


def save_eval_sets(eval_by_source: dict[str, list[str]], eval_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    for source_name, docs in eval_by_source.items():
        path = eval_dir / f"tokenizer_eval_{source_name}.jsonl"
        with path.open("w", encoding="utf-8") as fout:
            for text in docs:
                fout.write(json.dumps({"source": source_name, "text": text}, ensure_ascii=False) + "\n")


def compute_metrics(docs: list[str], encode_fn) -> dict[str, Any]:
    total_tokens = 0
    total_words = 0
    total_chars = 0
    for text in docs:
        total_tokens += len(encode_fn(text))
        total_words += len(text.split())
        total_chars += len(text)
    return {
        "docs": len(docs),
        "words": total_words,
        "chars": total_chars,
        "tokens": total_tokens,
        "tokens_per_word": round(total_tokens / total_words, 4) if total_words else 0.0,
        "chars_per_token": round(total_chars / total_tokens, 4) if total_tokens else 0.0,
        "words_per_1024_ctx": round((1024 * total_words) / total_tokens, 1) if total_tokens else 0.0,
    }


def verify_roundtrip_and_specials(tokenizer: Tokenizer, tok_cfg: dict[str, Any], docs: list[str]) -> dict[str, Any]:
    special_ok = {}
    for sp in tok_cfg["special_tokens"]:
        tok_id = tokenizer.token_to_id(sp)
        encoded = tokenizer.encode(sp).ids
        special_ok[sp] = {"id": tok_id, "single_token": encoded == [tok_id] and tok_id is not None}

    tool_sample = "<|user|>47 ile 89'u topla<|end|><|assistant|><tool>calc(47 + 89)</tool><result>136</result>Sonuç 136.<|end|>"
    tool_roundtrip = tokenizer.decode(tokenizer.encode(tool_sample).ids, skip_special_tokens=False) == tool_sample

    # NFC normalizasyonlu kaynak metinlerde kayıpsız round-trip kontrolü
    mismatches = 0
    sample_subset = docs[:50]
    for doc in sample_subset:
        norm = unicodedata.normalize("NFC", doc)
        ids = tokenizer.encode(norm).ids
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if decoded != norm:
            mismatches += 1

    # Ayrık (NFD) Türkçe karakter testi: NFC normalizer birleştirmeli
    nfd_text = unicodedata.normalize("NFD", "İstanbul'daki öğrencilerin başarısı çağdaşlığı gösteriyor.")
    nfc_text = unicodedata.normalize("NFC", nfd_text)
    nfc_match = tokenizer.encode(nfd_text).ids == tokenizer.encode(nfc_text).ids

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "all_specials_atomic": all(v["single_token"] for v in special_ok.values()),
        "special_token_ids": {k: v["id"] for k, v in special_ok.items()},
        "tool_format_roundtrip": tool_roundtrip,
        "doc_roundtrip_checked": len(sample_subset),
        "doc_roundtrip_mismatches": mismatches,
        "nfd_equals_nfc_ids": nfc_match,
    }


def benchmark_tokenizers(
    custom_tok: Tokenizer,
    eval_by_source: dict[str, list[str]],
    data_cfg: dict[str, Any],
    probe_sentences: list[str],
) -> dict[str, Any]:
    encoders: dict[str, tuple[int, Any]] = {
        "custom_tr_bpe_32k": (custom_tok.get_vocab_size(), lambda s: custom_tok.encode(s).ids),
    }
    for enc_name, label in [
        ("gpt2", "gpt2_r50k_base"),
        ("cl100k_base", "gpt4_cl100k_base"),
        ("o200k_base", "gpt4o_o200k_base"),
    ]:
        try:
            enc = tiktoken.get_encoding(enc_name)
            encoders[label] = (enc.n_vocab, lambda s, e=enc: e.encode(s, disallowed_special=()))
        except Exception as exc:
            print(f"[Uyarı] {enc_name} yüklenemedi: {exc}")

    by_source: dict[str, dict[str, Any]] = {}
    for source_name, docs in eval_by_source.items():
        by_source[source_name] = {}
        for label, (vsize, fn) in encoders.items():
            m = compute_metrics(docs, fn)
            m["vocab_size"] = vsize
            by_source[source_name][label] = m

    # Kaynak ağırlıklı (88/12) bileşik fertility ve sıkıştırma oranı
    weighted: dict[str, Any] = {}
    for label, (vsize, _) in encoders.items():
        tpw = sum(
            float(data_cfg["sources"][s]["target_weight"]) * by_source[s][label]["tokens_per_word"]
            for s in eval_by_source
        )
        cpt = sum(
            float(data_cfg["sources"][s]["target_weight"]) * by_source[s][label]["chars_per_token"]
            for s in eval_by_source
        )
        # 124M için ~768 hidden dimension varsayımıyla embedding parametre maliyeti
        emb_m = round((vsize * 768) / 1_000_000, 2)
        weighted[label] = {
            "vocab_size": vsize,
            "weighted_tokens_per_word": round(tpw, 4),
            "weighted_chars_per_token": round(cpt, 4),
            "weighted_words_per_1024_ctx": round(1024 / tpw, 1) if tpw else 0.0,
            "embedding_params_M_at_d768": emb_m,
        }

    # GPT-2'ye göre göreceli iyileşme
    if "gpt2_r50k_base" in weighted:
        gpt2_tpw = weighted["gpt2_r50k_base"]["weighted_tokens_per_word"]
        for label, info in weighted.items():
            reduction_pct = (1.0 - (info["weighted_tokens_per_word"] / gpt2_tpw)) * 100.0
            info["vs_gpt2_token_reduction_pct"] = round(reduction_pct, 2)

    probes = []
    for sent in probe_sentences:
        custom_enc = custom_tok.encode(sent)
        row: dict[str, Any] = {
            "text": sent,
            "words": len(sent.split()),
            "custom_tr_bpe_32k_tokens": len(custom_enc.ids),
            "custom_tr_bpe_32k_pieces": [custom_tok.decode([i]) for i in custom_enc.ids],
        }
        for label, (_, fn) in encoders.items():
            if label != "custom_tr_bpe_32k":
                row[f"{label}_tokens"] = len(fn(sent))
        probes.append(row)

    return {
        "by_source": by_source,
        "weighted_mix": weighted,
        "probe_sentences": probes,
    }


def print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 82)
    print("GÜN 2 — CUSTOM TÜRKÇE BPE TOKENIZER vs BASELINES (HELD-OUT EVAL)")
    print("=" * 82)
    print(f"{'Tokenizer':<22} {'Vocab':>8} {'Tok/Kelime':>11} {'Char/Tok':>9} {'Kelime/1024':>12} {'vs GPT-2':>10} {'Emb(M)':>8}")
    print("-" * 82)
    for label, info in report["benchmark"]["weighted_mix"].items():
        red = info.get("vs_gpt2_token_reduction_pct", 0.0)
        red_str = f"{red:+.1f}%"
        print(
            f"{label:<22} {info['vocab_size']:>8,} {info['weighted_tokens_per_word']:>11.3f} "
            f"{info['weighted_chars_per_token']:>9.3f} {info['weighted_words_per_1024_ctx']:>12.1f} "
            f"{red_str:>10} {info['embedding_params_M_at_d768']:>7.2f}M"
        )

    print("\n--- Kaynak Bazlı Detay ---")
    for src, metrics in report["benchmark"]["by_source"].items():
        c = metrics["custom_tr_bpe_32k"]
        g = metrics.get("gpt2_r50k_base")
        g_str = f" | GPT-2: {g['tokens_per_word']:.3f} tok/kelime" if g else ""
        print(f"• {src} ({c['docs']} doc, {c['words']:,} kelime): Custom={c['tokens_per_word']:.3f} tok/kelime{g_str}")

    print("\n--- Doğrulama Kontrolleri ---")
    v = report["verification"]
    print(
        f"• Vocab: {v['vocab_size']:,} | Special atomik: {v['all_specials_atomic']} | "
        f"Tool round-trip: {v['tool_format_roundtrip']} | "
        f"Doc round-trip hata: {v['doc_roundtrip_mismatches']}/{v['doc_roundtrip_checked']} | "
        f"NFD==NFC: {v['nfd_equals_nfc_ids']}"
    )

    print("\n--- Türkçe Eklemeli & Aritmetik Örnekler ---")
    for p in report["benchmark"]["probe_sentences"]:
        g_tok = p.get("gpt2_r50k_base_tokens", "-")
        print(f"• ({p['custom_tr_bpe_32k_tokens']} vs GPT-2 {g_tok} tok) {p['text']}")
        print(f"  Parçalar: {p['custom_tr_bpe_32k_pieces']}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Custom Türkçe BPE tokenizer eğitimi ve GPT-2 karşılaştırması")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_config.json"))
    parser.add_argument("--tokenizer-config", type=Path, default=Path("configs/tokenizer_config.json"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/tokenizer_corpus"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--target-mb", type=float, default=None, help="Eğitim metin hedefi (MB). Boşsa config'ten alınır.")
    parser.add_argument("--eval-docs", type=int, default=None, help="Kaynak başına held-out eval doküman sayısı.")
    parser.add_argument("--refresh-cache", action="store_true", help="Önbellekteki corpus'u yeniden indir.")
    parser.add_argument("--eval-only", action="store_true", help="Mevcut tokenizer'ı yeniden eğitmeden eval et.")
    args = parser.parse_args()

    data_cfg = json.loads(args.data_config.read_text(encoding="utf-8"))
    tok_cfg = json.loads(args.tokenizer_config.read_text(encoding="utf-8"))

    target_mb = args.target_mb if args.target_mb is not None else float(tok_cfg["target_total_mb"])
    eval_docs_per_source = args.eval_docs if args.eval_docs is not None else int(tok_cfg["eval_docs_per_source"])
    out_tok_path = Path(tok_cfg["tokenizer_output"])
    out_report_path = Path(tok_cfg["report_output"])

    eval_by_source: dict[str, list[str]] = {}
    stream_stats: dict[str, Any] = {}

    if args.eval_only:
        if not out_tok_path.exists():
            raise FileNotFoundError(f"Tokenizer bulunamadı: {out_tok_path}")
        tokenizer = Tokenizer.from_file(str(out_tok_path))
        for source_name in data_cfg["sources"]:
            eval_path = args.eval_dir / f"tokenizer_eval_{source_name}.jsonl"
            docs = [json.loads(ln)["text"] for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            eval_by_source[source_name] = docs
        train_elapsed = 0.0
    else:
        print(f"Tokenizer eğitimi başlıyor | vocab_size={tok_cfg['vocab_size']} | hedef={target_mb:.1f} MB", flush=True)
        train_files, eval_by_source, stream_stats = prepare_corpus(
            data_cfg=data_cfg,
            tok_cfg=tok_cfg,
            target_total_mb=target_mb,
            eval_docs_per_source=eval_docs_per_source,
            corpus_dir=args.corpus_dir,
            eval_dir=args.eval_dir,
            force_refresh=args.refresh_cache,
        )

        tokenizer = build_tokenizer(tok_cfg)
        trainer = trainers.BpeTrainer(
            vocab_size=int(tok_cfg["vocab_size"]),
            min_frequency=int(tok_cfg["min_frequency"]),
            special_tokens=tok_cfg["special_tokens"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=bool(tok_cfg.get("show_progress", True)) and sys.stdout.isatty(),
        )

        print(f"\n[BPE Train] Saf Rust eğitimi başlıyor: {[str(p) for p in train_files]}", flush=True)
        t_start = time.perf_counter()
        tokenizer.train(files=[str(p) for p in train_files], trainer=trainer)
        train_elapsed = time.perf_counter() - t_start

        out_tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(out_tok_path))
        print(f"Tokenizer kaydedildi: {out_tok_path} (BPE eğitim süresi: {train_elapsed:.1f}s)", flush=True)

    all_eval_docs = [doc for docs in eval_by_source.values() for doc in docs]
    verification = verify_roundtrip_and_specials(tokenizer, tok_cfg, all_eval_docs)
    benchmark = benchmark_tokenizers(tokenizer, eval_by_source, data_cfg, tok_cfg["probe_sentences"])

    report = {
        "tokenizer_path": str(out_tok_path),
        "target_mb": target_mb,
        "train_elapsed_sec": round(train_elapsed, 2),
        "tokenizer_config": {
            "vocab_size": tok_cfg["vocab_size"],
            "min_frequency": tok_cfg["min_frequency"],
            "pretokenizer_regex": tok_cfg["pretokenizer_regex"],
            "individual_digits": tok_cfg["individual_digits"],
            "special_tokens": tok_cfg["special_tokens"],
        },
        "streaming_stats": stream_stats,
        "verification": verification,
        "benchmark": benchmark,
    }

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"\nRapor kaydedildi: {out_report_path}")


if __name__ == "__main__":
    main()
