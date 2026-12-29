"""Gün 3 — Türkçe Pretraining Verisini `uint16` Binary Shard'lara Dönüştürme Pipeline'ı.

Tasarım kararları:
1. `uint16` (2 byte/token): Tokenizer `vocab_size=32,768` (`0..32,767`) olduğu için
   tüm token ID'leri `uint16` (0..65,535) aralığına kayıpsız sığar. 3B token ≈ 6.0 GB.
2. Document packing: Her doküman sonuna `<|eos|>` (ID 2) eklenerek tek 1D diziye
   paketlenir; gereksiz `<|pad|>` token'ı üretilmez.
3. Weighted interleaving (%88 FineWeb-2 / %12 Vikipedi): Her shard kendi içinde
   homojen karışımlıdır; `val` ayrımı her kaynaktan bağımsız SHA-256 hash kontrolüyle
   sızıntısız yapılır.
4. Rust multi-threaded `tokenizer.encode_batch()` ile yüksek throughput.
5. Çıktı: `val_0000.bin`, `train_0000.bin`, ... ve ayrıntılı `manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from test_data_stream import WIKI_DISAMBIG_RE, turkish_lower  # noqa: E402

# C-seviyesinde hızlı temizlik ve filtre regex'leri (Python `for ch in text:` yerine ~6-10x hızlı)
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
NON_LATIN_TR_RE = re.compile(r"[^A-Za-zçğıöşüÇĞİÖŞÜâîûÂÎÛ]")
NON_DIGIT_RE = re.compile(r"[^0-9]")


def fast_normalize(text: str) -> str:
    """Hızlı metin temizliği. NFC normalizasyonu tokenizer içinde Rust hızında yapılır."""
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL_CHARS_RE.sub("", text)
    if "  " in text or "\t" in text:
        text = MULTI_SPACE_RE.sub(" ", text)
    if "\n\n\n" in text:
        text = MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def fast_filter_reason(text: str, source_cfg: dict[str, Any], clean_cfg: dict[str, Any]) -> str | None:
    """C-seviyesi regex tabanlı hızlı kalite filtresi."""
    n = len(text)
    if n < source_cfg["min_chars"]:
        return "too_short_chars"
    if n > clean_cfg["max_chars"]:
        return "too_long_chars"

    if text.count(" ") + text.count("\n") + 1 < source_cfg["min_words"]:
        return "too_short_words"

    if source_cfg.get("filter_disambiguation", False):
        if WIKI_DISAMBIG_RE.search(turkish_lower(text[:300])):
            return "wiki_disambiguation"

    # Türkçe + Latin harf yoğunluğu (düşükse HTML/kod/Latin dışı spam)
    # NON_LATIN_TR_RE.sub("", text) sadece Latin+TR harfleri bırakır.
    n_latin = len(NON_LATIN_TR_RE.sub("", text))
    if (n_latin / n) < 0.55:
        return "low_latin_alpha_ratio"

    n_digit = len(NON_DIGIT_RE.sub("", text))
    if (n_digit / n) > clean_cfg["max_digit_ratio"]:
        return "high_digit_ratio"

    lines = text.split("\n")
    if len(lines) >= 6:
        non_empty = [ln for ln in lines if ln]
        if len(non_empty) >= 6:
            counts = Counter(non_empty)
            dup_lines = sum(c - 1 for c in counts.values() if c > 1)
            if (dup_lines / len(non_empty)) > clean_cfg["max_duplicate_line_ratio"]:
                return "high_duplicate_lines"

    return None


def fast_fingerprint(text: str) -> bytes:
    """8-byte blake2b parmak izi (sha256'ya göre ~5x hızlı ve 4x daha az RAM)."""
    return hashlib.blake2b(text.lower().encode("utf-8"), digest_size=8).digest()


class ShardWriter:
    """Sabit token sayılı `uint16` `.bin` shard yazıcı + manifest takibi."""

    def __init__(self, out_dir: Path, prefix: str, tokens_per_shard: int, dtype: np.dtype) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.tokens_per_shard = tokens_per_shard
        self.dtype = dtype
        self.shard_idx = 0
        self.buffer: list[np.ndarray] = []
        self.buffer_len = 0
        self.total_tokens = 0
        self.shards: list[dict[str, Any]] = []

    def add(self, arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        pos = 0
        n = arr.size
        while pos < n:
            space = self.tokens_per_shard - self.buffer_len
            take = min(space, n - pos)
            self.buffer.append(arr[pos : pos + take])
            self.buffer_len += take
            self.total_tokens += take
            pos += take
            if self.buffer_len >= self.tokens_per_shard:
                self._flush()

    def _flush(self) -> None:
        if self.buffer_len == 0:
            return
        data = np.concatenate(self.buffer) if len(self.buffer) > 1 else self.buffer[0]
        assert data.dtype == self.dtype
        filename = f"{self.prefix}_{self.shard_idx:04d}.bin"
        path = self.out_dir / filename
        tmp_path = path.with_suffix(".bin.tmp")
        data.tofile(tmp_path)
        tmp_path.replace(path)

        sha = hashlib.sha256(data[: min(len(data), 1_000_000)].tobytes()).hexdigest()[:16]
        self.shards.append(
            {
                "filename": filename,
                "tokens": int(data.size),
                "bytes": int(data.nbytes),
                "head_sha256_16": sha,
            }
        )
        print(
            f"  [Shard] {filename}: {data.size:,} token ({data.nbytes / (1024 * 1024):.1f} MB)",
            flush=True,
        )
        self.shard_idx += 1
        self.buffer.clear()
        self.buffer_len = 0

    def close(self) -> None:
        self._flush()


def iter_clean_batches(
    source_name: str,
    source_cfg: dict[str, Any],
    clean_cfg: dict[str, Any],
    batch_size: int,
    max_docs: int,
    seen_hashes: set[bytes],
    counters: dict[str, int],
) -> Iterator[list[str]]:
    """Tek bir kaynaktan streaming olarak temiz, dedup edilmiş doküman batch'leri üretir."""
    ds = load_dataset(
        source_cfg["dataset_id"],
        name=source_cfg["config_name"],
        split=source_cfg["split"],
        streaming=True,
    )
    text_col = source_cfg["text_column"]
    batch: list[str] = []

    for row in ds:
        if counters["seen"] >= max_docs:
            break
        counters["seen"] += 1

        text = fast_normalize(row.get(text_col) or "")
        reason = fast_filter_reason(text, source_cfg, clean_cfg)
        if reason is not None:
            counters[f"rej_{reason}"] += 1
            continue

        fp = fast_fingerprint(text)
        if fp in seen_hashes:
            counters["rej_exact_dup"] += 1
            continue
        seen_hashes.add(fp)

        counters["kept"] += 1
        batch.append(text)
        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


def encode_batch_to_docs(
    tokenizer: Tokenizer,
    texts: list[str],
    eos_id: int,
    dtype: np.dtype,
    vocab_size: int,
) -> list[np.ndarray]:
    """Batch halindeki metinleri Rust multi-thread ile tokenize edip doküman bazlı döndürür."""
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    docs: list[np.ndarray] = []
    for enc in encodings:
        ids = enc.ids
        ids.append(eos_id)
        arr = np.asarray(ids, dtype=dtype)
        docs.append(arr)
    return docs


def verify_shards(out_dir: Path, manifest: dict[str, Any], tokenizer: Tokenizer, eos_id: int) -> dict[str, Any]:
    """Yazılan binary shard'ları `np.memmap` ile açıp boyut, ID aralığı ve decode doğrular."""
    dtype = np.dtype(manifest["dtype"])
    vocab_size = manifest["vocab_size"]
    checks: dict[str, Any] = {"ok": True, "checked_files": 0, "sample_decode_preview": ""}

    for split in ("val", "train"):
        for info in manifest["splits"][split]["shards"]:
            path = out_dir / info["filename"]
            mm = np.memmap(path, dtype=dtype, mode="r")
            if mm.size != info["tokens"]:
                checks["ok"] = False
                raise RuntimeError(f"{path}: beklenen {info['tokens']} token, gerçek {mm.size}")
            if mm.size > 0:
                max_id = int(mm.max())
                eos_count = int(np.sum(mm == eos_id))
                if max_id >= vocab_size:
                    checks["ok"] = False
                    raise RuntimeError(f"{path}: max_id={max_id} >= vocab_size={vocab_size}")
                if not checks["sample_decode_preview"] and split == "val":
                    preview_ids = [int(x) for x in mm[:80]]
                    checks["sample_decode_preview"] = tokenizer.decode(preview_ids, skip_special_tokens=False)
                info["eos_count"] = eos_count
                info["max_token_id"] = max_id
            checks["checked_files"] += 1
            del mm

    return checks


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Türkçe pretraining verisini uint16 binary shard'lara tokenize et")
    parser.add_argument("--config", type=Path, default=Path("configs/shard_config.json"))
    parser.add_argument("--target-tokens", type=int, default=None, help="Override: train hedef token sayısı")
    parser.add_argument("--val-tokens", type=int, default=None, help="Override: val hedef token sayısı")
    parser.add_argument("--tokens-per-shard", type=int, default=None, help="Override: shard başına token")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override: çıktı klasörü")
    parser.add_argument("--smoke-test", action="store_true", help="Hızlı 5M train + 0.5M val smoke test çalıştır")
    parser.add_argument("--log-every-sec", type=float, default=15.0)
    args = parser.parse_args()

    scfg = json.loads(args.config.read_text(encoding="utf-8"))
    data_cfg = json.loads(Path(scfg["data_config_path"]).read_text(encoding="utf-8"))
    tok_path = Path(scfg["tokenizer_path"])
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer bulunamadı: {tok_path}")

    dtype = np.dtype(scfg["dtype"])
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size - 1 > int(np.iinfo(dtype).max):
        raise ValueError(f"vocab_size={vocab_size} seçilen dtype={dtype} içine sığmıyor!")

    eos_token = scfg["eos_token"]
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"EOS token bulunamadı: {eos_token}")

    if args.smoke_test:
        target_train = args.target_tokens if args.target_tokens is not None else 5_000_000
        target_val = args.val_tokens if args.val_tokens is not None else 500_000
        tokens_per_shard = args.tokens_per_shard if args.tokens_per_shard is not None else 2_500_000
        out_dir = args.output_dir if args.output_dir is not None else Path("data/shards_smoke")
    else:
        target_train = args.target_tokens if args.target_tokens is not None else int(scfg["target_train_tokens"])
        target_val = args.val_tokens if args.val_tokens is not None else int(scfg["val_tokens"])
        tokens_per_shard = args.tokens_per_shard if args.tokens_per_shard is not None else int(scfg["tokens_per_shard"])
        out_dir = args.output_dir if args.output_dir is not None else Path(scfg["output_dir"])

    batch_size = int(scfg["encode_batch_size"])
    max_docs = int(scfg["max_docs_per_source"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Eski shard'larla karışmaması için uyarı
    existing_bins = list(out_dir.glob("*.bin"))
    if existing_bins:
        print(f"[Bilgi] {out_dir} içinde {len(existing_bins)} mevcut .bin dosyası var, üzerine yazılacak.", flush=True)

    print(
        f"Shard üretimi başlıyor | dtype={dtype} | vocab={vocab_size:,} | eos={eos_token}({eos_id})\n"
        f"  Hedef train: {target_train:,} token | Hedef val: {target_val:,} token | "
        f"Shard boyutu: {tokens_per_shard:,} token | Çıktı: {out_dir}",
        flush=True,
    )

    val_writer = ShardWriter(out_dir, "val", tokens_per_shard, dtype)
    train_writer = ShardWriter(out_dir, "train", tokens_per_shard, dtype)

    sources = data_cfg["sources"]
    clean_cfg = data_cfg["cleaning"]
    source_names = list(sources.keys())
    weights = {s: float(sources[s]["target_weight"]) for s in source_names}
    total_w = sum(weights.values())
    weights = {s: w / total_w for s, w in weights.items()}

    # Her kaynak için bağımsız 8-byte blake2b dedup + streaming iterator + doküman kuyruğu
    seen_hashes: dict[str, set[bytes]] = {s: set() for s in source_names}
    counters: dict[str, dict[str, int]] = {s: defaultdict(int) for s in source_names}
    val_tokens_by_src: dict[str, int] = {s: 0 for s in source_names}
    train_tokens_by_src: dict[str, int] = {s: 0 for s in source_names}
    exhausted: dict[str, bool] = {s: False for s in source_names}
    pending_docs: dict[str, deque[np.ndarray]] = {s: deque() for s in source_names}

    iterators = {
        s: iter_clean_batches(
            source_name=s,
            source_cfg=sources[s],
            clean_cfg=clean_cfg,
            batch_size=(min(batch_size, 128) if "wiki" in s else batch_size),
            max_docs=max_docs,
            seen_hashes=seen_hashes[s],
            counters=counters[s],
        )
        for s in source_names
    }

    t0 = time.perf_counter()
    last_log = t0

    def pop_next_doc(src: str) -> np.ndarray | None:
        while not pending_docs[src]:
            if exhausted[src]:
                return None
            try:
                texts = next(iterators[src])
            except StopIteration:
                exhausted[src] = True
                print(f"  [Bilgi] Kaynak tükendi: {src}", flush=True)
                return None
            pending_docs[src].extend(encode_batch_to_docs(tokenizer, texts, eos_id, dtype, vocab_size))
        return pending_docs[src].popleft()

    def pick_next_source(current_by_src: dict[str, int]) -> str | None:
        """Hedef ağırlıktan en çok geride kalan (bitmemiş) kaynağı seçer (deficit round-robin)."""
        active = [s for s in source_names if pending_docs[s] or not exhausted[s]]
        if not active:
            return None
        total_now = sum(current_by_src.values()) + 1
        return max(active, key=lambda s: weights[s] - (current_by_src[s] / total_now))

    # Aşama 1: Validation shard'larını doldur (doküman sınırında kesin ayrım)
    print("\n[Aşama 1/2] Validation shard oluşturuluyor...", flush=True)
    while val_writer.total_tokens < target_val:
        src = pick_next_source(val_tokens_by_src)
        if src is None:
            print("[Uyarı] Tüm kaynaklar val aşamasında tükendi.", flush=True)
            break
        arr = pop_next_doc(src)
        if arr is None:
            continue
        remaining = target_val - val_writer.total_tokens
        if arr.size > remaining:
            arr = arr[:remaining]
        val_writer.add(arr)
        val_tokens_by_src[src] += int(arr.size)
    val_writer.close()

    # Aşama 2: Train shard'larını doldur (pending_docs zaten ayrı dokümanlardır; hash'ler seen_hashes'te!)
    print("\n[Aşama 2/2] Train shard'ları oluşturuluyor...", flush=True)
    while train_writer.total_tokens < target_train:
        src = pick_next_source(train_tokens_by_src)
        if src is None:
            print("[Uyarı] Tüm kaynaklar train hedefinden önce tükendi.", flush=True)
            break
        arr = pop_next_doc(src)
        if arr is None:
            continue
        remaining = target_train - train_writer.total_tokens
        if arr.size > remaining:
            arr = arr[:remaining]
        train_writer.add(arr)
        train_tokens_by_src[src] += int(arr.size)

        now = time.perf_counter()
        if now - last_log >= args.log_every_sec:
            elapsed = now - t0
            tok_done = val_writer.total_tokens + train_writer.total_tokens
            tps = tok_done / elapsed
            pct = (train_writer.total_tokens / target_train) * 100.0
            eta_min = ((target_train - train_writer.total_tokens) / max(tps, 1.0)) / 60.0
            ratios = ", ".join(
                f"{s}=%{(train_tokens_by_src[s] / max(train_writer.total_tokens, 1)) * 100:.1f}"
                for s in source_names
            )
            print(
                f"  [İlerleme] %{pct:.1f} | train={train_writer.total_tokens:,}/{target_train:,} | "
                f"{tps / 1000:.1f}K tok/s | ETA ~{eta_min:.1f} dk | {ratios}",
                flush=True,
            )
            last_log = now

    train_writer.close()
    elapsed = time.perf_counter() - t0
    total_tokens = val_writer.total_tokens + train_writer.total_tokens

    manifest: dict[str, Any] = {
        "tokenizer_path": str(tok_path),
        "vocab_size": vocab_size,
        "dtype": str(dtype),
        "eos_token": eos_token,
        "eos_id": eos_id,
        "target_weights": weights,
        "tokens_per_shard": tokens_per_shard,
        "elapsed_sec": round(elapsed, 2),
        "overall_tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "splits": {
            "val": {
                "total_tokens": val_writer.total_tokens,
                "tokens_by_source": val_tokens_by_src,
                "shards": val_writer.shards,
            },
            "train": {
                "total_tokens": train_writer.total_tokens,
                "tokens_by_source": train_tokens_by_src,
                "shards": train_writer.shards,
            },
        },
        "source_counters": {s: dict(counters[s]) for s in source_names},
    }

    checks = verify_shards(out_dir, manifest, tokenizer, eos_id)
    manifest["verification"] = checks

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("GÜN 3 — BINARY UINT16 SHARD ÖZETİ")
    print("=" * 78)
    print(f"• Süre: {elapsed:.1f}s | Hız: {total_tokens / max(elapsed, 1e-6) / 1000:.1f}K tok/s")
    print(
        f"• Val:   {val_writer.total_tokens:,} token ({len(val_writer.shards)} shard) | "
        f"Dağılım: { {s: round(v / max(val_writer.total_tokens, 1) * 100, 1) for s, v in val_tokens_by_src.items()} }"
    )
    print(
        f"• Train: {train_writer.total_tokens:,} token ({len(train_writer.shards)} shard) | "
        f"Dağılım: { {s: round(v / max(train_writer.total_tokens, 1) * 100, 1) for s, v in train_tokens_by_src.items()} }"
    )
    print(f"• Doğrulama (`np.memmap`): ok={checks['ok']} | kontrol edilen dosya={checks['checked_files']}")
    preview = checks["sample_decode_preview"].replace("\n", " ")[:180]
    print(f"• Val önizleme decode: {preview}...")
    print(f"• Manifest kaydedildi: {manifest_path}")


if __name__ == "__main__":
    main()
