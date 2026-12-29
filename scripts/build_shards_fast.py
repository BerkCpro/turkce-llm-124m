"""Hızlı Lokal/High-RAM `uint16` Binary Shard Üretici (Direct Parquet + PyArrow).

Neden `build_shards.py` (`streaming=True`) yerine bu?
- `streaming=True` satır bazlı HTTP/Python decoding yüzünden kopma ve gecikmeye açıktır.
- Bu script yalnızca gerekli parquet dosyalarını (`wikipedia_tr`: 0.55 GB,
  `fineweb2_tr`: ilk N parquet × ~4.85 GB) diske indirip `pyarrow` ile SSD'den
  batch halinde okur ve `RAYON_NUM_THREADS` ile kontrollü çoklu çekirdek kullanır.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_shards import (  # noqa: E402
    ShardWriter,
    encode_batch_to_docs,
    fast_filter_reason,
    fast_fingerprint,
    fast_normalize,
    verify_shards,
)


def download_parquet_files(
    repo_id: str,
    prefix: str,
    max_files: int | None,
    cache_dir: Path,
    token: str | None,
) -> list[Path]:
    api = HfApi(token=token)
    info = api.dataset_info(repo_id, files_metadata=True)
    parquet_files = sorted(
        [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.startswith(prefix) and s.rfilename.endswith(".parquet")]
    )
    if max_files is not None:
        parquet_files = parquet_files[:max_files]

    total_gb = sum(sz for _, sz in parquet_files) / 1e9
    print(f"[İndir] {repo_id} -> {len(parquet_files)} parquet ({total_gb:.2f} GB)", flush=True)

    paths: list[Path] = []
    for i, (rfilename, sz) in enumerate(parquet_files, 1):
        t0 = time.perf_counter()
        print(f"  ({i}/{len(parquet_files)}) {rfilename} ({sz / 1e6:.1f} MB)...", flush=True)
        local_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=rfilename,
            local_dir=str(cache_dir / repo_id.replace("/", "__")),
            token=token,
        )
        dt = time.perf_counter() - t0
        print(f"    -> hazır ({dt:.1f}s)", flush=True)
        paths.append(Path(local_path))
    return paths


def iter_parquet_clean_batches(
    parquet_paths: list[Path],
    source_cfg: dict[str, Any],
    clean_cfg: dict[str, Any],
    text_col: str,
    batch_size: int,
    seen_hashes: set[bytes],
    counters: dict[str, int],
) -> Iterator[list[str]]:
    batch: list[str] = []
    for pq_path in parquet_paths:
        print(f"  [Parquet] Okunuyor: {pq_path.name}", flush=True)
        pf = pq.ParquetFile(pq_path)
        for rb in pf.iter_batches(batch_size=2048, columns=[text_col]):
            col = rb.column(0).to_pylist()
            for raw_text in col:
                counters["seen"] += 1
                if not raw_text:
                    counters["rej_empty"] += 1
                    continue
                text = fast_normalize(raw_text)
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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Direct parquet + PyArrow hızlı uint16 shard üretici")
    parser.add_argument("--config", type=Path, default=Path("configs/shard_config.json"))
    parser.add_argument("--target-tokens", type=int, default=2_500_000_000, help="Varsayılan: 2.5B (124M Chinchilla optimal)")
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--tokens-per-shard", type=int, default=100_000_000)
    parser.add_argument("--fineweb-files", type=int, default=2, help="İndirilecek FineWeb-2 TR parquet sayısı (her biri ~4.85 GB)")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw_parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--threads", type=int, default=8, help="Rust tokenizer thread sayısı (16 thread PC'de 8 -> sıfır donma)")
    parser.add_argument("--download-only", action="store_true", help="Sadece parquet dosyalarını indir")
    parser.add_argument("--log-every-sec", type=float, default=15.0)
    args = parser.parse_args()

    # Tokenizers importundan önce RAYON_NUM_THREADS ayarla (sistem donmasın diye kontrollü CPU)
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    from tokenizers import Tokenizer

    scfg = json.loads(args.config.read_text(encoding="utf-8"))
    data_cfg = json.loads(Path(scfg["data_config_path"]).read_text(encoding="utf-8"))
    token = os.environ.get("HF_TOKEN")

    print(
        f"Hızlı Shard Pipeline | threads={args.threads} | target_train={args.target_tokens:,} | "
        f"val={args.val_tokens:,} | fineweb_files={args.fineweb_files}",
        flush=True,
    )

    parquet_map = {
        "fineweb2_tr": download_parquet_files(
            "HuggingFaceFW/fineweb-2", "data/tur_Latn/train/", args.fineweb_files, args.cache_dir, token
        ),
        "wikipedia_tr": download_parquet_files(
            "wikimedia/wikipedia", "20231101.tr/", None, args.cache_dir, token
        ),
    }

    if args.download_only:
        print("Tüm parquet dosyaları indirildi (--download-only).", flush=True)
        return

    tok_path = Path(scfg["tokenizer_path"])
    dtype = np.dtype(scfg["dtype"])
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size()
    eos_token = scfg["eos_token"]
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"EOS token bulunamadı: {eos_token}")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(scfg["encode_batch_size"])

    val_writer = ShardWriter(out_dir, "val", args.tokens_per_shard, dtype)
    train_writer = ShardWriter(out_dir, "train", args.tokens_per_shard, dtype)

    sources = data_cfg["sources"]
    clean_cfg = data_cfg["cleaning"]
    source_names = list(sources.keys())
    weights = {s: float(sources[s]["target_weight"]) for s in source_names}
    total_w = sum(weights.values())
    weights = {s: w / total_w for s, w in weights.items()}

    seen_hashes: dict[str, set[bytes]] = {s: set() for s in source_names}
    counters: dict[str, dict[str, int]] = {s: defaultdict(int) for s in source_names}
    val_tokens_by_src: dict[str, int] = {s: 0 for s in source_names}
    train_tokens_by_src: dict[str, int] = {s: 0 for s in source_names}
    exhausted: dict[str, bool] = {s: False for s in source_names}
    pending_docs: dict[str, deque[np.ndarray]] = {s: deque() for s in source_names}

    iterators = {
        s: iter_parquet_clean_batches(
            parquet_paths=parquet_map[s],
            source_cfg=sources[s],
            clean_cfg=clean_cfg,
            text_col=sources[s]["text_column"],
            batch_size=(min(batch_size, 128) if "wiki" in s else batch_size),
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
        active = [s for s in source_names if pending_docs[s] or not exhausted[s]]
        if not active:
            return None
        total_now = sum(current_by_src.values()) + 1
        return max(active, key=lambda s: weights[s] - (current_by_src[s] / total_now))

    print("\n[Aşama 1/2] Validation shard oluşturuluyor...", flush=True)
    while val_writer.total_tokens < args.val_tokens:
        src = pick_next_source(val_tokens_by_src)
        if src is None:
            break
        arr = pop_next_doc(src)
        if arr is None:
            continue
        remaining = args.val_tokens - val_writer.total_tokens
        if arr.size > remaining:
            arr = arr[:remaining]
        val_writer.add(arr)
        val_tokens_by_src[src] += int(arr.size)
    val_writer.close()

    print("\n[Aşama 2/2] Train shard'ları oluşturuluyor...", flush=True)
    while train_writer.total_tokens < args.target_tokens:
        src = pick_next_source(train_tokens_by_src)
        if src is None:
            print("[Uyarı] Tüm kaynaklar hedeften önce tükendi.", flush=True)
            break
        arr = pop_next_doc(src)
        if arr is None:
            continue
        remaining = args.target_tokens - train_writer.total_tokens
        if arr.size > remaining:
            arr = arr[:remaining]
        train_writer.add(arr)
        train_tokens_by_src[src] += int(arr.size)

        now = time.perf_counter()
        if now - last_log >= args.log_every_sec:
            elapsed = now - t0
            tok_done = val_writer.total_tokens + train_writer.total_tokens
            tps = tok_done / elapsed
            pct = (train_writer.total_tokens / args.target_tokens) * 100.0
            eta_min = ((args.target_tokens - train_writer.total_tokens) / max(tps, 1.0)) / 60.0
            ratios = ", ".join(
                f"{s}=%{(train_tokens_by_src[s] / max(train_writer.total_tokens, 1)) * 100:.1f}"
                for s in source_names
            )
            print(
                f"  [İlerleme] %{pct:.1f} | train={train_writer.total_tokens:,}/{args.target_tokens:,} | "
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
        "tokens_per_shard": args.tokens_per_shard,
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
    print("HIZLI PARQUET -> UINT16 SHARD ÖZETİ")
    print("=" * 78)
    print(f"• Süre: {elapsed / 60:.1f} dk | Hız: {total_tokens / max(elapsed, 1e-6) / 1000:.1f}K tok/s")
    print(
        f"• Val:   {val_writer.total_tokens:,} token ({len(val_writer.shards)} shard) | "
        f"Dağılım: { {s: round(v / max(val_writer.total_tokens, 1) * 100, 1) for s, v in val_tokens_by_src.items()} }"
    )
    print(
        f"• Train: {train_writer.total_tokens:,} token ({len(train_writer.shards)} shard) | "
        f"Dağılım: { {s: round(v / max(train_writer.total_tokens, 1) * 100, 1) for s, v in train_tokens_by_src.items()} }"
    )
    print(f"• Doğrulama (`np.memmap`): ok={checks['ok']} | kontrol edilen dosya={checks['checked_files']}")
    print(f"• Manifest kaydedildi: {manifest_path}")


if __name__ == "__main__":
    main()
