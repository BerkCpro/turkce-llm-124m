"""Gün 3 — Tokenizer, Config ve Binary Shard'ları HF Hub Private Repo'ya Yükleme.

Kullanım:
    $env:HF_TOKEN="hf_..."
    $env:PYTHONNOUSERSITE="1"
    python scripts/upload_to_hf.py --repo-id KULLANICI/turkce-llm-124m-data --shards-dir data/shards
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Binary shard ve tokenizer'ı HF Hub private dataset repo'ya yükle")
    parser.add_argument("--repo-id", required=True, help="Örn: kullaniciadi/turkce-llm-124m-data")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--public", action="store_true", help="Varsayılan private yerine public oluştur")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit("HF token bulunamadı. Önce `$env:HF_TOKEN='hf_...'` ayarlayın veya `huggingface-cli login` yapın.")

    if not args.shards_dir.exists() or not (args.shards_dir / "manifest.json").exists():
        raise FileNotFoundError(f"{args.shards_dir} içinde manifest.json bulunamadı.")

    api = HfApi(token=token)
    private = not args.public
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=private, exist_ok=True)
    print(f"Repo hazır: https://huggingface.co/datasets/{args.repo_id} (private={private})", flush=True)

    # 1. Shard klasörü (.bin + manifest.json)
    print(f"Yükleniyor: {args.shards_dir} -> shards/", flush=True)
    api.upload_folder(
        folder_path=str(args.shards_dir),
        path_in_repo="shards",
        repo_id=args.repo_id,
        repo_type="dataset",
        allow_patterns=["*.bin", "manifest.json"],
    )

    # 2. Tokenizer ve config dosyaları (eğitim ortamının birebir aynı dosyalarla çalışması için)
    if args.tokenizer_path.exists():
        print(f"Yükleniyor: {args.tokenizer_path} -> tokenizer/tokenizer.json", flush=True)
        api.upload_file(
            path_or_fileobj=str(args.tokenizer_path),
            path_in_repo="tokenizer/tokenizer.json",
            repo_id=args.repo_id,
            repo_type="dataset",
        )

    for cfg_name in ("data_config.json", "tokenizer_config.json", "shard_config.json"):
        cfg_path = Path("configs") / cfg_name
        if cfg_path.exists():
            api.upload_file(
                path_or_fileobj=str(cfg_path),
                path_in_repo=f"configs/{cfg_name}",
                repo_id=args.repo_id,
                repo_type="dataset",
            )

    print("Yükleme tamamlandı!", flush=True)


if __name__ == "__main__":
    main()
