"""Ücretsiz Hugging Face Spaces Canlı Demo + Public Model Yayınlama Script'i.

Ne yapar?
1. Private `BerkCpro/turkce-llm-124m-ckpt` reposundaki `sft/sft_best.pt` dosyasını indirir
   ve temiz public `BerkCpro/turkce-llm-124m` model reposuna (`sft_best.pt`, `tokenizer.json`,
   `model_124m.json`) kopyalar (böylece public Space gizli token gerektirmeden çalışır!).
2. `https://huggingface.co/spaces/BerkCpro/turkce-llm-124m` Gradio Space'ini oluşturur
   ve `app.py`, `src/`, `configs/model_124m.json`, `tokenizer/tokenizer.json`, Space
   `requirements.txt` + `README.md` dosyalarını yükler.

Kullanım:
  $env:PYTHONNOUSERSITE="1"
  $env:HF_TOKEN="hf_..."
  python -u scripts/deploy_space.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_download


def retry_hf(label: str, fn, attempts: int = 8, delay: float = 2.0):
    """Windows/ISP geçici TLS [WinError 10054] kopmalarında oturumu yenileyip tekrar dener."""
    last_exc = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if "401" in msg or "402" in msg or "403" in msg:
                raise
            print(f"  [Tekrar {i}/{attempts}] {label}: {type(exc).__name__} ({msg[:100]})", flush=True)
            try:
                from huggingface_hub.utils._http import close_session

                close_session()
            except Exception:
                pass
            time.sleep(delay * min(i, 4))
    raise last_exc

ROOT_DIR = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: Türkçe 124M LLM
emoji: 🚀
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# Türkçe 124M LLM — Canlı Demo

Sıfırdan `2.50B` Türkçe token üzerinde eğitilmiş (`best_val_loss=3.4818`, `ppl=32.52`), ardından SFT + güvenli AST tool calling (`calc`, `tarih`, `saat`) kazandırılmış `124.28M` parametreli Türkçe dil modeli.

- **Kod & Rapor:** https://github.com/BerkCpro/turkce-llm-124m
"""

SPACE_REQUIREMENTS = """torch>=2.4.0
tokenizers>=0.20.0
huggingface_hub>=0.25.0
numpy>=1.26.0
"""


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="SFT modelini public HF Model + ücretsiz HF Space'e yayınla")
    parser.add_argument("--ckpt-repo", default="BerkCpro/turkce-llm-124m-ckpt", help="Private checkpoint reposu")
    parser.add_argument("--public-model-repo", default="BerkCpro/turkce-llm-124m", help="Public final model reposu")
    parser.add_argument("--space-repo", default="BerkCpro/turkce-llm-124m", help="Ücretsiz HF Space adı")
    parser.add_argument("--space-only", action="store_true", help="Model zaten yüklüyse sadece Space dosyalarını yükle")
    parser.add_argument("--model-card-only", action="store_true", help="Sadece MODEL_CARD.md -> public model README.md yükle")
    parser.add_argument(
        "--enable-tracking",
        action="store_true",
        help="HF indirme sayacı için library_name: pytorch + config.json + pytorch_model.bin ekle",
    )
    args = parser.parse_args()

    token = (os.environ.get("HF_TOKEN") or get_token() or "").strip()
    if not token:
        raise SystemExit("HF_TOKEN bulunamadı! Önce `$env:HF_TOKEN='hf_...'` ayarlayın.")

    api = HfApi(token=token)

    model_card = ROOT_DIR / "MODEL_CARD.md"
    if args.enable_tracking:
        print(f"HF indirme sayacı etkinleştiriliyor -> {args.public_model_repo}", flush=True)
        sft_local = Path(
            retry_hf(
                "download sft_best.pt",
                lambda: hf_hub_download(
                    repo_id=args.public_model_repo,
                    repo_type="model",
                    filename="sft_best.pt",
                    token=token,
                ),
            )
        )
        for local_file, remote_name in [
            (model_card, "README.md"),
            (ROOT_DIR / "configs/model_124m.json", "config.json"),
            (sft_local, "pytorch_model.bin"),
        ]:
            print(f"  -> Yükleniyor: {args.public_model_repo}/{remote_name}", flush=True)
            retry_hf(
                f"upload {remote_name}",
                lambda lf=local_file, rn=remote_name: api.upload_file(
                    path_or_fileobj=str(lf),
                    path_in_repo=rn,
                    repo_id=args.public_model_repo,
                    repo_type="model",
                ),
            )
        print(f"Hazır! İndirme takibi aktif: https://huggingface.co/{args.public_model_repo}")
        return

    if args.model_card_only:
        if not model_card.exists():
            raise FileNotFoundError(f"Bulunamadı: {model_card}")
        print(f"Yükleniyor: MODEL_CARD.md -> {args.public_model_repo}/README.md", flush=True)
        retry_hf(
            "upload model README.md",
            lambda: api.upload_file(
                path_or_fileobj=str(model_card),
                path_in_repo="README.md",
                repo_id=args.public_model_repo,
                repo_type="model",
            ),
        )
        print(f"Model kartı güncellendi: https://huggingface.co/{args.public_model_repo}")
        return

    if not args.space_only:
        # 1) sft_best.pt dosyasını private ckpt reposundan indir -> public model reposuna koy
        print(f"[1/2] {args.ckpt_repo}/sft/sft_best.pt indiriliyor...", flush=True)
        sft_local = Path(
            retry_hf(
                "download sft_best.pt",
                lambda: hf_hub_download(
                    repo_id=args.ckpt_repo,
                    repo_type="model",
                    filename="sft/sft_best.pt",
                    token=token,
                ),
            )
        )
        print(f"  -> indi: {sft_local} ({sft_local.stat().st_size / 1e6:.1f} MB)", flush=True)

        retry_hf(
            "create_repo model",
            lambda: api.create_repo(repo_id=args.public_model_repo, repo_type="model", private=False, exist_ok=True),
        )
        for local_file, remote_name in [
            (sft_local, "sft_best.pt"),
            (ROOT_DIR / "tokenizer/tokenizer.json", "tokenizer.json"),
            (ROOT_DIR / "configs/model_124m.json", "model_124m.json"),
            (model_card, "README.md"),
        ]:
            print(f"  -> Public model yükleniyor: {args.public_model_repo}/{remote_name}", flush=True)
            retry_hf(
                f"upload {remote_name}",
                lambda lf=local_file, rn=remote_name: api.upload_file(
                    path_or_fileobj=str(lf),
                    path_in_repo=rn,
                    repo_id=args.public_model_repo,
                    repo_type="model",
                ),
            )

    # 2) Ücretsiz CPU Gradio HF Space (yoksa oluştur, varsa direkt yükle)
    print(f"\n[2/2] HF Space hazırlanıyor: https://huggingface.co/spaces/{args.space_repo}", flush=True)
    exists = retry_hf("check space exists", lambda: api.repo_exists(repo_id=args.space_repo, repo_type="space"))
    if not exists:
        retry_hf(
            "create_repo space",
            lambda: api.create_repo(
                repo_id=args.space_repo,
                repo_type="space",
                space_sdk="gradio",
                private=False,
                exist_ok=True,
            ),
        )

    stage_dir = Path(tempfile.mkdtemp(prefix="hf_space_stage_"))
    try:
        (stage_dir / "README.md").write_text(SPACE_README, encoding="utf-8")
        (stage_dir / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")
        shutil.copy2(ROOT_DIR / "app.py", stage_dir / "app.py")
        shutil.copytree(ROOT_DIR / "src", stage_dir / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (stage_dir / "configs").mkdir()
        shutil.copy2(ROOT_DIR / "configs/model_124m.json", stage_dir / "configs/model_124m.json")
        (stage_dir / "tokenizer").mkdir()
        shutil.copy2(ROOT_DIR / "tokenizer/tokenizer.json", stage_dir / "tokenizer/tokenizer.json")

        retry_hf(
            "upload_folder space",
            lambda: api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=args.space_repo,
                repo_type="space",
            ),
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    print("\nYAYINLANDI! 🎉")
    print(f"• Public Model : https://huggingface.co/{args.public_model_repo}")
    print(f"• Canlı Demo   : https://huggingface.co/spaces/{args.space_repo}")
    print("(Space ilk kez ~2–3 dk içinde build olup otomatik açılır.)")


if __name__ == "__main__":
    main()
