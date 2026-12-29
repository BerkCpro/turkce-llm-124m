"""Gün 4 — Atomik, Eksiksiz Checkpoint & Resume Yönetimi (Colab / 2 Hesap Geçişi)."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """`torch.compile` ile sarılı modellerden gerçek modülü döndürür."""
    return getattr(model, "_orig_mod", model)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        saved = [t.cpu() for t in state["torch_cuda"]]
        torch.cuda.set_rng_state_all(saved)


def find_latest_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    ckpts = sorted(checkpoint_dir.glob("ckpt_step_*.pt"))
    if not ckpts:
        latest = checkpoint_dir / "latest.pt"
        return latest if latest.exists() else None
    return ckpts[-1]


def save_checkpoint(
    checkpoint_dir: Path,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader_state: dict[str, Any],
    model_config: dict[str, Any],
    train_config: dict[str, Any],
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    keep_last_n: int = 2,
    hf_repo_id: Optional[str] = None,
    log_file: Optional[Path] = None,
) -> Path:
    """Atomik checkpoint kaydı (tmp -> replace); sadece son `keep_last_n` dosyayı tutar."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    raw_model = _unwrap_model(model)

    payload = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss),
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "loader": loader_state,
        "rng": capture_rng_state(),
        "model_config": model_config,
        "train_config": train_config,
    }

    ckpt_path = checkpoint_dir / f"ckpt_step_{step:07d}.pt"
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)

    # Disk yönetimi: yalnızca en güncel `keep_last_n` checkpoint tutulur
    ckpts = sorted(checkpoint_dir.glob("ckpt_step_*.pt"))
    while keep_last_n > 0 and len(ckpts) > keep_last_n:
        old = ckpts.pop(0)
        old.unlink(missing_ok=True)

    if hf_repo_id:
        push_checkpoint_to_hf(ckpt_path, hf_repo_id, log_file=log_file, keep_last_n=keep_last_n)

    return ckpt_path


def load_checkpoint(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    device: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Checkpoint yükler; model, optimizer, scaler, RNG state ve metadata geri getirilir."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    _unwrap_model(model).load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if restore_rng and payload.get("rng") is not None:
        restore_rng_state(payload["rng"])
    return payload


def push_checkpoint_to_hf(
    ckpt_path: Path,
    repo_id: str,
    log_file: Optional[Path] = None,
    keep_last_n: int = 2,
) -> None:
    """Opsiyonel: Son checkpoint + metrics.jsonl'i HF Hub private repo'ya iter ve eskileri temizler."""
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        print("[Uyarı] HF_TOKEN ayarlı değil; checkpoint HF Hub'a yüklenmedi.", flush=True)
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=f"checkpoints/{ckpt_path.name}",
            repo_id=repo_id,
            repo_type="model",
        )
        if log_file is not None and log_file.exists():
            api.upload_file(
                path_or_fileobj=str(log_file),
                path_in_repo="logs/metrics.jsonl",
                repo_id=repo_id,
                repo_type="model",
            )
        print(f"  [HF] Checkpoint yüklendi: {repo_id}/checkpoints/{ckpt_path.name}", flush=True)

        # Yeni checkpoint başarıyla yüklendikten SONRA HF'deki eski checkpoint'leri buda
        if keep_last_n > 0:
            files = api.list_repo_files(repo_id=repo_id, repo_type="model")
            remote_ckpts = sorted(
                f for f in files if f.startswith("checkpoints/ckpt_step_") and f.endswith(".pt")
            )
            while len(remote_ckpts) > keep_last_n:
                old_remote = remote_ckpts.pop(0)
                api.delete_file(path_in_repo=old_remote, repo_id=repo_id, repo_type="model")
                print(f"  [HF] Eski checkpoint silindi: {old_remote}", flush=True)
    except Exception as exc:
        print(f"  [HF Uyarı] Checkpoint yüklenemedi: {exc}", flush=True)
