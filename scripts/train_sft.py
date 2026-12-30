"""Türkçe 124M LLM Supervised Fine-Tuning (SFT) Script'i.

Özellikler:
- Pretrained base checkpoint (`ckpt_step_0004768.pt`) ağırlıklarından başlar.
- Assistant-only (+ `<result>...</result>`) loss masking (`ignore_index=-100`).
- Batch içi dinamik padding (8'in katına hizalı -> kısa sohbetlerde ~3x hız!).
- Donanıma göre native `bf16` (A100/L4), `fp16 + GradScaler` (T4) veya `fp32` (CPU).
- Her epoch sonunda sabit Türkçe sohbet + `<tool>calc(...)</tool>` testleri ve en iyi modelin HF Hub'a yüklenmesi.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chat_format import DEFAULT_SYSTEM_PROMPT, encode_conversation, get_special_ids  # noqa: E402
from src.checkpoint import find_latest_checkpoint, load_checkpoint  # noqa: E402
from src.inference import TurkishChatEngine  # noqa: E402
from src.model import ModelConfig, TurkishGPT  # noqa: E402
from src.tools import TOOL_CALL_RE, execute_tool  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def configure_optimizer(model: TurkishGPT, lr: float, weight_decay: float, beta1: float, beta2: float, device_type: str):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr,
        betas=(beta1, beta2),
        fused=(device_type == "cuda"),
    )


class SFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer: Tokenizer, max_seq_len: int) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids, labels = encode_conversation(tokenizer, row["messages"], max_seq_len=max_seq_len)
            if len(ids) >= 2 and any(y != -100 for y in labels[1:]):
                self.samples.append((ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_id: int, max_seq_len: int):
    def collate(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in batch)
        # Tensor Core için 8'in katına hizala (en az 2, en fazla max_seq_len)
        aligned = min(max_seq_len, max(2, ((max_len + 7) // 8) * 8))
        bsz = len(batch)
        x = torch.full((bsz, aligned - 1), pad_id, dtype=torch.long)
        y = torch.full((bsz, aligned - 1), -100, dtype=torch.long)
        for i, (ids, labels) in enumerate(batch):
            seq_x = ids[:-1][: aligned - 1]
            seq_y = labels[1:][: aligned - 1]
            x[i, : len(seq_x)] = torch.tensor(seq_x, dtype=torch.long)
            y[i, : len(seq_y)] = torch.tensor(seq_y, dtype=torch.long)
        return x, y

    return collate


@torch.no_grad()
def evaluate_sft(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x, y in val_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        if not torch.isnan(loss):
            total_loss += float(loss.item())
            n_batches += 1
    if was_training:
        model.train()
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def quick_chat_probe(model: TurkishGPT, tokenizer: Tokenizer, device: torch.device) -> None:
    """Eğitim sırasında 3 sabit Türkçe soru + tool çağrısı ile canlı kontrol."""
    from src.chat_format import build_inference_prompt_ids

    sp = get_special_ids(tokenizer)
    prompts = [
        "Merhaba, sen kimsin?",
        "Türkiye'nin başkenti neresidir?",
        "47 ile 89'u topla.",
    ]
    was_training = model.training
    model.eval()
    print("\n  --- SFT Canlı Sohbet Kontrolü ---", flush=True)
    for q in prompts:
        ids = build_inference_prompt_ids(tokenizer, [{"role": "user", "content": q}], DEFAULT_SYSTEM_PROMPT)
        stop_ids = [sp["<|end|>"], sp["<|eos|>"], sp["</tool>"]]
        cur = list(ids)
        trace = ""
        for _ in range(2):
            out = model.generate(
                torch.tensor([cur], dtype=torch.long, device=device),
                max_new_tokens=80,
                temperature=0.4,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.15,
                stop_token_ids=stop_ids,
                use_kv_cache=True,
            )
            new_ids = out[0].tolist()[len(cur) :]
            cur.extend(new_ids)
            chunk = tokenizer.decode(new_ids, skip_special_tokens=False)
            trace += chunk
            if new_ids and new_ids[-1] == sp["</tool>"]:
                m = TOOL_CALL_RE.search(chunk)
                if m:
                    res = execute_tool(m.group(1))
                    inj = f"<result>{res}</result>"
                    trace += inj
                    cur.extend(tokenizer.encode(inj, add_special_tokens=False).ids)
                    continue
            break
        print(f"  [U] {q}\n  [A] {trace.replace(chr(10), ' ')[:200]}", flush=True)
    if was_training:
        model.train()


def save_sft_checkpoint(
    path: Path,
    model: TurkishGPT,
    mcfg: ModelConfig,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "model_config": asdict(mcfg), "sft_meta": meta}, tmp)
    tmp.replace(path)


def push_sft_to_hf(ckpt_path: Path, log_file: Path, repo_id: str) -> None:
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        print("[Uyarı] HF_TOKEN ayarlı değil; SFT ağırlıkları HF Hub'a yüklenmedi.", flush=True)
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=f"sft/{ckpt_path.name}",
            repo_id=repo_id,
            repo_type="model",
        )
        if log_file.exists():
            api.upload_file(
                path_or_fileobj=str(log_file),
                path_in_repo="sft/sft_metrics.jsonl",
                repo_id=repo_id,
                repo_type="model",
            )
        print(f"  [HF] SFT yüklendi: {repo_id}/sft/{ckpt_path.name}", flush=True)
    except Exception as exc:
        print(f"  [HF Uyarı] SFT yüklenemedi: {exc}", flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Türkçe 124M LLM Supervised Fine-Tuning (SFT)")
    parser.add_argument("--config", type=Path, default=Path("configs/sft_124m.json"))
    parser.add_argument("--base-ckpt", type=Path, default=None, help="Pretrained base checkpoint yolu (boşsa en son ckpt)")
    parser.add_argument("--sft-data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None, choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Opsiyonel: SFT checkpoint HF Hub repo")
    args = parser.parse_args()

    scfg = json.loads(args.config.read_text(encoding="utf-8"))
    mcfg = ModelConfig.from_json(scfg["model_config_path"])
    tokenizer = Tokenizer.from_file(scfg["tokenizer_path"])
    sp = get_special_ids(tokenizer)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_str = args.dtype or scfg["dtype"]
    if device.type == "cpu" and dtype_str in ("bf16", "fp16"):
        dtype_str = "fp32"
    if device.type == "cuda" and dtype_str == "bf16":
        major, _ = torch.cuda.get_device_capability(device)
        if not torch.cuda.is_bf16_supported() or major < 8:
            print(f"[Bilgi] GPU (sm_{major}x) native bf16 desteklemiyor; fp16 + GradScaler kullanılıyor.", flush=True)
            dtype_str = "fp16"

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[dtype_str]
    use_scaler = device.type == "cuda" and dtype_str == "fp16"

    sft_dir = args.sft_data_dir or Path(scfg["sft_data_dir"])
    out_dir = args.output_dir or Path(scfg["output_dir"])
    log_file = Path(scfg["log_file"])
    batch_size = args.batch_size if args.batch_size is not None else int(scfg["batch_size"])
    grad_accum = args.grad_accum if args.grad_accum is not None else int(scfg["grad_accum_steps"])
    epochs = args.epochs if args.epochs is not None else int(scfg["epochs"])
    lr_max = args.lr if args.lr is not None else float(scfg["learning_rate"])
    lr_min = float(scfg["min_lr"])
    max_seq_len = int(scfg["max_seq_len"])

    seed_everything(int(scfg["seed"]))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"[Cihaz] CUDA: {torch.cuda.get_device_name(device)} | dtype={dtype_str} | GradScaler={use_scaler}", flush=True)
    else:
        print(f"[Cihaz] CPU | dtype={dtype_str}", flush=True)

    base_ckpt = args.base_ckpt or find_latest_checkpoint(Path(scfg["base_checkpoint_dir"]))
    if base_ckpt is None or not base_ckpt.exists():
        raise FileNotFoundError(f"Base pretraining checkpoint bulunamadı: {base_ckpt}")

    model = TurkishGPT(mcfg).to(device)
    payload = load_checkpoint(base_ckpt, model, device=device, restore_rng=False)
    print(
        f"[Base Model] Yüklendi: {base_ckpt} (pretrain_step={payload.get('step')}, "
        f"best_val={payload.get('best_val_loss')})",
        flush=True,
    )

    train_ds = SFTDataset(sft_dir / "train.jsonl", tokenizer, max_seq_len)
    val_ds = SFTDataset(sft_dir / "val.jsonl", tokenizer, max_seq_len)
    collate = make_collate_fn(sp["<|pad|>"], max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=False)

    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(10, int(total_steps * float(scfg["warmup_ratio"])))

    print(
        f"[SFT] train={len(train_ds):,} | val={len(val_ds):,} | bs={batch_size} x accum={grad_accum} = {batch_size*grad_accum} | "
        f"epochs={epochs} | total_steps={total_steps} | warmup={warmup_steps} | lr={lr_max:.1e}->{lr_min:.1e}",
        flush=True,
    )

    optimizer = configure_optimizer(
        model, lr=lr_max, weight_decay=float(scfg["weight_decay"]),
        beta1=float(scfg["beta1"]), beta2=float(scfg["beta2"]), device_type=device.type,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    init_val = evaluate_sft(model, val_loader, device, amp_dtype)
    print(f"  [EVAL] step 0 (SFT öncesi Base) | val_loss {init_val:.4f} | ppl {math.exp(min(init_val, 20)):.2f}", flush=True)

    best_val = init_val
    global_step = 0
    log_interval = int(scfg["log_interval"])
    eval_interval = int(scfg["eval_interval"])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    model.train()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
                    loss_scaled = loss / grad_accum
            else:
                _, loss = model(x, y)
                loss_scaled = loss / grad_accum

            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            accum_loss += float(loss.item()) / grad_accum
            micro += 1

            if micro < grad_accum:
                continue

            lr = get_lr(global_step, total_steps, warmup_steps, lr_max, lr_min)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(scfg["grad_clip"])).item())

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % log_interval == 0 or global_step == 1 or global_step == total_steps:
                dt = time.perf_counter() - t0
                print(
                    f"ep {ep}/{epochs} | step {global_step:>5}/{total_steps} | loss {accum_loss:.4f} | "
                    f"lr {lr:.2e} | gnorm {grad_norm:.2f} | {dt:.0f}s",
                    flush=True,
                )
                with log_file.open("a", encoding="utf-8") as fout:
                    fout.write(json.dumps({"epoch": ep, "step": global_step, "train_loss": round(accum_loss, 5), "lr": lr, "grad_norm": round(grad_norm, 4)}) + "\n")

            if eval_interval > 0 and global_step % eval_interval == 0:
                val_loss = evaluate_sft(model, val_loader, device, amp_dtype)
                improved = val_loss < best_val
                if improved:
                    best_val = val_loss
                    save_sft_checkpoint(
                        out_dir / "sft_best.pt",
                        model,
                        mcfg,
                        {"step": global_step, "epoch": ep, "val_loss": val_loss, "base_ckpt": str(base_ckpt)},
                    )
                print(
                    f"  [EVAL] step {global_step} | val_loss {val_loss:.4f} | ppl {math.exp(min(val_loss, 20)):.2f}"
                    f"{' (yeni en iyi -> sft_best.pt)' if improved else ''}",
                    flush=True,
                )
                with log_file.open("a", encoding="utf-8") as fout:
                    fout.write(json.dumps({"epoch": ep, "step": global_step, "val_loss": round(val_loss, 5)}) + "\n")

            accum_loss = 0.0
            micro = 0

        # Epoch sonu değerlendirme ve canlı sohbet testi
        val_loss = evaluate_sft(model, val_loader, device, amp_dtype)
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            save_sft_checkpoint(
                out_dir / "sft_best.pt",
                model,
                mcfg,
                {"step": global_step, "epoch": ep, "val_loss": val_loss, "base_ckpt": str(base_ckpt)},
            )
        print(
            f"\n[EPOCH {ep}/{epochs} SONU] val_loss {val_loss:.4f} | ppl {math.exp(min(val_loss, 20)):.2f}"
            f"{' (yeni en iyi!)' if improved else ''}",
            flush=True,
        )
        quick_chat_probe(model, tokenizer, device)

    final_path = out_dir / "sft_final.pt"
    save_sft_checkpoint(final_path, model, mcfg, {"step": global_step, "epoch": epochs, "best_val_loss": best_val})
    best_path = out_dir / "sft_best.pt"
    if not best_path.exists():
        best_path = final_path

    if args.hf_repo_id:
        push_sft_to_hf(best_path, log_file, args.hf_repo_id)

    print(f"\nSFT tamamlandı! best_val={best_val:.4f} | En iyi model: {best_path}", flush=True)


if __name__ == "__main__":
    main()
