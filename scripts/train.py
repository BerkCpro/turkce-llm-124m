"""Gün 4 — Türkçe 124M LLM Pretraining Döngüsü (bf16/fp16/CPU, Cosine LR, Atomik Resume).

Kullanım örnekleri:
  # Lokal CPU / smoke testi:
  python scripts/train.py --data-dir data/shards_smoke --device cpu --dtype fp32 --batch-size 2 --grad-accum 1 --max-steps 5 --seq-len 128

  # Colab T4 debug run (tek batch overfit testi):
  python scripts/train.py --data-dir data/shards --dtype fp16 --batch-size 8 --grad-accum 1 --max-steps 100 --overfit-single-batch

  # Colab A100 final pretraining:
  python scripts/train.py --config configs/pretrain_124m.json --compile --resume auto --hf-repo-id KULLANICI/turkce-llm-124m-ckpt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint  # noqa: E402
from src.data import ShardDataLoader  # noqa: E402
from src.model import ModelConfig, TurkishGPT  # noqa: E402

# Yaklaşık bf16/fp16 tensor core tepe FLOPs (MFU raporu için)
GPU_PEAK_FLOPS = {
    "A100": 312e12,
    "L4": 121e12,
    "T4": 65e12,
    "H100": 989e12,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Lineer warmup + cosine annealing LR takvimi."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def configure_optimizer(
    model: TurkishGPT,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    device_type: str,
) -> torch.optim.AdamW:
    """2D ağırlık matrislerine weight decay uygular; RMSNorm/1D parametrelere uygulamaz."""
    decay_params = []
    nodecay_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device_type == "cuda"
    return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), fused=use_fused)


def detect_peak_flops(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device).upper()
    for key, flops in GPU_PEAK_FLOPS.items():
        if key in name:
            return flops
    return None


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: ShardDataLoader,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    was_training = model.training
    model.eval()
    val_loader._reset_epoch(0)  # Her eval sabit aynı validation token'larında ölçülür!
    losses = []
    for _ in range(eval_batches):
        x, y = val_loader.next_batch(device)
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1)


def sample_text(
    model: TurkishGPT,
    tokenizer_path: Path,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 48,
) -> str:
    if not tokenizer_path.exists():
        return ""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id("<|eos|>")
    ids = tok.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.8, top_k=50, eos_id=eos_id)
    return tok.decode(out[0].tolist(), skip_special_tokens=False)


def append_metric(log_file: Path, record: dict[str, Any]) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Türkçe 124M LLM pretraining döngüsü")
    parser.add_argument("--config", type=Path, default=Path("configs/pretrain_124m.json"))
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu (boşsa otomatik)")
    parser.add_argument("--dtype", type=str, default=None, choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--ckpt-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--compile", action="store_true", help="torch.compile kullan (Linux A100/L4 önerilir)")
    parser.add_argument("--resume", type=str, default=None, help="'auto' veya checkpoint dosya yolu")
    parser.add_argument("--overfit-single-batch", action="store_true", help="T4 debug: tek batch ezberleme testi")
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Opsiyonel: checkpoint HF Hub private repo")
    parser.add_argument("--wandb-project", type=str, default=None, help="Opsiyonel: Weights & Biases proje adı")
    args = parser.parse_args()

    tcfg = json.loads(args.config.read_text(encoding="utf-8"))
    model_cfg_path = args.model_config or Path(tcfg["model_config_path"])
    mcfg = ModelConfig.from_json(model_cfg_path)
    if args.seq_len is not None:
        mcfg.max_seq_len = args.seq_len

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_str = args.dtype or tcfg["dtype"]
    if device.type == "cpu" and dtype_str in ("bf16", "fp16"):
        print(f"[Bilgi] CPU üzerinde {dtype_str} yerine fp32 kullanılıyor.", flush=True)
        dtype_str = "fp32"
    if device.type == "cuda" and dtype_str == "bf16":
        major, _ = torch.cuda.get_device_capability(device)
        if not torch.cuda.is_bf16_supported() or major < 8:
            print(
                f"[Bilgi] Bu GPU (sm_{major}x) donanımsal bf16 desteklemiyor (ör. T4); "
                f"yazılım emülasyonu yerine fp16 + GradScaler'a geçiliyor.",
                flush=True,
            )
            dtype_str = "fp16"

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[dtype_str]
    use_scaler = device.type == "cuda" and dtype_str == "fp16"

    data_dir = args.data_dir or Path(tcfg["data_dir"])
    ckpt_dir = args.checkpoint_dir or Path(tcfg["checkpoint_dir"])
    log_file = Path(tcfg["log_file"])
    batch_size = args.batch_size if args.batch_size is not None else int(tcfg["batch_size"])
    grad_accum = args.grad_accum if args.grad_accum is not None else int(tcfg["grad_accum_steps"])
    max_steps = args.max_steps if args.max_steps is not None else int(tcfg["max_steps"])
    eval_interval = args.eval_interval if args.eval_interval is not None else int(tcfg["eval_interval"])
    eval_batches = args.eval_batches if args.eval_batches is not None else int(tcfg["eval_batches"])
    ckpt_interval = args.ckpt_interval if args.ckpt_interval is not None else int(tcfg["ckpt_interval"])
    log_interval = args.log_interval if args.log_interval is not None else int(tcfg["log_interval"])

    seed = int(tcfg["seed"])
    seed_everything(seed)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(device)
        print(f"[Cihaz] CUDA: {gpu_name} | dtype={dtype_str} | GradScaler={use_scaler}", flush=True)
    else:
        print(f"[Cihaz] CPU | dtype={dtype_str}", flush=True)

    train_loader = ShardDataLoader(data_dir, "train", batch_size, mcfg.max_seq_len, seed=seed, shuffle_shards=True)
    val_loader = ShardDataLoader(data_dir, "val", batch_size, mcfg.max_seq_len, seed=seed, shuffle_shards=False)

    if mcfg.vocab_size != train_loader.vocab_size:
        raise ValueError(f"Model vocab_size ({mcfg.vocab_size}) != shard vocab_size ({train_loader.vocab_size})")

    raw_model = TurkishGPT(mcfg).to(device)
    params = raw_model.count_parameters()
    print(
        f"[Model] Toplam={params['total'] / 1e6:.2f}M | Embedding={params['embedding'] / 1e6:.2f}M | "
        f"Non-emb={params['non_embedding'] / 1e6:.2f}M | tied={mcfg.tie_embeddings}",
        flush=True,
    )

    optimizer = configure_optimizer(
        raw_model,
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
        beta1=float(tcfg["beta1"]),
        beta2=float(tcfg["beta2"]),
        device_type=device.type,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if args.resume:
        ckpt_path = find_latest_checkpoint(ckpt_dir) if args.resume == "auto" else Path(args.resume)
        if ckpt_path is not None and ckpt_path.exists():
            print(f"[Resume] Checkpoint yükleniyor: {ckpt_path}", flush=True)
            payload = load_checkpoint(ckpt_path, raw_model, optimizer, scaler=scaler, device=device, restore_rng=True)
            start_step = int(payload["step"])
            tokens_seen = int(payload["tokens_seen"])
            best_val_loss = float(payload["best_val_loss"])
            train_loader.load_state_dict(payload["loader"])
            print(f"[Resume] Devam ediliyor: step={start_step}, tokens_seen={tokens_seen:,}, best_val={best_val_loss:.4f}", flush=True)
        else:
            print(f"[Resume] Checkpoint bulunamadı ({args.resume}); sıfırdan başlanıyor.", flush=True)

    model: torch.nn.Module = torch.compile(raw_model) if args.compile else raw_model

    wandb_run = None
    if args.wandb_project:
        try:
            import wandb

            wandb_run = wandb.init(project=args.wandb_project, config={"model": asdict(mcfg), "train": tcfg})
        except Exception as exc:
            print(f"[Uyarı] wandb başlatılamadı: {exc}", flush=True)

    fixed_batch = train_loader.next_batch(device) if args.overfit_single_batch else None
    tokens_per_step = batch_size * grad_accum * mcfg.max_seq_len
    peak_flops = detect_peak_flops(device)
    print(
        f"[Eğitim] batch={batch_size} x accum={grad_accum} x seq={mcfg.max_seq_len} = {tokens_per_step:,} tok/step | "
        f"max_steps={max_steps} | overfit_single_batch={args.overfit_single_batch}",
        flush=True,
    )

    model.train()
    t_log = time.perf_counter()
    toks_since_log = 0

    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, int(tcfg["warmup_steps"]), float(tcfg["learning_rate"]), float(tcfg["min_lr"]))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(grad_accum):
            x, y = fixed_batch if fixed_batch is not None else train_loader.next_batch(device)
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

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"])).item())

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        next_step = step + 1
        tokens_seen += tokens_per_step
        toks_since_log += tokens_per_step

        if next_step % log_interval == 0 or next_step == start_step + 1 or next_step == max_steps:
            dt = max(time.perf_counter() - t_log, 1e-6)
            tps = toks_since_log / dt
            mfu = raw_model.estimate_mfu(tps, peak_flops) if peak_flops else None
            mfu_str = f" | MFU %{mfu * 100:.1f}" if mfu is not None else ""
            print(
                f"step {next_step:>6}/{max_steps} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                f"gnorm {grad_norm:.2f} | {tps / 1000:.1f}K tok/s{mfu_str}",
                flush=True,
            )
            record = {
                "step": next_step,
                "tokens_seen": tokens_seen,
                "train_loss": round(accum_loss, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tokens_per_sec": round(tps, 1),
                "mfu": round(mfu, 4) if mfu is not None else None,
            }
            append_metric(log_file, record)
            if wandb_run is not None:
                wandb_run.log(record, step=next_step)
            t_log = time.perf_counter()
            toks_since_log = 0

        did_side_work = False

        if eval_interval > 0 and (next_step % eval_interval == 0 or next_step == max_steps):
            val_loss = evaluate(model, val_loader, eval_batches, device, amp_dtype)
            val_ppl = math.exp(min(val_loss, 20.0))
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
            print(
                f"  [EVAL] step {next_step} | val_loss {val_loss:.4f} | ppl {val_ppl:.2f}"
                f"{' (yeni en iyi)' if improved else ''}",
                flush=True,
            )
            append_metric(log_file, {"step": next_step, "val_loss": round(val_loss, 5), "val_ppl": round(val_ppl, 2)})
            if wandb_run is not None:
                wandb_run.log({"val_loss": val_loss, "val_ppl": val_ppl}, step=next_step)
            did_side_work = True

        sample_interval = int(tcfg.get("sample_interval", 0))
        if sample_interval > 0 and next_step % sample_interval == 0:
            txt = sample_text(raw_model, Path(tcfg["tokenizer_path"]), tcfg["sample_prompt"], device)
            if txt:
                print(f"  [ÖRNEK] {txt.replace(chr(10), ' ')[:200]}", flush=True)
            did_side_work = True

        if ckpt_interval > 0 and (next_step % ckpt_interval == 0 or next_step == max_steps):
            path = save_checkpoint(
                checkpoint_dir=ckpt_dir,
                step=next_step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
                model=model,
                optimizer=optimizer,
                loader_state=train_loader.state_dict(),
                model_config=asdict(mcfg),
                train_config=tcfg,
                scaler=scaler,
                keep_last_n=int(tcfg.get("keep_last_checkpoints", 2)),
                hf_repo_id=args.hf_repo_id,
                log_file=log_file,
            )
            print(f"  [CKPT] Kaydedildi: {path}", flush=True)
            did_side_work = True

        if did_side_work:
            # Eval / sample / HF upload süreleri bir sonraki tok/s ve MFU ölçümünü bozmasın
            t_log = time.perf_counter()
            toks_since_log = 0

    if wandb_run is not None:
        wandb_run.finish()
    print(f"\nEğitim tamamlandı! Toplam step={max_steps}, tokens_seen={tokens_seen:,}, best_val={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
