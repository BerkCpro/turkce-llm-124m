"""Gün 4 — Lokal CPU Doğrulama Test Paketi.

Kontrol edilenler:
1. Gerçek 124M config parametre sayısı (~124.28M) ve weight tying özdeşliği.
2. Causal mask testi: Gelecekteki token (t+1) değişince geçmiş logits (<= t) değişmemeli!
3. Gerçek `data/shards_smoke` `uint16` shard'larından `ShardDataLoader` okuması.
4. Tek batch overfit testi (küçük modelde loss'un belirgin düşmesi).
5. Kesintisiz checkpoint/resume eşitlik testi:
   4 step -> kaydet -> 4 step daha devam (A) vs step 4'ten yükleyip 4 step (B).
   Loss ve model ağırlıkları birebir aynı olmalı (loss zıplaması = 0!).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from src.data import ShardDataLoader  # noqa: E402
from src.model import ModelConfig, TurkishGPT  # noqa: E402


def test_124m_config() -> None:
    cfg = ModelConfig.from_json(ROOT_DIR / "configs/model_124m.json")
    model = TurkishGPT(cfg)
    counts = model.count_parameters()
    assert model.lm_head.weight is model.tok_emb.weight, "Weight tying aktif değil!"
    assert 123_000_000 <= counts["total"] <= 126_000_000, f"Beklenmeyen param sayısı: {counts}"
    print(
        f"[OK] 1. 124M Parametre: toplam={counts['total']:,} ({counts['total']/1e6:.2f}M) | "
        f"emb={counts['embedding']/1e6:.2f}M | non-emb={counts['non_embedding']/1e6:.2f}M"
    )
    del model


def test_causal_mask() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, max_seq_len=32, n_layer=2, d_model=64, n_head=4, d_ff=128)
    model = TurkishGPT(cfg)
    model.eval()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 256, (2, 6))  # Sadece t >= 10 token'larını değiştir

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)
    max_diff_past = (logits1[:, :10, :] - logits2[:, :10, :]).abs().max().item()
    max_diff_future = (logits1[:, 10:, :] - logits2[:, 10:, :]).abs().max().item()
    assert max_diff_past < 1e-5, f"Causal sızıntı tespit edildi! max_diff_past={max_diff_past}"
    assert max_diff_future > 1e-3, "Gelecek token değişikliği etki etmedi!"
    print(f"[OK] 2. Causal Mask: geçmiş farkı={max_diff_past:.2e} | gelecek farkı={max_diff_future:.2e}")


def test_smoke_dataloader() -> ShardDataLoader:
    data_dir = ROOT_DIR / "data/shards_smoke"
    loader = ShardDataLoader(data_dir, "train", batch_size=2, seq_len=64, seed=42, shuffle_shards=True)
    x, y = loader.next_batch("cpu")
    assert x.shape == (2, 64) and y.shape == (2, 64)
    assert torch.equal(x[:, 1:], y[:, :-1]), "Target 1 token kaydırılmış olmalı!"
    assert x.dtype == torch.long and int(x.max()) < 32768
    print(f"[OK] 3. ShardDataLoader (`data/shards_smoke`): x={tuple(x.shape)}, max_id={int(x.max())}")
    return loader


def test_overfit_single_batch() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=512, max_seq_len=32, n_layer=2, d_model=64, n_head=4, d_ff=128)
    model = TurkishGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 512, (4, 32))
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.25, f"Overfit başarısız: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"[OK] 4. Tek Batch Overfit: {losses[0]:.4f} -> {losses[-1]:.4f} (30 step)")


def test_exact_checkpoint_resume() -> None:
    data_dir = ROOT_DIR / "data/shards_smoke"
    tmp_dir = Path(tempfile.mkdtemp(prefix="ckpt_test_"))
    try:
        cfg = ModelConfig(vocab_size=32768, max_seq_len=32, n_layer=2, d_model=64, n_head=4, d_ff=128)
        torch.manual_seed(123)
        model_a = TurkishGPT(cfg)
        opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3, betas=(0.9, 0.95))
        loader_a = ShardDataLoader(data_dir, "train", batch_size=2, seq_len=32, seed=42)

        # İlk 4 step
        for _ in range(4):
            x, y = loader_a.next_batch("cpu")
            opt_a.zero_grad(set_to_none=True)
            _, loss = model_a(x, y)
            loss.backward()
            opt_a.step()

        ckpt_path = save_checkpoint(
            checkpoint_dir=tmp_dir,
            step=4,
            tokens_seen=4 * 64,
            best_val_loss=99.0,
            model=model_a,
            optimizer=opt_a,
            loader_state=loader_a.state_dict(),
            model_config=asdict(cfg),
            train_config={"lr": 1e-3},
        )

        # Kesintisiz devam (A): step 4..7
        losses_a = []
        for _ in range(4):
            x, y = loader_a.next_batch("cpu")
            opt_a.zero_grad(set_to_none=True)
            _, loss = model_a(x, y)
            loss.backward()
            opt_a.step()
            losses_a.append(float(loss.item()))

        # Resume edilen koşu (B): sıfırdan oluştur -> yükle -> step 4..7
        torch.manual_seed(999)
        model_b = TurkishGPT(cfg)
        opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3, betas=(0.9, 0.95))
        loader_b = ShardDataLoader(data_dir, "train", batch_size=2, seq_len=32, seed=0)
        payload = load_checkpoint(ckpt_path, model_b, opt_b, device="cpu", restore_rng=True)
        loader_b.load_state_dict(payload["loader"])

        losses_b = []
        for _ in range(4):
            x, y = loader_b.next_batch("cpu")
            opt_b.zero_grad(set_to_none=True)
            _, loss = model_b(x, y)
            loss.backward()
            opt_b.step()
            losses_b.append(float(loss.item()))

        max_loss_diff = max(abs(a - b) for a, b in zip(losses_a, losses_b))
        max_weight_diff = max(
            (pa - pb).abs().max().item() for pa, pb in zip(model_a.parameters(), model_b.parameters())
        )
        assert max_loss_diff < 1e-6, f"Resume loss farkı: {max_loss_diff}"
        assert max_weight_diff < 1e-6, f"Resume ağırlık farkı: {max_weight_diff}"
        print(
            f"[OK] 5. Birebir Checkpoint Resume: max_loss_diff={max_loss_diff:.2e} | "
            f"max_weight_diff={max_weight_diff:.2e} | loss[4..7]={[round(v, 3) for v in losses_b]}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 72)
    print("GÜN 4 — LOKAL DOĞRULAMA TEST PAKETİ")
    print("=" * 72)
    test_124m_config()
    test_causal_mask()
    test_smoke_dataloader()
    test_overfit_single_batch()
    test_exact_checkpoint_resume()
    print("\nTÜM GÜN 4 TESTLERİ GEÇTİ!")


if __name__ == "__main__":
    main()
