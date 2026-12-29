"""Gün 4 — `np.memmap` Tabanlı, Deterministik ve Kesintisiz Resume Destekli Shard DataLoader."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


class ShardDataLoader:
    """`uint16` binary shard'ları deterministik sırayla ve RAM şişirmeden okur.

    `state_dict()` / `load_state_dict()` sayesinde Colab kesintisi sonrası
    eğitim tam kaldığı `(epoch, shard_pos, token_offset)` konumundan devam eder.
    """

    def __init__(
        self,
        data_dir: Path | str,
        split: str,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
        shuffle_shards: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.shuffle_shards = shuffle_shards

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json bulunamadı: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.dtype = np.dtype(manifest["dtype"])
        self.vocab_size = int(manifest["vocab_size"])

        split_info = manifest["splits"][split]
        self.shard_paths = [self.data_dir / s["filename"] for s in split_info["shards"]]
        if not self.shard_paths:
            raise ValueError(f"{split} için shard bulunamadı: {self.data_dir}")
        self.total_tokens = int(split_info["total_tokens"])

        self.epoch = 0
        self.shard_order: list[int] = []
        self.shard_pos = 0
        self.token_offset = 0
        self._memmap: np.memmap | None = None
        self._reset_epoch(0)

    def _reset_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        order = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng = random.Random(self.seed + epoch)
            rng.shuffle(order)
        self.shard_order = order
        self.shard_pos = 0
        self.token_offset = 0
        self._open_current_shard()

    def _open_current_shard(self) -> None:
        if self._memmap is not None:
            del self._memmap
        path = self.shard_paths[self.shard_order[self.shard_pos]]
        self._memmap = np.memmap(path, dtype=self.dtype, mode="r")

    def _advance_shard(self) -> None:
        self.shard_pos += 1
        self.token_offset = 0
        if self.shard_pos >= len(self.shard_order):
            self._reset_epoch(self.epoch + 1)
        else:
            self._open_current_shard()

    def next_batch(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Şekli (batch_size, seq_len) olan `(x, y)` token tensor'larını döndürür."""
        needed = self.batch_size * self.seq_len + 1
        if self._memmap is None:
            self._open_current_shard()

        buf_parts: list[np.ndarray] = []
        collected = 0
        while collected < needed:
            assert self._memmap is not None
            avail = self._memmap.size - self.token_offset
            if avail <= 0:
                self._advance_shard()
                continue
            take = min(avail, needed - collected)
            chunk = self._memmap[self.token_offset : self.token_offset + take]
            buf_parts.append(chunk)
            self.token_offset += take
            collected += take

        flat = np.concatenate(buf_parts) if len(buf_parts) > 1 else buf_parts[0]
        # Son token bir sonraki batch'in ilk x token'ı olarak kaybolmasın diye 1 geri sarılır
        if self.token_offset > 0:
            self.token_offset -= 1

        data = torch.from_numpy(flat.astype(np.int64, copy=True))
        x = data[:-1].view(self.batch_size, self.seq_len)
        y = data[1:].view(self.batch_size, self.seq_len)

        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            x = x.pin_memory().to(device_obj, non_blocking=True)
            y = y.pin_memory().to(device_obj, non_blocking=True)
        else:
            x = x.to(device_obj)
            y = y.to(device_obj)
        return x, y

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "shard_order": list(self.shard_order),
            "shard_pos": self.shard_pos,
            "token_offset": self.token_offset,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epoch = int(state["epoch"])
        self.shard_order = [int(i) for i in state["shard_order"]]
        self.shard_pos = int(state["shard_pos"])
        self.token_offset = int(state["token_offset"])
        self._open_current_shard()
