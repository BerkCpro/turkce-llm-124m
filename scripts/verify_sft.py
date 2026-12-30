"""SFT + KV-Cache + Güvenli Tool Calling Lokal Doğrulama Test Paketi.

Kontrol edilenler:
1. KV-cache matematiksel eşitliği (tam forward vs prefill + tekil decode + çoklu <result> devamı).
2. Assistant-only + `<result>...</result>` `-100` loss masking doğruluğu.
3. Güvenli AST `calc(...)` + kod enjeksiyonu engelleme + `tarih()` / `saat()`.
4. Mini SFT step: dinamik padding + `ignore_index=-100` ile loss düşüşü.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chat_format import encode_conversation, get_special_ids  # noqa: E402
from src.model import ModelConfig, TurkishGPT  # noqa: E402
from src.tools import execute_tool, safe_calc  # noqa: E402


def test_kv_cache_equivalence() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=512, max_seq_len=64, n_layer=2, d_model=64, n_head=4, d_ff=128)
    model = TurkishGPT(cfg)
    model.eval()

    full_ids = torch.randint(0, 512, (2, 18))
    with torch.no_grad():
        logits_full, _ = model(full_ids)

        # Prefill 10 token -> 4 tekil token decode -> 4 çoklu token (<result> gibi) devam!
        l0, _, kvs = model(full_ids[:, :10], use_cache=True)
        diffs = [(logits_full[:, :10] - l0).abs().max().item()]

        for pos in range(10, 14):
            lt, _, kvs = model(full_ids[:, pos : pos + 1], past_kvs=kvs, use_cache=True)
            diffs.append((logits_full[:, pos : pos + 1] - lt).abs().max().item())

        l_multi, _, kvs = model(full_ids[:, 14:18], past_kvs=kvs, use_cache=True)
        diffs.append((logits_full[:, 14:18] - l_multi).abs().max().item())

    max_diff = max(diffs)
    assert max_diff < 1e-4, f"KV-cache farkı çok büyük: {max_diff}"
    print(f"[OK] 1. KV-Cache Birebir Eşitlik (prefill + single + multi): max_diff={max_diff:.2e}")


def test_assistant_and_tool_masking() -> None:
    tok = Tokenizer.from_file(str(ROOT_DIR / "tokenizer/tokenizer.json"))
    sp = get_special_ids(tok)
    msgs = [
        {"role": "user", "content": "47 ile 89'u topla."},
        {"role": "assistant", "content": "<tool>calc(47 + 89)</tool><result>136</result>Sonuç 136."},
    ]
    ids, labels = encode_conversation(tok, msgs, max_seq_len=256)

    # `<|user|>` ve `<|system|>` tamamen -100 olmalı
    asst_idx = ids.index(sp["<|assistant|>"])
    assert all(y == -100 for y in labels[: asst_idx + 1]), "System/User/<|assistant|> maskelenmemiş!"

    # `<tool>calc(47 + 89)</tool>` AÇIK (unmasked) olmalı
    tool_start = ids.index(sp["<tool>"])
    tool_end = ids.index(sp["</tool>"])
    assert all(labels[i] == ids[i] for i in range(tool_start, tool_end + 1)), "<tool> bloğu açık olmalı!"

    # `<result>136</result>` MASKELİ (-100) olmalı
    res_start = ids.index(sp["<result>"])
    res_end = ids.index(sp["</result>"])
    assert all(labels[i] == -100 for i in range(res_start, res_end + 1)), "<result> bloğu -100 olmalı!"

    # Sonuç cevabı + kapanış `<|end|>` AÇIK olmalı
    after_res_end = ids.index(sp["<|end|>"], res_end)
    assert all(labels[i] == ids[i] for i in range(res_end + 1, after_res_end + 1)), "Cevap + <|end|> açık olmalı!"
    print(f"[OK] 2. Assistant-Only + <result> Masking: total={len(ids)}, aktif={sum(y != -100 for y in labels)}")


def test_safe_tools() -> None:
    assert safe_calc("47 + 89") == "136"
    assert safe_calc("(15 + 25) * 4") == "160"
    assert safe_calc("12 ** 2") == "144"
    assert safe_calc("10 / 4") == "2.5"
    # Güvenlik: kod enjeksiyonu, devasa üs, sıfıra bölme engellenmeli
    assert safe_calc("__import__('os').system('echo hack')").startswith("Hata")
    assert safe_calc("9999999 ** 99").startswith("Hata")
    assert safe_calc("5 / 0").startswith("Hata")
    assert execute_tool("calc(125 * 8)") == "1000"
    assert len(execute_tool("tarih()")) > 8
    assert ":" in execute_tool("saat()")
    print("[OK] 3. Güvenli AST Tool Runtime (`calc`, `tarih`, `saat`, enjeksiyon koruması)")


def test_mini_sft_step() -> None:
    torch.manual_seed(42)
    tok = Tokenizer.from_file(str(ROOT_DIR / "tokenizer/tokenizer.json"))
    cfg = ModelConfig(vocab_size=tok.get_vocab_size(), max_seq_len=128, n_layer=2, d_model=64, n_head=4, d_ff=128)
    model = TurkishGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    msgs = [
        {"role": "user", "content": "Merhaba"},
        {"role": "assistant", "content": "Merhaba! Sana nasıl yardımcı olabilirim?"},
    ]
    ids, labels = encode_conversation(tok, msgs, max_seq_len=128)
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([labels[1:]], dtype=torch.long)

    losses = []
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.4, f"Mini SFT loss düşmedi: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"[OK] 4. Mini SFT Step (`ignore_index=-100`): {losses[0]:.4f} -> {losses[-1]:.4f} (25 step)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 72)
    print("SFT + KV-CACHE + TOOL CALLING DOĞRULAMA PAKETİ")
    print("=" * 72)
    test_kv_cache_equivalence()
    test_assistant_and_tool_masking()
    test_safe_tools()
    test_mini_sft_step()
    print("\nTÜM SFT & KV-CACHE TESTLERİ GEÇTİ!")


if __name__ == "__main__":
    main()
