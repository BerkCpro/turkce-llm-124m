# Türkçe 124M LLM — Proje Çalışma Kuralları

## Çalışma Modu: Mimar + Review Modu
- **Kodu ajan yazar** (syntax ve boilerplate ile vakit kaybetmeden).
- **Her kritik parçadan önce** 3–4 satırda *ne yapıyoruz, neden?* mantığı paylaşılır.
- **Her kritik çalışma sonrasında** mülakatta sorulabilecek 2–3 anahtar karar / satır özetlenir (istenirse bölüm sonunda 1–2 kısa *why / trade-off* sorusu sorulur).
- Açıklamalar **Türkçe**, teknik terimler **İngilizce** tutulur.
- Notlar, kararlar ve kilometre taşları `d:\obsidianvault\BerkVault\Projeler\AI\124M Turkce LLM Pretraining + SFT.md` dosyasında; kod ve bağımlılıklar burada (`D:\projeler\turkce-llm-124m`) tutulur.

## Güncel Durum (2026-12-29)
- **Seçilen veri karışımı (~2.5B–3.5B token hedef):**
  - `%88` `HuggingFaceFW/fineweb-2` (`tur_Latn`)
  - `%12` `wikimedia/wikipedia` (`20231101.tr`)
- **Tamamlanan (Gün 1 — veri testi + filtre düzeltmeleri):**
  - `configs/data_config.json`, `scripts/test_data_stream.py`, `README.md`, `requirements.txt`, `.gitignore` oluşturuldu.
  - FineWeb-2 tek `\n` paragraf dedup (`204 → 1,881` paragraf, `%0.00 → %0.74` tekrar) ve Vikipedi `filter_disambiguation` regex'i (`wiki_disambiguation: 3`, false-positive yok) düzeltilip doğrulandı (`fineweb2_tr` 200/200, `wikipedia_tr` 186/200).
- **Tamamlanan (Gün 2 — Custom Türkçe BPE Tokenizer):**
  - `configs/tokenizer_config.json`, `scripts/train_tokenizer.py`, `tokenizer/tokenizer.json`, `reports/day2_tokenizer_benchmark.json` oluşturuldu.
  - `100 MB` (%88 FineWeb-2 + %12 Vikipedi, 22,358 doc) önbellekli veri üzerinde `vocab_size=32,768` Byte-Level BPE (`NFC` + Türkçe dostu Unicode regex + tekil rakam bölme + 12 özel token) 29.9s'de eğitildi.
  - Held-out eval (`600` doc, `656K` kelime): `custom_tr_bpe_32k` **1.748 tok/kelime** (`4.318 char/tok`, `585.8 kelime/1024 ctx`) vs `gpt2` 3.629 (`+51.8%`), `cl100k_base` 2.881, `o200k_base` 2.192.
  - Doğrulama: 12 özel token atomik (`0..11`), `<tool>` round-trip `True`, doküman round-trip `0/50` hata, `NFD == NFC` `True`.
  - Ortam notu: `$env:PYTHONNOUSERSITE="1"` ile `AppData\Roaming` `NumPy 2.5.5` çakışması temizce aşılıyor (`numpy 1.26.4`).
- **Tamamlanan (Gün 3 iskelet + smoke test — `uint16` Binary Shard Pipeline):**
  - `configs/shard_config.json`, `scripts/build_shards.py` (doküman bazlı deficit round-robin 88/12 karıştırma, `<|eos|>` ID `2` packing, Rust `encode_batch`, `np.memmap` doğrulama, `manifest.json`) ve `scripts/upload_to_hf.py` oluşturuldu.
  - Smoke test (`--smoke-test`: 5M train + 0.5M val) **57.5s** (`95.6K tok/s`) sürede geçti: Val `%87.7 / %12.3`, Train `%88.0 / %12.0`, `max_token_id=32,767`, `np.memmap ok=True` (`3/3` dosya).
  - Ortam: `D:` sürücüsünde **251.6 GB** boş; `HF_TOKEN` henüz ayarlı değil.
- **Tamamlanan (Gün 4 — 124M Model + Eğitim Döngüsü + Resume):**
  - `configs/model_124m.json`, `configs/pretrain_124m.json`, `src/model.py`, `src/data.py`, `src/checkpoint.py`, `scripts/train.py`, `scripts/verify_day4.py` oluşturuldu.
  - Mimari: **`124,275,456` (`124.28M`) parametre** (`12L / d=768 / 12H / SwiGLU d_ff=2560 / vocab=32,768 / tied embeddings`: `25.17M` emb + **`99.11M` non-emb**), `RMSNorm` (`fp32`), `RoPE`, `SDPA` (FlashAttention backend), `AdamW` 2D weight decay split, cosine LR + warmup, atomik checkpoint (`model + optimizer + scaler + loader + RNG`).
  - Doğrulama (`verify_day4.py` + gerçek 124M CLI smoke): Causal mask `0.00e+00`, tek batch overfit `6.26 → 1.07`, **birebir resume farkı `max_loss_diff=0.00e+00`, `max_weight_diff=0.00e+00`**, başlangıç loss `10.61` (`ln(32768)=10.40`).
- **Sıradaki adımlar:**
  1. **Colab CPU (0 CCU):** Tam 3B token (`~6.0 GB` `uint16`, 30 train + 1 val shard) üret ve HF Hub private repo'ya yükle (istenirse tek tık Colab notebook'u hazırlanabilir).
  2. **Gün 5 (Colab T4 debug run):** 100–500 step, tek batch overfit + bilerek kesip `--resume auto` testi + `tok/s` / MFU ölçümü.
  3. **Final Pretraining (Colab A100):** `524K tok/step × 6000 ≈ 3.15B token` (`--compile --resume auto --hf-repo-id ...`).
  4. **SFT + (opsiyonel) Minimal Tool Calling (`<tool>calc(...)</tool>`).**
