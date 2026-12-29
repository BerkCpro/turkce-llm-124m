# Türkçe 124M LLM (GPT-2 Small Ölçeği · Pretraining + SFT)

Sıfırdan Türkçe decoder-only Transformer (Llama tarzı: `RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`), custom Türkçe BPE tokenizer ve SFT pipeline'ı.

> Not: Proje planı, kararlar ve günlük notlar `BerkVault` içindeki proje notunda tutulur; kod ve bağımlılıklar burada yaşar.

## Veri Karışımı (Gün 1)
Hedef toplam: **~2.5B–3.5B Türkçe token** (Chinchilla optimal ~2.5B, 124M parametre için).

| Kaynak | Hugging Face Dataset | Config | Hedef Oran | Rol |
| --- | --- | --- | --- | --- |
| FineWeb-2 (TR) | `HuggingFaceFW/fineweb-2` | `tur_Latn` | **%85–90** | Geniş, filtrelenmiş ve deduplicate edilmiş Türkçe web omurgası |
| Türkçe Vikipedi | `wikimedia/wikipedia` | `20231101.tr` | **%10–15** | Düzgün cümle yapısı ve olgusal dil katkısı |

## Tokenizer Verimliliği (Gün 2 — Custom Türkçe BPE vs Baselines)
`100 MB` temiz (%88 FineWeb-2 + %12 Vikipedi) metin üzerinde eğitilen `vocab_size=32,768` Byte-Level BPE tokenizer, sızıntısız (held-out) `600` doküman (`656K` kelime) üzerinde test edildi:

| Tokenizer | Vocab | Tok/Kelime | Char/Tok | Kelime / 1024 ctx | vs GPT-2 | Emb (`d=768`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `custom_tr_bpe_32k` | **32,768** | **1.748** | **4.318** | **585.8** | **+51.8%** | **25.17M** |
| `gpt2_r50k_base` | 50,257 | 3.629 | 2.079 | 282.1 | +0.0% | 38.60M |
| `gpt4_cl100k_base` | 100,277 | 2.881 | 2.619 | 355.4 | +20.6% | 77.01M |
| `gpt4o_o200k_base` | 200,019 | 2.192 | 3.443 | 467.1 | +39.6% | 153.61M |

- Normalizer: `NFC` | Pre-tokenizer: Türkçe dostu Unicode regex (`'d/'s/'m` bölünme hatası yok) + tekil rakam bölme (` ?\p{N}`).
- Doğrulama: `12` atomik özel token (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, chat ve `<tool>/<result>`), `0/50` doküman round-trip hatası, `NFD == NFC`.

## Dizin Yapısı
- `configs/data_config.json`: Veri kaynakları, oranlar ve temizlik eşikleri
- `configs/tokenizer_config.json`: Custom Türkçe BPE tokenizer ayarları
- `configs/shard_config.json`: Gün 3 binary `uint16` shard ve val/train ayarları
- `configs/model_124m.json`: **124.28M** Llama tarzı mimari (`12L / 768H / 12A / SwiGLU 2560 / tied`)
- `configs/pretrain_124m.json`: Pretraining hiperparametreleri (`524K tok/step × 6000 ≈ 3.15B token`)
- `src/model.py`: `RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`, `TurkishGPT` (~124.28M)
- `src/data.py`: `np.memmap` tabanlı, kesintisiz resume destekli `ShardDataLoader`
- `src/checkpoint.py`: Atomik checkpoint/resume (`model + optimizer + scaler + loader + RNG`) + opsiyonel HF push
- `scripts/test_data_stream.py`: Gün 1 streaming + temizlik + deduplication testi
- `scripts/train_tokenizer.py`: Gün 2 önbellekli BPE tokenizer eğitimi ve benchmark
- `scripts/build_shards.py`: Gün 3 weighted interleaved `uint16` `.bin` shard üretici + `np.memmap` doğrulama
- `scripts/upload_to_hf.py`: Tokenizer, config ve `.bin` shard'ları HF Hub private repo'ya yükler
- `scripts/train.py`: Pretraining döngüsü (`bf16`/`fp16`/`cpu`, cosine LR, grad clip, eval, `--resume auto`)
- `scripts/verify_day4.py`: Causal mask, 124M parametre, dataloader, overfit ve birebir resume testi
- `reports/day2_tokenizer_benchmark.json`: Tokenizer karşılaştırma raporu (git-tracked)
- `tokenizer/tokenizer.json`: (`.gitignore`) Eğitilmiş custom Türkçe BPE tokenizer
- `data/`, `checkpoints/`, `runs/`: (`.gitignore`) Veri, shard, checkpoint ve loglar

## Hızlı Çalıştırma
```powershell
# Not: Lokal Anaconda + Roaming NumPy çakışmasını önlemek için:
$env:PYTHONNOUSERSITE="1"

# Gün 1 — Streaming & temizlik testi
python scripts/test_data_stream.py --limit 200

# Gün 2 — Custom Türkçe BPE tokenizer eğitimi & GPT-2 karşılaştırması
python -u scripts/train_tokenizer.py --target-mb 100 --eval-docs 300

# Gün 3 — Smoke test (5M train + 0.5M val uint16 shard)
python -u scripts/build_shards.py --smoke-test

# Gün 3 — Tam 3B token üretim (lokal veya Colab CPU'da 0 CCU) + HF Hub yükleme
python -u scripts/build_shards.py
$env:HF_TOKEN="hf_..."
python scripts/upload_to_hf.py --repo-id KULLANICI/turkce-llm-124m-data

# Gün 4 — Lokal doğrulama test paketi (causal mask, 124M, overfit, birebir resume)
python -u scripts/verify_day4.py

# Gün 5 — Colab T4 debug run (tek batch overfit testi)
python -u scripts/train.py --data-dir data/shards --dtype fp16 --batch-size 8 --grad-accum 1 --max-steps 100 --overfit-single-batch

# Final pretraining (Colab A100)
python -u scripts/train.py --config configs/pretrain_124m.json --compile --resume auto --hf-repo-id KULLANICI/turkce-llm-124m-ckpt
```
Varsayılan olarak streaming ile çalışır, diskte gereksiz büyük veri indirmez.
