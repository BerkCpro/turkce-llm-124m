# Türkçe 124M LLM

Sıfırdan geliştirilmiş Türkçe decoder-only Transformer (~124.28M parametre, GPT-2 Small ölçeğinde modern Llama tarzı mimari: `RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`), özel Türkçe Byte-Level BPE tokenizer (`vocab_size=32,768`), binary `uint16` shard pipeline'ı ve kesintisiz resume destekli pretraining altyapısı.

## Mimari Özeti
- **Parametre sayısı:** `124,275,456` (`25.17M` tied embedding + `99.11M` Transformer katmanı)
- **Yapı:** `12` katman, `d_model=768`, `12` head (`head_dim=64`), `SwiGLU d_ff=2560`, `max_seq_len=1024`
- **Bileşenler:** `RMSNorm` (`float32` hesaplama), `RoPE`, `Causal Self-Attention` (`PyTorch SDPA` / FlashAttention backend), `weight tying`, bias'sız lineer katmanlar
- **Karşılaştırma notu:** GPT-2 Small (`50,257` vocab) aynı toplam bütçede `38.60M` parametreyi embedding'e harcarken, `32,768` vocab ile **+13.43M daha fazla parametre** Transformer katmanlarına ayrılır.

## Veri Karışımı
Hedef toplam: **~3B Türkçe token** (Chinchilla optimal ~2.5B, 124M parametre için).

| Kaynak | Hugging Face Dataset | Config | Hedef Oran | Rol |
| --- | --- | --- | --- | --- |
| FineWeb-2 (TR) | `HuggingFaceFW/fineweb-2` | `tur_Latn` | **%88** | Geniş, filtrelenmiş Türkçe web korpusu |
| Türkçe Vikipedi | `wikimedia/wikipedia` | `20231101.tr` | **%12** | Düzenli anlatım ve olgusal dil katkısı |

- Unicode `NFC` normalizasyonu, düşük harf/Latin oranı filtreleri, satır bazlı tekrar tespiti, Vikipedi anlam ayrımı (disambiguation) filtresi ve kaynak bazlı SHA-256 exact deduplication uygulanır.
- Tokenize edilmiş veri `<|eos|>` ile paketlenip `uint16` `.bin` shard'lara yazılır (`3B token ≈ 6.0 GB`, `np.memmap` ile okunur).

## Custom Türkçe BPE Tokenizer
`100 MB` temiz (%88 FineWeb-2 + %12 Vikipedi, `22,358` doküman) korpus üzerinde eğitilen `vocab_size=32,768` Byte-Level BPE tokenizer, sızıntısız held-out `600` doküman (`656K` kelime) üzerinde karşılaştırıldı ([rapor](reports/day2_tokenizer_benchmark.json)):

| Tokenizer | Vocab | Tok/Kelime | Char/Tok | Kelime / 1024 ctx | vs GPT-2 | Emb (`d=768`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `custom_tr_bpe_32k` | **32,768** | **1.748** | **4.318** | **585.8** | **+51.8%** | **25.17M** |
| `gpt2_r50k_base` | 50,257 | 3.629 | 2.079 | 282.1 | +0.0% | 38.60M |
| `gpt4_cl100k_base` | 100,277 | 2.881 | 2.619 | 355.4 | +20.6% | 77.01M |
| `gpt4o_o200k_base` | 200,019 | 2.192 | 3.443 | 467.1 | +39.6% | 153.61M |

- **Normalizer:** `NFC` (`NFD == NFC` doğrulandı)
- **Pre-tokenizer:** İngilizce `'s/'d/'m` kısaltma regex'inin Türkçede yol açtığı `"İstanbul'daki" → ["İstanbul", "'d", "aki"]` kırılmasını gideren Unicode regex + tekil rakam bölme (` ?\p{N}`)
- **Özel token'lar:** `12` atomik token (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, chat şablonu ve `<tool>` / `<result>` etiketleri)
- **Doğrulama:** `0/50` doküman round-trip hatası, `<tool>` round-trip başarılı

## Dizin Yapısı
- `configs/`: Model, eğitim, veri, tokenizer ve shard konfigürasyonları
- `src/`: `TurkishGPT` (`model.py`), resumable `ShardDataLoader` (`data.py`), atomik checkpoint yönetimi (`checkpoint.py`)
- `scripts/`: Veri testi, tokenizer eğitimi, `uint16` shard üretimi, HF Hub yükleme, pretraining ve doğrulama scriptleri
- `notebooks/`: Colab CPU shard üretimi (`01_build_shards_cpu.ipynb`) ve T4 debug / A100 pretraining (`02_pretrain_colab.ipynb`)
- `tokenizer/tokenizer.json`: Eğitilmiş custom Türkçe BPE tokenizer
- `reports/`: Tokenizer benchmark çıktıları

## Kurulum & Kullanım
```bash
pip install -r requirements.txt
```

```bash
# 1. Veri streaming ve temizlik testi
python scripts/test_data_stream.py --limit 200

# 2. (İsteğe bağlı) Tokenizer'ı yeniden eğit / eval et
python -u scripts/train_tokenizer.py --target-mb 100 --eval-docs 300

# 3. Binary uint16 shard üretimi (smoke test veya tam koşu)
python -u scripts/build_shards.py --smoke-test
python -u scripts/build_shards.py

# 4. HF Hub dataset yükleme
export HF_TOKEN="hf_..."
python scripts/upload_to_hf.py --repo-id KULLANICI/turkce-llm-124m-data

# 5. Model, dataloader, causal mask ve birebir checkpoint/resume doğrulaması
python -u scripts/verify_day4.py

# 6. Pretraining (Colab T4 debug / tek batch overfit)
python -u scripts/train.py --data-dir data/shards --dtype fp16 --batch-size 8 --grad-accum 1 --max-steps 100 --overfit-single-batch

# 7. Final pretraining (A100 / bf16 / torch.compile / otomatik resume)
python -u scripts/train.py --config configs/pretrain_124m.json --compile --resume auto --hf-repo-id KULLANICI/turkce-llm-124m-ckpt
```
*(Windows ortamında global/user site-packages NumPy çakışması varsa komutlardan önce `$env:PYTHONNOUSERSITE="1"` ayarlanabilir.)*

## Eğitim & Doğrulama Pipeline'ı
- **Optimizer & Schedule:** `AdamW` (2D matrislerde weight decay, 1D `RMSNorm` parametrelerinde `0.0`), lineer warmup + cosine decay (`6e-4 → 6e-5`), gradient clipping (`1.0`).
- **Hassasiyet:** Donanıma göre `bf16` (A100/L4), `fp16 + GradScaler` (T4) veya `fp32` (CPU).
- **Atomik Checkpoint / Resume:** `model`, `optimizer`, `scaler`, `step`, `tokens_seen`, `best_val_loss`, dataloader konumu (`epoch/shard/offset`) ve RNG durumu `tmp → replace` ile kaydedilir. Yerel doğrulamada resume sonrası `max_loss_diff = 0.00e+00`, `max_weight_diff = 0.00e+00` elde edildi.
- **Sıradaki aşamalar:** Tam 3B token shard üretimi, A100 pretraining, validation loss/perplexity raporlaması, SFT (assistant-only loss masking) ve opsiyonel minimal tool calling (`<tool>calc(...)</tool>`).
