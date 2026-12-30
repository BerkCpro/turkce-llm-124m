---
language:
- tr
license: mit
library_name: pytorch
tags:
- turkish
- llm
- transformer
- decoder-only
- pretraining
- sft
- tool-calling
- pytorch
---

# BerkLM — Türkçe 124M LLM

Sıfırdan PyTorch ile eğitilmiş, **124.28M** parametreli Türkçe decoder-only dil modeli (Pretraining + SFT + basit araç çağrısı).

## Nedir, Neden Yapıldı?
Bu model, büyük dil modellerinin (LLM) veri hazırlama, özel tokenizer eğitimi, sıfırdan pretraining, supervised fine-tuning (SFT) ve inference aşamalarını uçtan uca uygulamalı olarak öğrenmek ve gerçek donanım sınırları altında test etmek amacıyla geliştirilmiş bir eğitim/portföy projesidir.

Hazır bir modeli fine-tune etmek yerine, Türkçe eklemeli yapıya uygun özel bir BPE tokenizer'dan başlayarak model ağırlıkları rastgele başlangıçtan (`~32,768` perplexity) eğitilmiştir.

## Kısa Teknik Özet
- **Mimari:** Llama tarzı decoder-only Transformer (`12` katman, `d_model=768`, `12` head, `SwiGLU d_ff=2560`, `RMSNorm`, `RoPE`, `SDPA`, weight tying) — toplam **`124,275,456`** parametre.
- **Tokenizer:** Özel Türkçe Byte-Level BPE (`vocab_size=32,768`, `NFC` normalizasyon, tekil rakam bölme). Held-out Türkçe eval setinde **`1.748` token/kelime** (GPT-2 `3.629`'a göre %51.8 daha az token).
- **Pretraining:** `2.50B` Türkçe token (`%91.4` FineWeb-2 TR + `%8.6` Türkçe Vikipedi, tam `1.0` epoch, `4,768` step). Final validation loss **`3.4818`** (perplexity **`32.52`**).
- **SFT & Tool Calling:** `TFLai/Turkish-Alpaca`, `serhatkagans/turkish-chat-sft-v4` (`thinking=False`) ve sentetik Türkçe `<tool>calc(...)</tool>`, `<tool>tarih()`, `<tool>saat()` örnekleriyle assistant-only (`-100`) loss masking kullanılarak fine-tune edildi.

## Dosyalar
- `sft_best.pt`: SFT sonrası en iyi validation loss ağırlıkları
- `tokenizer.json`: Özel 32K Türkçe BPE tokenizer
- `model_124m.json`: Mimari konfigürasyonu

## Neler Yapabilir, Sınırları Neler?
- **İyi olduğu alanlar:** Kısa Türkçe sohbet, basit kavram açıklamaları, dört işlem / parantezli hesaplamalar (`<tool>calc(...)` ile) ve güncel tarih/saat sorguları.
- **Sınırları:** 124M parametre küçük bir ölçek olduğu için ayrıntılı olgusal sorularda, sayısal değerlerde ve gelecek/güncel olaylarda halüsinasyon üretebilir; uzun çok turlu sohbetlerde konudan sapabilir. Prodüksiyon veya kritik karar sistemleri için değil, araştırma ve eğitim amaçlıdır.

## Bağlantılar
- **Kaynak Kod & Raporlar:** https://github.com/BerkCpro/turkce-llm-124m
- **Canlı Demo (Ücretsiz HF Space):** https://huggingface.co/spaces/BerkCpro/turkce-llm-124m

## Veri Kaynakları & Lisans Notu
Pretraining verisi `HuggingFaceFW/fineweb-2` (ODC-By 1.0) ve `wikimedia/wikipedia` (CC BY-SA 4.0) Türkçe alt kümelerinden hazırlanmıştır. Geliştirme sürecinde mimari kararlar, veri/donanım doğrulamaları ve deneyler doğrudan yönetilerek AI-assisted coding araçlarından yararlanılmıştır.
