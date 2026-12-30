# Türkçe 124M LLM (Pretraining + SFT + Tool Calling)

**Canlı Demo:** [Hugging Face Space (Ücretsiz ZeroGPU)](https://huggingface.co/spaces/BerkCpro/turkce-llm-124m) · **Model Ağırlıkları:** [Hugging Face Model](https://huggingface.co/BerkCpro/turkce-llm-124m)

Sıfırdan geliştirilmiş Türkçe decoder-only Transformer (**124.28M** parametre, modern Llama tarzı mimari: `RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`, `KV-cache`), özel Türkçe Byte-Level BPE tokenizer (`vocab_size=32,768`), `2.50B` token binary `uint16` shard pipeline'ı, kesintisiz çapraz-GPU pretraining, assistant-only loss masking'li SFT ve güvenli AST tabanlı minimal tool calling (`calc`, `tarih`, `saat`).

## Öne Çıkan Sonuçlar
- **Pretraining (tam `1.000` epoch):** `4,768` step · `2,499,805,184` (`2.50B`) Türkçe token · Final `best_val_loss = 3.4818` → **Validation Perplexity = `32.52`** (`~1.163 BPC`, başlangıç `~32,768`'den **>1,000× düşüş**)
- **Tokenizer Verimliliği (held-out `600` doküman, `656K` kelime):** **`1.748` tok/kelime** (`4.318` char/tok) vs GPT-2 `3.629` (**+%51.8 daha az token**, 1024 context'e **2.08×** daha fazla Türkçe kelime)
- **GPU Verimliliği (A100-80GB, `bf16` + `SDPA` + `torch.compile` + `fused AdamW`):** **`202.3K tok/s` · `%55.7 MFU`**
- **SFT + Minimal Tool Calling:** Sabit test setindeki `5/5` aritmetik (`calc`) ve `tarih()` çağrısında `%100` doğruluk, normal sohbet sorularında sıfır yanlış tetikleme

---

## Mimari Özeti (`124,275,456` Parametre)
- **Bütçe dağılımı:** `25.17M` tied embedding (`32,768 × 768`) + **`99.11M` Transformer katmanı** (`12` katman, `d_model=768`, `12` head / `head_dim=64`, `SwiGLU d_ff=2560`, `max_seq_len=1024`)
- **Modern bileşenler:** `RMSNorm` (`float32` kararlılık), `RoPE`, `SwiGLU`, `PyTorch SDPA` (FlashAttention backend), `KV-cache` (`max_diff = 3.58e-07` doğrulandı), weight tying, bias'sız lineer katmanlar
- **GPT-2 Small karşılaştırması:** GPT-2 Small (`50,257` vocab) aynı `124M` bütçede `38.60M` parametreyi embedding'e harcarken, `32,768` custom Türkçe vocab sayesinde **+13.43M daha fazla parametre** Transformer katmanlarına ayrılır.

---

## Custom Türkçe BPE Tokenizer ([rapor](reports/day2_tokenizer_benchmark.json))
`100 MB` temiz (%88 FineWeb-2 + %12 Vikipedi, `22,358` doküman) üzerinde eğitilen Byte-Level BPE tokenizer (`NFC` normalizer, İngilizce `'d/'s/'m` bölünme hatasını gideren Türkçe Unicode regex, tekil rakam bölme ` ?\p{N}`, `12` atomik özel token):

| Tokenizer | Vocab | Tok/Kelime | Char/Tok | Kelime / 1024 ctx | vs GPT-2 | Emb (`d=768`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`custom_tr_bpe_32k`** | **32,768** | **1.748** | **4.318** | **585.8** | **+51.8%** | **25.17M** |
| `gpt2_r50k_base` | 50,257 | 3.629 | 2.079 | 282.1 | +0.0% | 38.60M |
| `gpt4_cl100k_base` | 100,277 | 2.881 | 2.619 | 355.4 | +20.6% | 77.01M |
| `gpt4o_o200k_base` | 200,019 | 2.192 | 3.443 | 467.1 | +39.6% | 153.61M |

---

## Veri Pipeline & Lisanslar (`2.51B` Token → `4.68 GB` `uint16`)
| Kaynak | Dataset | Lisans | Final Train Oranı | Temizlik Özeti |
| --- | --- | --- | ---: | --- |
| FineWeb-2 (TR) | `HuggingFaceFW/fineweb-2` (`tur_Latn`) | ODC-By 1.0 | **%91.4** (`2.29B`) | `3,625,152` → `3,623,936` temiz doküman |
| Türkçe Vikipedi | `wikimedia/wikipedia` (`20231101.tr`) | CC BY-SA 4.0 | **%8.6** (`214M`) | `534,988` → `365,187` temiz madde (`2,683` anlam ayrımı elendi) |

- **Val (`val_0000.bin`):** `10,000,000` token (`%88.0` FineWeb-2 / `%12.0` Vikipedi), doküman sınırında sızıntısız ayrım.
- **Sistem optimizasyonu:** Colab 2-vCPU streaming (`112K tok/s`) darboğazı profil edilip C-seviyesi regex + `blake2b` 8-byte dedup + lokal direct parquet (`PyArrow`, `RAYON_NUM_THREADS=8`) yapısına geçildi → **`449.1K tok/s` (4× hızlanma)**, `26/26` `uint16` shard `np.memmap ok=True`.

---

## Pretraining & Sistem Performansı
- **Hiperparametreler:** Efektif batch `524,288 tok/step`, `AdamW` (2D weight decay `0.1`, 1D `RMSNorm` `0.0`), linear warmup (`200` step) + cosine decay (`6e-4 → 6e-5`), grad clip `1.0`.
- **Atomik Resume Doğrulaması:** Yerel testte `max_loss_diff = 0.00e+00`, `max_weight_diff = 0.00e+00`; canlı eğitimde `L4 → A100-40GB → A100-80GB → A100-40GB` çapraz-GPU geçişlerinde sıfır loss zıplaması.

| Donanım | Ayar | Hız (`tok/s`) | MFU | Not |
| --- | --- | ---: | ---: | --- |
| Tesla T4 (15GB) | `bf16` (emulated) | `2.5K` | `%3.3` | `sm_75` emülasyon darboğazı tespit edilip `sm < 8 → fp16` düzeltildi |
| NVIDIA L4 (24GB) | `bf16`, `bs=16`, `--compile` | `37.7K` | `%26.8` | `300 GB/s` bellek bant genişliği sınırı |
| NVIDIA A100-40GB | `bf16`, `bs=32`, `--compile` | `184.7K` | `%50.8` | `L4 → A100` canlı resume (`4.4323 → 4.4336`) |
| **NVIDIA A100-80GB** | **`bf16`, `bs=64`, `--compile`** | **`202.3K`** | **`%55.7`** | Tepe verimlilik |

### Pretraining Boyunca Türkçe Gelişimi (Prompt: *"Türkiye'nin başkenti"*)
- **Step 500** (`loss 4.43`): *"Türkiye'nin başkenti Belgihha'nın ilk büyük kenti olan Rex Lalehra..."* *(ek/gramer var, isimler uydurma)*
- **Step 1000** (`val_loss 4.08`, `ppl 59.2`): *"Türkiye'nin başkenti Ankara'ya 1991 yılında Türk Devletleri'nin..."* *(Ankara öğrenildi, hafif tekrar)*
- **Step 2500** (`loss 3.58`): *"Türkiye'nin başkenti Ankara'da, Cumhurbaşkanlığı Devlet Başkan Yardımcılığı'nda yer alan bakanlığa karşı yürütmeyi durdurdu..."*
- **Step 4500** (`loss 3.24`): *"Türkiye'nin başkenti Ankara'da, 24 Haziran'da yapılacak Genel Seçimler için Türkiye genelinde yoğun bir katılım bekleniyor..."*

---

## SFT + Minimal Tool Calling & Evaluation
- **Veri:** `TFLai/Turkish-Alpaca` + `serhatkagans/turkish-chat-sft-v4` (`thinking=False, tools=None`) + temel Türkçe sohbet çekirdeği + `2,500` sentetik Türkçe `<tool>calc(...)</tool>` / `tarih()` / `saat()` örneği.
- **Masking:** Yalnızca asistan cevabı, `<tool>...</tool>` çağrısı ve `<|end|>` token'ından loss hesaplanır; `<|system|>`, `<|user|>` ve runtime tarafından enjekte edilen `<result>...</result>` aralığı `-100` ile maskelenir.

### Base vs SFT v2 (`BerkLM` + Tool Calling) Karşılaştırması
| Kategori | Soru | Base Model (Tamamlama) | SFT v2 (`BerkLM` + Tool Calling) |
| --- | --- | --- | --- |
| Selamlaşma | `Merhaba, nasılsın?` | Döviz piyasası haber devamı | `Merhaba! Sana nasıl yardımcı olabilirim?` |
| Kimlik | `Sen kimsin ve neler yapabilirsin?` | Röportaj metni devamı | `Ben BerkLM — sıfırdan Türkçe verilerle eğitilmiş 124 milyon parametreli bir Türkçe dil modeliyim.` |
| Bilgi | `Türkiye'nin başkenti neresidir?` | `Ankara, 1974 yılında kurulmuştur...` | `Türkiye'nin başkenti Ankara'dır.` |
| Bilgi | `Cumhuriyet ne zaman ilan edildi?` | `19 Mayıs 2021 Cumartesi...` | `Türkiye Cumhuriyeti 1923'te ilan edildi.` |
| Açıklama | `Yapay zekâ nedir? Kısaca açıkla.` | `Dijital pazarlama stratejinizi...` | `Yapay zekâ (YZ), bilgisayarların insan benzeri düşünebilen ve hareket edebilen bilgisayarlara denir.` |
| Tool: Toplama | `47 ile 89'u topla.` | `102-58, 132-69...` | `calc(47 + 89)` → `136` → `Cevap 136.` |
| Tool: Çarpma | `125 çarpı 8 kaç eder?` | `5.6 milyon dolar yatırım...` | `calc(125 * 8)` → `1000` → `İşlemin sonucu 1000.` |
| Tool: Karmaşık | `(15 + 25) * 4 işleminin sonucu kaçtır?` | `15 -30 = 3600...` | `calc((15 + 25) * 4)` → `160` → `Cevap 160.` |
| Tool: 4-Sayılı | `(18 * 10) + 76 / 19` | `3- İşverenin...` | `calc((18 * 10) + 76 / 19)` → `184` → `Sonuç 184.` |
| Tool: Tarih | `Bugünün tarihi nedir?` | `1915'te İngiltere'de...` | `tarih()` → `30 Aralık 2026, Çarşamba` → `Bugün 30 Aralık 2026, Çarşamba.` |

### Dürüst Başarısızlık Analizi & Sınırlılıklar (124M Ölçeği)
- **Kısmi olgusal hata:** *"Su kaç derecede kaynar ve donar?"* sorusunda `sft_v2` kaynamayı doğru (`100°C`) veriyor ancak donma sıcaklığını hâlâ yanlış üretebiliyor.
- **Zamansal halüsinasyon:** *"2040 Dünya Kupası'nı hangi ülke kazandı?"* gibi gelecek tarihli sorularda model bilmediğini söylemek yerine ülke listesi uydurabiliyor.
- **Çok turlu sohbet sınırı:** Demo arayüzünde varsayılan olarak her soru bağımsız (tek turlu) gönderilir; çok turlu bağlam ayarlardan açılabilir.

---

## Dizin Yapısı & Kullanım
- `configs/`: Model, pretraining, SFT, veri, tokenizer ve shard konfigürasyonları
- `src/`: `model.py` (`TurkishGPT` + `KV-cache`), `data.py`, `checkpoint.py`, `chat_format.py`, `tools.py` (güvenli AST), `inference.py`
- `scripts/`: Veri temizleme, tokenizer, `uint16` shard üretimi (`build_shards_fast.py`), pretraining (`train.py`), SFT (`prepare_sft_data.py`, `train_sft.py`), değerlendirme (`eval_compare.py`), doğrulama (`verify_day4.py`, `verify_sft.py`) ve HF Spaces deploy (`deploy_space.py`)
- `notebooks/`: Colab uçtan uca notebook'lar (`01_build_shards_cpu.ipynb`, `02_pretrain_colab.ipynb`, `03_sft_colab.ipynb`)
- `app.py`: Ücretsiz HF Spaces Gradio canlı sohbet & tool calling demosu

```bash
pip install -r requirements.txt
python -u scripts/verify_day4.py
python -u scripts/verify_sft.py
```

## Geliştirme Yaklaşımı
Bu proje, mimari kararlar, veri/tokenizer tasarımı, donanım darboğaz teşhisleri ve deney doğrulamaları doğrudan yönetilerek **AI-assisted coding** desteğiyle geliştirilmiştir. Tüm sayısal metrikler (tokenizer fertility, shard doğrulama, MFU/throughput, `val_loss`/`perplexity`, KV-cache eşitliği ve Base vs SFT çıktıları) gerçek koşularda bizzat ölçülüp doğrulanmıştır.
