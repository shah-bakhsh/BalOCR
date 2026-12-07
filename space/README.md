---
title: BalOCR — Balochi OCR testing
emoji: 📖
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.31.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
models:
- shah-bakhsh/BalOCR
- PaddlePaddle/PaddleOCR-VL-1.6
datasets:
- shah-bakhsh/BalDataset
tags:
- balochi
- ocr
- image-to-text
startup_duration_timeout: 30m
preload_from_hub:
- shah-bakhsh/BalOCR adapter_model.safetensors,adapter_config.json 602d04257c6f288f194389f26ab2c4894f33a028
- PaddlePaddle/PaddleOCR-VL-1.6 model.safetensors,config.json,generation_config.json,preprocessor_config.json,processor_config.json,tokenizer.json,tokenizer.model,tokenizer_config.json,special_tokens_map.json,added_tokens.json,chat_template.jinja 132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd
---

# BalOCR testing Space

Upload a printed Balochi image in Arabic or Latin script and extract its visible text. A small crop is recommended on this CPU demo. The output length is bounded, and incomplete output is flagged.

**Actual model:** `shah-bakhsh/BalOCR` v3, pinned to `602d04257c6f288f194389f26ab2c4894f33a028`, using PaddleOCR-VL-1.6 base revision `132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`. The LoRA adapter continued from v2 for one full pass over all 24,608 examples, followed by comparison of both versions on 128 reserved diagnostics. Inference uses native Transformers code, FP32 and eager attention.

Arabic output still has substantial errors and can repeat text on long passages. New Latin test CER was 0.0335% on 40 synthetic crops, and earlier synthetic Latin CER was 2.63% on 24 crops. These are not real-scan accuracy claims. Arabic raw CER was 109.80%, with five capped outputs, and NFC/whitespace CER was 70.53%. **Arabic word error rate regressed from 76.48% to 107.74%.** Insertions can raise error rates above 100%. The diagnostics have unverified source-book independence, synthetic Latin images using the same font families as training, and zero native-speaker reviews. [Complete results and limitations](https://huggingface.co/shah-bakhsh/BalOCR/blob/main/README.md)

Hardware: CPU Basic; no paid GPU or provider endpoint. The shared deployment includes the exact pinned adapter files and checks their SHA-256 before loading; the SDK downloads the same pinned files when that bundle is absent. The first OCR request loads the model; requests are serialized. CPU inference may take several minutes for a long crop. The example Latin image is synthetic printed text, not a real scan. See `examples/ATTRIBUTION.md` for the CC BY 4.0 image/text credits and OFL font provenance.

The app does not add uploads or predictions to the training dataset. Gradio temporary uploads are scheduled for deletion after about 10 minutes; Hugging Face hosts and processes them.

Project code: MIT. Base model and adapter: Apache 2.0. Public example source text/images: CC BY 4.0. Fonts used to render Latin examples: SIL OFL 1.1. Individual attribution and modification notes accompany the examples. The new training CSV has user-provided training authorization and unspecified source redistribution terms; its text/images are not included in this public app or repository.

[Source code and training status](https://github.com/shah-bakhsh/BalOCR) · [Complete prepared data](https://huggingface.co/datasets/shah-bakhsh/BalDataset/tree/main/ocr/canonical)
