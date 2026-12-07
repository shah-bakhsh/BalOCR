# BalOCR

Balochi printed-text OCR in Arabic and Latin scripts. This project prepares real image/transcription pairs, adds explicitly synthetic printed Latin images, and adapts a pretrained vision model. It is a research development release; it does not promise perfect OCR or native-speaker certification.

The [BalOCR testing tab on Hugging Face](https://huggingface.co/spaces/shah-bakhsh/balcorpus-balochi-demo) runs the completed BalOCR v3 LoRA adapter on CPU. It accepts printed Arabic and Latin crops and has an example of each script. The Space app and deployment recipes are in `space/`.

## Current experiment status

**V3 continuation training and evaluation completed.** Starting from the completed v2 adapter, one additional pass processed all **24,608 training pairs** through **6,152 optimizer updates**. This includes 10,205 real Arabic pairs and 14,403 synthetic Latin pairs: 13,565 new Latin training images plus all 11,043 v2 replay examples. Training took 135.8 hours on four CPU threads, with 139.7 hours including evaluation. Both v2 and v3 were evaluated on the same 128 diagnostics. The [published adapter](https://huggingface.co/shah-bakhsh/BalOCR/tree/v3-latin-complete) is pinned by immutable revision in the Space.

| Diagnostics | v2 raw CER | v3 raw CER | v2 WER | v3 WER |
|---|---:|---:|---:|---:|
| New Latin validation, 40 synthetic crops | 0.2356% | 0.0353% | 1.31% | 0.19% |
| New Latin test, 40 synthetic crops | 0.2231% | 0.0335% | 1.22% | 0.12% |
| Earlier Latin, 24 synthetic crops | 3.4578% | 2.6326% | 12.46% | 10.44% |
| Arabic, 24 real crops | 160.3852% | 109.8003% | 76.48% | 107.74% |

**Arabic WER worsened**, despite lower character error rates. Arabic NFC/whitespace CER changed from 72.10% to 70.53%, with five v3 outputs reaching the 4,096-token cap versus eight v2 outputs. All capped outputs are scored against complete references; insertions and repetition can raise error rates above 100%. See [full v3 results](reports/full_training_v3.json) and [training summary](reports/training_summary_v3.json). Latin results use synthetic images with the same two font families as training, not real scans. Source-book independence and native-speaker certification remain unverified, and Arabic OCR remains unreliable on long text.

V2 completed an earlier 11,043-example pass with 2,761 updates, taking 60.2 hours for training and 63.8 hours including evaluation. Its [weights and public predictions remain available](https://huggingface.co/shah-bakhsh/BalOCR/tree/v2-complete), with [historical metrics](reports/full_training_v2.json).

The earlier pilot and failed GPU run are retained as historical evidence. V1 diagnostics were superseded by v2 crop/paragraph overlap checks.

## New Latin extension

The user supplied a 55,229-record CSV and confirmed that it was originally written in Latin-script Balochi. It contains 54,423 Naganj lexical entries, 770 Labzank poetry records and 36 prose records. Supplied splits are 55,149 training records, 40 validation and 40 test records. The pipeline preserves spelling and accents, packs short lexical spans into image blocks and retains exact source-span metadata. Rendering produced 13,871 accepted images, including 13,565 new training images; seven unsupported-symbol blocks were quarantined. All 55,149 supplied training IDs are represented. The diagnostic comparison reserves one crop per each of the 80 held-out records plus the earlier 48 diagnostics.

The provider authorized training. A source redistribution license and independently verified author/book provenance were not supplied, so this extension's raw CSV, images, reference labels and predictions are not distributed. Only aggregate metrics, checksums, counts and preparation/training code are published. The frozen server training manifest is `4ff13ef163530ddb24dcf4c76f2e203d3ea3424dd1fc0dcda7b87e2e15d90e38`. The exact executed scripts are in `experiments/latin_extension/`; they require the original experiment paths and private input to reproduce that run.

## Frozen v2 archive data

| Data | Images/pairs | Notes |
|---|---:|---|
| Supplied Arabic archive | 10,374 label records; 10,372 PNGs | Source declares CC BY 4.0 and provider linguistic verification |
| Retained Arabic pairs | 10,265 | 4,514 filename links repaired using occurrence suffixes and matching dimensions |
| Excluded Arabic records | 109 | 2 missing images, 46 exact pair duplicates, 61 conflicting image/label records |
| Synthetic Latin images | 930 | 465 text spans, two OFL Noto fonts, 11 original licensed documents |
| Canonical Latin splits | 838 train; 92 validation | Original document groups preserved |
| Total retained image pairs | 11,195 | Includes synthetic variants; not 11,195 independent documents |

Arabic retained labels contain **1,893,658 whitespace words**. The Latin source documents contain **17,268 words**, counted once before rendering. Synthetic images add visual examples, not new authored Balochi language. The Latin sources include scholarly transcription, with diacritics preserved; they do not cover every community spelling convention.

See `reports/arabic_report.json`, `reports/latin_report.json`, `data/prepared/source_metadata/` and `SOURCES.json` for provenance. Archive metadata claims human review; **this project has performed zero native-speaker reviews**. Repaired filename associations are not independently native-reviewed.

## Model and hardware

Initial base: [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6), pinned revision `132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`, Apache 2.0. It is a compact OCR vision model, not a text-only chat model. Native Transformers code loads it with `trust_remote_code=False`, checks loading mismatches and preserves untied pretrained embeddings.

The official Paddle deployment requirements specify GPU compute capability >=7.0. The user's TITAN X Pascal cards are 6.1, so this project uses an **experimental, actually tested FP32/eager-attention path** with the existing Torch `2.14.1+cu126` build. It passed Arabic and Latin generation plus LoRA backward on a 12 GB card, with peak allocated GPU memory 4,304,699,904 bytes for the small preflight. That is not a guarantee that every long input fits. BF16, FlashAttention and quantized training are not enabled. Do not install a newer CUDA build that drops Pascal support.

## Setup

On Linux, starting from the existing Python installation with working CUDA PyTorch:

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-pascal.txt
python -m pytest tests -q
```

For other hardware, install the appropriate PyTorch build separately and omit the Pascal constraint. CPU uses FP32 and needs several GB of free RAM; this laptop's low available RAM makes the Linux server the practical model host.

## Regenerate the data

Download the complete frozen v2 package without a sibling project:

```bash
python tools/download_ocr_release.py --complete \
  --revision 9446db1014b1bc788c0eacbfba9bcd653392362d --output downloaded-data
```

The result includes all canonical/source/quarantine material in `downloaded-data/data/prepared`, plus fonts, attribution, reports and configuration. Without `--complete`, the helper downloads the smaller corrected training experiment into `downloaded-data/prepared`. Every download verifies archive/part checksums, row counts and attribution paths. See [public data files](https://huggingface.co/datasets/shah-bakhsh/BalDataset/tree/main/ocr/canonical).

The complete ZIP is 491,991,763 bytes, SHA256 `c1ecdbfb0e1f09c7058d7d4c25a43d1e5cbc311107cbbc6e81a0d9286717c26a`. An independent Linux download reproduced that hash and passed the manifest, attribution and row-count checks. Receipts are in [reports/complete_data_release_v2.json](reports/complete_data_release_v2.json).

Run from this project folder. `../BalCorpus-Final` is the existing frozen corpus, not a network dependency.

```powershell
python -m balocr.data --archive "C:/Users/Lenovo/Downloads/balochi-ocr-dataset.zip" --output data/prepared
python -m balocr.render --source ../BalCorpus-Final/data/recommended/commercial --fonts assets/fonts --output data/prepared
```

The data release includes the exact Latin source documents and font license snapshots. To regenerate Latin images from those accompanying snapshots, use `--source data/prepared/source_metadata`. Arabic raw labels, the source README and declared license are preserved. Missing/corrupt/conflicting pairs are quarantined rather than relabeled or supplied with invented text.

## Fine-tune

Use a manifest containing only `split=train` rows and keep evaluation IDs outside training. The corrected v2 full training manifest contains 10,205 Arabic and 838 synthetic Latin records. It reserves 48 diagnostic examples (24 Arabic, including 12 longer images, and 24 synthetic Latin images), excluding 60 Arabic records related by exact images or text containment. Regenerate the frozen split with `python -m balocr.splits --data-root data/prepared --config config/experiment-v2.json`. All 11,043 training examples passed CPU encoding, assistant-prefix, complete-label roundtrip and patch-geometry checks; the longest contained 2,861 tokens. This does not establish successful GPU training. Maximum steps are explicit so a run cannot silently spend unlimited GPU time:

```bash
CUDA_VISIBLE_DEVICES=1 python -m balocr.train \
  --manifest data/prepared/train.jsonl --data-root data/prepared \
  --output runs/full --max-steps 2761 --accumulation 4 \
  --max-pixels 401408 --allow-experimental-pascal
```

Use the actual `ceil(full_training_records / 4)` from `training_input_report.json` for one nominal pass; the frozen full manifest has 11,043 records and therefore 2,761 nominal one-pass steps. Each run records the exact input hash, IDs actually seen, rejected over-length records, actual step count and loss history. Over-length labels are rejected whole, never silently truncated. Only the assistant transcription tokens contribute to loss. LoRA adapts decoder query/value projections with rank 8.

## Use the Python SDK

```python
from PIL import Image
from balocr.model import load_model, predict

model, processor = load_model(
    device="cuda:0", adapter="runs/full/adapter", allow_pascal=True
)
model.eval()
result = predict(model, processor, Image.open("page.png").convert("RGB"))
print(result["text"])
print(result["finished"])  # False means generation hit the token cap
```

Omit `adapter` to test the original pretrained model. That does not use a trained BalOCR adapter. OCR reproduces visible text; it does not automatically translate or convert the script.

## Test on a labeled manifest

```bash
python -m balocr.model --manifest data/prepared/evaluation.jsonl \
  --data-root data/prepared --adapter runs/full/adapter --device cuda:0 \
  --allow-experimental-pascal --output runs/full/predictions.jsonl
python -m balocr.metrics --references data/prepared/evaluation.jsonl \
  --predictions runs/full/predictions.jsonl --output runs/full/scores.json
```

Metrics require every reference ID exactly once, score unfinished predictions against the complete reference and report character/word error rates separately for real Arabic and synthetic Latin. Raw CER counts Unicode code points including diacritics; an additional NFC/whitespace-normalized CER also preserves diacritics. Lower is better.

## Evaluation limits

The archive does not identify original source books. Conservative date/duplicate grouping yielded **no defensible Arabic book-independent validation set**; canonical Arabic data is train-only. The corrected v2 experiment reserves 24 Arabic diagnostic images, including 12 longer passages; the first v1 split had crop/paragraph leakage and is superseded. V2 excludes exact image matches, complete-text containment for records of at least 10 words, and five-word-shingle containment of at least 85% relative to the smaller record. It must not be described as a verified unseen-book benchmark. The Latin validation source is a held-out original document, but its images are synthetic. There are no real Latin scan evaluation pairs yet and no certified handwriting benchmark.

Before production use, obtain document-level provenance, real Latin scans with exact transcriptions, and native review of representative unseen Arabic/Latin documents. Character/word error rates on that benchmark should determine whether to ship. General OCR leaderboard scores do not measure Balochi accuracy.

## Rights

Earlier v2 source text and paired Arabic data: CC BY 4.0 declarations, with individual attribution in `SOURCES.json` and source metadata. The new privately held Latin CSV has user-provided training authorization and an unspecified source redistribution license. Noto fonts: SIL OFL 1.1, in `assets/fonts/*-OFL.txt`. Base model and published adapters: Apache 2.0. Project code: MIT. Synthetic rendering is explicitly documented as a modification of source text presentation.
