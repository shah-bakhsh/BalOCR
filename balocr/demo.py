"""Bounded CPU demo of the completed, pinned BalOCR v2 adapter."""
from functools import lru_cache
from threading import Lock
import time

from PIL import Image, ImageOps

from .model import load_model, predict

_model_lock = Lock()
ADAPTER_MODEL = 'shah-bakhsh/BalOCR'
ADAPTER_REVISION = '01e46f15f5232ff51b70c2921e65c84c4fad7544'


def prepare_image(image):
    if image is None:
        raise ValueError('Upload a printed page or text crop first.')
    if not isinstance(image, Image.Image):
        raise ValueError('Upload a supported image file.')
    if image.width * image.height > 25_000_000:
        raise ValueError('Use an image below 25 megapixels, or crop the page.')
    image = ImageOps.exif_transpose(image)
    if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        background = Image.new('RGBA', image.size, 'white')
        image = Image.alpha_composite(background, rgba)
    return image.convert('RGB')


def format_result(result, elapsed):
    status = f"{elapsed:.1f} seconds · {result['generated_tokens']} output tokens."
    if not result['finished']:
        status += ' **Output may be incomplete:** the length limit was reached. Increase the limit or use a smaller crop.'
    return result['text'], status


@lru_cache(maxsize=1)
def _load_ocr():
    import torch
    from huggingface_hub import snapshot_download
    torch.set_num_threads(2)
    adapter = snapshot_download(ADAPTER_MODEL, revision=ADAPTER_REVISION, token=False,
                                allow_patterns=['adapter_config.json', 'adapter_model.safetensors'])
    try:
        model, processor = load_model(device='cpu', adapter=adapter)
    except Exception as exc:
        # Initialization has no user-image content. Retain its diagnostic cause.
        print(f'Model initialization failed ({type(exc).__name__}): {exc}', flush=True)
        raise
    model.eval()
    return model, processor


def recognize(image, max_tokens=768):
    image = prepare_image(image)
    if (isinstance(max_tokens, bool) or not isinstance(max_tokens, (int, float))
            or not 128 <= max_tokens <= 2048 or int(max_tokens) != max_tokens):
        raise ValueError('Choose an output length from 128 to 2048 tokens.')
    started = time.monotonic()
    # Also serialize direct calls outside Gradio; concurrent loading duplicates
    # several GB of model weights on the small CPU host.
    with _model_lock:
        model, processor = _load_ocr()
        result = predict(model, processor, image, max_new_tokens=int(max_tokens), max_pixels=225792)
    return format_result(result, time.monotonic() - started)
