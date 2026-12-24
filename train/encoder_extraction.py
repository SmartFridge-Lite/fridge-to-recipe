"""
Extracts the image-only half of the published model and saves it in full and half precision.

Output:
  models/encoder_full_precision.safetensors   the image half, no number changed (144 MB)
  models/encoder.safetensors                  the same at half precision (72 MB); the notebook loads this
"""
from pathlib import Path

from safetensors.torch import load_file, save_file

MODELS = Path(__file__).resolve().parents[1] / 'models'

# 1. Extract the image-only layers: keep the parts named visual.*, which drops the text half.
whole = load_file(MODELS / 'encoder_original.safetensors')
image = {k[len('visual.'):]: v for k, v in whole.items() if k.startswith('visual.')}
save_file(image, MODELS / 'encoder_full_precision.safetensors')

# 2. Half precision: store each number in 2 bytes instead of 4. Whole-number counters are left as they are.
half = {k: v.half() if v.is_floating_point() else v for k, v in image.items()}
save_file(half, MODELS / 'encoder.safetensors')
